"""Unit tests for domain-scoped query planning."""

import io
import json
import os
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import plan_queries


class PlanQueriesTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.index_path = Path(self.temp_dir.name) / "toc_index.json"
        self.books = [
            {
                "source_file": "cyber.pdf", "page_count": 10, "has_toc": True,
                "chapters": [{"level": 1, "title": "Threats", "start_page": 2, "end_page": 5}],
            },
            {
                "source_file": "whole.pdf", "page_count": 7, "has_toc": False,
                "chapters": [],
            },
        ]
        self.index_path.write_text(json.dumps({"domains": {"cyber": self.books, "ai_agents": [{"source_file": "other.pdf"}], "scripting": []}}), encoding="utf-8")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_compact_prompt_filters_to_selected_domain_and_fields(self):
        books = plan_queries.load_domain_index(self.index_path, "cyber")
        stage_one = plan_queries.shortlist_messages("goal", "cyber", books)
        prompt_one = stage_one[1]["content"]
        self.assertIn("cyber.pdf", prompt_one)
        self.assertIn("whole.pdf", prompt_one)
        self.assertNotIn("Threats", prompt_one)
        self.assertNotIn("other.pdf", prompt_one)

        stage_two = plan_queries.chapter_plan_messages("goal", "cyber", [books[0]], 4)
        prompt_two = stage_two[1]["content"]
        self.assertIn("BOOK: cyber.pdf (pages=10, has_toc=True)", prompt_two)
        self.assertIn("- [2-5] Threats", prompt_two)
        self.assertNotIn("whole.pdf", prompt_two)
        self.assertIn("ONLY books and chapters directly relevant", prompt_two)
        self.assertIn("ignore unrelated books", prompt_two)

    def test_chapter_prompt_stays_compact_for_large_shortlisted_tocs(self):
        books = [
            {
                "source_file": f"book-{book_index}.pdf", "page_count": 400,
                "has_toc": True,
                "chapters": [
                    {"title": f"Threat detection chapter {chapter_index} and detailed procedure", "start_page": chapter_index + 1, "end_page": chapter_index + 2}
                    for chapter_index in range(120)
                ],
            }
            for book_index in range(2)
        ]
        messages = plan_queries.chapter_plan_messages("threat detection", "cyber", books, 4)
        prompt_chars = sum(len(message["content"]) for message in messages)
        self.assertLess(prompt_chars // 4, 1500)
        prompt = messages[1]["content"]
        self.assertIn("BOOK: book-0.pdf", prompt)
        self.assertIn("BOOK: book-1.pdf", prompt)

    def test_ollama_payload_contains_strict_json_schema_and_required_chat_options(self):
        books = plan_queries.load_domain_index(self.index_path, "cyber")
        client = Mock()
        client.chat.return_value = {"message": {"content": '{"steps": []}'}}
        plan_queries.call_ollama(
            client, "qwen3:14b",
            plan_queries.chapter_plan_messages("goal", "cyber", books, 3),
            32768,
            plan_queries.response_schema(3, books),
        )
        payload = client.chat.call_args.kwargs
        self.assertEqual(payload["stream"], False)
        self.assertNotIn("think", payload)
        self.assertEqual(payload["options"], {"temperature": 0, "num_ctx": 32768})
        self.assertEqual(payload["format"]["properties"]["steps"]["maxItems"], 3)
        item = payload["format"]["properties"]["steps"]["items"]
        self.assertEqual(set(item["required"]), {"book", "chapter", "page_range", "rag_query", "rationale"})
        self.assertEqual(item["properties"]["book"]["enum"], ["cyber.pdf", "whole.pdf"])

    def test_generate_plan_calls_shortlist_then_chapter_plan(self):
        books = plan_queries.load_domain_index(self.index_path, "cyber")
        raw_steps = {"steps": [{"book": "cyber.pdf", "chapter": "Threats", "page_range": [2, 5], "rag_query": "signals", "rationale": "Find evidence."}]}
        client = Mock()
        client.chat.side_effect = [
            {"message": {"content": json.dumps({"books": ["cyber.pdf"]})}},
            {"message": {"content": json.dumps(raw_steps)}},
        ]
        steps = plan_queries.generate_plan(client, "Threats", "cyber", books, num_ctx=20480)
        self.assertEqual(steps[0]["book"], "cyber.pdf")
        self.assertEqual(client.chat.call_count, 2)
        shortlist_call, chapter_call = client.chat.call_args_list
        self.assertEqual(set(shortlist_call.kwargs["format"]["required"]), {"books"})
        self.assertEqual(shortlist_call.kwargs["options"]["num_ctx"], 20480)
        self.assertNotIn("think", shortlist_call.kwargs)
        self.assertEqual(chapter_call.kwargs["format"]["properties"]["steps"]["maxItems"], 4)
        self.assertIn("BOOK: cyber.pdf", chapter_call.kwargs["messages"][1]["content"])
        self.assertNotIn("whole.pdf", chapter_call.kwargs["messages"][1]["content"])

    def test_empty_shortlist_falls_back_to_keyword_overlap(self):
        books = plan_queries.load_domain_index(self.index_path, "cyber")
        plan = {"steps": [{"book": "cyber.pdf", "chapter": "Threats", "page_range": [2, 5], "rag_query": "threat signals", "rationale": "Find relevant evidence."}]}
        client = Mock()
        client.chat.side_effect = [
            {"message": {"content": '{"books": []}'}},
            {"message": {"content": json.dumps(plan)}},
        ]
        steps = plan_queries.generate_plan(client, "Threats", "cyber", books)
        self.assertEqual(steps[0]["book"], "cyber.pdf")
        stage_two_prompt = client.chat.call_args_list[1].kwargs["messages"][1]["content"]
        self.assertIn("cyber.pdf", stage_two_prompt)
        self.assertNotIn("whole.pdf", stage_two_prompt)

    def test_generate_plan_warns_when_validation_drops_raw_steps(self):
        books = plan_queries.load_domain_index(self.index_path, "cyber")
        client = Mock()
        client.chat.side_effect = [
            {"message": {"content": '{"books": ["cyber.pdf"]}'}},
            {"message": {"content": json.dumps({"steps": [{"book": "invented.pdf", "chapter": "Threats", "page_range": [1, 2], "rag_query": "query", "rationale": "reason"}]})}},
        ]
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            steps = plan_queries.generate_plan(client, "Threats", "cyber", books)
        self.assertEqual(steps, [])
        self.assertIn("plan validation dropped 1 of 1 raw step(s)", stderr.getvalue())

    def test_num_ctx_is_passed_for_planning_and_synthesis(self):
        plan = {"steps": [{"book": "cyber.pdf", "chapter": "Threats", "page_range": [2, 5], "rag_query": "signals", "rationale": "Find evidence."}]}
        client = Mock()
        client.chat.side_effect = [
            {"message": {"content": '{"books": ["cyber.pdf"]}'}},
            {"message": {"content": json.dumps(plan)}},
            {"message": {"content": "Grounded answer [cyber.pdf, p. 3]."}},
        ]
        output = io.StringIO()
        with (
            patch("plan_queries.load_dotenv"),
            patch("plan_queries.create_ollama_client", return_value=client),
            patch("plan_queries.retrieve_step", return_value=[{"source_file": "cyber.pdf", "page_number": 3, "text": "Evidence"}]),
            redirect_stdout(output),
        ):
            status = plan_queries.main([
                "--domain", "cyber", "--toc-index", str(self.index_path), "--execute", "--synthesize",
                "--num-ctx", "32768", "--json", "goal",
            ])
        self.assertEqual(status, 0)
        result = json.loads(output.getvalue())
        self.assertEqual(result["answer"], "Grounded answer [cyber.pdf, p. 3].")
        self.assertEqual(client.chat.call_count, 3)
        for call in client.chat.call_args_list:
            self.assertEqual(call.kwargs["options"], {"temperature": 0, "num_ctx": 32768})
        self.assertNotIn("think", client.chat.call_args_list[0].kwargs)
        self.assertNotIn("think", client.chat.call_args_list[1].kwargs)
        self.assertIs(client.chat.call_args_list[2].kwargs["think"], False)

    def test_dotenv_host_fallback_and_api_key_authorization(self):
        token = "test-secret-token"
        plan = {"steps": [{"book": "cyber.pdf", "chapter": "Threats", "page_range": [2, 5], "rag_query": "signals", "rationale": "Find evidence."}]}
        client = Mock()
        client.chat.return_value = {"message": {"content": json.dumps(plan)}}
        created = {}

        def fake_client(*, host, headers):
            created.update(host=host, headers=headers)
            return client

        def fake_load_dotenv(path):
            self.assertEqual(Path(path), Path(plan_queries.__file__).parent / ".env")
            os.environ["OLLAMA_HOST"] = "http://dotenv-host:11434"
            os.environ["OLLAMA_API_KEY"] = token

        output = io.StringIO()
        env = {"OLLAMA_URL": "", "OLLAMA_HOST": "", "OLLAMA_API_KEY": ""}
        with (
            patch.dict(os.environ, env, clear=False),
            patch("plan_queries.load_dotenv", side_effect=fake_load_dotenv) as dotenv,
            patch.dict("sys.modules", {"ollama": types.SimpleNamespace(Client=fake_client)}),
            redirect_stdout(output),
        ):
            status = plan_queries.main([
                "--domain", "cyber", "--toc-index", str(self.index_path), "--json", "goal",
            ])
        self.assertEqual(status, 0)
        dotenv.assert_called_once()
        self.assertEqual(created["host"], "http://dotenv-host:11434")
        self.assertEqual(created["headers"], {"Authorization": f"Bearer {token}"})
        self.assertNotIn(token, output.getvalue())

    def test_ollama_host_resolution_precedence(self):
        with patch.dict(os.environ, {"OLLAMA_URL": "http://url-env", "OLLAMA_HOST": "http://host-env"}):
            self.assertEqual(plan_queries.resolve_ollama_host("http://explicit"), "http://explicit")
            self.assertEqual(plan_queries.resolve_ollama_host(), "http://url-env")
        with patch.dict(os.environ, {"OLLAMA_URL": "", "OLLAMA_HOST": "http://host-env"}):
            self.assertEqual(plan_queries.resolve_ollama_host(), "http://host-env")
        with patch.dict(os.environ, {"OLLAMA_URL": "", "OLLAMA_HOST": ""}):
            self.assertEqual(plan_queries.resolve_ollama_host(), "http://localhost:11434")

    def test_guardrails_drop_unknown_books_and_clamp_page_ranges(self):
        books = plan_queries.load_domain_index(self.index_path, "cyber")
        steps = plan_queries.validate_steps([
            {"book": "invented.pdf", "chapter": "Threats", "page_range": [1, 2]},
            {"book": "cyber.pdf", "chapter": "Threats", "page_range": [-4, 99], "rag_query": "signals"},
            {"book": "cyber.pdf", "chapter": "Threats", "page_range": [9, 3]},
        ], books, 4)
        self.assertEqual(len(steps), 2)
        self.assertEqual(steps[0]["page_range"], [1, 10])
        self.assertEqual(steps[1]["page_range"], [3, 9])

    def test_non_toc_book_forces_full_book_and_no_page_range(self):
        books = plan_queries.load_domain_index(self.index_path, "cyber")
        steps = plan_queries.validate_steps([
            {"book": "whole.pdf", "chapter": "invented", "page_range": [2, 4]},
        ], books, 4)
        self.assertEqual(steps[0]["chapter"], "Full Book")
        self.assertIsNone(steps[0]["page_range"])

    def test_execute_attaches_citations_from_query_main(self):
        citation = {"source_file": "cyber.pdf", "page_number": 3, "text": "Evidence"}
        query_json = json.dumps({"citations": [citation]})
        query_buffer = io.StringIO()

        def fake_query_main(argv):
            self.assertIn("--retrieve-only", argv)
            self.assertIn("--json", argv)
            print(query_json)
            return 0

        plan = {"steps": [{"book": "cyber.pdf", "chapter": "Threats", "page_range": [2, 5], "rag_query": "signals", "rationale": "Find evidence."}]}
        fake_query = types.SimpleNamespace(main=fake_query_main)
        shortlist = json.dumps({"books": ["cyber.pdf"]})
        with (
            patch("plan_queries.load_dotenv"),
            patch("plan_queries.create_ollama_client", return_value=Mock()),
            patch("plan_queries.call_ollama", side_effect=[shortlist, json.dumps(plan)]),
            patch.dict("sys.modules", {"query": fake_query}),
            redirect_stdout(query_buffer),
        ):
            status = plan_queries.main([
                "--domain", "cyber", "--toc-index", str(self.index_path), "--execute", "--json", "goal",
            ])
        result = json.loads(query_buffer.getvalue())
        self.assertEqual(status, 0)
        self.assertEqual(result["steps"][0]["citations"], [citation])
        self.assertTrue(result["executed"])

    def test_json_output_is_single_parseable_object_with_exact_keys(self):
        plan = {"steps": [{"book": "cyber.pdf", "chapter": "Threats", "page_range": [2, 5], "rag_query": "signals", "rationale": "Find evidence."}]}
        shortlist = json.dumps({"books": ["cyber.pdf"]})
        output = io.StringIO()
        with patch("plan_queries.load_dotenv"), patch("plan_queries.create_ollama_client", return_value=Mock()), patch("plan_queries.call_ollama", side_effect=[shortlist, json.dumps(plan)]), redirect_stdout(output):
            status = plan_queries.main([
                "--domain", "cyber", "--toc-index", str(self.index_path), "--json", "goal",
            ])
        result = json.loads(output.getvalue())
        self.assertEqual(status, 0)
        self.assertEqual(set(result), {"schema_version", "goal", "domain", "executed", "steps", "answer", "meta"})
        self.assertEqual(result["schema_version"], "1.0")
        self.assertFalse(result["executed"])
        self.assertEqual(result["steps"][0]["citations"], [])
        self.assertIsNone(result["answer"])
        self.assertEqual(result["meta"]["step_count"], 1)


if __name__ == "__main__":
    unittest.main()
