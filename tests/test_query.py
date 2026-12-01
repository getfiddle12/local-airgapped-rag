"""Unit tests for query catalog and domain filter helpers."""

import json
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from query import (
    build_query_filter,
    load_books,
    main,
    parse_page_range,
    prompt_interactive_scope,
)


class QueryTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.catalog_path = Path(self.temp_dir.name) / "catalog.json"
        self.catalog_path.write_text(json.dumps([
            {"source_file": "same.pdf", "collection": "technical_docs", "domain": "cyber"},
            {"source_file": "same.pdf", "collection": "technical_docs", "domain": "ai_agents"},
            {"source_file": "legacy.pdf", "collection": "technical_docs"},
        ]))
        self.toc_path = Path(self.temp_dir.name) / "toc_index.json"
        self.toc_path.write_text("{}", encoding="utf-8")
        self.catalog_patcher = patch("query.CATALOG_PATH", self.catalog_path)
        self.catalog_patcher.start()
        self.toc_patcher = patch("query.TOC_INDEX_PATH", self.toc_path)
        self.toc_patcher.start()

    def tearDown(self):
        self.catalog_patcher.stop()
        self.toc_patcher.stop()
        self.temp_dir.cleanup()

    def test_load_books_filters_by_domain_and_keeps_legacy_when_unfiltered(self):
        self.assertEqual(len(load_books("technical_docs")), 3)
        books = load_books("technical_docs", "ai_agents")
        self.assertEqual([book["domain"] for book in books], ["ai_agents"])

    def test_build_query_filter_for_domain_only(self):
        query_filter = build_query_filter(domain="cyber")
        self.assertEqual(
            [(condition.key, condition.match.value) for condition in query_filter.must],
            [("domain", "cyber")],
        )

    def test_build_query_filter_for_book_only_includes_catalog_domain(self):
        query_filter = build_query_filter(
            selected_book={"source_file": "same.pdf", "domain": "ai_agents"}
        )
        self.assertEqual(
            [(condition.key, condition.match.value) for condition in query_filter.must],
            [("domain", "ai_agents"), ("source_file", "same.pdf")],
        )

    def test_build_query_filter_combines_domain_and_book(self):
        query_filter = build_query_filter(
            domain="ai_agents",
            selected_book={"source_file": "same.pdf", "domain": "ai_agents"},
        )
        self.assertEqual(
            [(condition.key, condition.match.value) for condition in query_filter.must],
            [("domain", "ai_agents"), ("source_file", "same.pdf")],
        )

    def test_build_query_filter_adds_inclusive_page_range(self):
        query_filter = build_query_filter(
            domain="cyber",
            selected_book={"source_file": "same.pdf", "domain": "cyber"},
            page_range=(8, 11),
        )
        page_condition = query_filter.must[-1]
        self.assertEqual(page_condition.key, "page_number")
        self.assertEqual(page_condition.range.gte, 8)
        self.assertEqual(page_condition.range.lte, 11)

    def test_parse_page_range(self):
        self.assertEqual(parse_page_range("8:11"), (8, 11))
        for value in ("11:8", "eight:11", "0:2", "-1:2", "2:0", "2: "):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_page_range(value)

    def test_json_retrieve_only_emits_schema_without_chat(self):
        stdout = io.StringIO()
        hit = SimpleNamespace(
            payload={
                "source_file": "same.pdf",
                "domain": "cyber",
                "page_number": 9,
                "chunk_index": 2,
                "text": "A useful chunk.",
            },
            score=0.87,
        )
        ollama_client = SimpleNamespace(
            embed=lambda **_kwargs: {"embeddings": [[0.1, 0.2]]},
            chat=unittest.mock.Mock(),
        )
        qdrant_client = SimpleNamespace(
            query_points=Mock(return_value=SimpleNamespace(points=[hit]))
        )
        with (
            redirect_stdout(stdout),
            patch("query.load_dotenv"),
            patch("query.ollama.Client", return_value=ollama_client),
            patch("query.QdrantClient", return_value=qdrant_client),
        ):
            status = main(
                ["--json", "--retrieve-only", "--page-range", "8:11", "find it"]
            )

        output = json.loads(stdout.getvalue())
        self.assertEqual(status, 0)
        self.assertEqual(
            set(output),
            {"schema_version", "query", "filters", "mode", "answer", "citations", "meta"},
        )
        self.assertEqual(output["schema_version"], "1.0")
        self.assertEqual(output["query"], "find it")
        self.assertEqual(output["filters"]["page_range"], [8, 11])
        self.assertEqual(output["mode"], "retrieve_only")
        self.assertIsNone(output["answer"])
        self.assertEqual(output["citations"][0]["page_number"], 9)
        self.assertEqual(output["meta"]["result_count"], 1)
        ollama_client.chat.assert_not_called()

    def test_json_invalid_page_range_emits_error_and_nonzero_status(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            status = main(["--json", "--page-range", "11:8", "find it"])
        output = json.loads(stdout.getvalue())
        self.assertEqual(status, 1)
        self.assertEqual(output["schema_version"], "1.0")
        self.assertEqual(output["error"]["code"], "invalid_page_range")
        self.assertIn("less than or equal", output["error"]["message"])

    def test_interactive_scope_opt_out_with_zero_and_enter(self):
        with redirect_stdout(io.StringIO()):
            with patch("builtins.input", side_effect=["", "0", ""]):
                scope = prompt_interactive_scope("technical_docs")
        self.assertEqual(scope, ("technical_docs", None, None))

    def test_interactive_scope_opt_out_with_enter(self):
        with redirect_stdout(io.StringIO()):
            with patch("builtins.input", side_effect=["", "", ""]):
                scope = prompt_interactive_scope("technical_docs")
        self.assertEqual(scope, ("technical_docs", None, None))

    def test_interactive_scope_selects_smart_toc_planner_with_s(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout), patch("builtins.input", side_effect=["", "1", "S"]):
            scope = prompt_interactive_scope("technical_docs")
        self.assertEqual(scope[:2], ("technical_docs", "cyber"))
        self.assertEqual(scope[2], {"_smart": True})
        self.assertIn("[Enter] All books in domain (0 also selects all)", stdout.getvalue())
        self.assertIn("[S] Smart ToC Planner (Ollama narrows books & chapters automatically)", stdout.getvalue())

    def test_smart_cli_plans_retrieves_deduplicates_and_synthesizes(self):
        stdout = io.StringIO()
        hit = SimpleNamespace(
            payload={
                "source_file": "same.pdf", "domain": "cyber", "page_number": 3,
                "chunk_index": 2, "text": "Grounded evidence.",
            },
            score=0.9,
        )
        ollama_client = SimpleNamespace(
            embed=lambda **_kwargs: {"embeddings": [[0.1, 0.2]]},
            chat=lambda **_kwargs: iter([{"message": {"content": "Answer [1]."}}]),
        )
        qdrant_client = SimpleNamespace(
            query_points=Mock(return_value=SimpleNamespace(points=[hit]))
        )
        plan = [
            {"book": "same.pdf", "chapter": "Threats", "page_range": [2, 5], "rag_query": "signals"},
            {"book": "same.pdf", "chapter": "Threats", "page_range": [2, 5], "rag_query": "indicators"},
        ]
        with (
            redirect_stdout(stdout),
            patch("query.load_dotenv"),
            patch("query.ollama.Client", return_value=ollama_client),
            patch("query.QdrantClient", return_value=qdrant_client),
            patch("plan_queries.load_domain_index", return_value=[{"source_file": "same.pdf"}]),
            patch("plan_queries.generate_plan", return_value=plan) as generate_plan,
        ):
            status = main([
                "--json", "--collection", "technical_docs", "--domain", "cyber", "--smart", "find it",
            ])

        output = json.loads(stdout.getvalue())
        self.assertEqual(status, 0)
        self.assertEqual(output["answer"], "Answer [1].")
        self.assertEqual(len(output["citations"]), 1)
        self.assertEqual(output["citations"][0]["source_file"], "same.pdf")
        self.assertEqual(generate_plan.call_args.args[1:3], ("find it", "cyber"))
        self.assertEqual(qdrant_client.query_points.call_count, 2)

    def test_smart_cli_requires_a_supported_domain(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            status = main(["--json", "--smart", "find it"])
        output = json.loads(stdout.getvalue())
        self.assertEqual(status, 1)
        self.assertEqual(output["error"]["code"], "argument_error")

    def test_interactive_starts_at_ask_without_scope_menu(self):
        stdout = io.StringIO()
        with (
            redirect_stdout(stdout),
            patch("query.load_dotenv"),
            patch("query.ollama.Client"),
            patch("query.QdrantClient"),
            patch("builtins.input", side_effect=["quit"]) as prompt,
        ):
            self.assertEqual(main([]), 0)
        self.assertEqual(prompt.call_args.args[0], "Ask> ")
        self.assertNotIn("Select collection", stdout.getvalue())

    def test_manual_flag_opens_scope_wizard(self):
        stdout = io.StringIO()
        with (
            redirect_stdout(stdout),
            patch("query.load_dotenv"),
            patch("query.ollama.Client"),
            patch("query.QdrantClient"),
            patch("builtins.input", side_effect=["", "", "", "quit"]) as mock_input,
        ):
            self.assertEqual(main(["--manual"]), 0)
        self.assertTrue(any(
            call.args and "Select collection" in call.args[0]
            for call in mock_input.call_args_list
        ))

    def test_inline_focus_and_reset_commands(self):
        stdout = io.StringIO()
        inputs = ["/focus", "", "", "", "/reset", "quit"]
        with (
            redirect_stdout(stdout), patch("query.load_dotenv"),
            patch("query.ollama.Client"), patch("query.QdrantClient"),
            patch("builtins.input", side_effect=inputs),
            patch("query.prompt_interactive_scope", wraps=prompt_interactive_scope) as scope_prompt,
        ):
            self.assertEqual(main([]), 0)
        # The only scope prompt comes from the explicit inline /focus command.
        self.assertEqual(scope_prompt.call_count, 1)
        self.assertEqual(scope_prompt.call_args.args, ("technical_docs",))
        self.assertIn("Focus:", stdout.getvalue())
        self.assertIn("Focus and Smart ToC mode reset.", stdout.getvalue())

    def test_followup_number_selects_grounded_question(self):
        stdout = io.StringIO()
        hit = SimpleNamespace(payload={
            "source_file": "same.pdf", "domain": "cyber", "page_number": 9,
            "chunk_index": 2, "text": "Detection evidence.",
        }, score=0.9)
        chat = Mock(side_effect=[
            iter([{"message": {"content": "Answer [1]."}}]),
            iter([{"message": {"content": "Drilled down [1]."}}]),
        ])
        ollama_client = SimpleNamespace(
            embed=lambda **_kwargs: {"embeddings": [[0.1, 0.2]]}, chat=chat,
        )
        qdrant_client = SimpleNamespace(
            query_points=Mock(return_value=SimpleNamespace(points=[hit]))
        )
        with (
            redirect_stdout(stdout), patch("query.load_dotenv"),
            patch("query.ollama.Client", return_value=ollama_client),
            patch("query.QdrantClient", return_value=qdrant_client),
            patch("builtins.input", side_effect=["find signals", "1", "quit"]),
        ):
            self.assertEqual(main(["--domain", "cyber"]), 0)
        self.assertIn("[1] What evidence on page 9 of same.pdf supports this?", stdout.getvalue())
        second_question = chat.call_args_list[1].kwargs["messages"][-1]["content"]
        self.assertIn("What evidence on page 9 of same.pdf supports this?", second_question)

    def test_refine_command_uses_toc_and_review_choice(self):
        stdout = io.StringIO()
        ollama_client = SimpleNamespace(
            chat=Mock(return_value={"message": {"content": "1. Target prompt\n2. Variation A\n3. Variation B"}})
        )
        with (
            redirect_stdout(stdout), patch("query.load_dotenv"),
            patch("query.ollama.Client", return_value=ollama_client),
            patch("query.QdrantClient"),
            patch("builtins.input", side_effect=["/refine investigate signals", "cancel", "quit"]) as mock_input,
        ):
            self.assertEqual(main(["--domain", "cyber"]), 0)
        self.assertIn("Variation A", stdout.getvalue())
        self.assertTrue(any(
            call.args and "[Enter to run / edit / cancel]" in call.args[0]
            for call in mock_input.call_args_list
        ))
        ollama_client.chat.assert_called_once()


if __name__ == "__main__":
    unittest.main()
