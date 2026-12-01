"""Unit tests for building the local ToC index."""

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from build_toc_index import build_index, main, write_index


class BuildTocIndexTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.catalog_path = self.root / "catalog.json"

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_catalog(self, entries):
        self.catalog_path.write_text(json.dumps(entries), encoding="utf-8")

    def test_filters_domains_deduplicates_and_calculates_page_spans(self):
        self.write_catalog(
            [
                {"source_file": "legacy.pdf", "page_count": 5, "toc": []},
                {"source_file": "bad-domain.pdf", "domain": "general", "toc": []},
                {
                    "source_file": "book.pdf",
                    "domain": "cyber",
                    "page_count": 12,
                    "toc": [],
                },
                {
                    "source_file": "book.pdf",
                    "domain": "cyber",
                    "page_count": 12,
                    "toc": [
                        {"level": 1, "title": "Intro", "page": 0},
                        {"level": 1, "title": "Introduction", "page": 3},
                        {"level": 2, "title": "AD", "page": 4},
                        {"level": 3, "title": "Deep detail", "page": 7},
                        {"level": 2, "title": "Conclusion", "page": 10},
                        {"level": 2, "title": "Invalid", "page": True},
                    ],
                },
                {
                    "source_file": "other.pdf",
                    "domain": "ai_agents",
                    "page_count": 4,
                    "toc": [{"level": 1, "title": "Only", "page": 8}],
                },
            ]
        )

        stderr = StringIO()
        with redirect_stderr(stderr):
            index = build_index(self.catalog_path, max_level=2)

        self.assertIn("duplicate catalog entries for book.pdf", stderr.getvalue())
        self.assertEqual(index["schema_version"], "1.0")
        self.assertEqual(index["domains"]["scripting"], [])
        cyber_book = index["domains"]["cyber"][0]
        self.assertEqual(cyber_book["source_file"], "book.pdf")
        self.assertTrue(cyber_book["has_toc"])
        self.assertEqual(
            cyber_book["chapters"],
            [
                {"level": 1, "title": "Introduction", "start_page": 3, "end_page": 3},
                {"level": 2, "title": "AD", "start_page": 4, "end_page": 9},
                {"level": 2, "title": "Conclusion", "start_page": 10, "end_page": 12},
            ],
        )
        agent_book = index["domains"]["ai_agents"][0]
        self.assertEqual(agent_book["chapters"][0]["start_page"], 4)
        self.assertEqual(agent_book["chapters"][0]["end_page"], 4)
        self.assertFalse(agent_book["has_toc"])

    def test_latest_entry_wins_when_both_have_no_toc(self):
        self.write_catalog(
            [
                {"source_file": "book.pdf", "domain": "cyber", "page_count": 5, "toc": []},
                {"source_file": "book.pdf", "domain": "ai_agents", "page_count": 9, "toc": []},
            ]
        )
        with redirect_stderr(StringIO()):
            index = build_index(self.catalog_path, max_level=2)
        self.assertEqual(index["domains"]["cyber"], [])
        self.assertEqual(index["domains"]["ai_agents"][0]["page_count"], 9)

    def test_empty_or_single_entry_toc_uses_has_toc_false(self):
        self.write_catalog(
            [
                {"source_file": "empty.pdf", "domain": "scripting", "page_count": 0, "toc": []},
                {
                    "source_file": "one.pdf",
                    "domain": "scripting",
                    "toc": [{"level": 1, "title": "One", "page": 2}],
                },
            ]
        )
        index = build_index(self.catalog_path, max_level=2)
        books = {book["source_file"]: book for book in index["domains"]["scripting"]}
        self.assertFalse(books["empty.pdf"]["has_toc"])
        self.assertFalse(books["one.pdf"]["has_toc"])
        self.assertEqual(books["one.pdf"]["chapters"][0]["end_page"], 2)

    def test_write_index_and_stats_cli(self):
        self.write_catalog(
            [{"source_file": "book.pdf", "domain": "cyber", "toc": []}]
        )
        output_path = self.root / "toc_index.json"
        stdout = StringIO()
        with redirect_stdout(stdout):
            main(["--catalog", str(self.catalog_path), "--output", str(output_path), "--stats"])

        actual = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(actual["schema_version"], "1.0")
        self.assertEqual(
            stdout.getvalue().splitlines(),
            [
                "cyber: books=1, chapters=0, estimated_tokens="
                + str(
                    len(
                        json.dumps(
                            actual["domains"]["cyber"], separators=(",", ":")
                        ).encode("utf-8")
                    )
                    // 4
                ),
                "ai_agents: books=0, chapters=0, estimated_tokens=0",
                "scripting: books=0, chapters=0, estimated_tokens=0",
            ],
        )

    def test_write_index_preserves_utf8_and_schema_order(self):
        output_path = self.root / "index.json"
        write_index(
            {"schema_version": "1.0", "domains": {"cyber": [{"title": "Résumé"}]}},
            output_path,
        )
        serialized = output_path.read_text(encoding="utf-8")
        self.assertIn("Résumé", serialized)
        self.assertLess(serialized.index("schema_version"), serialized.index("domains"))
        self.assertTrue(serialized.endswith("\n"))


if __name__ == "__main__":
    unittest.main()
