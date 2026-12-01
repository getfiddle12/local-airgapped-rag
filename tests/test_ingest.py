"""Unit tests for deterministic PDF ingestion helpers."""

import unittest
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from ingest import catalog_key, chunk_text, domain_for_path, point_id


class IngestTests(unittest.TestCase):
    def test_folder_to_domain_mapping(self):
        root = Path("data")
        cases = {
            "01_RAG_Cyber": "cyber",
            "02_RAG_AI_Agents": "ai_agents",
            "03_RAG_Scripting_Code": "scripting",
            "other": "general",
        }
        for folder, expected in cases.items():
            with self.subTest(folder=folder):
                self.assertEqual(
                    domain_for_path(root / folder / "book.pdf", root), expected
                )

    def test_chunk_text_splits_and_preserves_content(self):
        result = chunk_text("First sentence. Second sentence.\n\nNew paragraph.")
        self.assertEqual(result, ["First sentence.\nSecond sentence.\nNew paragraph."])

    def test_uuid5_is_deterministic(self):
        expected = str(uuid5(NAMESPACE_URL, "cyber:book.pdf:p2:c3"))
        self.assertEqual(point_id("cyber", "book.pdf", 2, 3), expected)
        self.assertEqual(
            point_id("cyber", "book.pdf", 2, 3),
            point_id("cyber", "book.pdf", 2, 3),
        )
        self.assertNotEqual(
            point_id("cyber", "book.pdf", 2, 3),
            point_id("ai_agents", "book.pdf", 2, 3),
        )

    def test_catalog_keys_keep_same_filename_in_separate_domains(self):
        cyber_key = catalog_key("technical_docs", "cyber", "shared.pdf")
        agents_key = catalog_key("technical_docs", "ai_agents", "shared.pdf")
        entries = {cyber_key: {"domain": "cyber"}, agents_key: {"domain": "ai_agents"}}

        self.assertEqual(len(entries), 2)
        self.assertNotEqual(cyber_key, agents_key)


if __name__ == "__main__":
    unittest.main()
