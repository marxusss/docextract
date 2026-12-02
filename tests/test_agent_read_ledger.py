import unittest
from unittest.mock import Mock, patch

from metric_toolkit.agent_tools import DocumentTools
from metric_toolkit.config import AgentConfig, RetrievalConfig, ToolkitConfig
from metric_toolkit.documents import ParsedDocument


class AgentReadLedgerTests(unittest.TestCase):
    def test_bounded_search_paginates_full_document(self):
        pages = {str(i): f"page {i}" for i in range(1, 6)}
        index_factory = Mock()
        index_factory.return_value.rank.return_value = [
            {"page": page, "score": 1} for page in pages
        ]
        config = ToolkitConfig(
            agent=AgentConfig(max_search_results=2),
            retrieval=RetrievalConfig(strategy="lexical", max_pages=None),
        )
        tools = DocumentTools(None, config, pages=pages, index_factory=index_factory)
        first = tools.search("query")
        self.assertEqual([hit["page"] for hit in first["hits"]], ["1", "2"])
        self.assertEqual(first["total_hits"], 5)
        second = tools.search("query", offset=first["next_offset"], limit=100)
        self.assertEqual([hit["page"] for hit in second["hits"]], ["3", "4"])
        last = tools.search("query", offset=second["next_offset"])
        self.assertEqual([hit["page"] for hit in last["hits"]], ["5"])
        self.assertIsNone(last["next_offset"])
        index_factory.return_value.rank.assert_called_once()

    def test_bounded_reads_preserve_full_document_access(self):
        pages = {str(i): f"page {i}" for i in range(1, 6)}
        config = ToolkitConfig(agent=AgentConfig(max_pages_per_read=2))
        tools = DocumentTools(None, config, pages=pages, index_factory=Mock())
        with self.assertRaisesRegex(ValueError, "at most 2 distinct pages"):
            tools.read_pages(["1", "2", "3"])
        with self.assertRaisesRegex(ValueError, "at most 2 distinct pages"):
            tools.read_neighbors("3", radius=1)
        with self.assertRaisesRegex(ValueError, "at most 2 distinct pages"):
            tools.find_facts("query", ["1", "2", "3"])
        self.assertEqual(tools.observed(), ({}, set()))
        self.assertEqual(
            [row["page"] for row in tools.read_pages(["1", "1", "2"])["slices"]],
            ["1", "2"],
        )
        self.assertEqual(tools.read("5")["text"], "page 5")
        self.assertEqual(tools.observed()[1], {"1", "2", "5"})

    def test_agent_batch_limits_must_be_positive(self):
        for name in ("max_search_results", "max_pages_per_read"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                AgentConfig(**{name: 0})

    def test_bulk_read_deduplicates_and_resumes(self):
        pages = {str(i): f"page {i}" for i in range(1, 6)}
        with patch("metric_toolkit.agent_tools.parse_pdf", return_value=pages):
            tools = DocumentTools("source.pdf", index_factory=Mock())
        self.assertEqual(len(tools.read_pages(["1", "2", "3"])["slices"]), 3)
        result = tools.read_pages(["3", "4", "5"])
        self.assertEqual(result["already_read_pages"], ["3"])
        self.assertEqual([row["page"] for row in result["slices"]], ["4", "5"])
        self.assertEqual(tools.read_pages(["1", "2", "4", "5"])["slices"], [])

    def test_partial_overlap_returns_only_unread_ranges(self):
        with patch("metric_toolkit.agent_tools.parse_pdf", return_value={"1": "abcdefghij"}):
            tools = DocumentTools("source.pdf", index_factory=Mock())
        tools.read("1", offset=3, length=4)
        result = tools.read("1")
        self.assertEqual([item["text"] for item in result["slices"]], ["abc", "hij"])
        self.assertEqual(tools.read("1")["status"], "already_read")
        self.assertEqual(tools.observed(), ({"1": ["abcdefghij"]}, {"1"}))

    def test_table_scope_and_repeat_reads(self):
        structure = {
            "tables": [
                {
                    "self_ref": "#/tables/0",
                    "prov": [{"page_no": 1}],
                    "data": {"num_rows": 1, "num_cols": 1, "table_cells": [{"text": "42"}]},
                },
                {
                    "self_ref": "#/tables/1",
                    "prov": [{"page_no": 2}],
                    "data": {"num_rows": 1, "num_cols": 1, "table_cells": [{"text": "hidden"}]},
                },
            ]
        }
        pages = {"1": "42", "2": "hidden"}
        with patch("metric_toolkit.agent_tools.parse_pdf", return_value=pages):
            tools = DocumentTools(
                "source.pdf",
                index_factory=Mock(),
                structured=ParsedDocument(pages, structure),
                allowed_pages=["1"],
            )
        self.assertEqual([item["table_id"] for item in tools.list_tables(["1"])], ["#/tables/0"])
        self.assertEqual(tools.read_table("#/tables/0")["data"]["table_cells"][0]["text"], "42")
        self.assertEqual(tools.read_table("#/tables/0")["status"], "already_read")
        with self.assertRaises(ValueError):
            tools.read_table("#/tables/1")
