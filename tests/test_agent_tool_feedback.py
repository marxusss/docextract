import unittest
from unittest.mock import Mock

from metric_toolkit.agent_tools import DocumentTools, page_preview
from metric_toolkit.config import AgentConfig, ToolkitConfig


class AgentToolFeedbackTests(unittest.TestCase):
    def tools(self, pages, config=None):
        return DocumentTools(None, config or ToolkitConfig(), pages=pages, index_factory=Mock())

    def test_reread_returns_length_and_seen_ranges(self):
        tools = self.tools({"1": "abcdefghij"})
        self.assertEqual(tools.read("1")["text"], "abcdefghij")
        again = tools.read("1", offset=0, length=2000)
        self.assertEqual(again["status"], "already_read")
        self.assertEqual(again["text"], "")
        self.assertEqual(again["offset"], 0)
        self.assertEqual(again["end"], 10)
        self.assertEqual(again["total_characters"], 10)
        self.assertEqual(again["seen_ranges"], [[0, 10]])
        self.assertIn("already returned", again["note"])

    def test_reread_after_fact_span_explains_the_gap(self):
        tools = self.tools({"1": "abcdefghij"})
        tools.seen[("1", "native")] = [(3, 6)]
        again = tools.read("1", offset=3, length=3)
        self.assertEqual(again["status"], "already_read")
        self.assertEqual(again["total_characters"], 10)
        self.assertEqual(again["seen_ranges"], [[3, 6]])
        full = tools.read("1")
        self.assertEqual([item["text"] for item in full["slices"]], ["abc", "ghij"])

    def test_read_pages_reports_already_read_details(self):
        tools = self.tools({"1": "one", "2": "two"})
        tools.read_pages(["1", "2"])
        again = tools.read_pages(["1", "2"])
        self.assertEqual(again["already_read_pages"], ["1", "2"])
        details = {item["page"]: item for item in again["already_read_details"]}
        self.assertEqual(details["1"]["total_characters"], 3)
        self.assertEqual(details["1"]["seen_ranges"], [[0, 3]])

    def test_search_hits_carry_preview_and_read_state(self):
        pages = {
            "1": "Table of Contents\n\nEfficiency ratio means output to input.",
            "2": "Inspection report\n\nEquipment Efficiency Ratio is tested here.",
        }
        config = ToolkitConfig(agent=AgentConfig(max_search_results=10))
        index = Mock()
        index.rank.return_value = [
            {"page": "1", "score": 2.0},
            {"page": "2", "score": 1.0},
        ]
        tools = DocumentTools(None, config, pages=pages, index_factory=lambda *args: index)
        first = tools.search("Equipment Efficiency Ratio")
        self.assertEqual(first["unread_hits"], 2)
        self.assertNotIn("repeat", first)
        for hit in first["hits"]:
            self.assertLessEqual(len(hit["preview"]), 202)
            self.assertFalse(hit["read"])
            self.assertEqual(hit["read_characters"], 0)
        self.assertIn("Equipment Efficiency", first["hits"][1]["preview"])
        tools.read("1")
        tools.read("2")
        repeated = tools.search("Equipment Efficiency Ratio")
        self.assertEqual(repeated["repeat"], 1)
        self.assertEqual(repeated["unread_hits"], 0)
        self.assertTrue(all(hit["read"] for hit in repeated["hits"]))
        self.assertEqual([hit["page"] for hit in repeated["hits"]], ["1", "2"])

    def test_preview_is_query_centered_and_bounded(self):
        text = "x" * 500 + " operating mode is automatic" + "y" * 500
        preview = page_preview(text, "operating mode")
        self.assertIn("operating mode", preview)
        self.assertLessEqual(len(preview), 202)


if __name__ == "__main__":
    unittest.main()
