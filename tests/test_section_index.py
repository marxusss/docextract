import unittest
from unittest.mock import patch

from metric_toolkit.config import load_config
from metric_toolkit.pipeline import prepare_text_metrics
from metric_toolkit.section_index import SectionIndex


class SectionIndexTests(unittest.TestCase):
    def test_hierarchy_and_explicit_reference_routing(self):
        pages = {
            "1": "# Operations",
            "2": "## Section 2.1 Safety\nRead Section 2.2.",
            "3": "## Section 2.2 Limits\nLimit 10",
            "4": "Continuation",
            "5": "# Other",
        }
        index = SectionIndex(pages)
        section = index.resolve("See §2.2")[0]
        self.assertEqual(section.parents, ("Operations",))
        self.assertEqual((section.first_page, section.last_page), ("3", "5"))
        ranking = [{"page": "1", "score": 2}, {"page": "4", "score": 1}]
        routed, receipt = index.route("Section 2.2", ranking)
        self.assertEqual(routed[0]["page"], "3")
        self.assertEqual(routed[1]["page"], "4")
        self.assertEqual(receipt[0]["reference"], "section 2.2")
        self.assertEqual(index.route("Limit", ranking), (ranking, []))

    def test_duplicate_reference_is_not_guessed(self):
        index = SectionIndex({"1": "Section 1.2 Overview", "2": "Section 1.2 Details"})
        self.assertEqual(index.resolve("section 1.2"), [])

    def test_planned_page_retrieval_uses_real_heading_anchor(self):
        class Index:
            def __init__(self, pages, config):
                pass

            def rank(self, query):
                return [{"page": "1", "score": 1}]

        metric = {"id": "limit", "description": "Extract limit", "unit": "count"}
        config = load_config(
            overrides={
                "retrieval": {
                    "schema_query_mode": "planned",
                    "planner_max_queries": 2,
                    "section_reference_routing": True,
                    "max_pages": 2,
                },
                "extraction": {"max_output_tokens": 1024},
            }
        )
        with patch(
            "metric_toolkit.retrieval_plan.request_model_json",
            return_value={"queries": [{"role": "limit", "query": "Section 2.2"}]},
        ):
            prepared = prepare_text_metrics(
                {"1": "Overview", "2": "Section 2.2 Limits\nLimit 10"},
                [metric],
                config,
                index_factory=Index,
            )["limit"]
        self.assertIsNone(prepared.error)
        self.assertEqual(list(prepared.context.pages), ["1", "2"])
        self.assertIn("Section 2.2", prepared.retrieval_plan["section_routes"])
