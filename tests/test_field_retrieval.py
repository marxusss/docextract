import unittest

from metric_toolkit.config import RetrievalConfig, ToolkitConfig
from metric_toolkit.pipeline import prepare_text_metrics
from metric_toolkit.query import interleave_rankings
from metric_toolkit.ranking import metric_queries


class FieldRetrievalTests(unittest.TestCase):
    def test_independent_property_queries_and_shared_budget(self):
        metric = {
            "id": "report",
            "description": "Extract report fields",
            "schema": {
                "type": "object",
                "properties": {
                    "supplier_name": {"type": "string"},
                    "renewal_date": {"type": "string"},
                },
            },
        }
        settings = RetrievalConfig(schema_query_mode="fields", max_pages=2)
        queries = metric_queries(metric, settings)
        self.assertEqual(len(queries), 2)
        self.assertIn("supplier name", queries[0])
        self.assertNotIn("renewal date", queries[0])
        self.assertIn("renewal date", queries[1])
        self.assertEqual(len(metric_queries(metric, RetrievalConfig())), 1)

        class Index:
            def __init__(self, pages, config):
                pass

            def rank(self, query):
                page = "1" if "supplier name" in query else "2"
                return [{"page": page, "score": 1.0}]

        prepared = prepare_text_metrics(
            {"1": "Supplier Acme", "2": "Renewal 2029"},
            [metric],
            ToolkitConfig(retrieval=settings),
            index_factory=Index,
        )
        self.assertEqual(set(prepared["report"].context.pages), {"1", "2"})

    def test_balanced_fields_preserve_unique_results_under_page_budget(self):
        metric = {
            "id": "report",
            "description": "Extract report fields",
            "schema": {
                "type": "object",
                "properties": {
                    "primary_value": {"type": "number"},
                    "qualification": {"type": "string"},
                },
            },
        }
        settings = RetrievalConfig(schema_query_mode="balanced_fields", max_pages=3)
        queries = metric_queries(metric, settings)
        self.assertEqual(len(queries), 3)

        class Index:
            def __init__(self, pages, config):
                pass

            def rank(self, query):
                if "primary value" in query and "qualification" in query:
                    order = ("1", "2", "3", "4")
                elif "primary value" in query:
                    order = ("1", "2", "3", "4")
                else:
                    order = ("4", "1", "2", "3")
                return [{"page": page, "score": 4 - i} for i, page in enumerate(order)]

        prepared = prepare_text_metrics(
            {str(i): f"Page {i}" for i in range(1, 5)},
            [metric],
            ToolkitConfig(retrieval=settings),
            index_factory=Index,
        )["report"]
        self.assertIsNone(prepared.error)
        self.assertEqual(list(prepared.context.pages), ["1", "2", "4"])
        self.assertEqual(prepared.context.ranked_pages, ("1", "2", "4", "3"))
        self.assertEqual(prepared.context.dropped["3"], "page_budget")

    def test_interleave_handles_duplicate_and_exhausted_rankings(self):
        self.assertEqual(
            interleave_rankings(
                [[], ["a", "a", "b"], ["a", "c"], ["d"]],
                key=lambda hit: hit,
            ),
            ["a", "c", "d", "b"],
        )

    def test_balanced_all_pages_only_ranks_once(self):
        calls = []
        metric = {
            "id": "report",
            "description": "Extract report fields",
            "schema": {
                "type": "object",
                "properties": {"first": {"type": "string"}, "second": {"type": "string"}},
            },
        }

        class Index:
            def __init__(self, pages, config):
                pass

            def rank(self, query):
                calls.append(query)
                return [{"page": "1", "score": None}]

        prepared = prepare_text_metrics(
            {"1": "Report"},
            [metric],
            ToolkitConfig(
                retrieval=RetrievalConfig(strategy="all_pages", schema_query_mode="balanced_fields")
            ),
            index_factory=Index,
        )
        self.assertIsNone(prepared["report"].error)
        self.assertEqual(len(calls), 1)
