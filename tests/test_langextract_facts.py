import unittest
from unittest.mock import Mock, patch

from metric_toolkit.agent_runtime import run_agent
from metric_toolkit.agent_tools import DocumentTools
from metric_toolkit.config import ToolkitConfig
from metric_toolkit.langextract_facts import extract_facts
from metric_toolkit.evidence import source_quote_spans


METRIC = {"id": "debt", "description": "Debt amount", "schema": {"type": "string"}}


class LangExtractTests(unittest.TestCase):
    def test_real_upstream_alignment_preserves_physical_page(self):
        call = Mock(return_value={"extractions": [{"fact": "Debt 42"}, {"fact": "Revenue 999"}]})
        result = extract_facts(METRIC, {"3": "Debt 42", "9": "Revenue 10"}, call=call)
        self.assertEqual(
            result["facts"],
            [{"quote": "Debt 42", "alignment": "match_exact", "page": "3", "start": 0, "end": 7}],
        )
        self.assertEqual(result["unaligned"][0]["quote"], "Revenue 999")
        call.assert_called_once()

    def test_normalized_fact_recovers_original_multiline_source(self):
        source = "FY2022 operating margin\n   19.1%"
        call = Mock(return_value={"extractions": [{"fact": "FY2022 operating margin 19.1%"}]})
        result = extract_facts(METRIC, {"27": source}, call=call)
        self.assertEqual(result["unaligned"], [])
        fact = result["facts"][0]
        self.assertEqual(fact["quote"], source)
        self.assertEqual((fact["page"], fact["start"], fact["end"]), ("27", 0, len(source)))

    def test_normalized_span_preserves_numeric_boundaries(self):
        self.assertEqual(source_quote_spans("8.70", "8.738"), [])
        self.assertEqual(source_quote_spans("42", "-42"), [])
        self.assertEqual(source_quote_spans("42", "(42)"), [])
        self.assertEqual(source_quote_spans("19.1", "19.15"), [])
        self.assertEqual(source_quote_spans("19.1", "19.1"), [(0, 4)])
        self.assertEqual(source_quote_spans("debt 42", "Debt\n42"), [(0, 7)])

    def test_recovery_does_not_choose_between_duplicate_normalized_spans(self):
        call = Mock(return_value={"extractions": [{"fact": "Debt 42"}]})
        result = extract_facts(METRIC, {"1": "Debt\n42", "2": "Debt\t42"}, call=call)
        self.assertEqual(result["facts"], [])
        self.assertEqual(len(result["unaligned"]), 1)

    def test_recovery_does_not_accept_paraphrased_or_changed_amount(self):
        call = Mock(return_value={"extractions": [{"fact": "Debt: 42"}, {"fact": "Debt 43"}]})
        result = extract_facts(METRIC, {"1": "Debt 42"}, call=call)
        self.assertEqual(result["facts"], [])
        self.assertEqual(len(result["unaligned"]), 2)

    def test_agent_only_observes_returned_fact_ranges(self):
        with patch("metric_toolkit.agent_tools.parse_pdf", return_value={"3": "Debt 42 OTHER"}):
            tools = DocumentTools("source.pdf", ToolkitConfig(), index_factory=Mock())
        facts = {
            "facts": [{"page": "3", "quote": "Debt 42", "start": 0, "end": 7}],
            "unaligned": [],
        }
        with (
            patch("metric_toolkit.agent_tools.resolve_local_endpoint"),
            patch("metric_toolkit.agent_tools.extract_facts", return_value=facts),
        ):
            self.assertEqual(tools.find_facts("Debt", ["3"]), facts)
        fragments, complete = tools.observed()
        self.assertEqual(fragments, {"3": ["Debt 42"]})
        self.assertEqual(complete, set())

    def test_native_agent_dispatches_shared_langextract_tool(self):
        from pydantic_ai.messages import ModelResponse, ToolCallPart
        from pydantic_ai.models.function import FunctionModel

        with patch("metric_toolkit.agent_tools.parse_pdf", return_value={"3": "Debt 42 OTHER"}):
            documents = DocumentTools("source.pdf", ToolkitConfig(), index_factory=Mock())
        turns = iter(
            [
                ToolCallPart("find_facts", {"query": "Debt amount", "pages": ["3"]}),
                ToolCallPart("finish", {"status": "extracted", "value": "42"}),
            ]
        )

        def reply(messages, info):
            self.assertIn("find_facts", {tool.name for tool in info.function_tools})
            return ModelResponse(parts=[next(turns)])

        with (
            patch("metric_toolkit.agent_tools.resolve_local_endpoint"),
            patch(
                "metric_toolkit.langextract_facts.request_model_json",
                return_value={"extractions": [{"fact": "Debt 42"}]},
            ),
        ):
            result = run_agent(
                METRIC,
                documents,
                FunctionModel(reply),
                require_evidence=False,
                langextract_tools=True,
                output_retries=2,
            )
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["unverified_candidate_value"], "42")
        self.assertEqual(result["usage"]["agent_model_requests"], 2)
        self.assertEqual(result["usage"]["model_requests"], 3)
        self.assertEqual(result["fact_tool_usage"]["model_requests"], 1)
        self.assertEqual(documents.observed(), ({"3": ["Debt 42"]}, set()))

    def test_neighbor_tool_respects_restricted_scope(self):
        with patch(
            "metric_toolkit.agent_tools.parse_pdf", return_value={"1": "secret", "2": "allowed"}
        ):
            tools = DocumentTools(
                "source.pdf", ToolkitConfig(), index_factory=Mock(), allowed_pages=["2"]
            )
        result = tools.read_neighbors("2", 1)
        self.assertEqual([item["page"] for item in result["slices"]], ["2"])
        with self.assertRaises(ValueError):
            tools.find_facts("anything", ["1"])


if __name__ == "__main__":
    unittest.main()
