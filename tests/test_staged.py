import json
import unittest
from unittest.mock import Mock

from metric_toolkit.config import ToolkitConfig, RetrievalConfig
from metric_toolkit.staged import cite_value, derive_value, extract_value, staged_answer


METRIC = {"id": "debt", "description": "Debt amount", "schema": {"type": "string"}}
PAGES = {"3": "Debt 42"}


class StagedTests(unittest.TestCase):
    def test_value_only_is_not_grounded_acceptance(self):
        call = Mock(return_value={"status": "extracted", "value": "42"})
        result = extract_value(METRIC, PAGES, call=call)
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["unverified_candidate_value"], "42")
        call.assert_called_once()
        self.assertNotEqual(result["status"], "extracted")

    def test_budget_refusal_does_not_count_as_execution_error(self):
        for mode in ("value", "staged", "staged_cited"):
            with self.subTest(mode=mode):
                call = Mock(side_effect=AssertionError("model must not be called"))
                result = staged_answer(
                    METRIC,
                    PAGES,
                    ToolkitConfig(retrieval=RetrievalConfig(max_characters=1)),
                    mode=mode,
                    call=call,
                )
                self.assertEqual(result["status"], "not_run")
                self.assertEqual(result["pages_searched"], [])
                call.assert_not_called()

    def test_facts_then_answer_and_optional_citations(self):
        call = Mock(
            side_effect=[
                {"extractions": [{"fact": "Debt 42"}]},
                {"status": "extracted", "value": "42"},
                {"evidence": [{"page": "3", "quote": "Debt 42", "path": ""}]},
            ]
        )
        result = staged_answer(METRIC, PAGES, ToolkitConfig(), mode="staged_cited", call=call)
        self.assertEqual(result["status"], "extracted")
        self.assertEqual(result["value"], "42")
        self.assertEqual(
            result["facts"],
            [{"quote": "Debt 42", "alignment": "match_exact", "page": "3", "start": 0, "end": 7}],
        )
        self.assertEqual(call.call_count, 3)
        second = json.loads(call.call_args_list[1].args[0][1]["content"])
        self.assertNotIn("document_pages", second)
        third = json.loads(call.call_args_list[2].args[0][1]["content"])
        self.assertEqual(third["candidate_value"], "42")

    def test_citation_failure_retains_candidate(self):
        call = Mock(
            side_effect=[
                {"extractions": [{"fact": "Debt 42"}]},
                {"status": "extracted", "value": "42"},
                {"evidence": [{"page": "3", "quote": "Debt 99", "path": ""}]},
            ]
        )
        result = staged_answer(METRIC, PAGES, ToolkitConfig(), mode="staged_cited", call=call)
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["unverified_candidate_value"], "42")

    def test_citation_prompt_and_schema_agree_for_scalar_and_structured_metrics(self):
        for metric, value in (
            (METRIC, "42"),
            ({"id": "debt", "description": "Debt amount", "unit": "USD"}, 42),
            ({**METRIC, "allow_calculation": True}, "42"),
        ):
            with self.subTest(metric=metric):
                evidence = {"page": "3", "quote": "Debt 42"}
                if "schema" in metric:
                    evidence["path"] = ""
                raw = {"evidence": [evidence]}
                if metric.get("allow_calculation"):
                    raw["calculations"] = []
                call = Mock(return_value=raw)
                cite_value(metric, value, PAGES, call=call)
                messages = call.call_args.args[0]
                instruction = messages[0]["content"]
                payload = json.loads(messages[1]["content"])
                self.assertIn("Do not return top-level status, value or unit", instruction)
                self.assertNotIn("Status must be extracted", instruction)
                self.assertNotIn("Return JSON with status", instruction)
                self.assertNotIn("Return a JSON object with status", instruction)
                self.assertEqual(set(payload["response_schema"]["required"]), set(raw))
                self.assertFalse(payload["response_schema"]["additionalProperties"])
                self.assertEqual(payload["candidate_value"], value)

    def test_citation_stage_cannot_revise_answer(self):
        with self.assertRaisesRegex(ValueError, "invalid stage response"):
            cite_value(
                METRIC,
                "42",
                PAGES,
                call=lambda _: {"value": "99", "evidence": []},
            )

    def test_caller_owned_calculation_is_independent(self):
        result = derive_value(
            METRIC,
            ["40", "2"],
            calculate=lambda facts: {"status": "extracted", "value": str(sum(map(int, facts)))},
        )
        self.assertEqual(result["unverified_candidate_value"], "42")


if __name__ == "__main__":
    unittest.main()
