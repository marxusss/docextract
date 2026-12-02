import unittest
from unittest.mock import Mock

from metric_toolkit.config import ToolkitConfig, load_config
from metric_toolkit.contracts import MetricContext, PackedContext
from metric_toolkit.extraction import extract_metric, validate_extraction_response
from metric_toolkit.pipeline import extract_prepared_metric, extract_selected_metric
from metric_toolkit.ranking import metric_query
from metric_toolkit.staged import staged_answer


class SharedExtractionTests(unittest.TestCase):
    def test_joint_input_budget_is_shared_by_direct_and_prepared_extraction(self):
        metric = {"id": "debt", "description": "Debt", "unit": "USD"}
        pages = {"1": "Debt 42"}
        call = Mock(side_effect=AssertionError("oversized request was sent"))
        config = load_config(overrides={"retrieval": {"max_characters": 2}})
        prepared = MetricContext(PackedContext(pages, ("1",)), 1)
        for result in (
            extract_metric(metric, pages, config=config, call=call),
            extract_prepared_metric(metric, prepared, config, call=call),
        ):
            self.assertEqual(result["status"], "not_run")
            self.assertEqual(result["pages_searched"], [])
            self.assertEqual(result["input_characters"], 7)
        call.assert_not_called()

    def test_joint_chunk_budget_uses_actual_prompt_and_reports_no_read_pages(self):
        metric = {"id": "debt", "description": "Debt", "unit": "USD"}
        config = load_config(overrides={"retrieval": {"max_input_tokens": 5}})
        call = Mock(side_effect=AssertionError("oversized request was sent"))
        result = extract_selected_metric(
            metric,
            {"1": "Debt 42"},
            config,
            chunk_sources={"1": {"chunk_id": "c", "pages": ["3"], "item_refs": []}},
            original_pages={"3": "Debt 42"},
            call=call,
            count_messages=lambda _: 6,
        )
        self.assertEqual(result["status"], "not_run")
        self.assertEqual(result["input_tokens"], 6)
        self.assertEqual(result["pages_searched"], [])
        call.assert_not_called()

    def test_configured_mode_uses_prepared_context(self):
        metric = {"id": "debt", "description": "Debt amount", "schema": {"type": "string"}}
        prepared = MetricContext(PackedContext({"2": "Debt 42"}, ("2",)), 5)
        result = extract_prepared_metric(
            metric,
            prepared,
            load_config(overrides={"extraction_mode": "value"}),
            call=lambda _: {"status": "extracted", "value": "42"},
        )
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["pages_searched"], ["2"])
        self.assertNotIn("model_trace", result)

    def test_unsupported_unit_bearing_answer_rejected(self):
        metric = {"id": "debt", "description": "Debt amount", "schema": {"type": "string"}}
        for value, quote, expected in (
            ("$1,577 million", "PP&E (1,577)", "review"),
            ("USD 42 million", "Debt USD 42 million", "extracted"),
            ("USD 42 billion", "Debt USD 42 million", "review"),
            ("EUR 42 million", "Debt USD 42 million", "review"),
            ("42%", "Ratio 42", "review"),
            ("42%", "Ratio 42%", "extracted"),
            ("42 pp", "Ratio 42%", "review"),
        ):
            with self.subTest(value=value, quote=quote):
                raw = {"value": value, "evidence": [{"page": "1", "quote": quote, "path": ""}]}
                self.assertEqual(
                    validate_extraction_response(raw, metric, {"1": quote})["status"], expected
                )

    def test_empty_aligned_facts_do_not_trigger_derivation(self):
        metric = {"id": "debt", "description": "Debt amount", "schema": {"type": "string"}}
        call = Mock(return_value={"extractions": [{"fact": "invented 999"}]})
        result = staged_answer(metric, {"1": "Debt 42"}, ToolkitConfig(), call=call)
        self.assertEqual(result["status"], "ambiguous")
        self.assertEqual(result["unaligned_fact_count"], 1)
        call.assert_called_once()

    def test_schema_field_names_are_available_to_retrieval(self):
        metric = {
            "id": "extract",
            "description": "Extract fields",
            "schema": {
                "type": "object",
                "properties": {"interest_rate": {"type": "number", "description": "Annual rate"}},
            },
        }
        self.assertIn("interest rate", metric_query(metric))
        self.assertIn("Annual rate", metric_query(metric))
