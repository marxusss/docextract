import unittest

from metric_toolkit.config import ModelConfig, RetrievalConfig
from metric_toolkit.context import pack_context
from metric_toolkit.extraction import validate_extraction_response
from metric_toolkit.response_schema import extraction_schema
from metric_toolkit.table_binding import matching_cells
from jsonschema import Draft202012Validator


class GroundedPipelineTests(unittest.TestCase):
    def test_preamble_survives_rerank_and_budget(self):
        pages = {"1": "Supplier", "2": "Other", "3": "Debt"}
        packed = pack_context(
            [{"page": "3", "score": 1}],
            pages,
            RetrievalConfig(preamble_pages=1, max_pages=1),
        )
        self.assertEqual(packed.pages, {"1": "Supplier"})

    def test_wrong_column_rejected_despite_real_quote(self):
        source = "| Metric | 2025 | 2024 |\n| --- | --- | --- |\n| Revenue | 100 | 80 |"
        metric = {
            "id": "revenue",
            "description": "2025 revenue",
            "unit": "USD",
            "table_bindings": {"": {"row": "Revenue", "column": "2025"}},
        }
        raw = {
            "value": 80,
            "unit": "USD",
            "evidence": [{"page": "1", "quote": "| Revenue | 100 | 80 |"}],
        }
        self.assertEqual(
            validate_extraction_response(raw, metric, {"1": source})["status"], "review"
        )
        raw["value"] = 100
        self.assertEqual(
            validate_extraction_response(raw, metric, {"1": source})["status"], "extracted"
        )

    def test_empty_edge_cells_preserve_column_positions(self):
        text = "||2025|2024||\n|---|---|---|---|\n|Revenue|100|80||"
        self.assertEqual(matching_cells(text, "Revenue", "2025"), [("100", "|Revenue|100|80||")])

    def test_duplicate_columns_are_not_guessed(self):
        text = "| Metric | 2025 | 2025 |\n| --- | --- | --- |\n| Revenue | 1 | 2 |"
        self.assertEqual(matching_cells(text, "Revenue", "2025"), [])

    def test_recursive_schema_references_keep_original_resource_root(self):
        metric = {
            "id": "tree",
            "description": "Nested result",
            "schema": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer"},
                    "child": {"anyOf": [{"$ref": "#"}, {"type": "null"}]},
                },
                "required": ["n", "child"],
            },
        }
        validator = Draft202012Validator(extraction_schema(metric))
        result = {
            "status": "extracted",
            "value": {"n": 1, "child": {"n": 2, "child": None}},
            "evidence": [],
        }
        self.assertTrue(validator.is_valid(result))
        result["value"]["child"] = {"child": None}
        self.assertFalse(validator.is_valid(result))

    def test_standard_validator_uses_wire_shape_with_compatible_aliases(self):
        metric = {"id": "x", "description": "Debt", "unit": "USD"}
        pages = {"1": "Debt USD 42"}
        raw = {"value": 42, "unit": "USD", "evidence": [{"page": 1, "exact_quote": pages["1"]}]}
        self.assertEqual(validate_extraction_response(raw, metric, pages)["status"], "extracted")
        for invalid in (
            {**raw, "status": []},
            {**raw, "unexpected": True},
            {**raw, "calculations": []},
            {"status": "not_found", "value": None, "evidence": "invalid"},
        ):
            self.assertEqual(
                validate_extraction_response(invalid, metric, pages)["status"], "review"
            )

    def test_schema_supports_abstention_and_rejects_missing_evidence(self):
        metric = {"id": "x", "description": "x", "unit": "USD"}
        validator = Draft202012Validator(extraction_schema(metric))
        self.assertTrue(
            validator.is_valid(
                {"status": "not_found", "value": None, "unit": "USD", "evidence": []}
            )
        )
        self.assertFalse(validator.is_valid({"status": "extracted", "value": 1}))
        self.assertFalse(ModelConfig().structured_outputs)
