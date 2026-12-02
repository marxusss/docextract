import unittest

from metric_toolkit.config import FinancialConfig, ToolkitConfig, load_config
from metric_toolkit.calculation_grounding import _calculation_result
from metric_toolkit.response_schema import extraction_schema
from metric_toolkit.staged import packing_messages, value_messages


class EffectiveLimitTests(unittest.TestCase):
    def test_long_formula_is_valid_with_bounded_arithmetic(self):
        formula = "a" + " + 1 - 1" * 100
        proof = {
            "path": "",
            "operands": [{"value": "42", "evidence_index": 0}],
            "formula": formula,
            "decimal_places": 16,
        }
        result = _calculation_result(
            proof, [{"page": "1", "quote": "Debt 42"}], {"1": "Debt 42"}, ""
        )
        self.assertEqual(result, 42)
        schema = extraction_schema({"id": "debt", "allow_calculation": True, "unit": "units"})
        properties = schema["properties"]["calculations"]["items"]["properties"]
        self.assertNotIn("maxLength", properties["formula"])
        self.assertNotIn("maximum", properties["decimal_places"])

    def test_calculation_resource_policy_is_configurable(self):
        evidence = [{"page": "1", "quote": "Debt 42"}]
        proof = {
            "path": "",
            "operands": [{"value": "42", "evidence_index": 0}],
            "formula": "a",
            "decimal_places": None,
        }
        config = load_config(overrides={"financial": {"arithmetic_max_bits": 5}})
        with self.assertRaisesRegex(ValueError, "resource budget"):
            _calculation_result(proof, evidence, {"1": "Debt 42"}, "", financial=config.financial)
        self.assertEqual(
            _calculation_result(proof, evidence, {"1": "Debt 42"}, "", financial=FinancialConfig()),
            42,
        )
        with self.assertRaisesRegex(ValueError, "single-letter"):
            FinancialConfig(max_calculation_operands=27)
        proof["operands"].append({"value": "42", "evidence_index": 0})
        proof["formula"] = "a + b"
        with self.assertRaisesRegex(ValueError, "invalid calculation operands"):
            _calculation_result(
                proof,
                evidence,
                {"1": "Debt 42"},
                "",
                financial=FinancialConfig(max_calculation_operands=1),
            )

    def test_arithmetic_resource_budget_remains(self):
        proof = {
            "path": "",
            "operands": [{"value": "42", "evidence_index": 0}],
            "formula": "a",
            "decimal_places": 1000000,
        }
        with self.assertRaisesRegex(ValueError, "resource budget"):
            _calculation_result(proof, [{"page": "1", "quote": "Debt 42"}], {"1": "Debt 42"}, "")

    def test_value_packing_matches_actual_prompt(self):
        metric = {"id": "debt", "description": "Debt amount", "unit": "units"}
        pages = {"1": "Debt 42"}
        config = ToolkitConfig(extraction_mode="value")
        self.assertEqual(packing_messages(metric, pages, config), value_messages(metric, pages))

    def test_staged_packing_uses_langextract_prompt(self):
        metric = {"id": "debt", "description": "Debt amount", "unit": "units"}
        messages = packing_messages(
            metric, {"1": "Debt 42"}, ToolkitConfig(extraction_mode="staged")
        )
        self.assertIn("[Source 1]", messages[1]["content"])
        self.assertIn("Debt 42", messages[1]["content"])
        self.assertIn("Do not compute", messages[1]["content"])
