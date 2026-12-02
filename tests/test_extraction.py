import unittest
from fractions import Fraction
from urllib.error import HTTPError

from metric_toolkit.config import ModelConfig, ToolkitConfig, EvaluationConfig, RetrievalConfig
from metric_toolkit.extraction import extract_metric, validate_extraction_response
from metric_toolkit.calculation_grounding import _decimal_leaf
from metric_toolkit.grounding import check_metric


DEBT = {"id": "debt", "description": "Debt in 2025", "unit": "USD"}


def scalar(value, quote, page="1", unit="USD"):
    return {"value": value, "unit": unit, "evidence": [{"page": page, "quote": quote}]}


class ExtractionTests(unittest.TestCase):
    def test_grounding_does_not_round_scaled_source_amount(self):
        amount = 123456789012345678901234567891
        quote = f"Debt USD {amount} million"
        for value, expected in ((amount * 1000000, "extracted"), (amount * 1000000 + 1, "review")):
            with self.subTest(value=value):
                self.assertEqual(
                    validate_extraction_response(scalar(value, quote), DEBT, {"1": quote})[
                        "status"
                    ],
                    expected,
                )

    def test_ambiguous_accounting_signs_are_not_source_values(self):
        for quote in ("Debt (+42)", "Debt (-42)"):
            for value in (-42, 42):
                with self.subTest(quote=quote, value=value):
                    self.assertEqual(
                        validate_extraction_response(scalar(value, quote), DEBT, {"1": quote})[
                            "status"
                        ],
                        "review",
                    )

    def test_external_schema_reference_is_not_retrieved(self):
        metric = {
            "id": "external",
            "description": "External schema",
            "schema": {"$ref": "https://example.invalid/schema.json"},
        }
        result = validate_extraction_response(
            {
                "value": "Debt",
                "evidence": [{"page": "1", "quote": "Debt", "path": ""}],
            },
            metric,
            {"1": "Debt"},
        )
        self.assertEqual(result["status"], "review")
        self.assertIn("unresolved schema reference", str(result))

    def test_malformed_numeric_group_is_not_a_source_value(self):
        quote = "Debt USD 1,57"
        self.assertEqual(
            validate_extraction_response(scalar(57, quote), DEBT, {"1": quote})["status"],
            "review",
        )

    def test_calculations_respect_currency_and_magnitude(self):
        metric = {**DEBT, "allow_calculation": True, "require_explicit_currency": True}
        for quote, unit, value, sign, expected in (
            ("Debt USD (42)", "USD", -42, "signed", "extracted"),
            ("Debt USD (42)", "USD", -42, "magnitude", "review"),
            ("Debt (42)", "USD", -42, "signed", "review"),
            ("Debt EUR (42)", "USD/share", -42, "signed", "review"),
            ("Debt USD (42)", "USD/share", -42, "signed", "extracted"),
        ):
            with self.subTest(quote=quote, unit=unit, sign=sign):
                raw = scalar(value, quote, unit=unit)
                raw["calculations"] = [
                    {
                        "path": "",
                        "operands": [{"value": "-42", "evidence_index": 0}],
                        "formula": "a",
                        "decimal_places": None,
                    }
                ]
                definition = {**metric, "unit": unit, "sign_policy": sign}
                self.assertEqual(
                    validate_extraction_response(raw, definition, {"1": quote})["status"],
                    expected,
                )
                del raw["calculations"]
                self.assertEqual(
                    validate_extraction_response(raw, definition, {"1": quote})["status"],
                    expected,
                )

    def test_calculation_accepts_display_currency_and_scale(self):
        metric = {
            "id": "answer",
            "description": "Assume you are an analyst. Answer in USD billions.",
            "schema": {"type": "string"},
            "allow_calculation": True,
        }
        quote = "Property, plant and equipment — net 8,738 8,866"
        raw = {
            "value": "$8.738 billion",
            "evidence": [{"page": "58", "quote": quote, "path": ""}],
            "calculations": [
                {
                    "path": "",
                    "operands": [{"value": "8738", "evidence_index": 0}],
                    "formula": "a / 1000",
                    "decimal_places": 3,
                }
            ],
        }
        result = validate_extraction_response(raw, metric, {"58": quote})
        self.assertEqual(result["status"], "extracted")
        self.assertTrue(result["arithmetic_verified"])

    def test_calculation_target_must_be_a_numeric_leaf(self):
        metric = {
            "id": "answer",
            "description": "Explain the quick ratio",
            "schema": {"type": "string"},
            "allow_calculation": True,
        }
        pages = {"5": "Cash 4,258. Total current liabilities 10,936. Quick ratio 0.39."}
        evidence = [
            {"page": "5", "quote": "Cash 4,258", "path": ""},
            {"page": "5", "quote": "Total current liabilities 10,936", "path": ""},
        ]
        raw = {
            "status": "extracted",
            "value": "The quick ratio was 0.39 at close.",
            "evidence": evidence,
            "calculations": [
                {
                    "path": "",
                    "operands": [
                        {"value": "4258", "evidence_index": 0},
                        {"value": "10936", "evidence_index": 1},
                    ],
                    "formula": "a / b",
                    "decimal_places": 2,
                }
            ],
        }
        result = validate_extraction_response(raw, metric, pages)
        self.assertEqual(result["status"], "review")
        self.assertEqual(
            result["reason"],
            "invalid calculation: calculation path does not identify a numeric value: <root>",
        )
        self.assertNotIn("invalid decimal", result["reason"])

        structured = {
            **metric,
            "schema": {
                "type": "object",
                "properties": {"explanation": {"type": "string"}},
                "required": ["explanation"],
            },
        }
        structured_raw = {
            "status": "extracted",
            "value": {"explanation": "The quick ratio was 0.39 at close."},
            "evidence": [{"page": "5", "quote": "Quick ratio 0.39", "path": "/explanation"}],
            "calculations": [
                {
                    "path": "/explanation",
                    "operands": [{"value": "0.39", "evidence_index": 0}],
                    "formula": "a",
                    "decimal_places": None,
                }
            ],
        }
        result = validate_extraction_response(structured_raw, structured, pages)
        self.assertEqual(result["status"], "review")
        self.assertEqual(
            result["reason"],
            "invalid calculation: calculation path does not identify a numeric value: /explanation",
        )

    def test_quote_rejection_names_the_failed_citation_and_exact_change(self):
        metric = {
            "id": "answer",
            "description": "Cost explanation",
            "schema": {"type": "string"},
        }
        pages = {"1": "In 2022, costs (see measures section) totaled $2.3 billion."}
        raw = {
            "value": "Costs were $2.3 billion",
            "evidence": [
                {
                    "page": "1",
                    "quote": "In 2022, costs (see measures)section) totaled $2.3 billion.",
                    "path": "",
                }
            ],
        }
        result = validate_extraction_response(raw, metric, pages)
        self.assertEqual(result["reason"], "source quote not found")
        self.assertEqual(result["citation_page"], "1")
        self.assertEqual(result["citation_path"], "")
        self.assertIn("remove ')'", result["mismatch"])
        self.assertIn("(see measures section)", result["quote_mismatch"]["source_excerpt"])

    def test_decimal_leaf_accepts_currency_scale_and_accounting_signs(self):
        self.assertEqual(_decimal_leaf("$8.738 billion"), Fraction(8738, 1000))
        self.assertEqual(_decimal_leaf("$8.70"), Fraction(87, 10))
        self.assertEqual(_decimal_leaf("(1,234)"), Fraction(-1234))
        self.assertEqual(
            _decimal_leaf("$8.738 billion", unit_scale=1000000, unit_declared=True),
            Fraction(8738),
        )
        with self.assertRaisesRegex(ValueError, "invalid decimal"):
            _decimal_leaf("eight point seven")

    def test_table_scale_header_supports_free_form_currency(self):
        metric = {
            "id": "answer",
            "description": "Adjusted revenue",
            "schema": {"type": "string"},
            "allow_calculation": True,
        }
        quote = "Revenue 2,117 2,018"
        raw = {
            "value": "$2,018 million",
            "evidence": [{"page": "1", "quote": quote, "path": ""}],
            "calculations": [],
        }
        for header, expected in (
            ("Adjusted non-GAAP results 2022 $ million 2023 $ million", "extracted"),
            ("Adjusted non-GAAP results 2022 $ thousand 2023 $ thousand", "review"),
            ("Adjusted non-GAAP results 2022 ($ million) 2023 ($ million)", "extracted"),
        ):
            with self.subTest(header=header):
                pages = {"1": header + "\nNet sales 14,544 14,694\n" + quote}
                self.assertEqual(
                    validate_extraction_response(raw, metric, pages)["status"], expected
                )

    def test_named_operands_and_average_constant(self):
        metric = {
            "id": "answer",
            "description": "Ratio",
            "schema": {"type": "string"},
            "allow_calculation": True,
        }
        pages = {
            "1": (
                "Total current assets 1,001,425 705,563\n"
                "Total current liabilities 577,464 334,202\n"
                "Total revenues 194,579\n"
                "Property and equipment, net $ 11,349 $ 10,292"
            )
        }
        current = {
            "value": "1.73",
            "evidence": [
                {"page": "1", "quote": "Total current assets 1,001,425 705,563", "path": ""},
                {"page": "1", "quote": "Total current liabilities 577,464 334,202", "path": ""},
            ],
            "calculations": [
                {
                    "path": "",
                    "operands": [
                        {"name": "a", "value": "1001425", "evidence_index": 0},
                        {"name": "b", "value": "577464", "evidence_index": 1},
                    ],
                    "formula": "a / b",
                    "decimal_places": 2,
                }
            ],
        }
        self.assertEqual(
            validate_extraction_response(current, metric, pages)["status"], "extracted"
        )
        average = {
            "value": "17.98",
            "evidence": [
                {"page": "1", "quote": "Total revenues 194,579", "path": ""},
                {"page": "1", "quote": "Property and equipment, net $ 11,349 $ 10,292", "path": ""},
                {"page": "1", "quote": "Property and equipment, net $ 11,349 $ 10,292", "path": ""},
            ],
            "calculations": [
                {
                    "path": "",
                    "operands": [
                        {"value": "194579", "evidence_index": 0},
                        {"value": "11349", "evidence_index": 1},
                        {"value": "10292", "evidence_index": 2},
                    ],
                    "formula": "a / ((b + c) / 2)",
                    "decimal_places": 2,
                }
            ],
        }
        self.assertEqual(
            validate_extraction_response(average, metric, pages)["status"], "extracted"
        )
        average["calculations"][0]["formula"] = "a / ((b + c) / 3)"
        average["value"] = "26.97"
        self.assertEqual(validate_extraction_response(average, metric, pages)["status"], "review")

    def test_prose_calculation_target_uses_direction(self):
        metric = {
            "id": "answer",
            "description": "Change in effective tax rate",
            "schema": {"type": "string"},
            "allow_calculation": True,
        }
        quote = "Actual tax rates 21.6 % 24.6 % 27.0 %"
        proof = {
            "path": "",
            "operands": [
                {"value": "21.6", "evidence_index": 0},
                {"value": "24.6", "evidence_index": 0},
            ],
            "formula": "a - b",
            "decimal_places": 1,
        }
        for value, expected in (
            (
                "decreased by 3.0 percentage points (from 24.6% in FY2021 to 21.6% in FY2022)",
                "extracted",
            ),
            (
                "increased by 3.0 percentage points (from 21.6% in FY2021 to 24.6% in FY2022)",
                "review",
            ),
            ("a change of 3.0 percentage points", "review"),
        ):
            with self.subTest(value=value):
                raw = {
                    "value": value,
                    "evidence": [{"page": "1", "quote": quote, "path": ""}],
                    "calculations": [proof],
                }
                self.assertEqual(
                    validate_extraction_response(raw, metric, {"1": quote})["status"],
                    expected,
                )

    def test_free_form_numeric_claims_require_evidence(self):
        metric = {
            "id": "answer",
            "description": "Change in effective tax rate",
            "schema": {"type": "string"},
            "allow_calculation": True,
        }
        quote = "Effective income tax rate (0.6) % 14.8 % 17.5 %"
        raw = {
            "value": "The rate fell from 14.8% to (0.6)%, a decrease of 15.4 percentage points.",
            "evidence": [{"page": "1", "quote": quote, "path": ""}],
            "calculations": [],
        }
        self.assertEqual(
            validate_extraction_response(raw, metric, {"1": quote})["status"], "review"
        )
        raw["value"] = "The rate was (0.6)% in FY2022 versus 14.8% in FY2021."
        self.assertEqual(
            validate_extraction_response(raw, metric, {"1": quote})["status"], "extracted"
        )

    def test_free_form_answers_require_direct_value_or_verified_calculation(self):
        metric = {
            "id": "answer",
            "description": "Who are the primary customers?",
            "schema": {"type": "string"},
            "allow_calculation": True,
            "free_form": True,
        }
        pages = {
            "1": (
                "We depend heavily on commercial airlines. "
                "Our services serve commercial and government customers worldwide."
            ),
            "2": "Effective income tax rate (0.6) % 14.8 % 17.5 %",
        }
        prose = "Commercial airlines and commercial/government (defense) customers worldwide"
        result = validate_extraction_response(
            {
                "value": prose,
                "evidence": [
                    {"page": "1", "quote": "We depend heavily on commercial airlines.", "path": ""}
                ],
            },
            metric,
            pages,
        )
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["reason"], "free-form answer requires semantic review")

        # Every explicit quantity is grounded, but the comparison is still prose.
        comparison = "The rate was (0.6)% in FY2022 versus 14.8% in FY2021."
        result = validate_extraction_response(
            {
                "value": comparison,
                "evidence": [
                    {
                        "page": "2",
                        "quote": "Effective income tax rate (0.6) % 14.8 % 17.5 %",
                        "path": "",
                    }
                ],
            },
            metric,
            pages,
        )
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["reason"], "free-form answer requires semantic review")

        # A short multi-quantity comparison is not a single direct answer.
        short_comparison = "14.8% vs (0.6)%"
        result = validate_extraction_response(
            {
                "value": short_comparison,
                "evidence": [
                    {
                        "page": "2",
                        "quote": "Effective income tax rate (0.6) % 14.8 % 17.5 %",
                        "path": "",
                    }
                ],
            },
            metric,
            pages,
        )
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["reason"], "free-form answer requires semantic review")

        # Direct values, labels, and polarity answers remain accepted.
        for value, quote in (
            ("$2,018 million", "Adjusted revenue $2,018 million"),
            ("None", "No material change"),
            ("Consumer Health", "Consumer Health segment"),
            ("Yes", "The ratio improved"),
        ):
            with self.subTest(value=value):
                page = {"1": quote}
                raw = {"value": value, "evidence": [{"page": "1", "quote": quote, "path": ""}]}
                self.assertEqual(
                    validate_extraction_response(raw, metric, page)["status"], "extracted"
                )

        # A verified calculation can support a derived prose answer.
        quote = "Actual tax rates 21.6 % 24.6 % 27.0 %"
        derived = {
            "value": "Decreased by 3.0 percentage points (from 24.6% in FY2021 to 21.6% in FY2022)",
            "evidence": [{"page": "1", "quote": quote, "path": ""}],
            "calculations": [
                {
                    "path": "",
                    "operands": [
                        {"value": "21.6", "evidence_index": 0},
                        {"value": "24.6", "evidence_index": 0},
                    ],
                    "formula": "a - b",
                    "decimal_places": 1,
                }
            ],
        }
        self.assertEqual(
            validate_extraction_response(derived, metric, {"1": quote})["status"], "extracted"
        )

        # A string leaf inside a structured schema is not a root free-form answer.
        structured = {
            "id": "facts",
            "description": "Explain the change",
            "schema": {
                "type": "object",
                "properties": {"explanation": {"type": "string"}},
                "required": ["explanation"],
            },
            "free_form": True,
        }
        structured_raw = {
            "value": {"explanation": prose},
            "evidence": [
                {
                    "page": "1",
                    "quote": "We depend heavily on commercial airlines.",
                    "path": "/explanation",
                }
            ],
        }
        self.assertEqual(
            validate_extraction_response(structured_raw, structured, pages)["status"], "extracted"
        )

    def test_free_form_flag_must_be_boolean(self):
        with self.assertRaisesRegex(ValueError, "free_form must be boolean"):
            check_metric(
                {
                    "id": "answer",
                    "description": "Answer",
                    "schema": {"type": "string"},
                    "free_form": "yes",
                }
            )

    def test_arbitrary_metrics_share_one_extractor(self):
        pages = {"1": "Supplier: Example Corp. Debt USD 42. Renewal 2029-06-30."}
        metric = {
            "id": "package",
            "description": "Supplier and balance",
            "schema": {
                "type": "object",
                "properties": {
                    "supplier": {"type": "string"},
                    "debt": {"type": "number"},
                    "dates": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["supplier", "debt", "dates"],
            },
        }
        value = {"supplier": "Example Corp", "debt": 42, "dates": ["2029-06-30"]}
        evidence = [
            {"page": "1", "quote": "Supplier: Example Corp", "path": "/supplier"},
            {"page": "1", "quote": "Debt USD 42", "path": "/debt"},
            {"page": "1", "quote": "Renewal 2029-06-30", "path": "/dates/0"},
        ]
        result = extract_metric(
            metric,
            pages,
            call=lambda _: {"status": "extracted", "value": value, "evidence": evidence},
        )
        self.assertEqual(result["value"], value)
        self.assertEqual(result["verification"], "structural_only")
        wrong = {**value, "debt": "42"}
        rejected = extract_metric(
            metric, pages, call=lambda _: {"value": wrong, "evidence": evidence}
        )
        self.assertEqual(rejected["status"], "review")

    def test_evidence_paths_are_relative_to_value_and_array_elements(self):
        pages = {"1": "Rule R1: Debt must not exceed 42."}
        metric = {
            "id": "rules",
            "description": "Rule list",
            "schema": {
                "type": "object",
                "properties": {
                    "rules": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "rule_id": {"type": "string"},
                                "text": {"type": "string"},
                                "conditions": {"type": "array", "items": {"type": "string"}},
                            },
                            "required": ["rule_id", "text", "conditions"],
                        },
                    }
                },
                "required": ["rules"],
            },
        }
        value = {
            "rules": [{"rule_id": "R1", "text": "Debt must not exceed 42", "conditions": ["42"]}]
        }
        evidence = [
            {"page": "1", "quote": "Rule R1: Debt must not exceed 42", "path": "/rules/0/rule_id"},
            {"page": "1", "quote": "Rule R1: Debt must not exceed 42", "path": "/rules/0/text"},
            {"page": "1", "quote": "Debt must not exceed 42", "path": "/rules/0/conditions/0"},
        ]
        prefixed = [{**item, "path": "/value" + item["path"]} for item in evidence]
        accepted = validate_extraction_response(
            {"status": "extracted", "value": value, "evidence": prefixed}, metric, pages
        )
        self.assertEqual(accepted["status"], "extracted")
        self.assertEqual(accepted["evidence"][0]["path"], "/rules/0/rule_id")

        array_path = [{**item} for item in evidence]
        array_path[-1]["path"] = "/rules/0/conditions"
        rejected = validate_extraction_response(
            {"status": "extracted", "value": value, "evidence": array_path}, metric, pages
        )
        self.assertEqual(rejected["status"], "review")
        self.assertIn("evidence", rejected["reason"])

        missing_id = [item for item in evidence if item["path"] != "/rules/0/rule_id"]
        rejected = validate_extraction_response(
            {"status": "extracted", "value": value, "evidence": missing_id}, metric, pages
        )
        self.assertEqual(rejected["status"], "review")
        self.assertIn("/rules/0/rule_id", rejected["reason"])

        bad_quote = [{**item} for item in evidence]
        bad_quote[0]["quote"] = "Rule R9: Debt must not exceed 99"
        rejected = validate_extraction_response(
            {"status": "extracted", "value": value, "evidence": bad_quote}, metric, pages
        )
        self.assertEqual(rejected["status"], "review")
        self.assertEqual(rejected["reason"], "source quote not found")

    def test_empty_containers_assert_no_fact_and_need_no_evidence(self):
        metric = {
            "id": "rules",
            "description": "Rule list",
            "schema": {
                "type": "object",
                "properties": {
                    "rules": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "rule_id": {"type": "string"},
                                "text": {"type": "string"},
                                "conditions": {"type": "array", "items": {"type": "string"}},
                                "dependencies": {"type": "array", "items": {"type": "string"}},
                            },
                            "required": ["rule_id", "text", "conditions", "dependencies"],
                        },
                    }
                },
                "required": ["rules"],
            },
        }
        pages = {"1": "Rule R1: Debt must not exceed 42."}
        evidence = [
            {"page": "1", "quote": "Rule R1: Debt must not exceed 42", "path": "/rules/0/rule_id"},
            {"page": "1", "quote": "Debt must not exceed 42", "path": "/rules/0/text"},
        ]
        empty = {
            "rules": [
                {
                    "rule_id": "R1",
                    "text": "Debt must not exceed 42",
                    "conditions": [],
                    "dependencies": [],
                }
            ]
        }
        self.assertEqual(
            validate_extraction_response(
                {"status": "extracted", "value": empty, "evidence": evidence}, metric, pages
            )["status"],
            "extracted",
        )
        populated = {
            "rules": [
                {
                    "rule_id": "R1",
                    "text": "Debt must not exceed 42",
                    "conditions": ["Debt must not exceed 42"],
                    "dependencies": [],
                }
            ]
        }
        rejected = validate_extraction_response(
            {"status": "extracted", "value": populated, "evidence": evidence}, metric, pages
        )
        self.assertEqual(rejected["status"], "review")
        self.assertIn("/rules/0/conditions/0", rejected["reason"])

    def test_evidence_repair_targets_the_failed_citation(self):
        pages = {"1": "Supplier: Example Corp. Debt USD 42."}
        metric = {
            "id": "package",
            "description": "Supplier and debt",
            "schema": {
                "type": "object",
                "properties": {
                    "supplier": {"type": "string"},
                    "debt": {"type": "number"},
                },
                "required": ["supplier", "debt"],
            },
        }
        good = [
            {"page": "1", "quote": "Supplier: Example Corp", "path": "/supplier"},
            {"page": "1", "quote": "Debt USD 42", "path": "/debt"},
        ]
        calls = []

        def call(messages):
            calls.append(messages)
            if len(calls) == 1:
                return {
                    "status": "extracted",
                    "value": {"supplier": "Example Corp", "debt": 42},
                    "evidence": [good[0], {"page": "1", "quote": "Debt USD 99", "path": "/debt"}],
                }
            return {
                "status": "extracted",
                "value": {"supplier": "Example Corp", "debt": 42},
                "evidence": good,
            }

        config = ToolkitConfig(extraction=ModelConfig(evidence_retries=1))
        result = extract_metric(metric, pages, call=call, config=config)
        self.assertEqual(result["status"], "extracted")
        self.assertEqual(len(calls), 2)
        repair = calls[1][-1]["content"]
        self.assertIn("source quote not found", repair)
        self.assertIn('"citation_page": "1"', repair)
        self.assertIn('"citation_quote": "Debt USD 99"', repair)
        self.assertIn('"citation_path": "/debt"', repair)
        self.assertIn("replace '99' with '42", repair)
        self.assertIn("Debt USD 42", repair)
        self.assertIn("Do not repeat this instruction", repair)

    def test_explicit_literal_and_date_values_must_be_supported(self):
        metric = {
            "id": "supplier",
            "description": "Supplier legal name and renewal",
            "evidence_rules": {"/supplier": {"literal_value": True}},
            "schema": {
                "type": "object",
                "properties": {
                    "supplier": {"type": "string"},
                    "renewal": {"type": "string"},
                },
                "required": ["supplier", "renewal"],
            },
        }
        pages = {"1": "Supplier: Example Corp. Renewal: 2029-06-30."}
        evidence = [
            {"page": "1", "quote": "Supplier: Example Corp", "path": "/supplier"},
            {"page": "1", "quote": "Renewal: 2029-06-30", "path": "/renewal"},
        ]
        good = {"value": {"supplier": "Example Corp", "renewal": "2029-06-30"}}
        self.assertEqual(
            validate_extraction_response({**good, "evidence": evidence}, metric, pages)["status"],
            "extracted",
        )
        wrong_supplier = {
            "value": {"supplier": "Totally Different Inc", "renewal": "2029-06-30"},
            "evidence": evidence,
        }
        self.assertEqual(
            validate_extraction_response(wrong_supplier, metric, pages)["status"], "review"
        )
        # Semantic labels need not repeat the exact source words.
        inferred = {**metric, "evidence_rules": {}}
        self.assertEqual(
            validate_extraction_response(
                {
                    **good,
                    "value": {**good["value"], "supplier": "Example Corporation"},
                    "evidence": evidence,
                },
                inferred,
                pages,
            )["verification"],
            "structural_only",
        )
        wrong_date = {
            "value": {"supplier": "Example Corp", "renewal": "1999-01-01"},
            "evidence": evidence,
        }
        self.assertEqual(
            validate_extraction_response(wrong_date, metric, pages)["status"], "review"
        )

    def test_explicit_literal_enum_values_must_be_supported_by_the_quote(self):
        metric = {
            "id": "rating",
            "description": "Quality rating",
            "evidence_rules": {"/rating": {"literal_value": True}},
            "schema": {
                "type": "object",
                "properties": {"rating": {"enum": ["Standard Grade", "Premium Grade"]}},
                "required": ["rating"],
            },
        }
        page = {"1": "Rating: Standard Grade"}
        evidence = [{"page": "1", "quote": page["1"], "path": "/rating"}]
        good = {"value": {"rating": "Standard Grade"}, "evidence": evidence}
        self.assertEqual(validate_extraction_response(good, metric, page)["status"], "extracted")
        bad = {"value": {"rating": "Premium Grade"}, "evidence": evidence}
        self.assertEqual(validate_extraction_response(bad, metric, page)["status"], "review")

    def test_numeric_string_answers_are_not_rejected_by_string_grounding(self):
        metric = {"id": "answer", "description": "Answer", "schema": {"type": "string"}}
        for value, quote in (
            ("FY2025", "fiscal year 2025"),
            ("increased", "Sales increased 10%"),
        ):
            with self.subTest(value=value):
                raw = {"value": value, "evidence": [{"page": "1", "quote": quote, "path": ""}]}
                self.assertEqual(
                    validate_extraction_response(raw, metric, {"1": quote})["status"], "extracted"
                )

    def test_arithmetic_proof_checks_operand_sources_and_result(self):
        metric = {
            "id": "ratio",
            "description": "Ratio of revenue to assets",
            "schema": {"type": "string"},
            "allow_calculation": True,
        }
        pages = {"1": "Revenue 97.04\nAssets 4"}
        evidence = [
            {"page": "1", "quote": "Revenue 97.04", "path": ""},
            {"page": "1", "quote": "Assets 4", "path": ""},
        ]
        proof = {
            "path": "",
            "operands": [
                {"value": "97.04", "evidence_index": 0},
                {"value": "4", "evidence_index": 1},
            ],
            "formula": "a / b",
            "decimal_places": 2,
        }
        raw = {"value": "24.26", "evidence": evidence, "calculations": [proof]}
        self.assertTrue(validate_extraction_response(raw, metric, pages)["arithmetic_verified"])
        self.assertEqual(
            validate_extraction_response({"value": "24.26", "evidence": evidence}, metric, pages)[
                "status"
            ],
            "review",
        )
        for wrong in (
            {**raw, "value": "24.27"},
            {**raw, "calculations": [{**proof, "formula": "a + b"}]},
            {**raw, "calculations": [{**proof, "formula": "a / b + 2"}]},
            {**raw, "calculations": [{**proof, "formula": "__import__('os')"}]},
            {
                **raw,
                "calculations": [
                    {
                        **proof,
                        "operands": [
                            {"value": "97.04", "evidence_index": 1},
                            {"value": "4", "evidence_index": 1},
                        ],
                    }
                ],
            },
        ):
            self.assertEqual(validate_extraction_response(wrong, metric, pages)["status"], "review")

    def test_schema_permitted_null_is_unverified_not_fabricated_evidence(self):
        metric = {
            "id": "package",
            "description": "Supplier and debt",
            "schema": {
                "type": "object",
                "properties": {
                    "supplier": {"type": "string"},
                    "debt": {"type": ["number", "null"]},
                },
            },
        }
        raw = {
            "value": {"supplier": "Example Corp", "debt": None},
            "evidence": [{"page": "1", "quote": "Example Corp", "path": "/supplier"}],
        }
        result = validate_extraction_response(raw, metric, {"1": "Example Corp"})
        self.assertEqual(result["status"], "extracted")
        self.assertEqual(result["unverified_null_paths"], ["/debt"])
        self.assertFalse(result["complete_extraction"])

    def test_date_support_tolerates_pdf_punctuation(self):
        from metric_toolkit.grounding import string_supported

        self.assertTrue(string_supported("2021-03-30", ["Expiration: March 30. 2021"]))
        self.assertTrue(string_supported("2021-03-30", ["Expiration: 30.03.2021"]))
        self.assertFalse(string_supported("2021-03-30", ["Expiration: March 30. 2020"]))
        self.assertFalse(string_supported("2021-03-30", ["Expiration: March 30. 20210"]))

    def test_short_string_and_date_support_has_word_boundaries(self):
        from metric_toolkit.grounding import string_supported

        self.assertFalse(string_supported("Secured", ["Unsecured notes"]))
        self.assertFalse(string_supported("Q1 2025", ["Q2 2025"]))
        self.assertTrue(string_supported("2029-06-30", ["Renewal June 30, 2029"]))
        self.assertFalse(string_supported("2029-06-30", ["Renewal June 30, 2028"]))

    def test_two_digit_year_dates_are_supported(self):
        from metric_toolkit.grounding import string_supported

        for quote in (
            "Order Date : 01/21/26 08:13:57",
            "Order Date : 21/01/2026",
            "Order Date : 21-01-26",
            "Order Date : Jan 21, 26",
        ):
            with self.subTest(quote=quote):
                self.assertTrue(string_supported("2026-01-21", [quote]))
        self.assertFalse(string_supported("2026-01-21", ["Order Date : 01/22/26 08:13:57"]))
        self.assertFalse(string_supported("2026-01-21", ["Order Date : 01/21/25 08:13:57"]))

    def test_generated_ordinals_are_verified_by_array_position(self):
        def metric(description):
            return {
                "id": "lines",
                "description": "Line items",
                "schema": {
                    "type": "object",
                    "properties": {
                        "line_items": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "line_no": {"type": "integer", "description": description},
                                    "description": {"type": "string"},
                                },
                                "required": ["line_no", "description"],
                            },
                        }
                    },
                    "required": ["line_items"],
                },
            }

        pages = {"1": "Chairs 2 EACH $448.00\nTables 1 EACH $540.00"}

        def raw(numbers):
            return {
                "status": "extracted",
                "value": {
                    "line_items": [
                        {"line_no": numbers[0], "description": "Chairs"},
                        {"line_no": numbers[1], "description": "Tables"},
                    ]
                },
                "evidence": [
                    {
                        "page": "1",
                        "quote": "Chairs 2 EACH $448.00",
                        "path": "/line_items/0/description",
                    },
                    {
                        "page": "1",
                        "quote": "Tables 1 EACH $540.00",
                        "path": "/line_items/1/description",
                    },
                ],
            }

        one_based = metric("1-based sequential line number assigned by reading order.")
        self.assertEqual(
            validate_extraction_response(raw((1, 2)), one_based, pages)["status"], "extracted"
        )
        self.assertEqual(
            validate_extraction_response(raw((0, 1)), one_based, pages)["status"], "review"
        )
        self.assertEqual(
            validate_extraction_response(raw((1, 3)), one_based, pages)["status"], "review"
        )

        zero_based = metric("0-based positional index assigned by reading order.")
        self.assertEqual(
            validate_extraction_response(raw((0, 1)), zero_based, pages)["status"], "extracted"
        )
        self.assertEqual(
            validate_extraction_response(raw((1, 2)), zero_based, pages)["status"], "review"
        )

    def test_printed_sequential_row_numbers_are_verified_by_position(self):
        metric = {
            "id": "comparables",
            "description": "Comparable vehicles",
            "schema": {
                "type": "object",
                "properties": {
                    "comparable_vehicles": {
                        "anyOf": [
                            {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "row_number": {
                                            "type": "integer",
                                            "description": (
                                                "Sequential row number of the comparable vehicle as "
                                                "printed in the '#' column. Starts at 1."
                                            ),
                                        },
                                        "description": {"type": "string"},
                                    },
                                    "required": ["row_number", "description"],
                                },
                            },
                            {"type": "null"},
                        ]
                    }
                },
                "required": ["comparable_vehicles"],
            },
        }
        pages = {
            "1": ("1 125,000 $11,764.92\n82,089 322 miles $14,712.02\n105,350 323 miles $13,218.45")
        }

        def raw(numbers):
            return {
                "status": "extracted",
                "value": {
                    "comparable_vehicles": [
                        {"row_number": numbers[0], "description": "first"},
                        {"row_number": numbers[1], "description": "second"},
                        {"row_number": numbers[2], "description": "third"},
                    ]
                },
                "evidence": [
                    {
                        "page": "1",
                        "quote": "1 125,000 $11,764.92",
                        "path": "/comparable_vehicles/0/description",
                    },
                    {
                        "page": "1",
                        "quote": "82,089 322 miles $14,712.02",
                        "path": "/comparable_vehicles/1/description",
                    },
                    {
                        "page": "1",
                        "quote": "105,350 323 miles $13,218.45",
                        "path": "/comparable_vehicles/2/description",
                    },
                ],
            }

        self.assertEqual(
            validate_extraction_response(raw((1, 2, 3)), metric, pages)["status"], "extracted"
        )
        self.assertEqual(
            validate_extraction_response(raw((0, 1, 2)), metric, pages)["status"], "review"
        )
        self.assertEqual(
            validate_extraction_response(raw((1, 2, 4)), metric, pages)["status"], "review"
        )

    def test_missing_decimal_point_in_table_cells_is_recovered(self):
        cost = "Cost basis 4,81382"
        self.assertEqual(
            validate_extraction_response(scalar(4813.82, cost), DEBT, {"1": cost})["status"],
            "extracted",
        )
        self.assertEqual(
            validate_extraction_response(scalar(481382, cost), DEBT, {"1": cost})["status"],
            "review",
        )
        proceeds = "Proceeds 2,282 93 4,81382"
        self.assertEqual(
            validate_extraction_response(scalar(2282.93, proceeds), DEBT, {"1": proceeds})[
                "status"
            ],
            "extracted",
        )
        for wrong in (2282, 2282.94):
            with self.subTest(wrong=wrong):
                self.assertEqual(
                    validate_extraction_response(scalar(wrong, proceeds), DEBT, {"1": proceeds})[
                        "status"
                    ],
                    "review",
                )

    def test_spaced_decimal_is_supported_only_with_a_canonical_page_number(self):
        quote = "AMOUNT DUE 392. 07"
        page = "INVOICE SUB TOTAL 392.07\nAMOUNT DUE 392. 07"
        self.assertEqual(
            validate_extraction_response(scalar(392.07, quote), DEBT, {"1": page})["status"],
            "extracted",
        )
        self.assertEqual(
            validate_extraction_response(scalar(392.08, quote), DEBT, {"1": page})["status"],
            "review",
        )
        uncorroborated = "Section 3. 12"
        self.assertEqual(
            validate_extraction_response(scalar(3.12, uncorroborated), DEBT, {"1": uncorroborated})[
                "status"
            ],
            "review",
        )
        corroborated = "Item 3.12\nSection 3. 12"
        self.assertEqual(
            validate_extraction_response(scalar(3.12, "Section 3. 12"), DEBT, {"1": corroborated})[
                "status"
            ],
            "extracted",
        )
        three_digits = "AMOUNT DUE 392. 070"
        self.assertEqual(
            validate_extraction_response(scalar(392.07, three_digits), DEBT, {"1": three_digits})[
                "status"
            ],
            "review",
        )

    def test_string_field_validation_failure_gets_one_bounded_repair(self):
        pages = {"1": "Issued: 01/22/26\nIssued: 01/21/26"}
        metric = {
            "id": "issued",
            "description": "Issue date",
            "schema": {
                "type": "object",
                "properties": {"issued": {"type": "string"}},
                "required": ["issued"],
            },
        }
        calls = []

        def call(messages):
            calls.append(messages)
            quote = "Issued: 01/22/26" if len(calls) == 1 else "Issued: 01/21/26"
            return {
                "status": "extracted",
                "value": {"issued": "2026-01-21"},
                "evidence": [{"page": "1", "quote": quote, "path": "/issued"}],
            }

        result = extract_metric(metric, pages, call=call)
        self.assertEqual(result["status"], "extracted")
        self.assertEqual(
            result["evidence_repair_reasons"],
            ["string field not supported by cited evidence: /issued"],
        )
        self.assertEqual(len(calls), 2)

    def test_wrong_values_units_pages_and_fabricated_quotes_are_rejected(self):
        pages = {"1": "Debt USD 42"}
        for raw in (
            scalar(43, pages["1"]),
            scalar(42, pages["1"], page="2"),
            scalar(True, pages["1"]),
            scalar(42, "fabricated 42"),
            scalar(42, pages["1"], unit="EUR"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(validate_extraction_response(raw, DEBT, pages)["status"], "review")

    def test_live_model_exact_quote_alias_preserves_strict_grounding(self):
        text = (
            "The device was required to maintain a ratio of output pressure "
            "to input pressure of not greater than 0.70 to 1.00 at all times."
        )
        metric = {"id": "ratio", "description": "Maximum pressure ratio", "unit": "x"}
        pages = {"23": text}
        raw = {
            "status": "extracted",
            "value": 0.7,
            "unit": "x",
            "evidence": [{"page": 23, "exact_quote": text}],
        }
        result = validate_extraction_response(raw, metric, pages)
        self.assertEqual(result["status"], "extracted")
        self.assertEqual(result["evidence"], [{"page": "23", "quote": text}])
        raw["evidence"][0]["quote"] = "fabricated"
        self.assertEqual(
            validate_extraction_response(raw, metric, pages)["reason"], "conflicting quote fields"
        )
        del raw["evidence"][0]["quote"]
        raw["evidence"][0]["exact_quote"] = "not greater than 0.80"
        self.assertEqual(
            validate_extraction_response(raw, metric, pages)["reason"], "source quote not found"
        )

    def test_pdf_spacing_artifacts_preserve_threshold_evidence(self):
        quote = (
            "The Company was required to maintain a ratio of total indebtedness "
            "to total capitalization of not greater than 0.70 to 1.00 at all times."
        )
        source = quote.replace("required", "r equired").replace("greater than", "greaterthan")
        metric = {
            "id": "threshold",
            "description": "Debt ratio",
            "schema": {
                "type": "object",
                "properties": {"operator": {"enum": ["<=", ">="]}, "threshold": {"type": "number"}},
                "required": ["operator", "threshold"],
            },
        }
        raw = {
            "value": {"operator": "<=", "threshold": 0.7},
            "evidence": [
                {"page": 23, "quote": quote, "path": "/operator"},
                {"page": 23, "quote": quote, "path": "/threshold"},
            ],
        }
        result = validate_extraction_response(raw, metric, {"23": source})
        self.assertEqual(result["status"], "extracted")
        self.assertEqual(result["evidence"][0]["source_quote"], source)
        self.assertEqual(result["evidence"][0]["match_method"], "pdf_spacing")
        raw["value"]["operator"] = ">="
        self.assertEqual(
            validate_extraction_response(raw, metric, {"23": source})["status"], "review"
        )

    def test_pdf_spacing_cannot_change_numbers_or_signs(self):
        for source, quote in (
            ("D ebt USD 4 2", "Debt USD 42"),
            ("D ebt USD -42", "Debt USD 42"),
            ("D ebt USD 42.5", "Debt USD 42"),
            ("D ebt USD 142", "Debt USD 42"),
            ("D ebt USD 42", "Debt USD 4 2"),
        ):
            with self.subTest(source=source, quote=quote):
                self.assertEqual(
                    validate_extraction_response(scalar(42, quote), DEBT, {"1": source})["status"],
                    "review",
                )

    def test_glued_scale_connector_does_not_change_amount(self):
        for text in ("Debt USD 7.5 millionfor September", "Debt USD 7.5 millionf or September"):
            self.assertEqual(
                validate_extraction_response(scalar(7500000, text), DEBT, {"1": text})["status"],
                "extracted",
            )
        text = "Debt USD 7.5 millionaires"
        self.assertEqual(
            validate_extraction_response(scalar(7500000, text), DEBT, {"1": text})["status"],
            "review",
        )

    def test_empty_evidence_gets_one_bounded_repair(self):
        pages = {"1": "Supplier: Example Corp"}
        metric = {
            "id": "supplier",
            "description": "Supplier name",
            "schema": {
                "type": "object",
                "properties": {"supplier": {"type": "string"}},
                "required": ["supplier"],
            },
        }
        calls = []

        def call(messages):
            calls.append(messages)
            evidence = (
                []
                if len(calls) == 1
                else [{"page": "1", "quote": "Supplier: Example Corp", "path": "/supplier"}]
            )
            return {
                "status": "extracted",
                "value": {"supplier": "Example Corp"},
                "evidence": evidence,
            }

        result = extract_metric(metric, pages, call=call)
        self.assertEqual(result["status"], "extracted")
        self.assertEqual(result["evidence_repair_reasons"], ["no source evidence"])
        self.assertEqual(len(calls), 2)

    def test_repair_is_bounded_and_validated_without_gold(self):
        pages = {"1": "Debt USD 42"}
        calls = []

        def call(messages):
            calls.append(messages)
            if len(calls) == 1:
                return scalar(42, "paraphrase 42")
            return scalar(42, pages["1"])

        result = extract_metric(DEBT, pages, call=call)
        self.assertEqual(result["status"], "extracted")
        self.assertEqual(result["evidence_repair_reasons"], ["source quote not found"])
        self.assertEqual(len(calls), 2)
        self.assertIn("source quote not found", calls[-1][-1]["content"])
        result = extract_metric(DEBT, pages, call=lambda _: scalar(42, "fabricated 42"))
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["evidence_repair_reasons"], ["source quote not found"])

    def test_evidence_repair_cannot_exceed_input_budget(self):
        pages = {"1": "Debt USD 42"}
        calls = []

        def call(messages):
            calls.append(messages)
            return scalar(42, "fabricated 42")

        config = ToolkitConfig(retrieval=RetrievalConfig(max_input_tokens=2))
        result = extract_metric(
            DEBT, pages, call=call, config=config, count_messages=len, record_trace=True
        )
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["reason"], "source quote not found")
        self.assertEqual(result["evidence_repair_skipped"], "context_budget_exceeded")
        self.assertEqual(len(calls), 1)
        self.assertEqual(result["submission_attempts"], 1)
        self.assertNotIn("evidence_repair_reasons", result)

    def test_numeric_substrings_and_signs_are_not_source_quotes(self):
        for text in (
            "Debt USD 142",
            "Debt USD 42.5",
            "Debt USD (42)",
            "Debt USD -42",
            "Debt USD - 42",
            "Debt USD ( 42 )",
            "Debt -$42",
            "Debt (USD 42)",
        ):
            with self.subTest(text=text):
                result = validate_extraction_response(scalar(42, "42"), DEBT, {"1": text})
                self.assertEqual(result["status"], "review")

    def test_currency_prefix_cannot_hide_negative_sign(self):
        for source, quote in (
            ("Debt -$42", "$42"),
            ("Debt - USD 42", "USD 42"),
            ("Debt − $42", "$42"),
            ("Debt USD -.42", ".42"),
        ):
            with self.subTest(source=source, quote=quote):
                value = 0.42 if quote == ".42" else 42
                result = validate_extraction_response(scalar(value, quote), DEBT, {"1": source})
                self.assertEqual(result["status"], "review")

    def test_signed_currency_quotes_preserve_the_sign(self):
        for text in ("Debt USD - 42", "Debt USD ( 42 )", "Debt -$42", "Debt (USD 42)"):
            with self.subTest(text=text):
                wrong = validate_extraction_response(scalar(42, text), DEBT, {"1": text})
                correct = validate_extraction_response(scalar(-42, text), DEBT, {"1": text})
                self.assertEqual(wrong["status"], "review")
                self.assertEqual(correct["status"], "extracted")

    def test_explicit_scale_and_negative_accounting(self):
        for text, expected in (("Debt USD 42 million", 42000000), ("Debt USD (42)", -42)):
            result = validate_extraction_response(scalar(expected, text), DEBT, {"1": text})
            self.assertEqual(result["status"], "extracted")

    def test_parenthetical_scale_preserves_signed_accounting_value(self):
        source = "(Millions)\nCapital expenditures (1,577)"
        raw = {
            "value": -1577000000,
            "unit": "USD",
            "evidence": [
                {"page": "1", "quote": "(Millions)"},
                {"page": "1", "quote": "Capital expenditures (1,577)"},
            ],
        }
        self.assertEqual(
            validate_extraction_response(raw, DEBT, {"1": source})["status"], "extracted"
        )
        self.assertEqual(
            validate_extraction_response({**raw, "value": 1577000000}, DEBT, {"1": source})[
                "status"
            ],
            "review",
        )
        self.assertEqual(
            validate_extraction_response(raw, DEBT, {"1": source.replace("\n", "\n\n")})["status"],
            "review",
        )

    def test_scale_only_from_same_cited_table_block(self):
        raw = {
            "value": 42000000,
            "unit": "USD",
            "evidence": [
                {"page": "1", "quote": "Amounts in millions"},
                {"page": "1", "quote": "Debt | 42"},
            ],
        }
        good = {"1": "Amounts in millions\nDebt | 42"}
        bad = {"1": "Amounts in millions\nRevenue | 100\n\nOther table\nDebt | 42"}
        self.assertEqual(validate_extraction_response(raw, DEBT, good)["status"], "extracted")
        self.assertEqual(validate_extraction_response(raw, DEBT, bad)["status"], "review")

    def test_conflicting_monetary_scales_do_not_support_unscaled_value(self):
        quote = "Amounts in thousands; amounts in millions; Debt USD 42"
        for value in (42, 42000, 42000000):
            with self.subTest(value=value):
                result = validate_extraction_response(scalar(value, quote), DEBT, {"1": quote})
                self.assertEqual(result["status"], "review")
        quote = "Amounts in thousands; amounts in millions; Debt USD 42 million"
        result = validate_extraction_response(scalar(42000000, quote), DEBT, {"1": quote})
        self.assertEqual(result["status"], "extracted")

    def test_calculation_prompt_matches_normalized_currency_operands(self):
        from metric_toolkit.prompts import extraction_messages

        metric = {**DEBT, "allow_calculation": True, "unit": "USD millions"}
        quote = "Debt USD 42 million"
        raw = scalar(42, quote, unit="USD millions")
        raw["calculations"] = [
            {
                "path": "",
                "operands": [{"value": "42000000", "evidence_index": 0}],
                "formula": "a",
                "decimal_places": None,
            }
        ]
        self.assertEqual(
            validate_extraction_response(raw, metric, {"1": quote})["status"], "extracted"
        )
        message = extraction_messages(metric, {"1": quote})[0]["content"]
        self.assertIn("Normalize each monetary operand to whole USD units", message)
        self.assertIn("returned value multiplied by 1000000", message)

    def test_requested_currency_scale_and_explicit_magnitude(self):
        metric = {**DEBT, "unit": "USD millions"}
        pages = {"1": "Debt USD (1,577) million"}
        quote = pages["1"]
        self.assertEqual(
            validate_extraction_response(scalar(-1577, quote, unit="USD millions"), metric, pages)[
                "status"
            ],
            "extracted",
        )
        self.assertEqual(
            validate_extraction_response(scalar(1577, quote, unit="USD millions"), metric, pages)[
                "status"
            ],
            "review",
        )
        self.assertEqual(
            validate_extraction_response(
                scalar(1577, quote, unit="USD millions"),
                {**metric, "sign_policy": "magnitude"},
                pages,
            )["status"],
            "extracted",
        )
        self.assertEqual(
            validate_extraction_response(
                scalar(-1577000000, quote, unit="USD millions"), metric, pages
            )["status"],
            "review",
        )

    def test_explicit_foreign_currency_is_not_usd(self):
        result = validate_extraction_response(scalar(42, "Debt EUR 42"), DEBT, {"1": "Debt EUR 42"})
        self.assertEqual(result["status"], "review")

    def test_reversed_threshold_operator_rejected_even_with_real_quote(self):
        metric = {
            "id": "threshold",
            "description": "Operating threshold",
            "schema": {
                "type": "object",
                "properties": {"operator": {"enum": ["<=", ">="]}, "threshold": {"type": "number"}},
                "required": ["operator", "threshold"],
            },
        }
        quote = "The operating ratio shall not exceed 3.50x."
        evidence = [
            {"page": "1", "quote": quote, "path": "/operator"},
            {"page": "1", "quote": quote, "path": "/threshold"},
        ]
        for operator, status in (("<=", "extracted"), (">=", "review")):
            result = validate_extraction_response(
                {"value": {"operator": operator, "threshold": 3.5}, "evidence": evidence},
                metric,
                {"1": quote},
            )
            self.assertEqual(result["status"], status)

    def test_explicit_metric_constraints_reject_wrong_period_and_metric(self):
        metric = {
            **DEBT,
            "evidence_rules": {"": {"contains_all": ["Debt", "2025"], "same_quote": True}},
        }
        pages = {"1": "Revenue 2025 USD 100\nDebt 2024 USD 100\nDebt 2025 USD 50"}
        for quote in ("Revenue 2025 USD 100", "Debt 2024 USD 100"):
            result = validate_extraction_response(scalar(100, quote), metric, pages)
            self.assertEqual(result["status"], "review")
        valid = validate_extraction_response(scalar(50, "Debt 2025 USD 50"), metric, pages)
        self.assertEqual(valid["status"], "extracted")

    def test_missing_ambiguous_unreadable_and_error_are_distinct(self):
        pages = {"1": "Unrelated content"}
        self.assertEqual(
            extract_metric(DEBT, pages, call=lambda _: {"value": None})["status"], "ambiguous"
        )

        def explicit(_):
            return {"status": "not_found", "value": None}

        partial = extract_metric(DEBT, pages, call=explicit)
        self.assertEqual(partial["status"], "ambiguous")
        self.assertFalse(partial["complete_readable_coverage"])
        self.assertIsNone(partial["total_pages"])
        complete = extract_metric(DEBT, pages, total_pages=1, call=explicit)
        self.assertEqual(complete["status"], "not_found")
        self.assertTrue(complete["complete_readable_coverage"])
        self.assertEqual(
            extract_metric(DEBT, pages, total_pages=3, call=explicit)["status"], "ambiguous"
        )
        self.assertEqual(
            extract_metric(DEBT, {"1": "", "2": "text"}, call=explicit)["status"], "ambiguous"
        )
        self.assertEqual(extract_metric(DEBT, {"1": ""}, call=explicit)["status"], "unreadable")

    def test_semantic_review_can_reject_a_real_but_wrong_citation(self):
        pages = {"1": "Revenue 2025 USD 100\nDebt 2025 USD 50"}
        config = ToolkitConfig(evaluation=EvaluationConfig(require_semantic_review=True))

        def wrong(_):
            return scalar(100, "Revenue 2025 USD 100")

        unreviewed = extract_metric(DEBT, pages, config=config, call=wrong)
        self.assertEqual(unreviewed["status"], "review")
        rejected = extract_metric(
            DEBT,
            pages,
            config=config,
            call=wrong,
            reviewer=lambda _: {"accepted": False, "reason": "Revenue is not debt"},
        )
        self.assertEqual(rejected["verification"], "semantic_rejected")
        self.assertEqual(rejected["status"], "review")
        accepted = extract_metric(
            DEBT,
            pages,
            config=config,
            call=lambda _: scalar(50, "Debt 2025 USD 50"),
            reviewer=lambda _: {"accepted": True, "reason": "Correct metric and period"},
        )
        self.assertEqual(accepted["verification"], "semantic_accepted")

    def test_http_diagnostics_preserve_stage_and_status_without_body(self):
        def unavailable(_):
            raise HTTPError("http://localhost", 503, "sensitive body", {}, None)

        result = extract_metric(DEBT, {"1": "Debt USD 42"}, call=unavailable)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error"]["stage"], "extraction")
        self.assertEqual(result["error"]["code"], 503)
        self.assertTrue(result["error"]["retryable"])
        self.assertNotIn("sensitive", str(result))


if __name__ == "__main__":
    unittest.main()
