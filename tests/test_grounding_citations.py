import json
import unittest

from metric_toolkit.extraction import validate_extraction_response
from metric_toolkit.quantity_grounding import quantity_supported
from metric_toolkit.prompts import extraction_messages
from metric_toolkit.response_schema import extraction_schema


SPAN_ANSWER = "the device operates in either automatic or manual mode within the specified limits"
SPAN_QUOTE = (
    "In normal operation, the device operates in either automatic or manual mode "
    "within the specified limits."
)
MULTI_SPAN_VALUE = {
    "answer": ["automatic", "manual", "maintenance"],
    "scale": "",
}
MULTI_SPAN_EVIDENCE = [
    {"page": "3", "quote": "The automatic operating mode", "path": "/answer/0"},
    {"page": "3", "quote": "The manual operating mode", "path": "/answer/1"},
    {
        "page": "3",
        "quote": "The maintenance operating mode",
        "path": "/answer/2",
    },
    {
        "page": "2",
        "quote": (
            "Most devices use automatic operating mode. "
            "Other operating modes include manual and "
            "maintenance."
        ),
        "path": "/answer",
    },
]


def structured_metric(question):
    return {
        "id": "answer",
        "description": question,
        "schema": {
            "type": "object",
            "properties": {
                "answer": {
                    "oneOf": [
                        {"type": "string", "minLength": 1},
                        {
                            "type": "array",
                            "items": {"type": "string", "minLength": 1},
                            "minItems": 1,
                        },
                    ]
                },
                "scale": {"enum": ["", "thousand", "million", "billion", "percent"]},
            },
            "required": ["answer", "scale"],
            "additionalProperties": False,
        },
        "allow_calculation": True,
    }


def pages_from(evidence):
    pages = {}
    for item in evidence:
        page = str(item["page"])
        pages[page] = "\n".join(filter(None, (pages.get(page), item["quote"])))
    return pages


def validate(value, evidence):
    return validate_extraction_response(
        {"value": value, "evidence": evidence},
        structured_metric("What are the operating modes?"),
        pages_from(evidence),
    )


class StructuredPathPromptTests(unittest.TestCase):
    def test_prompt_requires_exact_contiguous_quotes_and_numeric_calculations(self):
        metric = structured_metric("What was the amount?")
        prompt = extraction_messages(metric, {"1": "Table | amount | 42"})[0]["content"]
        self.assertIn("exact contiguous substring", prompt)
        self.assertIn("Never insert, delete or correct characters", prompt)
        self.assertIn("never attach a calculation to a free-text", prompt)

    def test_citation_and_calculation_paths_are_value_relative(self):
        metric = structured_metric("What was the amount?")
        messages = extraction_messages(metric, {"1": "Table | amount | 42"})
        prompt = messages[0]["content"]
        self.assertIn("relative to the value object", prompt)
        self.assertIn("never use /value", prompt)
        self.assertIn("array element at its own index", prompt)
        self.assertIn("same JSON Pointer to that leaf in the returned value", prompt)
        schema = extraction_schema(metric)
        evidence_path = schema["properties"]["evidence"]["items"]["properties"]["path"]
        calculation_path = schema["properties"]["calculations"]["items"]["properties"]["path"]
        self.assertIn("relative to the value object", evidence_path["description"])
        self.assertIn("returned value", calculation_path["description"])

    def test_prompt_explains_citation_metadata_exemption(self):
        annotated = with_citation_metadata(json.loads(json.dumps(CITATION_RULE_METRIC)))
        prompt = extraction_messages(annotated, CITATION_RULE_PAGES)[0]["content"]
        self.assertIn("x-citation-metadata", prompt)
        plain = extraction_messages(
            json.loads(json.dumps(CITATION_RULE_METRIC)), CITATION_RULE_PAGES
        )[0]["content"]
        self.assertNotIn("x-citation-metadata", plain)


class CitationPathTests(unittest.TestCase):
    def test_span_row_maps_empty_path_to_the_only_answer_leaf(self):

        evidence = [{"page": "3", "quote": SPAN_QUOTE, "path": ""}]
        result = validate({"answer": SPAN_ANSWER, "scale": ""}, evidence)
        self.assertEqual(result["status"], "extracted")
        self.assertEqual(result["value"]["answer"], SPAN_ANSWER)

    def test_multi_span_row_drops_non_leaf_array_citation(self):

        result = validate(MULTI_SPAN_VALUE, MULTI_SPAN_EVIDENCE)
        self.assertEqual(result["status"], "extracted")
        self.assertEqual(result["value"]["answer"], MULTI_SPAN_VALUE["answer"])

    def test_ambiguous_empty_path_is_still_rejected(self):
        evidence = [{"page": "1", "quote": "42 million", "path": ""}]
        result = validate({"answer": "42", "scale": "million"}, evidence)
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["reason"], "evidence must identify a valid leaf JSON Pointer")

    def test_non_leaf_only_array_citation_is_still_rejected(self):
        evidence = [
            {"page": "1", "quote": "automatic manual", "path": "/answer"},
        ]
        result = validate({"answer": ["automatic", "manual"], "scale": ""}, evidence)
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["reason"], "evidence must identify a valid leaf JSON Pointer")

    def test_empty_key_is_not_an_ancestor_of_other_fields(self):
        evidence = [
            {"page": "1", "quote": "42", "path": "/answer"},
            {"page": "1", "quote": "42", "path": "/"},
        ]
        result = validate({"answer": "42", "scale": ""}, evidence)
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["reason"], "evidence must identify a valid leaf JSON Pointer")

    def test_unrelated_pointer_is_not_silently_dropped(self):
        evidence = [
            {"page": "1", "quote": "42", "path": "/answer"},
            {"page": "1", "quote": "42", "path": "/unknown"},
        ]
        result = validate({"answer": "42", "scale": ""}, evidence)
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["reason"], "evidence must identify a valid leaf JSON Pointer")


CITATION_RULE_METRIC = {
    "id": "rules",
    "description": "Rule list with page and quote citations",
    "schema": {
        "type": "object",
        "properties": {
            "rules": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "rule_id": {"type": "string"},
                        "rule_text": {"type": "string"},
                        "source_page": {"type": "string"},
                        "source_quote": {"type": "string"},
                    },
                    "required": ["rule_id", "rule_text", "source_page", "source_quote"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["rules"],
    },
}
CITATION_RULE_PAGES = {"17": "Rule R1: Debt must not exceed 42."}
CITATION_RULE_VALUE = {
    "rules": [
        {
            "rule_id": "R1",
            "rule_text": "Debt must not exceed 42",
            "source_page": "17",
            "source_quote": "Debt must not exceed 42",
        }
    ]
}
CITATION_RULE_EVIDENCE = [
    {"page": "17", "quote": "Rule R1: Debt must not exceed 42", "path": "/rules/0/rule_id"},
    {"page": "17", "quote": "Debt must not exceed 42", "path": "/rules/0/rule_text"},
]


def with_citation_metadata(metric):
    rule = metric["schema"]["properties"]["rules"]["items"]
    rule["properties"]["source_page"]["x-citation-metadata"] = True
    rule["properties"]["source_quote"]["x-citation-metadata"] = True
    return metric


class CitationMetadataContractTests(unittest.TestCase):
    def test_annotated_citation_fields_need_no_leaf_evidence(self):
        metric = with_citation_metadata(json.loads(json.dumps(CITATION_RULE_METRIC)))
        result = validate_extraction_response(
            {
                "status": "extracted",
                "value": CITATION_RULE_VALUE,
                "evidence": CITATION_RULE_EVIDENCE,
            },
            metric,
            CITATION_RULE_PAGES,
        )
        self.assertEqual(result["status"], "extracted")

    def test_annotated_page_number_is_not_grounded_as_a_numeric_fact(self):
        # The page number is metadata; the quote on that page need not contain "17".
        metric = with_citation_metadata(json.loads(json.dumps(CITATION_RULE_METRIC)))
        result = validate_extraction_response(
            {
                "status": "extracted",
                "value": CITATION_RULE_VALUE,
                "evidence": [
                    *CITATION_RULE_EVIDENCE,
                    {
                        "page": "17",
                        "quote": "Rule R1: Debt must not exceed 42",
                        "path": "/rules/0/source_page",
                    },
                ],
            },
            metric,
            CITATION_RULE_PAGES,
        )
        self.assertEqual(result["status"], "extracted")

    def test_unannotated_citation_field_still_needs_fact_evidence(self):
        result = validate_extraction_response(
            {
                "status": "extracted",
                "value": CITATION_RULE_VALUE,
                "evidence": CITATION_RULE_EVIDENCE,
            },
            json.loads(json.dumps(CITATION_RULE_METRIC)),
            CITATION_RULE_PAGES,
        )
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["reason"], "missing field evidence: /rules/0/source_page")

    def test_annotation_does_not_hide_missing_evidence_for_a_real_fact(self):
        metric = with_citation_metadata(json.loads(json.dumps(CITATION_RULE_METRIC)))
        result = validate_extraction_response(
            {
                "status": "extracted",
                "value": CITATION_RULE_VALUE,
                "evidence": CITATION_RULE_EVIDENCE[:1],
            },
            metric,
            CITATION_RULE_PAGES,
        )
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["reason"], "missing field evidence: /rules/0/rule_text")

    def test_local_schema_reference_keeps_the_annotation(self):
        metric = with_citation_metadata(json.loads(json.dumps(CITATION_RULE_METRIC)))
        rule = metric["schema"]["properties"]["rules"].pop("items")
        metric["schema"]["$defs"] = {"rule": rule}
        metric["schema"]["properties"]["rules"]["items"] = {"$ref": "#/$defs/rule"}
        result = validate_extraction_response(
            {
                "status": "extracted",
                "value": CITATION_RULE_VALUE,
                "evidence": CITATION_RULE_EVIDENCE,
            },
            metric,
            CITATION_RULE_PAGES,
        )
        self.assertEqual(result["status"], "extracted")


class FreeFormQuantityGroundingTests(unittest.TestCase):
    def supported(self, value, quote, description=""):
        items = [{"page": "1", "quote": quote}]
        return quantity_supported(value, items, {"1": quote}, description)

    def test_nonnegative_quantity_matches_parenthesized_source_magnitude(self):
        self.assertTrue(self.supported("1,577", "(1,577)"))

    def test_negative_candidate_remains_sign_sensitive(self):
        self.assertFalse(self.supported("-1,577", "1,577"))
        self.assertTrue(self.supported("-1,577", "(1,577)"))

    def test_signed_source_and_magnitude_are_still_checked(self):
        self.assertTrue(self.supported("-1,577", "-1,577"))
        self.assertTrue(self.supported("1,577", "-1,577"))
        self.assertFalse(self.supported("1,578", "(1,577)"))

    def test_currency_and_scale_still_require_exact_sign_and_units(self):
        self.assertFalse(self.supported("USD 1,577", "USD (1,577)"))
        self.assertTrue(self.supported("USD 1,577", "USD 1,577"))
        self.assertFalse(self.supported("1,577 million", "(1,577) million"))
        self.assertTrue(self.supported("1,577 million", "1,577 million"))


if __name__ == "__main__":
    unittest.main()
