"""Required source-unit coverage: definitions and dependency spans must be cited."""

import json
import unittest

from metric_toolkit.config import ModelConfig, ToolkitConfig
from metric_toolkit.extraction import extract_metric, validate_extraction_response
from metric_toolkit.prompts import extraction_messages
from metric_toolkit.response_schema import extraction_schema


PAGES = {
    "1": "The device must maintain an operating ratio of 4.00 to 1.00.",
    "2": (
        "“Adjusted operating total” means the measured total plus adjustments.\n\n"
        "(ii) calibration offsets shall be added back.\n\n"
        "Section 8.01 Maintenance procedures."
    ),
    "3": (
        "“Approved components” means any components that are not "
        "excluded components. A bracket means any mounting fixture."
    ),
}
HEAD = "“Adjusted operating total” means the measured total plus adjustments."
DEP = "(ii) calibration offsets shall be added back."
DEF = "“Approved components” means any components that are not excluded components."
BRACKET = "A bracket means any mounting fixture."
SUMMARY = (
    "Adjusted operating total adds back calibration offsets; Approved "
    "components exclude excluded components."
)
EVIDENCE = [{"page": "2", "quote": DEP, "path": "/summary"}]


def metric(units=None, required_default=True):
    return {
        "id": "review",
        "description": "Review the technical specification",
        "schema": {
            "type": "object",
            "properties": {"summary": {"type": "string"}},
            "required": ["summary"],
        },
        "coverage_units": units
        if units is not None
        else [
            {"id": "head", "page": "2", "text": HEAD},
            {"id": "dep", "page": "2", "text": DEP},
            {"id": "def", "page": "3", "text": DEF},
            {"id": "absent", "page": "9", "text": "Not in the selected context."},
        ],
    }


def coverage(**overrides):
    entries = {
        "head": {"unit_id": "head", "status": "cited", "page": "2", "quote": HEAD},
        "dep": {"unit_id": "dep", "status": "cited", "page": "2", "quote": DEP},
        "def": {"unit_id": "def", "status": "cited", "page": "3", "quote": DEF},
    }
    for unit_id, value in overrides.items():
        if value is None:
            entries.pop(unit_id, None)
        else:
            entries[unit_id] = value
    return list(entries.values())


def response(entries=None, value=None, evidence=None):
    return {
        "status": "extracted",
        "value": value or {"summary": SUMMARY},
        "evidence": evidence or EVIDENCE,
        "coverage": coverage() if entries is None else entries,
    }


class CoverageAcceptanceTests(unittest.TestCase):
    def test_all_required_units_cited_and_absent_page_recorded(self):
        result = validate_extraction_response(response(), metric(), PAGES)
        self.assertEqual(result["status"], "extracted")
        ledger = result["source_coverage"]
        self.assertEqual((ledger["units"], ledger["available"], ledger["cited"]), (4, 3, 3))
        self.assertEqual(ledger["not_observed_in_context"], 1)
        absent = next(entry for entry in ledger["entries"] if entry["unit_id"] == "absent")
        self.assertEqual(absent["status"], "not_observed_in_context")

    def test_strict_coverage_reports_missing_pages_without_same_context_repair(self):
        strict = {**metric(), "require_all_coverage_units": True}
        calls = []

        def call(messages):
            calls.append(messages)
            return response()

        result = extract_metric(
            strict,
            PAGES,
            call=call,
            config=ToolkitConfig(extraction=ModelConfig(evidence_retries=2)),
        )
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["reason"], "required source units not in selected context")
        self.assertEqual(result["source_coverage"]["missing_required_units"], ["absent"])
        self.assertEqual(len(calls), 1)

    def test_no_available_units_are_reported(self):
        strict = {
            **metric([{"id": "absent", "page": "9", "text": "Missing."}]),
            "require_all_coverage_units": True,
        }
        result = validate_extraction_response(response([]), strict, PAGES)
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["source_coverage"]["not_observed_in_context"], 1)

    def test_optional_absent_unit_does_not_block_strict_coverage(self):
        units = metric()["coverage_units"]
        units[-1]["required"] = False
        result = validate_extraction_response(
            response(), {**metric(units), "require_all_coverage_units": True}, PAGES
        )
        self.assertEqual(result["status"], "extracted")

    def test_unit_answer_coupling_requires_the_finding_in_the_value(self):
        units = metric()["coverage_units"]
        for unit in units:
            if unit["id"] == "def":
                unit["answer_path"] = "/summary"
                unit["finding"] = "Approved components"
        result = validate_extraction_response(response(), metric(units), PAGES)
        self.assertEqual(result["status"], "extracted")
        wrong = response(value={"summary": "A summary without the definition."})
        result = validate_extraction_response(wrong, metric(units), PAGES)
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["reason"], "source coverage: unit finding absent from answer: def")
        missing = response(value={"other": "Approved components"})
        result = validate_extraction_response(missing, metric(units), PAGES)
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["reason"], "source coverage: unit absent from answer: def")

    def test_optional_unit_may_be_declared_not_relevant(self):
        units = metric()["coverage_units"] + [
            {"id": "bracket", "page": "3", "text": BRACKET, "required": False}
        ]
        entries = coverage() + [
            {
                "unit_id": "bracket",
                "status": "not_relevant",
                "reason": "The bracket definition is not relevant to the operating ratio.",
            }
        ]
        result = validate_extraction_response(response(entries), metric(units), PAGES)
        self.assertEqual(result["status"], "extracted")
        bracket = next(
            entry for entry in result["source_coverage"]["entries"] if entry["unit_id"] == "bracket"
        )
        self.assertEqual(bracket["status"], "not_relevant")


class CoverageRejectionTests(unittest.TestCase):
    def test_missing_dependency_unit_is_rejected(self):
        result = validate_extraction_response(response(coverage(dep=None)), metric(), PAGES)
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["reason"], "source coverage: source unit not covered: dep")
        self.assertEqual(result["coverage_unit"], "dep")

    def test_same_page_quote_outside_unit_does_not_satisfy_coverage(self):
        entries = coverage(
            dep={
                "unit_id": "dep",
                "status": "cited",
                "page": "2",
                "quote": "Section 8.01 Maintenance procedures.",
            }
        )
        result = validate_extraction_response(response(entries), metric(), PAGES)
        self.assertEqual(result["status"], "review")
        self.assertEqual(
            result["reason"], "source coverage: citation quote is outside source unit: dep"
        )

    def test_citation_page_must_match_unit_page(self):
        entries = coverage(dep={"unit_id": "dep", "status": "cited", "page": "3", "quote": DEF})
        result = validate_extraction_response(response(entries), metric(), PAGES)
        self.assertEqual(result["status"], "review")
        self.assertEqual(
            result["reason"], "source coverage: citation page does not match unit: dep"
        )

    def test_fabricated_coverage_quote_is_rejected(self):
        entries = coverage(
            dep={
                "unit_id": "dep",
                "status": "cited",
                "page": "2",
                "quote": "calibration offsets are added back",
            }
        )
        result = validate_extraction_response(response(entries), metric(), PAGES)
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["reason"], "source coverage: source quote not found for unit: dep")

    def test_required_unit_cannot_be_dismissed(self):
        entries = coverage(
            dep={
                "unit_id": "dep",
                "status": "not_relevant",
                "reason": "Not needed.",
            }
        )
        result = validate_extraction_response(response(entries), metric(), PAGES)
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["reason"], "source coverage: required unit is not cited: dep")

    def test_unknown_and_duplicate_units_are_rejected(self):
        unknown = coverage() + [{"unit_id": "other", "status": "cited", "page": "2", "quote": DEP}]
        result = validate_extraction_response(response(unknown), metric(), PAGES)
        self.assertEqual(result["reason"], "source coverage: unknown unit id: other")
        duplicate = coverage() + [{"unit_id": "dep", "status": "cited", "page": "2", "quote": DEP}]
        result = validate_extraction_response(response(duplicate), metric(), PAGES)
        self.assertEqual(result["reason"], "source coverage: duplicate unit id: dep")

    def test_unit_not_in_context_cannot_be_claimed_cited(self):
        entries = coverage() + [
            {
                "unit_id": "absent",
                "status": "cited",
                "page": "9",
                "quote": "Not in the selected context.",
            }
        ]
        result = validate_extraction_response(response(entries), metric(), PAGES)
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["reason"], "source coverage: unit is not in context: absent")


class CoverageContractTests(unittest.TestCase):
    def test_prompt_redacts_full_unit_text_and_keeps_locator(self):
        long_text = "HEAD TEXT " + "x" * 200 + " SECRET TAIL"
        units = [{"id": "long", "page": "2", "text": long_text, "label": "Clause (ii)"}]
        pages = {"2": long_text}
        messages = extraction_messages(metric(units), pages)
        payload = json.loads(messages[1]["content"])
        visible = payload["metric"]["coverage_units"]
        self.assertEqual(visible[0]["label"], "Clause (ii)")
        self.assertNotIn("anchor", visible[0])
        self.assertNotIn("text", visible[0])
        self.assertNotIn("SECRET TAIL", json.dumps(visible))
        self.assertIn("coverage_units", messages[0]["content"])

    def test_schema_accepts_optional_coverage_entries(self):
        schema = extraction_schema(metric())
        self.assertIn("coverage", schema["properties"])
        self.assertNotIn("coverage", schema["required"])

    def test_prompt_hides_units_outside_the_context(self):
        messages = extraction_messages(metric(), PAGES)
        payload = json.loads(messages[1]["content"])
        ids = [unit["id"] for unit in payload["metric"]["coverage_units"]]
        self.assertEqual(ids, ["head", "dep", "def"])

    def test_invalid_unit_declaration_fails_before_inference(self):
        bad = metric(
            [
                {"id": "dup", "page": "2", "text": HEAD},
                {"id": "dup", "page": "2", "text": DEP},
            ]
        )

        def call(_messages):
            self.fail("inference must not run")

        with self.assertRaises(ValueError):
            extract_metric(bad, PAGES, call=call)

    def test_repair_reruns_when_coverage_is_missing(self):
        calls = []

        def call(messages):
            calls.append(messages)
            if len(calls) == 1:
                return response(coverage(dep=None))
            return response()

        config = ToolkitConfig(extraction=ModelConfig(evidence_retries=1))
        result = extract_metric(metric(), PAGES, call=call, config=config)
        self.assertEqual(result["status"], "extracted")
        self.assertEqual(len(calls), 2)
        repair = calls[1][-1]["content"]
        self.assertIn(
            "The previous extraction failed validation: "
            "source coverage: source unit not covered: dep.",
            repair,
        )
        self.assertIn("Coverage unit: dep.", repair)
        self.assertIn("coverage ledger", repair)


if __name__ == "__main__":
    unittest.main()
