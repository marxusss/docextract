import json
import unittest

from metric_toolkit.config import EvaluationConfig, ModelConfig, ToolkitConfig
from metric_toolkit.extraction import extract_metric


METRIC = {
    "id": "notice",
    "description": "Extract notice requirements",
    "schema": {
        "type": "object",
        "properties": {"summary": {"type": "string"}},
        "required": ["summary"],
    },
}
PAGES = {"1": "Notice due Friday. Except holidays."}
UNITS = {
    "units": [
        {"page": "1", "quote": "Notice due Friday.", "fact": "Deadline Friday"},
        {"page": "1", "quote": "Except holidays.", "fact": "Holiday exception"},
    ]
}


def config():
    return ToolkitConfig(
        evaluation=EvaluationConfig(require_atomic_review=True),
        reviewer=ModelConfig(max_output_tokens=2048),
    )


def candidate(messages):
    return {
        "value": {"summary": "Notice due Friday. Except holidays."},
        "evidence": [
            {"page": "1", "quote": "Notice due Friday.", "path": "/summary"},
            {"page": "1", "quote": "Except holidays.", "path": "/summary"},
        ],
    }


def audit(status="covered"):
    return {
        "entries": [
            {"unit_id": "1", "status": "covered", "answer_path": "/summary", "reason": "Present"},
            {
                "unit_id": "2",
                "status": status,
                "answer_path": "/summary" if status == "covered" else None,
                "reason": "Checked",
            },
        ],
        "unsupported_paths": [],
        "omissions": [],
    }


class AtomicReviewTests(unittest.TestCase):
    def test_discovery_precedes_answer_and_gate_detects_missing_fact(self):
        for status, expected in (("covered", "extracted"), ("missing", "review")):
            order = []

            def reviewer(messages):
                payload = json.loads(messages[1]["content"])
                if "value" not in payload:
                    order.append("discovery")
                    self.assertNotIn("coverage_units", payload["task"])
                    return UNITS
                order.append("review")
                return audit(status)

            def extract(messages):
                order.append("extraction")
                return candidate(messages)

            result = extract_metric(METRIC, PAGES, config=config(), call=extract, reviewer=reviewer)
            self.assertEqual(order, ["discovery", "extraction", "review"])
            self.assertEqual(result["status"], expected)
            self.assertEqual(result["atomic_review"]["usage"]["model_requests"], 2)

    def test_audit_requires_citation_at_answer_path(self):
        raw = candidate([])
        raw["evidence"].pop()
        responses = iter([UNITS, audit()])
        result = extract_metric(
            METRIC,
            PAGES,
            config=config(),
            call=lambda messages: raw,
            reviewer=lambda messages: next(responses),
        )
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["atomic_review"]["entries"][1]["status"], "ambiguous")

    def test_fabricated_source_span_fails_before_extraction(self):
        result = extract_metric(
            METRIC,
            PAGES,
            config=config(),
            call=lambda messages: self.fail("invalid discovery must not extract"),
            reviewer=lambda messages: {
                "units": [{"page": "1", "quote": "Never stated", "fact": "Invalid"}]
            },
        )
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["reason"], "atomic source discovery failed")
