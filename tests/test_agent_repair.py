import unittest

from metric_toolkit.agent_runtime import _retry_message, validate_candidate
from metric_toolkit.config import ToolkitConfig


class _Documents:
    def __init__(self, fragments):
        self._fragments = fragments
        self.config = ToolkitConfig()
        self.restricted_scope = False
        self.full_page_ids = set(fragments)

    def observed(self):
        return self._fragments, set(self._fragments)


METRIC = {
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
                        "conditions": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["rule_id", "conditions"],
                },
            }
        },
        "required": ["rules"],
    },
}


class AgentRepairMessageTests(unittest.TestCase):
    def test_bad_quote_names_the_failed_citation(self):
        documents = _Documents({"1": ["Rule R1: Debt must not exceed 42."]})
        candidate = {
            "status": "extracted",
            "value": {"rules": [{"rule_id": "R1", "conditions": ["Debt must not exceed 42"]}]},
            "evidence": [
                {
                    "page": "1",
                    "quote": "Rule R1: Debt must not exceed 99",
                    "path": "/rules/0/rule_id",
                }
            ],
        }
        result = validate_candidate(candidate, METRIC, documents)
        self.assertEqual(result["status"], "review")
        failed = result["failed_citation"]
        self.assertEqual(failed["page"], "1")
        self.assertEqual(failed["quote"], "Rule R1: Debt must not exceed 99")
        self.assertEqual(failed["path"], "/rules/0/rule_id")
        message = _retry_message(result)
        self.assertIn("Rule R1: Debt must not exceed 99", message)
        self.assertIn("/rules/0/rule_id", message)

    def test_non_leaf_pointer_names_the_failed_path(self):
        documents = _Documents({"1": ["Rule R1: Debt must not exceed 42."]})
        candidate = {
            "status": "extracted",
            "value": {"rules": [{"rule_id": "R1", "conditions": ["Debt must not exceed 42"]}]},
            "evidence": [
                {
                    "page": "1",
                    "quote": "Rule R1: Debt must not exceed 42",
                    "path": "/rules/0/conditions",
                }
            ],
        }
        result = validate_candidate(candidate, METRIC, documents)
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["failed_citation"]["path"], "/rules/0/conditions")
        self.assertIn("/rules/0/conditions", _retry_message(result))


if __name__ == "__main__":
    unittest.main()
