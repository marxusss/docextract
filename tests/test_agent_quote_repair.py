import unittest

from metric_toolkit.agent_runtime import validate_candidate
from metric_toolkit.config import ToolkitConfig


class Documents:
    def __init__(self, fragments, complete, total_pages=1):
        self._fragments = fragments
        self._complete = complete
        self.full_page_ids = {str(index + 1) for index in range(total_pages)}
        self.restricted_scope = False
        self.config = ToolkitConfig()

    def observed(self):
        return self._fragments, self._complete


METRIC = {
    "id": "answer",
    "description": "Cost explanation",
    "schema": {"type": "string"},
}


class AgentQuoteRepairTests(unittest.TestCase):
    def test_rejected_quote_names_index_page_path_and_exact_change(self):
        source = "In 2022, costs (see measures section) totaled $2.3 billion."
        result = validate_candidate(
            {
                "status": "extracted",
                "value": "Costs were $2.3 billion",
                "evidence": [
                    {
                        "page": "19",
                        "quote": ("In 2022, costs (see measures)section) totaled $2.3 billion."),
                        "path": "",
                    }
                ],
            },
            METRIC,
            Documents({"19": [source]}, {"19"}),
        )
        self.assertEqual(result["status"], "review")
        self.assertIn("evidence[0]", result["reason"])
        self.assertIn("page 19", result["reason"])
        self.assertIn('path ""', result["reason"])
        self.assertIn("remove ')'", result["reason"])
        failed = result["failed_citation"]
        self.assertEqual(failed["evidence_index"], 0)
        self.assertEqual(failed["page"], "19")
        self.assertEqual(failed["path"], "")
        self.assertIn("(see measures section)", failed["quote_mismatch"]["source_excerpt"])

    def test_unread_quote_page_is_named_without_inventing_a_diff(self):
        result = validate_candidate(
            {
                "status": "extracted",
                "value": "Costs were $2.3 billion",
                "evidence": [{"page": "99", "quote": "Costs were $2.3 billion", "path": ""}],
            },
            METRIC,
            Documents({"19": ["Costs were $2.3 billion"]}, {"19"}),
        )
        self.assertEqual(result["status"], "review")
        self.assertIn("page 99", result["reason"])
        self.assertIn("was not read", result["reason"])
        self.assertEqual(result["failed_citation"]["page"], "99")
        self.assertNotIn("quote_mismatch", result["failed_citation"])


if __name__ == "__main__":
    unittest.main()
