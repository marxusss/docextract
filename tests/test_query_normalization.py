import unittest
from unittest.mock import patch

from metric_toolkit.config import RetrievalConfig, ToolkitConfig, load_config
from metric_toolkit.query import prepare_query
from metric_toolkit.ranking import DocumentIndex


QUESTION_1 = (
    "What is the FY2025 capital expenditure amount (in USD millions) for Acme? "
    "Give a response to the question by relying on the details shown in the cash flow statement."
)
QUESTION_2 = (
    "Assume that you are a public equities analyst. Answer the following question by "
    "primarily using information that is shown in the balance sheet: what is the year end "
    "FY2025 net PPNE for Acme? Answer in USD billions."
)


class QueryNormalizationTests(unittest.TestCase):
    def test_default_is_off_and_returns_question_unchanged(self):
        self.assertFalse(RetrievalConfig().query_normalization)
        self.assertEqual(prepare_query(QUESTION_2, RetrievalConfig()), QUESTION_2)
        self.assertFalse(load_config().retrieval.query_normalization)

    def test_instructions_are_removed_and_statement_terms_are_kept(self):
        settings = RetrievalConfig(query_normalization=True)
        normalized = prepare_query(QUESTION_1, settings)
        self.assertEqual(
            normalized,
            "What is the FY2025 capital expenditures amount (in USD millions) for Acme? "
            "consolidated statement of cash flows.",
        )
        self.assertIn("Acme", normalized)
        self.assertIn("FY2025", normalized)
        self.assertIn("capital expenditures", normalized)
        self.assertNotIn("Give a response", normalized)

    def test_role_framing_is_removed_and_statement_terms_are_kept(self):
        normalized = prepare_query(QUESTION_2, RetrievalConfig(query_normalization=True))
        self.assertEqual(
            normalized,
            "consolidated balance sheet: what is the year end FY2025 net property plant "
            "and equipment for Acme?",
        )
        for retained in ("Acme", "FY2025", "net property plant and equipment"):
            self.assertIn(retained, normalized)
        for removed in ("public equities analyst", "primarily using", "Answer in"):
            self.assertNotIn(removed, normalized)

    def test_preparation_is_idempotent(self):
        settings = RetrievalConfig(query_normalization=True)
        once = prepare_query(QUESTION_2, settings)
        self.assertEqual(prepare_query(once, settings), once)

    def test_lexical_ranking_receives_the_prepared_query(self):
        config = ToolkitConfig(retrieval=RetrievalConfig(query_normalization=True))
        with patch("metric_toolkit.ranking.LexicalIndex") as lexical:
            lexical.return_value.rank.return_value = [{"page": "1", "score": 1.0}]
            index = DocumentIndex({"1": "balance sheet text"}, config)
            index.lexical_rank(QUESTION_2)
        lexical.return_value.rank.assert_called_once_with(
            "consolidated balance sheet: what is the year end FY2025 net property plant "
            "and equipment for Acme?",
            None,
        )


if __name__ == "__main__":
    unittest.main()
