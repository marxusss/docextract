"""Presentation-only quote equivalence must not change word/number semantics."""

import unittest

from metric_toolkit.evidence import (
    find_source_quote,
    normalize_text,
    quote_occurs,
    source_quote_spans,
)
from metric_toolkit.extraction import validate_citation


class TypographicEquivalenceTests(unittest.TestCase):
    def test_curly_and_straight_quotes_are_equivalent(self):
        self.assertTrue(
            quote_occurs(
                'The Company refers to various "adjusted" amounts',
                "The Company refers to various \u201cadjusted\u201d amounts",
            )
        )
        self.assertTrue(
            quote_occurs("3M's consolidated net sales", "3M\u2019s consolidated net sales")
        )

    def test_typographic_dashes_and_minus_are_equivalent(self):
        for source in ("Revenue \u2013 5", "Revenue \u2014 5", "Revenue \u2212 5", "Revenue - 5"):
            self.assertTrue(quote_occurs("Revenue - 5", source))

    def test_duplicated_table_dash_is_presentation_only(self):
        self.assertTrue(
            quote_occurs(
                "Gain on business divestitures (8.0) \u2014 \u2014 (8.0)",
                "Gain on business divestitures (8.0) \u2014 (8.0)",
            )
        )

    def test_control_character_used_as_hyphen_is_equivalent(self):
        self.assertTrue(
            quote_occurs(
                "3M completed the split-off of the Food Safety business",
                "3M completed the split\x02off of the Food Safety business",
            )
        )

    def test_soft_hyphen_and_ligature_are_equivalent(self):
        self.assertTrue(quote_occurs("office", "of\ufb01ce"))
        self.assertTrue(quote_occurs("split-off", "split\u00adoff"))

    def test_normalization_is_idempotent(self):
        value = normalize_text("  \u201cAdjusted\u201d  3M\u2019s  ")
        self.assertEqual(normalize_text(value), value)
        self.assertEqual(value, '"adjusted" 3m\'s')


class SemanticPreservationTests(unittest.TestCase):
    def test_different_number_fails(self):
        self.assertFalse(
            quote_occurs(
                "Gain on business divestitures (8.0) \u2014 (8.0)",
                "Gain on business divestitures (8.0) \u2014 (8.1)",
            )
        )

    def test_reordered_numbers_fail(self):
        self.assertFalse(quote_occurs("19.1 % 20.8 %", "20.8 % 19.1 %"))

    def test_parenthesized_sign_is_not_dropped(self):
        self.assertFalse(quote_occurs("1.4", "(1.4)"))
        self.assertFalse(quote_occurs("(1.4)", "1.4"))

    def test_decimal_point_is_not_dropped(self):
        self.assertFalse(quote_occurs("1.4", "14"))

    def test_spaced_unary_minus_is_not_collapsed(self):
        self.assertFalse(quote_occurs("1 - 2", "1 - - 2"))
        self.assertFalse(quote_occurs("1 - - 2", "1 - 2"))
        self.assertFalse(quote_occurs("1 - $5", "1 - - $5"))

    def test_word_change_fails(self):
        self.assertFalse(quote_occurs("operating margin increased", "operating margin decreased"))

    def test_inserted_punctuation_still_fails(self):
        # The saved case-4 quote inserted a closing parenthesis absent from the source.
        self.assertFalse(
            quote_occurs(
                "(non-GAAP measures)section below",
                "(non-GAAP measuressection below",
            )
        )


class UnsegmentedScriptBoundaryTests(unittest.TestCase):
    def test_cjk_quote_matches_inside_an_unspaced_ocr_line(self):
        source = "01761科   別：27200產科K3025016781"
        quote = "科   別：27200產科"
        self.assertTrue(quote_occurs(quote, source))
        self.assertEqual(find_source_quote(quote, source)["match_method"], "literal")
        self.assertEqual(
            validate_citation({"page": "1", "quote": quote, "path": "/department"}, {"1": source}),
            {"page": "1", "quote": quote, "path": "/department"},
        )

    def test_cjk_quote_with_changed_number_or_order_fails(self):
        source = "01761科   別：27200產科K3025016781"
        self.assertFalse(quote_occurs("科   別：27201產科", source))
        self.assertFalse(quote_occurs("別：27200產科科", source))
        self.assertFalse(quote_occurs("科   別：27200婦科", source))

    def test_latin_word_boundaries_still_reject_embedded_substrings(self):
        self.assertFalse(quote_occurs("net income", "net incomex"))
        self.assertFalse(quote_occurs("10", "100"))
        self.assertFalse(quote_occurs("10", "210"))


class SourceSpanTests(unittest.TestCase):
    def test_find_source_quote_accepts_typography(self):
        match = find_source_quote("3M's consolidated net sales", "3M\u2019s consolidated net sales")
        self.assertEqual(match["match_method"], "literal")

    def test_source_spans_cover_duplicated_table_dash(self):
        source = "x\r\nGain on business divestitures (8.0) \u2014 \u2014 (8.0)\r\ny"
        spans = source_quote_spans("Gain on business divestitures (8.0) \u2014 (8.0)", source)
        self.assertEqual(len(spans), 1)
        start, end = spans[0]
        self.assertIn("(8.0) \u2014 \u2014 (8.0)", source[start:end])

    def test_source_spans_accept_curly_quotes(self):
        self.assertEqual(source_quote_spans("3M's", "3M\u2019s"), [(0, 4)])

    def test_numeric_boundaries_remain(self):
        self.assertEqual(source_quote_spans("8.70", "8.738"), [])
        self.assertEqual(source_quote_spans("42", "-42"), [])
        self.assertEqual(source_quote_spans("42", "(42)"), [])
        self.assertEqual(source_quote_spans("19.1", "19.15"), [])
        self.assertEqual(source_quote_spans("19.1", "19.1"), [(0, 4)])


class CitationTests(unittest.TestCase):
    def test_conflicting_quote_fields_resolves_typography_only(self):
        citation = validate_citation(
            {
                "page": "1",
                "quote": 'various "adjusted" amounts',
                "exact_quote": "various \u201cadjusted\u201d amounts",
            },
            {"1": "The Company refers to various \u201cadjusted\u201d amounts or measures."},
        )
        self.assertEqual(citation.get("status"), None)
        self.assertEqual(citation["page"], "1")

    def test_conflicting_quote_fields_rejects_different_text(self):
        citation = validate_citation(
            {
                "page": "1",
                "quote": "various adjusted amounts",
                "exact_quote": "various unadjusted amounts",
            },
            {"1": "The Company refers to various adjusted amounts."},
        )
        self.assertEqual(citation["status"], "review")
        self.assertEqual(citation["reason"], "conflicting quote fields")


if __name__ == "__main__":
    unittest.main()
