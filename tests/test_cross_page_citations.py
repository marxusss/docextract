"""Deterministic provenance boundary tests."""

import unittest

from metric_toolkit.chunk_context import extract_chunks, resolve_chunk_citations


class CrossPageEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.metric = {
            "id": "ratio",
            "description": "Operating ratio",
            "schema": {"type": "string"},
        }
        self.quote = "maximum operating ratio of 4.50 to 1.00"
        self.pages = {
            "42": "Device shall maintain a maximum operating ratio of",
            "43": "4.50 to 1.00 subject to exceptions.",
        }
        self.sources = {"1": {"chunk_id": "clause", "pages": ["42", "43"], "item_refs": []}}
        self.citation = {"page": "1", "quote": self.quote, "path": ""}

    def test_cross_page_citation_returns_both_physical_pages(self):
        result = extract_chunks(
            self.metric,
            {"1": self.quote},
            self.sources,
            self.pages,
            call=lambda _: {"value": "4.50 to 1.00", "evidence": [self.citation]},
            include_candidate=True,
        )
        self.assertEqual(result["status"], "extracted")
        for field in ("evidence", "candidate_source_citations"):
            self.assertEqual([item["page"] for item in result[field]], ["42", "43"])
            self.assertEqual(" ".join(item["quote"] for item in result[field]), self.quote)
            self.assertTrue(all(item["path"] == "" for item in result[field]))

    def test_nonadjacent_pages_are_not_combined(self):
        pages = {"42": self.pages["42"], "44": self.pages["43"]}
        sources = {"1": {**self.sources["1"], "pages": ["42", "44"]}}
        resolved, unresolved = resolve_chunk_citations([self.citation], sources, pages)
        self.assertEqual(resolved, [])
        self.assertEqual(len(unresolved), 1)

    def test_ambiguous_single_and_cross_page_matches_are_rejected(self):
        pages = {**self.pages, "44": self.quote}
        sources = {"1": {**self.sources["1"], "pages": ["42", "43", "44"]}}
        resolved, unresolved = resolve_chunk_citations([self.citation], sources, pages)
        self.assertFalse(resolved)
        self.assertEqual(unresolved[0]["matching_pages"], ["44"])
        self.assertEqual(unresolved[0]["matching_page_sequences"], [["42", "43"]])

    def test_missing_or_invalid_page_provenance_fails_before_inference(self):
        for ids in ([], ["99"], ["42", "42"], [42]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                extract_chunks(
                    self.metric,
                    {"1": self.quote},
                    {"1": {**self.sources["1"], "pages": ids}},
                    self.pages,
                    call=lambda _: self.fail("inference must not run"),
                )

    def test_no_numeric_repair_across_boundary(self):
        pages = {"42": "maximum operating ratio of 4.", "43": "50 to 1.00"}
        resolved, unresolved = resolve_chunk_citations([self.citation], self.sources, pages)
        self.assertFalse(resolved)
        self.assertTrue(unresolved)
