import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from metric_toolkit.config import ToolkitConfig, RetrievalConfig, ParsingConfig
from metric_toolkit.documents import remap_pages
from metric_toolkit.pipeline import prepare_pdf_metrics


class DocumentTests(unittest.TestCase):
    def test_subset_parser_preserves_original_page_ids_and_never_reranks(self):
        from pypdf import PdfWriter, PdfReader

        class Index:
            def __init__(self, pages, config):
                self.pages = pages

            def rank(self, question):
                return [{"page": "3", "score": 2}, {"page": "29", "score": 1}]

        with TemporaryDirectory() as directory:
            path = Path(directory) / "pages.pdf"
            writer = PdfWriter()
            for index in range(30):
                writer.add_blank_page(width=100 + index, height=100)
            with path.open("wb") as stream:
                writer.write(stream)

            def parser(subset):
                reader = PdfReader(subset)
                return {
                    str(index + 1): str(int(page.mediabox.width))
                    for index, page in enumerate(reader.pages)
                }

            config = ToolkitConfig(
                parsing=ParsingConfig(backend="docling", full_parse_limit=5),
                retrieval=RetrievalConfig(candidate_limit=2),
            )
            metric = {"id": "debt", "description": "Debt", "unit": "USD"}
            result = prepare_pdf_metrics(
                path, [metric], config, parser=parser, index_factory=Index
            )["debt"]
        self.assertEqual(result.total_pages, 30)
        self.assertEqual(result.context.pages, {"3": "102", "29": "128"})
        self.assertEqual(result.context.ranked_pages, ("3", "29"))
        self.assertEqual(len(result.context.dropped), 28)

    def test_custom_parser_is_rejected_for_native_backend(self):
        from pypdf import PdfWriter

        with TemporaryDirectory() as directory:
            path = Path(directory) / "page.pdf"
            writer = PdfWriter()
            writer.add_blank_page(width=100, height=100)
            with path.open("wb") as stream:
                writer.write(stream)
            with self.assertRaisesRegex(ValueError, "parsing.backend"):
                prepare_pdf_metrics(
                    path,
                    [{"id": "debt", "description": "Debt", "unit": "USD"}],
                    ToolkitConfig(parsing=ParsingConfig(backend="native")),
                    parser=lambda _: {"1": "custom"},
                )

    def test_physical_ids_cannot_exceed_declared_document(self):
        from metric_toolkit.extraction import extract_metric
        from metric_toolkit.pipeline import prepare_text_metrics

        metric = {"id": "debt", "description": "Debt", "unit": "USD"}
        with self.assertRaisesRegex(ValueError, "physical page count"):
            extract_metric(metric, {"29": "Debt 42"}, total_pages=3, call=lambda _: None)
        with self.assertRaisesRegex(ValueError, "physical page count"):
            prepare_text_metrics({"29": "Debt 42"}, [metric], total_pages=3)
        result = extract_metric(
            metric, {"29": "Other"}, call=lambda _: {"status": "not_found", "value": None}
        )
        self.assertEqual(result["status"], "ambiguous")
        self.assertIsNone(result["total_pages"])

    def test_prepared_partial_pages_do_not_assert_document_extent(self):
        from metric_toolkit.pipeline import prepare_text_metrics, extract_prepared_metric

        metric = {"id": "debt", "description": "Debt", "unit": "USD"}
        config = ToolkitConfig(retrieval=RetrievalConfig(strategy="all_pages"))
        for total, expected in ((None, "ambiguous"), (1, "not_found"), (2, "ambiguous")):
            with self.subTest(total=total):
                prepared = prepare_text_metrics(
                    {"1": "Other"}, [metric], config, total_pages=total
                )["debt"]
                result = extract_prepared_metric(
                    metric,
                    prepared,
                    config,
                    call=lambda _: {"status": "not_found", "value": None},
                )
                self.assertEqual(result["total_pages"], total)
                self.assertEqual(result["status"], expected)

    def test_ocr_fallback_only_replaces_blank_physical_pages(self):
        from metric_toolkit.documents import parse_pdf

        native = {"1": "Native text", "2": "", "3": "Other text", "4": " "}
        with (
            patch("metric_toolkit.documents.read_native_pdf", return_value=native),
            patch(
                "metric_toolkit.documents.parse_pdf_subset",
                return_value={"2": "Recovered", "4": ""},
            ) as fallback,
        ):
            result = parse_pdf("unused", ParsingConfig(ocr_fallback=True))
        self.assertEqual(result, {"1": "Native text", "2": "Recovered", "3": "Other text", "4": ""})
        self.assertEqual(fallback.call_args.args[1], ["2", "4"])

    def test_structured_ocr_fallback_keeps_text_and_structure_from_same_conversion(self):
        from metric_toolkit.documents import ParsedDocument, parse_structured_pdf

        initial = ParsedDocument({"1": "Native", "2": ""}, {"version": "initial"})
        recovered = ParsedDocument({"1": "Native", "2": "OCR"}, {"version": "recovered"})
        config = ParsingConfig(backend="docling", ocr_fallback=True)
        with patch(
            "metric_toolkit.documents._convert_structured_pdf",
            side_effect=[initial, recovered],
        ) as convert:
            result = parse_structured_pdf("unused", config)
        self.assertIs(result, recovered)
        self.assertFalse(convert.call_args_list[0].args[1].ocr)
        self.assertTrue(convert.call_args_list[1].args[1].ocr)
        self.assertFalse(convert.call_args_list[1].args[1].ocr_fallback)

    def test_structured_ocr_does_not_repeat_or_lose_readable_pages(self):
        from metric_toolkit.documents import ParsedDocument, parse_structured_pdf

        readable = ParsedDocument({"1": "Native"}, {})
        with patch(
            "metric_toolkit.documents._convert_structured_pdf", return_value=readable
        ) as convert:
            self.assertIs(
                parse_structured_pdf("unused", ParsingConfig(backend="docling", ocr_fallback=True)),
                readable,
            )
        convert.assert_called_once()

        initial = ParsedDocument({"1": "Native", "2": ""}, {})
        lost = ParsedDocument({"1": "", "2": "OCR"}, {})
        with patch("metric_toolkit.documents._convert_structured_pdf", side_effect=[initial, lost]):
            with self.assertRaisesRegex(RuntimeError, "lost previously readable pages"):
                parse_structured_pdf("unused", ParsingConfig(backend="docling", ocr_fallback=True))

    def test_placeholder_page_triggers_ocr_fallback(self):
        from metric_toolkit.documents import parse_pdf

        native = {"1": "2\n\n<!-- image -->", "2": "Real text"}
        with (
            patch("metric_toolkit.documents.read_native_pdf", return_value=native),
            patch(
                "metric_toolkit.documents.parse_pdf_subset",
                return_value={"1": "Recovered OCR"},
            ) as fallback,
        ):
            result = parse_pdf("unused", ParsingConfig(ocr_fallback=True))
        self.assertEqual(result, {"1": "Recovered OCR", "2": "Real text"})
        self.assertEqual(fallback.call_args.args[1], ["1"])

    def test_structured_parse_fills_native_text_for_layout_gaps(self):
        from metric_toolkit.documents import ParsedDocument, parse_structured_pdf

        initial = ParsedDocument({"1": "", "2": "Docling text"}, {"version": 1})
        with (
            patch("metric_toolkit.documents._convert_structured_pdf", return_value=initial),
            patch(
                "metric_toolkit.documents.read_native_pdf",
                return_value={"1": "PDF text", "2": "PDF other"},
            ),
        ):
            result = parse_structured_pdf(
                "unused", ParsingConfig(backend="docling", ocr_fallback=False)
            )
        self.assertEqual(result.pages, {"1": "PDF text", "2": "Docling text"})
        self.assertEqual(result.native_filled_pages, ("1",))
        self.assertIn("native_page_fill", result.warnings)

    def test_structured_placeholder_page_triggers_ocr(self):
        from metric_toolkit.documents import ParsedDocument, parse_structured_pdf

        initial = ParsedDocument({"1": "<!-- image -->"}, {"version": 1})
        recovered = ParsedDocument({"1": "OCR text"}, {"version": 2})
        with (
            patch(
                "metric_toolkit.documents._convert_structured_pdf",
                side_effect=[initial, recovered],
            ) as convert,
            patch("metric_toolkit.documents.read_native_pdf", side_effect=OSError),
        ):
            result = parse_structured_pdf(
                "unused", ParsingConfig(backend="docling", ocr_fallback=True)
            )
        self.assertEqual(result.pages, {"1": "OCR text"})
        self.assertEqual(convert.call_count, 2)

    def test_subset_mapping_does_not_accept_missing_or_reordered_ids(self):
        self.assertEqual(
            remap_pages({"1": "first", "2": "second"}, [27, 91]), {"27": "first", "91": "second"}
        )
        with self.assertRaises(RuntimeError):
            remap_pages({"1": "first"}, [27, 91])


if __name__ == "__main__":
    unittest.main()
