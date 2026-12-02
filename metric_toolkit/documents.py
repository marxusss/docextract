"""Native PDF and Docling adapters; no retrieval dependencies."""

from dataclasses import dataclass, replace
from functools import lru_cache
import logging
from pathlib import Path
from threading import RLock
from tempfile import TemporaryDirectory

from .config import ParsingConfig
from .contracts import has_page_content, validate_pages
from .document_cache import cached_pages, cached_structure


_logger = logging.getLogger(__name__)
MIN_OCR_CUDA_FREE_BYTES = int(2.5 * 1024**3)


def _cuda_memory_available():
    try:
        import torch

        if not torch.cuda.is_available():
            return False, 0
        free_bytes, _ = torch.cuda.mem_get_info()
        return True, free_bytes
    except (ImportError, RuntimeError):
        return False, 0


def resolve_ocr_runtime(backend, device, *, cuda_status=None):
    if backend not in {"auto", "torch", "onnxruntime"}:
        raise ValueError("unknown OCR backend")
    if backend == "onnxruntime":
        return backend, device
    available, free_bytes = cuda_status if cuda_status is not None else _cuda_memory_available()
    if device == "cpu":
        return "torch", "cpu"
    if device == "cuda":
        if not available:
            raise RuntimeError("CUDA was requested for OCR but is unavailable")
        return "torch", "cuda"
    if device == "auto":
        if available and free_bytes >= MIN_OCR_CUDA_FREE_BYTES:
            return "torch", "cuda"
        _logger.warning("RapidOCR auto selected CPU (CUDA unavailable or below 2.5 GiB free)")
        return "torch", "cpu"
    if device == "mps":
        return "torch", "mps"
    raise ValueError("unsupported OCR device")


def read_native_pdf(path, engine="pdfium"):
    if engine == "pdfium":
        import pypdfium2 as pdfium

        pages = {}
        with pdfium.PdfDocument(path) as document:
            for index in range(len(document)):
                page = document[index]
                try:
                    textpage = page.get_textpage()
                    try:
                        pages[str(index + 1)] = textpage.get_text_bounded()
                    finally:
                        textpage.close()
                finally:
                    page.close()
        return pages
    if engine != "pypdf":
        raise ValueError("unknown native parser engine")
    from pypdf import PdfReader

    reader = PdfReader(path)
    return {str(index + 1): page.extract_text() or "" for index, page in enumerate(reader.pages)}


def _unreadable_pages(pages):
    return [page for page, text in pages.items() if not has_page_content(text)]


def _fill_unreadable_pages(path, pages, config):
    """Fill layout-parser gaps from the PDF's own text layer when it has content."""
    missing = _unreadable_pages(pages)
    if not missing:
        return pages, []
    try:
        native = read_native_pdf(path, config.native_engine)
    except Exception:
        return pages, []
    filled, result = [], dict(pages)
    for page in missing:
        text = native.get(page)
        if has_page_content(text):
            result[page] = text
            filled.append(page)
    return result, filled


def parse_pdf(path, config=None):
    config = config or ParsingConfig()
    if config.backend in {"paddleocr", "nemotron"}:
        from .visual_parsers import parse_visual_pdf

        return parse_visual_pdf(path, config)
    pages = cached_pages(path, config, lambda: _parse_pdf(path, config))
    pages, _ = _fill_unreadable_pages(path, pages, config)
    return pages


def _parse_pdf(path, config):
    if config.backend == "native":
        pages = read_native_pdf(path, config.native_engine)
    else:
        pages = parse_structured_pdf(path, replace(config, ocr_fallback=False)).pages
    pages, _ = _fill_unreadable_pages(path, pages, config)
    missing = _unreadable_pages(pages)
    if missing and config.ocr_fallback and not config.ocr:
        settings = replace(
            config, backend="docling", ocr=True, ocr_fallback=False, cache_directory=None
        )
        recovered = parse_pdf_subset(path, missing, lambda subset: parse_pdf(subset, settings))
        merged = dict(pages)
        for page, text in recovered.items():
            if has_page_content(text) or not has_page_content(pages.get(page, "")):
                merged[page] = text
        pages, _ = _fill_unreadable_pages(path, merged, config)
    return pages


@dataclass(frozen=True)
class ParsedDocument:
    """Page projection plus full Docling JSON, including source geometry."""

    pages: dict[str, str]
    structure: dict
    warnings: tuple[str, ...] = ()
    native_filled_pages: tuple[str, ...] = ()


def parse_structured_pdf(path, config=None):
    """Retain Docling table cells, hierarchy and provenance for downstream use."""
    config = config or ParsingConfig(backend="docling")
    if config.backend != "docling":
        raise ValueError("structured parsing requires the Docling backend")
    if not config.cache_directory:
        document = _parse_structured_pdf(path, config)
    else:

        def load():
            document = _parse_structured_pdf(path, config)
            return document.pages, document.structure

        pages, structure = cached_structure(path, config, load)
        document = ParsedDocument(pages, structure)
    pages, filled = _fill_unreadable_pages(path, document.pages, config)
    if not filled:
        return document
    return ParsedDocument(
        pages,
        document.structure,
        tuple(dict.fromkeys((*document.warnings, "native_page_fill"))),
        tuple(sorted({*document.native_filled_pages, *filled}, key=int)),
    )


def _parse_structured_pdf(path, config):
    document = _convert_structured_pdf(path, config)
    pages, filled = _fill_unreadable_pages(path, document.pages, config)
    missing = _unreadable_pages(pages)
    if missing and config.ocr_fallback and not config.ocr:
        recovered = _convert_structured_pdf(path, replace(config, ocr=True, ocr_fallback=False))
        if recovered.pages.keys() != document.pages.keys():
            raise RuntimeError("OCR conversion changed physical page IDs")
        if any(
            has_page_content(pages[page]) and not has_page_content(recovered.pages[page])
            for page in document.pages
        ):
            raise RuntimeError("OCR conversion lost previously readable pages")
        merged = dict(recovered.pages)
        for page in document.pages:
            if page in filled:
                merged[page] = pages[page]
            elif has_page_content(pages[page]) and not has_page_content(merged[page]):
                merged[page] = pages[page]
        pages, more = _fill_unreadable_pages(path, merged, config)
        filled.extend(more)
        if not filled and pages == recovered.pages:
            return recovered
        warnings = tuple(
            dict.fromkeys(
                (
                    "ocr_page_fallback",
                    *(("native_page_fill",) if filled else ()),
                    *document.warnings,
                )
            )
        )
        return ParsedDocument(
            pages,
            recovered.structure,
            warnings,
            tuple(sorted(set(filled), key=int)),
        )
    if not filled:
        return document
    return ParsedDocument(
        pages,
        document.structure,
        tuple(dict.fromkeys((*document.warnings, "native_page_fill"))),
        tuple(sorted(set(filled), key=int)),
    )


_docling_conversion_lock = RLock()


@lru_cache(maxsize=1)
def _docling_converter(ocr, table_structure, device, ocr_backend=None):
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        PdfPipelineOptions,
        AcceleratorOptions,
        AcceleratorDevice,
    )

    pipeline_options = {
        "do_ocr": ocr,
        "do_table_structure": table_structure,
        "accelerator_options": AcceleratorOptions(
            device=getattr(AcceleratorDevice, device.upper())
        ),
    }
    if ocr_backend is not None:
        from docling.datamodel.pipeline_options import RapidOcrOptions

        pipeline_options["ocr_options"] = RapidOcrOptions(backend=ocr_backend)
    options = PdfPipelineOptions(**pipeline_options)
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=options),
        }
    )


def _is_cuda_failure(exc):
    text = str(exc).lower()
    return any(
        token in text
        for token in (
            "cuda",
            "out of memory",
            "cudnn",
            "cublas",
            "gpu",
            "nvidia",
            "driver",
            "initializ",
            "device-side",
        )
    )


def _run_docling(path, config, device, backend):
    with _docling_conversion_lock:
        return _docling_converter(config.ocr, config.table_structure, device, backend).convert(path)


def _run_docling_with_fallback(path, config, device, backend):
    try:
        return _run_docling(path, config, device, backend)
    except Exception as exc:
        if backend != "torch" or device != "cuda" or not _is_cuda_failure(exc):
            raise
        _logger.warning(
            "RapidOCR CUDA failed; retrying this document on CPU (%s)", type(exc).__name__
        )
        try:
            import torch

            torch.cuda.empty_cache()
        except (ImportError, RuntimeError):
            pass
        return _run_docling(path, config, "cpu", "torch")


def _convert_structured_pdf(path, config):
    from docling.datamodel.base_models import ConversionStatus

    backend, device = config.ocr_backend, config.device
    if backend == "auto":
        backend, device = resolve_ocr_runtime(backend, device)
    result = _run_docling_with_fallback(path, config, device, backend)
    if result.status != ConversionStatus.SUCCESS:
        raise RuntimeError(f"Docling conversion failed: {result.status}")
    document = result.document
    pages = {
        str(number): document.export_to_markdown(page_no=number)
        for number in sorted(document.pages)
    }
    validate_pages(pages)
    if set(pages) != {str(number) for number in range(1, result.input.page_count + 1)}:
        raise RuntimeError("Docling conversion did not preserve all physical pages")
    return ParsedDocument(pages, document.export_to_dict())


def remap_pages(parsed, originals):
    if set(parsed) != {str(index + 1) for index in range(len(originals))}:
        raise RuntimeError("parsed subset page mapping mismatch")
    return {str(number): parsed[str(index + 1)] for index, number in enumerate(originals)}


def parse_pdf_subset(path, page_ids, parser):
    from pypdf import PdfReader, PdfWriter

    originals = sorted({int(page) for page in page_ids})
    if not originals:
        return {}
    reader = PdfReader(path)
    if any(number < 1 or number > len(reader.pages) for number in originals):
        raise ValueError("subset contains an out-of-range page")
    if originals == list(range(1, len(reader.pages) + 1)):
        parsed = parser(path)
        return remap_pages(parsed, originals)
    writer = PdfWriter()
    for number in originals:
        writer.add_page(reader.pages[number - 1])
    with TemporaryDirectory() as directory:
        subset = Path(directory) / "selected.pdf"
        with subset.open("wb") as stream:
            writer.write(stream)
        parsed = parser(subset)
    return remap_pages(parsed, originals)
