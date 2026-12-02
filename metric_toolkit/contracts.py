"""Page provenance and structured diagnostic contracts."""

import re
from dataclasses import dataclass, field
from typing import Optional

_IMAGE_MARKERS = re.compile(r"!\[[^\]]*\]\([^)]*\)|<!--\s*image\s*-->", re.IGNORECASE)
_PAGE_WORDS = frozenset(
    {"page", "p", "pg", "of", "pagina", "página", "pág", "pag", "seite", "pagine"}
)
_ROMAN = re.compile(
    r"^(?=[ivxlcdm]+$)m{0,4}(cm|cd|d?c{0,3})(xc|xl|l?x{0,3})(ix|iv|v?i{0,3})$",
    re.IGNORECASE,
)
_BINARY_MARKERS = (
    "\ufffd\ufffd\ufffd",
    "JFIF\x00",
    "Exif\x00\x00",
    "\x89PNG\r\n\x1a\n",
    "%PDF-",
    "PK\x03\x04",
)


@dataclass(frozen=True)
class PackedContext:
    pages: dict[str, str]
    ranked_pages: tuple[str, ...]
    dropped: dict[str, str] = field(default_factory=dict)
    input_tokens: Optional[int] = None


@dataclass(frozen=True)
class MetricContext:
    context: PackedContext
    total_pages: int | None
    error: Optional[dict[str, object]] = None
    ranking_errors: tuple[dict[str, object], ...] = ()
    preparation_seconds: dict[str, float] = field(default_factory=dict)
    chunk_sources: Optional[dict[str, object]] = None
    original_pages: Optional[dict[str, str]] = None
    retrieval_plan: Optional[dict[str, object]] = None


def validate_pages(pages: object, total_pages: int | None = None) -> None:
    if not isinstance(pages, dict):
        raise ValueError("pages must be a mapping")
    if any(
        not isinstance(key, str)
        or not key.isdigit()
        or str(int(key)) != key
        or int(key) <= 0
        or not isinstance(text, str)
        for key, text in pages.items()
    ):
        raise ValueError("page IDs must be canonical positive integers and texts must be strings")
    if total_pages is not None and (
        type(total_pages) is not int
        or total_pages < 0
        or any(int(page) > total_pages for page in pages)
    ):
        raise ValueError("page IDs exceed the declared physical page count")


def _control_character_count(text: str) -> int:
    return sum(
        1
        for char in text
        if char == "\ufffd"
        or (ord(char) < 32 and char not in "\n\r\t\f")
        or 0x7F <= ord(char) <= 0x9F
    )


def _looks_binary(text: str) -> bool:
    """Identify byte-oriented payloads that were decoded or copied as page text."""
    if "\x00" in text or any(marker in text for marker in _BINARY_MARKERS):
        return True
    return _control_character_count(text) > max(16, len(text) // 10)


def is_fragmented_ocr_page(text: object) -> bool:
    """Return whether page text is a mass of isolated OCR tokens, not prose.

    Some image OCR adapters preserve only word boxes and lose line grouping:
    hundreds of one-token lines with short median length and almost no
    multi-word lines. Such text is not usable document evidence, even though a
    few alphanumeric tokens make :func:`has_page_content` true. The thresholds
    deliberately require a large page so ordinary forms, tables and indexes are
    not reclassified.
    """
    if not isinstance(text, str) or not text.strip():
        return False
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 100:
        return False
    tokens = text.split()
    if not tokens:
        return False
    short_ratio = sum(1 for line in lines if len(line.split()) <= 1) / len(lines)
    if short_ratio < 0.9:
        return False
    lengths = sorted(len(line) for line in lines)
    if lengths[len(lengths) // 2] > 6:
        return False
    if sum(char.isalpha() for char in text) / len(text) < 0.2:
        return False
    multi_word = sum(
        1
        for line in lines
        if sum(1 for token in line.split() if any(char.isalpha() for char in token)) > 1
    )
    return multi_word / len(lines) <= 0.1


def page_text_is_usable(text: object) -> bool:
    """Return whether page text can serve as readable extraction evidence."""
    return has_page_content(text) and not is_fragmented_ocr_page(text)


def has_page_content(text: object) -> bool:
    """Return whether page text carries content beyond image markers or page numbers.

    Layout parsers represent picture-only pages with placeholders such as
    ``<!-- image -->``. Those placeholders are not readable text, so parsers must
    treat them as empty when deciding whether to run OCR fallback or to emit a
    chunk. The same applies to page numbers and whitespace-only pages. Binary
    bytes accidentally stored as text (for example an embedded JPEG payload) are
    not content either.
    """
    if not isinstance(text, str):
        return False
    if _looks_binary(text):
        return False
    tokens, numbers, page_word = [], 0, False
    for raw in _IMAGE_MARKERS.sub(" ", text).split():
        token = raw.strip()
        while token and not token[0].isalnum():
            token = token[1:]
        while token and not token[-1].isalnum():
            token = token[:-1]
        if (
            not token
            or "\ufffd" in token
            or any(ord(char) < 32 or 0x7F <= ord(char) <= 0x9F for char in token)
        ):
            continue
        if token.lower() in _PAGE_WORDS:
            page_word = True
            continue
        if token.isdigit():
            numbers += 1
        elif not _ROMAN.fullmatch(token):
            tokens.append(token)
    if tokens:
        bad = sum(
            1
            for char in text
            if char == "\ufffd"
            or (ord(char) < 32 and char not in "\n\r\t\f")
            or 0x7F <= ord(char) <= 0x9F
        )
        return bad <= max(1, len(text) // 50)
    if page_word:
        return False
    return numbers > 1
