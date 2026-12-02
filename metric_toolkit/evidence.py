"""Literal evidence matching and conservative, scoped comparison checks."""

from difflib import SequenceMatcher
import re
import unicodedata

_TYPOGRAPHIC = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u02bc": "'",
        "\u2032": "'",
        "\uff07": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u2033": '"',
        "\uff02": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2043": "-",
        "\u2212": "-",
        "\ufe58": "-",
        "\ufe63": "-",
        "\uff0d": "-",
        "\u00ad": "-",
        "\u2026": "...",
    }
)


def _fold_character(character):
    """Fold one character to its canonical comparison form."""
    folded = []
    for item in unicodedata.normalize("NFKC", character).translate(_TYPOGRAPHIC):
        category = unicodedata.category(item)
        if category == "Cf":
            continue
        if category == "Cc":
            folded.append(" " if item.isspace() else "-")
        else:
            folded.append(item)
    return "".join(folded).casefold()


_PLAIN_NUMERIC = re.compile(r"^(?:[$€£]|(?:usd|eur|gbp|chf|cad|aud|jpy)\b)?\s*[+-]?\d")
_UNSEGMENTED = re.compile(
    r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff"
    r"\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]"
)


def _requires_word_boundary(character):
    """Word boundaries do not exist inside scripts that are written without spaces."""
    return character.isalnum() and not _UNSEGMENTED.match(character)


def _collapse_dash_runs(characters, offsets):
    """Collapse presentation-only dash runs without absorbing a numeric sign."""
    result, result_offsets = [], []
    index = 0
    while index < len(characters):
        if characters[index] == "-":
            count, cursor = 0, index
            while cursor < len(characters) and characters[cursor] == "-":
                if cursor + 1 < len(characters) and characters[cursor + 1].isdigit():
                    break
                count += 1
                cursor += 1
                while cursor < len(characters) and characters[cursor] == " ":
                    cursor += 1
            previous = next(
                (characters[item] for item in range(index - 1, -1, -1) if characters[item] != " "),
                "",
            )
            following = "".join(characters[cursor:]).lstrip()
            if count >= 2 and not (
                (previous.isdigit() or previous == ")") and _PLAIN_NUMERIC.match(following)
            ):
                result.append("-")
                result_offsets.append(offsets[index])
                if cursor > index and characters[cursor - 1] == " ":
                    result.append(" ")
                    result_offsets.append(offsets[cursor - 1])
                index = cursor
                continue
        result.append(characters[index])
        result_offsets.append(offsets[index])
        index += 1
    return "".join(result), result_offsets


def _collapse_dash_tokens(text):
    tokens = text.split(" ")
    result = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token and set(token) == {"-"}:
            end = index
            while end < len(tokens) and tokens[end] and set(tokens[end]) == {"-"}:
                end += 1
            count = end - index
            previous = result[-1] if result else ""
            following = tokens[end] if end < len(tokens) else ""
            if count >= 2 and not (
                (previous[-1:].isdigit() or previous[-1:] == ")")
                and _PLAIN_NUMERIC.match(following)
            ):
                result.append("-")
                index = end
                continue
            result.extend(tokens[index:end])
            index = end
            continue
        result.append(re.sub(r"-{2,}(?!\d)", "-", token))
        index += 1
    return " ".join(result)


def normalize_text(text):
    """Canonical comparison text: NFKC, typographic folding, whitespace."""
    normalized = unicodedata.normalize("NFKC", text)
    folded = "".join(_fold_character(character) for character in normalized)
    return _collapse_dash_tokens(" ".join(folded.split()))


def quote_occurs(quote, source):
    if not isinstance(quote, str) or not quote.strip():
        return False
    needle = normalize_text(quote)
    haystack = normalize_text(source)
    return any(_quote_matches(needle, haystack))


def _quote_matches(needle, haystack):
    prefix = (
        r"(?<![\w.,\-−(])"
        if needle[0].isdigit()
        else r"(?<!\w)"
        if _requires_word_boundary(needle[0])
        else ""
    )
    suffix = (
        r"(?!\w|[.,]\d|\))"
        if needle[-1].isdigit()
        else r"(?!\w)"
        if _requires_word_boundary(needle[-1])
        else ""
    )
    pattern = prefix + re.escape(needle) + suffix
    numeric_start = re.match(
        r"(?:(?:[$€£]|(?:usd|eur|gbp|chf|cad|aud|jpy)\b)\s*)?(?:\d|\.\d)", needle
    )
    for match in re.finditer(pattern, haystack):
        if numeric_start and re.search(
            r"[-−(]\s*(?:[$€£]|usd|eur|gbp|chf|cad|aud|jpy)?\s*$",
            haystack[: match.start()],
        ):
            continue
        if needle[-1].isdigit() and re.match(r"\s*\)", haystack[match.end() :]):
            continue
        yield match


def source_quote_spans(quote, source):
    """Return original offsets for boundary-safe presentation-equivalent quotations."""
    needle = normalize_text(quote)
    if not needle:
        return []
    characters, offsets = [], []
    for token in re.finditer(r"\S+", source):
        if characters:
            characters.append(" ")
            offsets.append(token.start() - 1)
        for index, character in enumerate(token.group(), token.start()):
            for folded in _fold_character(character):
                characters.append(folded)
                offsets.append(index)
    haystack, offsets = _collapse_dash_runs(characters, offsets)
    return [
        (offsets[match.start()], offsets[match.end() - 1] + 1)
        for match in _quote_matches(needle, haystack)
    ]


def _compact_with_offsets(text):
    characters, offsets = [], []
    for index, character in enumerate(text):
        for folded in _fold_character(character):
            if folded.isspace():
                continue
            characters.append(folded)
            offsets.append(index)
    return _collapse_dash_runs(characters, offsets)


def _numeric_spacing_safe(needle, source, quote_offsets, source_offsets):
    for index in range(1, len(quote_offsets)):
        left, right = needle[quote_offsets[index - 1]], needle[quote_offsets[index]]
        if not (left.isdigit() and right.isdigit()):
            if not ((left.isdigit() and right in ".,") or (right.isdigit() and left in ".,+-−")):
                continue
        quote_gap = quote_offsets[index] - quote_offsets[index - 1] > 1
        source_gap = source_offsets[index] - source_offsets[index - 1] > 1
        if quote_gap != source_gap:
            return False
    return True


def find_source_quote(quote, source):
    """Match literal text, or only PDF word-spacing artifacts with intact numeric tokens."""
    if quote_occurs(quote, source):
        return {"match_method": "literal"}
    if not isinstance(quote, str) or not quote.strip() or not any(c.isalpha() for c in quote):
        return None
    needle, quote_offsets = _compact_with_offsets(quote)
    haystack, offsets = _compact_with_offsets(source)
    if not needle:
        return None
    start = 0
    while (position := haystack.find(needle, start)) != -1:
        start = position + 1
        candidate_offsets = offsets[position : position + len(needle)]
        first, last = candidate_offsets[0], candidate_offsets[-1]
        candidate = source[first : last + 1]
        if not quote_occurs(candidate, source):
            continue
        before = source[:first]
        after = source[last + 1 :]
        if _requires_word_boundary(candidate[0]) and before and before[-1].isalnum():
            continue
        if _requires_word_boundary(candidate[-1]) and after and after[0].isalnum():
            continue
        if _numeric_spacing_safe(quote, source, quote_offsets, candidate_offsets):
            return {"match_method": "pdf_spacing", "source_quote": candidate}
    return None


def _display_context(text, offsets, start, end, radius):
    if not offsets:
        return ""
    low = max(0, start - radius)
    high = min(len(offsets), max(end, start) + radius)
    if high <= low:
        return ""
    return text[offsets[low] : offsets[high - 1] + 1]


def _display_text(text, limit=140):
    if text is None:
        return None
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rstrip() + "..."


def quote_mismatch(quote, source, *, context=60):
    """Describe how a rejected quote differs from its closest source span.

    Matching ignores whitespace and case, so this comparison does too. It reports
    inserted, removed and replaced characters separately, giving a repair enough
    detail to copy a contiguous source substring without changing the source.
    """
    if not isinstance(quote, str) or not quote.strip():
        return None
    needle, quote_offsets = _compact_with_offsets(quote)
    haystack, source_offsets = _compact_with_offsets(source)
    if not needle or not haystack:
        return None
    matcher = SequenceMatcher(None, needle, haystack, autojunk=False)
    changes = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if i1 == i2 and (i1 == 0 or i1 == len(needle)):
            continue
        operation = "remove" if tag == "delete" else "add" if tag == "insert" else "replace"
        changes.append(
            {
                "operation": operation,
                "quote": _display_text(needle[i1:i2]) or None,
                "source": _display_text(haystack[j1:j2]) or None,
                "quote_context": _display_text(
                    _display_context(quote, quote_offsets, i1, i2, context)
                ),
                "source_context": _display_text(
                    _display_context(source, source_offsets, j1, j2, context)
                ),
            }
        )
    if not changes:
        return None
    source_start = source_end = None
    for _tag, _i1, i2, j1, j2 in matcher.get_opcodes():
        if i2 > 0 and source_start is None:
            source_start = j1
        if i2 >= len(needle):
            source_end = j2
            break
    excerpt = None
    if source_start is not None:
        source_end = source_end if source_end is not None else source_start
        if source_start < len(source_offsets) and source_end > source_start:
            excerpt = source[source_offsets[source_start] : source_offsets[source_end - 1] + 1]
    return {"changes": changes, "source_excerpt": _display_text(excerpt, 600)}


def describe_quote_mismatch(detail, limit=3):
    """A compact repair sentence for a ``quote_mismatch`` result."""
    if not detail or not detail.get("changes"):
        return ""
    parts = []
    for change in detail["changes"][:limit]:
        if change["operation"] == "remove":
            parts.append(f"remove {change['quote']!r} near {change['quote_context']!r}")
        elif change["operation"] == "add":
            parts.append(f"add {change['source']!r} near {change['source_context']!r}")
        else:
            parts.append(
                f"replace {change['quote']!r} with {change['source']!r} "
                f"near {change['source_context']!r}"
            )
    return "; ".join(parts)


def _unique_block_prefix(quote, source):
    """Return the normalized block prefix before a quote that occurs exactly once."""
    normalized = normalize_text(quote)
    blocks = [
        normalize_text(block)
        for block in re.split(r"\n\s*\n", source)
        if quote_occurs(quote, block)
    ]
    if len(blocks) != 1:
        return None
    block = blocks[0]
    positions = [match.start() for match in re.finditer(re.escape(normalized), block)]
    if len(positions) != 1:
        return None
    return block[: positions[0]]


def contextual_quotes(item, items, pages):
    """A separately cited heading must precede the number in the same source block."""
    prefix = _unique_block_prefix(item["quote"], pages[str(item["page"])])
    if prefix is None:
        return []
    context = []
    for other in items:
        if (
            other is not item
            and str(other["page"]) == str(item["page"])
            and quote_occurs(other["quote"], prefix)
        ):
            context.append(other["quote"])
    return context


def source_block_prefix(item, pages):
    """Text preceding a citation inside its own source block, including table headers."""
    source = pages.get(str(item["page"]))
    if not isinstance(source, str):
        return ""
    return _unique_block_prefix(item["quote"], source) or ""


_COMPARATORS = re.compile(
    r"(?P<le><=|≤|\bless than or equal to\b|\bat most\b|\bno (?:more|greater) than\b|"
    r"\bnot (?:to )?(?:be )?(?:exceed|more than|greater than)\b)"
    r"|(?P<ge>>=|≥|\bgreater than or equal to\b|\bat least\b|\bno less than\b|"
    r"\bnot (?:to )?(?:be )?less than\b)"
    r"|(?P<lt><|\bless than\b|\bbelow\b)"
    r"|(?P<gt>>|\bgreater than\b|\babove\b|\bmore than\b)"
    r"|(?P<eq>(?<![<>])=(?!=)|\bequal to\b)",
    re.I,
)
_OPERATOR = {"le": "<=", "ge": ">=", "lt": "<", "gt": ">", "eq": "="}


def operator_supported(operator, quotes):
    found = {
        _OPERATOR[match.lastgroup]
        for quote in quotes
        for match in _COMPARATORS.finditer(normalize_text(quote))
    }
    return found == {operator}
