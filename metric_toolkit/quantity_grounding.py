"""Verify literal numeric values, units, currency and scale against source evidence."""

from decimal import Decimal, InvalidOperation
from fractions import Fraction
import re

from .answer_values import iter_quantities, normalize_quantity
from .evidence import contextual_quotes, source_block_prefix

CURRENCIES = {"USD", "EUR", "GBP", "CHF", "CAD", "AUD", "JPY"}
_CURRENCY_CODES = "|".join(sorted(CURRENCIES))
NUMBER = re.compile(
    r"(?<![\w.,])(?P<open>\()?\s*(?P<sign>[+−-])?\s*"
    rf"(?:[$€£]|(?:{_CURRENCY_CODES})\b)?\s*"
    r"(?P<second_sign>[+−-])?\s*"
    r"(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.[0-9]+|\d{1,3},\d{5})"
    r"(?:\s*(?P<close>\)))?(?!\d|[.,]\d)",
    re.I,
)
NUMBER_LOSS = re.compile(r"(?<![\w.,])\d{1,3},\d{5}(?!\d)")
TRAILING_CENTS = re.compile(r"[ \t]+(?P<cents>\d{2})(?![.,]\d|\d)")
SPACED_DECIMAL = re.compile(
    r"(?<![\w.,])(?P<whole>\d{1,3}(?:,\d{3})*|\d+)\.(?P<gap>[ \t]+)"
    r"(?P<cents>\d{2})(?![\d.,])"
)
SCALE = {"thousand": 1000, "million": 1000000, "billion": 1000000000}
CURRENCY_CODE = re.compile(rf"\b(?:{_CURRENCY_CODES})\b", re.I)
CURRENCY_SYMBOL = {"€": "EUR", "£": "GBP", "US$": "USD", "CA$": "CAD", "AU$": "AUD"}


def explicit_currencies(quote):
    return {code.upper() for code in CURRENCY_CODE.findall(quote)} | {
        code for symbol, code in CURRENCY_SYMBOL.items() if symbol.casefold() in quote.casefold()
    }


HEADER = re.compile(
    r"\b(?:in|amounts?\s+in|expressed\s+in)\s+(?:USD\s+|US\s+dollars\s+|dollars\s+|\$\s*)?(thousands?|millions?|billions?)\b",
    re.I,
)
PAREN_HEADER = re.compile(r"\(\s*(thousands?|millions?|billions?)\s*\)", re.I)
TABLE_SCALE = re.compile(
    r"(?:(?:US|CA|AU)\s*)?\$\s*(thousands?|millions?|billions?)\b"
    r"|\(\s*(?:US\s*)?\$?\s*(thousands?|millions?|billions?)\s*\)"
    r"|\b(?:USD|EUR|GBP|CHF|CAD|AUD|JPY)\s*(thousands?|millions?|billions?)\b"
    r"|\b(thousands?|millions?|billions?)\s+(?:of\s+)?(?:US\s+|U\.S\.\s+)?dollars\b",
    re.I,
)
TABLE_SCALE_PATTERNS = (HEADER, PAREN_HEADER, TABLE_SCALE)
SUFFIX = re.compile(r"\s*(thousands?|millions?|billions?)(?=\b|f\s*o\s*r\b)", re.I)


def numbers(quote, context=(), monetary=False):
    """Literal numeric tokens plus explicit, narrowly scoped monetary scaling."""
    headers = (
        {
            next(group for group in m.groups() if group).lower().rstrip("s")
            for t in (quote, *context)
            for pattern in TABLE_SCALE_PATTERNS
            for m in pattern.finditer(t)
        }
        if monetary
        else set()
    )
    lossy_table = bool(NUMBER_LOSS.search(quote))
    consumed_until = -1
    for match in NUMBER.finditer(quote):
        if match.start() < consumed_until:
            continue
        number = match.group("num")
        try:
            if re.fullmatch(r"\d{1,3},\d{5}", number):
                digits = number.replace(",", "")
                amount = Decimal(digits[:-2] + "." + digits[-2:])
            else:
                amount = Decimal(number.replace(",", ""))
        except InvalidOperation:
            continue
        open_paren = match.group("open")
        close_paren = match.group("close")
        if lossy_table and "," in number and "." not in number:
            cents = TRAILING_CENTS.match(quote, match.end())
            if cents:
                amount += Decimal(cents.group("cents")) / 100
                consumed_until = cents.end()
                if open_paren:
                    close = re.match(r"\s*\)", quote[cents.end() :])
                    if close:
                        close_paren = ")"
                        consumed_until = cents.end() + close.end()
        signs = [match.group(name) for name in ("sign", "second_sign") if match.group(name)]
        accounting = open_paren and close_paren
        if len(signs) > 1 or (signs and accounting):
            continue
        if (signs and signs[0] in "-−") or accounting:
            amount = amount.copy_negate()
        suffix = SUFFIX.match(quote, match.end()) if monetary else None
        if suffix:
            yield Fraction(amount) * SCALE[suffix.group(1).lower().rstrip("s")]
        elif len(headers) == 1:
            yield Fraction(amount) * SCALE[next(iter(headers))]
        elif not headers:
            yield amount


def _citation_context(item, items, pages):
    """Cited headings plus the source block prefix, which may declare table scale."""
    context = contextual_quotes(item, items, pages)
    prefix = source_block_prefix(item, pages)
    if prefix:
        context.append(prefix)
    return context


def _corroborated_decimal_gap_quote(item, pages):
    """Fold "392. 07" only where the same page also prints "392.07" canonically."""
    quote = item.get("quote")
    page = pages.get(str(item.get("page")))
    if not isinstance(quote, str) or not isinstance(page, str):
        return None
    if not SPACED_DECIMAL.search(quote):
        return None
    page_numbers = list(numbers(page))
    changed = False

    def replace(match):
        nonlocal changed
        whole = match.group("whole")
        raw = Decimal(whole.replace(",", "") + "." + match.group("cents"))
        if any(abs(number) == raw for number in page_numbers):
            changed = True
            return whole + "." + match.group("cents")
        return match.group(0)

    folded = SPACED_DECIMAL.sub(replace, quote)
    return folded if changed else None


def numeric_supported(
    value,
    items,
    pages,
    monetary=False,
    currency=None,
    require_explicit_currency=False,
    target_scale=1,
    magnitude=False,
    selected_item=None,
):
    target = (
        value if isinstance(value, Fraction) else Fraction(Decimal(str(value)))
    ) * target_scale
    if magnitude and target < 0:
        return False
    for item in items:
        if selected_item is not None and item is not selected_item:
            continue
        context = _citation_context(item, items, pages)
        if currency:
            explicit = explicit_currencies(item["quote"]) or set().union(
                *(explicit_currencies(t) for t in context)
            )
            if (explicit and explicit != {currency}) or (
                require_explicit_currency and not explicit
            ):
                continue
        quotes = [item["quote"]]
        folded = _corroborated_decimal_gap_quote(item, pages)
        if folded is not None:
            quotes.append(folded)
        for quote in quotes:
            for number in numbers(quote, context, monetary):
                if target == (abs(number) if magnitude else number):
                    return True
    return False


def quantity_supported(value, items, pages, description=""):
    """Check standalone unit-bearing quantities without dropping signs or scale."""
    quantity = normalize_quantity(value)
    if quantity is None:
        return None
    amount, scale, kind, currency = quantity
    if kind == "number" and scale is None and currency is None:
        return numeric_supported(amount, items, pages, magnitude=amount >= 0)
    if kind != "number":
        for item in items:
            for match in NUMBER.finditer(item["quote"]):
                suffix = re.match(
                    r"\s*(?:percentage[\s-]+points?|percent|pct|pp|%|x)(?!\w)",
                    item["quote"][match.end() :],
                    re.I,
                )
                if suffix is not None:
                    source = normalize_quantity(match.group() + suffix.group())
                    if source == quantity:
                        return True
        return False
    requested = explicit_currencies(description)
    if currency == "$" and len(requested) == 1 and requested <= {"USD", "CAD", "AUD"}:
        currency = next(iter(requested))
    for item in items:
        context = _citation_context(item, items, pages)
        if currency == "$":
            if "$" not in item["quote"] and not any("$" in text for text in context):
                continue
            if explicit_currencies(item["quote"]) - {"USD", "CAD", "AUD"}:
                continue
        if numeric_supported(
            amount,
            items,
            pages,
            monetary=True,
            currency=None if currency == "$" else currency,
            target_scale=scale or 1,
            require_explicit_currency=currency not in {None, "$"},
            selected_item=item,
        ):
            return True
    return False


def free_form_supported(value, items, pages, description=""):
    """Check every explicit quantity in a free-form answer; None when there are none."""
    if normalize_quantity(value) is not None:
        return quantity_supported(value, items, pages, description)
    claims = list(iter_quantities(value))
    if not claims:
        return None
    return all(
        quantity_supported(text, items, pages, description) is not False
        for _start, text, _quantity in claims
    )


def monetary_unit(unit):
    """Return explicit currency and requested scale, never guess a monetary unit."""
    if "/" in unit:
        currency = unit.split("/", 1)[0]
        return (currency if currency in CURRENCIES else None), 1
    parts = unit.split()
    if len(parts) == 1 and parts[0] in CURRENCIES:
        return parts[0], 1
    if len(parts) == 2 and parts[0] in CURRENCIES:
        scale = SCALE.get(parts[1].lower().rstrip("s"))
        if scale is not None:
            return parts[0], scale
    return None, 1
