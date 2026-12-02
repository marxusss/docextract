"""Exact numeric and unit normalization for source evidence."""

import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

_CURRENCY_SIGNS = "$€£¥₹₩₽₺₴₫฿"
_SCALES = {
    "k": 1000,
    "thousand": 1000,
    "m": 1000000,
    "million": 1000000,
    "b": 1000000000,
    "billion": 1000000000,
    "t": 1000000000000,
    "trillion": 1000000000000,
}
_CURRENCY = r"USD|EUR|GBP|CAD|AUD|CHF|JPY|INR|KRW|[$€£¥₹₩₽₺₴₫฿]"
_NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+"
_UNIT = (
    r"percentage[\s-]+points?|percent|pct|pp|%|thousands?|millions?|billions?|trillions?"
    r"|[kmbt](?!\w)|x(?!\w)"
)
_QUANTITY = re.compile(
    rf"(?P<sign>[+-])?\s*(?P<before>{_CURRENCY})?\s*(?P<number>{_NUMBER})"
    rf"\s*(?P<after>{_CURRENCY})?\s*(?P<unit>{_UNIT})?\s*(?P<last>{_CURRENCY})?",
    re.IGNORECASE,
)
_SYMBOL_CODES = {"€": "EUR", "£": "GBP", "₹": "INR", "₩": "KRW"}


def normalize_quantity(text):
    value = text.strip().replace("−", "-")
    accounting = value.startswith("(") and value.endswith(")")
    if accounting:
        value = value[1:-1].strip()
    match = _QUANTITY.fullmatch(value)
    if match is None or (accounting and match.group("sign")):
        return None
    try:
        number = Decimal(match.group("number").replace(",", ""))
    except InvalidOperation:
        return None
    currencies = {
        _SYMBOL_CODES.get(item, item.upper())
        for name in ("before", "after", "last")
        if (item := match.group(name))
    }
    if len(currencies) > 1:
        return None
    if accounting or match.group("sign") == "-":
        number = number.copy_negate()
    unit = re.sub(r"[\s-]+", " ", (match.group("unit") or "").lower())
    if unit in {"%", "percent", "pct"}:
        kind = "percent"
    elif unit in {"pp", "percentage point", "percentage points"}:
        kind = "percentage_point"
    elif unit == "x":
        kind = "ratio"
    else:
        kind = "number"
    if currencies and kind != "number":
        return None
    return Fraction(number), _SCALES.get(unit.rstrip("s")), kind, next(iter(currencies), None)


def iter_quantities(text):
    """Yield (start, text, quantity) for explicit quantities embedded in free-form text."""
    if not isinstance(text, str):
        return
    for match in _QUANTITY.finditer(text):
        if not any(match.group(name) for name in ("before", "after", "last", "unit")):
            continue
        quantity = normalize_quantity(match.group(0))
        if quantity is not None:
            yield match.start(), match.group(0).strip(), quantity
