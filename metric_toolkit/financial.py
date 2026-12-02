"""Independent decimal financial transformations. No implicit FX or accounting assumptions."""

from decimal import Decimal, InvalidOperation, localcontext
from .config import FinancialConfig
import re

SCALES = {
    "units": Decimal(1),
    "thousands": Decimal(1000),
    "millions": Decimal(1000000),
    "billions": Decimal(1000000000),
}


def decimal_value(value):
    """Accept decimal numbers or accounting-formatted strings; reject missing/nonfinite values."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise ValueError("expected a number")
    if not isinstance(value, str):
        amount = Decimal(str(value))
        if not amount.is_finite():
            raise ValueError("nonfinite number")
        return amount
    text = value.strip().replace("−", "-")
    negative = text.startswith("(") and text.endswith(")")
    if negative:
        text = text[1:-1].strip()
    if not re.fullmatch(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[+-]?\.\d+", text):
        raise ValueError("invalid decimal")
    if negative and text.startswith(("+", "-")):
        raise ValueError("ambiguous accounting sign")
    try:
        amount = Decimal(text.replace(",", ""))
    except InvalidOperation as exc:
        raise ValueError("invalid decimal") from exc
    return amount.copy_negate() if negative else amount


def normalize_amount(value, *, scale="units", config=None):
    """Convert an explicitly supplied scale to base units; never infer currency."""
    if scale not in SCALES:
        raise ValueError("unknown scale")
    config = config or FinancialConfig()
    with localcontext() as context:
        context.prec = config.precision
        context.rounding = config.rounding
        return decimal_value(value) * SCALES[scale]


def map_accounts(rows, aliases):
    """Preserve all rows and map only exact normalized aliases."""

    def key(label):
        return " ".join(label.split()).casefold()

    lookup = {}
    for canonical, labels in aliases.items():
        for label in [canonical, *labels]:
            alias = key(label)
            if alias in lookup and lookup[alias] != canonical:
                raise ValueError("ambiguous account alias: " + label)
            lookup[alias] = canonical
    return [{**row, "canonical_account": lookup.get(key(row["label"]))} for row in rows]
