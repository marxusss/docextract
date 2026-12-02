"""Conservative evidence and schema validation for extracted values."""

from datetime import date
from decimal import Decimal
import re

from babel.dates import format_date
from jsonschema import Draft202012Validator
from referencing import Registry
from referencing.exceptions import Unresolvable

from .answer_values import iter_quantities, normalize_quantity
from .evidence import operator_supported, quote_occurs
from .quantity_grounding import (
    free_form_supported,
    monetary_unit,
    numeric_supported,
    numbers,
)
from .calculation_grounding import _verified_calculations
from .coverage import validate_coverage_units
from .response_schema import citation_metadata_paths, finite, leaves, schema_description
from .table_binding import matching_cells


def _iso_date(value):
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


_DATE_PUNCTUATION = re.compile(r"[.,;:/\-]")


def _date_key(text):
    return " ".join(_DATE_PUNCTUATION.sub(" ", text).casefold().split())


def string_supported(value, quotes):
    """Literal labels and ISO dates; not semantic proof."""
    target = _iso_date(value)
    variants = [value]
    if target is not None:
        variants.extend(
            format_date(target, format=pattern, locale="en_US")
            for pattern in (
                "MMMM d, yyyy",
                "MMM d, yyyy",
                "MMMM d yyyy",
                "MMM d yyyy",
                "d MMMM yyyy",
                "d MMM yyyy",
                "yyyy/MM/dd",
                "dd/MM/yyyy",
                "d/M/yyyy",
                "MM/dd/yyyy",
                "M/d/yyyy",
                "MM/dd/yy",
                "M/d/yy",
                "MM-dd-yy",
                "M-d-yy",
                "MM.dd.yy",
                "M.d.yy",
                "dd/MM/yy",
                "d/M/yy",
                "dd-MM-yy",
                "d-M-yy",
                "dd.MM.yy",
                "d.M.yy",
                "MMM d, yy",
                "MMM d yy",
            )
        )
    if any(quote_occurs(variant, quote) for quote in quotes for variant in variants):
        return True
    if target is None:
        return False
    # PDF text and OCR frequently substitute ., /, - or omit punctuation in
    # dates. Compare the date components, not the separators.
    for quote in quotes:
        haystack = _date_key(quote)
        for variant in variants:
            needle = _date_key(variant)
            if needle and re.search(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", haystack):
                return True
    return False


_ORDINAL_POSITION = re.compile(
    r"\b(?:1-based|one-based|0-based|zero-based|"
    r"sequential(?:ly)?\s+(?:(?:line|row)\s+)?(?:number|index|ordinal)|ordinal|"
    r"(?:line|row)\s+number|"
    r"assign(?:ed)?\s+(?:1\s*,\s*2\s*,\s*3|by\s+(?:printed\s+)?(?:position|order)))\b",
    re.I,
)
_ONE_BASED = re.compile(
    r"\b(?:1|one)-based\b|\bassign(?:ed)?\s+1\s*,\s*2\s*,\s*3\b|\bstart(?:s|ing)?\s+at\s+1\b",
    re.I,
)
_ZERO_BASED = re.compile(r"\b(?:0|zero)-based\b", re.I)


def _array_position(path):
    parts = path.split("/")
    if len(parts) >= 3 and parts[-2].isdigit():
        return int(parts[-2])
    return None


def _positional_ordinal_supported(value, path, metric):
    """A generated line number is supported by its own array position, not by a quote."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value):
        return False
    description = schema_description(metric.get("schema"), path)
    if not description or not _ORDINAL_POSITION.search(description):
        return False
    position = _array_position(path)
    if position is None:
        return False
    if _ZERO_BASED.search(description):
        offset = 0
    elif _ONE_BASED.search(description):
        offset = 1
    else:
        return False
    return value == position + offset


_DIRECT_ANSWER = re.compile(r"^(?:yes|no|none|n/?a|unknown|true|false)$", re.I)
_ANSWER_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9.,/$%&'’+-]*")


def _direct_free_form_answer(value):
    """True for a self-contained value, polarity, or short label that needs no review."""
    text = value.strip()
    if not text:
        return False
    if normalize_quantity(text) is not None:
        return True
    if _DIRECT_ANSWER.fullmatch(text):
        return True
    if len(list(iter_quantities(text))) > 1:
        return False
    return len(_ANSWER_TOKEN.findall(text)) <= 3 and not re.search(r"[.!?;:]", text)


def check_metric(metric):
    if (
        not isinstance(metric, dict)
        or not isinstance(metric.get("id"), str)
        or not metric["id"].strip()
    ):
        raise ValueError("metric requires a nonempty id")
    if not isinstance(metric.get("description"), str) or not metric["description"].strip():
        raise ValueError("metric requires a nonempty description")
    aliases = metric.get("aliases", [])
    if not isinstance(aliases, list) or not all(isinstance(a, str) for a in aliases):
        raise ValueError("aliases must be a list of strings")
    if "allow_calculation" in metric and type(metric["allow_calculation"]) is not bool:
        raise ValueError("allow_calculation must be boolean")
    if (
        "require_explicit_currency" in metric
        and type(metric["require_explicit_currency"]) is not bool
    ):
        raise ValueError("require_explicit_currency must be boolean")
    if metric.get("sign_policy", "signed") not in {"signed", "magnitude"}:
        raise ValueError("sign_policy must be signed or magnitude")
    if "schema" in metric and "sign_policy" in metric:
        raise ValueError("sign_policy applies only to scalar metrics")
    bindings = metric.get("table_bindings", {})
    if not isinstance(bindings, dict):
        raise ValueError("table_bindings must map leaf JSON Pointers to row/column labels")
    for path, binding in bindings.items():
        if (
            not isinstance(path, str)
            or not isinstance(binding, dict)
            or set(binding) != {"row", "column"}
            or not all(isinstance(v, str) and v.strip() for v in binding.values())
        ):
            raise ValueError("table binding requires explicit row and column labels")
    rules = metric.get("evidence_rules", {})
    if not isinstance(rules, dict):
        raise ValueError("evidence_rules must map JSON Pointers to rules")
    for path, rule in rules.items():
        if (
            not isinstance(path, str)
            or not isinstance(rule, dict)
            or set(rule) - {"contains_all", "contains_any", "same_quote", "literal_value"}
        ):
            raise ValueError("invalid evidence rule")
        for key in ("contains_all", "contains_any"):
            if key in rule and (
                not isinstance(rule[key], list)
                or not rule[key]
                or not all(isinstance(term, str) and term.strip() for term in rule[key])
            ):
                raise ValueError("evidence rule terms must be nonempty strings")
        for key in ("same_quote", "literal_value"):
            if key in rule and type(rule[key]) is not bool:
                raise ValueError("evidence rule flags must be boolean")
    if "free_form" in metric and type(metric["free_form"]) is not bool:
        raise ValueError("free_form must be boolean")
    if "schema" in metric:
        Draft202012Validator.check_schema(metric["schema"])
    elif not isinstance(metric.get("unit"), str) or not metric["unit"]:
        raise ValueError("scalar metric requires a unit")
    validate_coverage_units(metric)


def _check_evidence_rules(metric, values, evidence_by_path):
    for path, rule in metric.get("evidence_rules", {}).items():
        if path not in values or path not in evidence_by_path:
            return "evidence rule refers to a missing value: " + path
        quotes = [entry["quote"] for entry in evidence_by_path[path]]
        required = list(rule.get("contains_all", []))
        if rule.get("literal_value"):
            if not isinstance(values[path], str):
                return "literal_value rule requires a string: " + path
            required.append(values[path])
        alternatives = rule.get("contains_any", [])
        candidates = quotes if rule.get("same_quote") else ["\n".join(quotes)]
        if not any(
            all(quote_occurs(term, quote) for term in required)
            and (not alternatives or any(quote_occurs(term, quote) for term in alternatives))
            for quote in candidates
        ):
            return "explicit evidence rule failed: " + path
    return None


def _check_table_bindings(metric, values, evidence_by_path, pages):
    for path, binding in metric.get("table_bindings", {}).items():
        if path not in values or path not in evidence_by_path:
            return "table binding refers to a missing value: " + path
        value = values[path]
        if type(value) not in (int, float):
            return "table binding requires a numeric value: " + path
        matches = []
        for page in dict.fromkeys(item["page"] for item in evidence_by_path[path]):
            for cell, row in matching_cells(pages[page], binding["row"], binding["column"]):
                if any(
                    item["page"] == page and quote_occurs(row, item["quote"])
                    for item in evidence_by_path[path]
                ):
                    matches.append(cell)
        if len(matches) != 1 or Decimal(str(value)) not in set(numbers(matches[0])):
            return "numeric value not bound to requested table row and column: " + path
    return None


def _meaningful_scalar(value):
    """True for a non-empty scalar that can stand alone as a cited answer."""
    return not isinstance(value, (dict, list)) and value not in (None, "")


def _is_citation_metadata(path, citation_paths):
    """True when a leaf restates citation metadata rather than asserting a fact."""
    return path in citation_paths or any(
        path.startswith(citation + "/") for citation in citation_paths
    )


def _is_non_leaf_path(path, expected):
    """True when a JSON Pointer names an ancestor of a leaf, including the root."""
    if path == "":
        return True
    prefix = path + "/"
    return any(leaf.startswith(prefix) for leaf in expected)


def normalize_evidence_path(path):
    """Evidence pointers are relative to the value object; accept the response root prefix."""
    if path == "/value":
        return ""
    if isinstance(path, str) and path.startswith("/value/"):
        return path[len("/value") :]
    return path


def _evidence_by_leaf(value, evidence):
    """Map citations to leaf paths; drop or resolve non-leaf pointers."""

    expected = dict(leaves(value))
    by_path, non_leaf = {}, []
    for item in evidence:
        path = normalize_evidence_path(item.get("path"))
        if not isinstance(path, str):
            return None, "evidence must identify a valid leaf JSON Pointer"
        if path in expected:
            by_path.setdefault(path, []).append(item)
        elif _is_non_leaf_path(path, expected):
            non_leaf.append(item)
        else:
            return None, "evidence must identify a valid leaf JSON Pointer"
    if non_leaf:
        empty = [item for item in non_leaf if item.get("path") == ""]
        targets = [
            path
            for path, child in expected.items()
            if _meaningful_scalar(child) and path not in by_path
        ]
        if len(empty) == 1 and len(non_leaf) == 1 and len(targets) == 1:
            by_path[targets[0]] = [empty[0]]
        elif not by_path:
            return None, "evidence must identify a valid leaf JSON Pointer"
        # Otherwise a valid leaf citation exists; ignore the non-leaf pointer.
    if not by_path:
        return None, "evidence must identify a valid leaf JSON Pointer"
    return by_path, None


def check_value(value, metric, evidence, pages, *, calculations=None, financial=None):
    """Return an error reason or None; source existence is checked by the caller."""
    if not finite(value):
        return "nonfinite value"
    try:
        calculated = _verified_calculations(value, metric, evidence, pages, calculations, financial)
    except (ValueError, ArithmeticError, TypeError) as exc:
        return "invalid calculation: " + str(exc)
    if "schema" not in metric:
        if type(value) not in (int, float):
            return "invalid numeric value"
        currency, scale = monetary_unit(metric["unit"])
        if metric.get("sign_policy") == "magnitude" and value < 0:
            return "magnitude must be nonnegative"
        if "" not in calculated and not numeric_supported(
            value,
            evidence,
            pages,
            monetary=currency is not None and "/" not in metric["unit"],
            currency=currency,
            target_scale=scale,
            magnitude=metric.get("sign_policy") == "magnitude",
            require_explicit_currency=metric.get("require_explicit_currency", False),
        ):
            return "numeric value not supported by cited evidence"
        return _check_table_bindings(
            metric, {"": value}, {"": evidence}, pages
        ) or _check_evidence_rules(metric, {"": value}, {"": evidence})
    try:
        valid = Draft202012Validator(metric["schema"], registry=Registry()).is_valid(value)
    except Unresolvable:
        return "unresolved schema reference"
    if not valid:
        return "value does not satisfy requested schema"
    expected = dict(leaves(value))
    by_path, reason = _evidence_by_leaf(value, evidence)
    if reason:
        return reason
    rule_paths = set(metric.get("evidence_rules", {}))
    binding_paths = set(metric.get("table_bindings", {}))
    citation_paths = citation_metadata_paths(metric["schema"], value)
    for path, child in expected.items():
        if _is_citation_metadata(path, citation_paths):
            continue
        if isinstance(child, (list, dict)) and not child:
            continue
        if child is None and path not in rule_paths and path not in binding_paths:
            # A schema-permitted null is an abstention, not a verified assertion.
            continue
        if path not in by_path:
            if _positional_ordinal_supported(child, path, metric):
                continue
            if (
                isinstance(child, str)
                and child == ""
                and path not in rule_paths
                and path not in binding_paths
            ):
                # An empty-string sentinel (for example an unscaled answer)
                # asserts no fact of its own.
                continue
            return "missing field evidence: " + path
        if path in calculated:
            continue
        if type(child) in (int, float):
            # Structured outputs use literal units; conversion rules should be
            # expressed explicitly by the schema and separately verified.
            if _positional_ordinal_supported(child, path, metric):
                continue
            if not numeric_supported(child, by_path[path], pages):
                return "numeric field not supported by cited evidence: " + path
        elif isinstance(child, str) and child in {"<=", "<", ">=", ">", "="}:
            if not operator_supported(child, [item["quote"] for item in by_path[path]]):
                return "comparison operator not supported by cited evidence: " + path
        elif isinstance(child, str) and path not in rule_paths:
            supported = free_form_supported(child, by_path[path], pages, metric["description"])
            if supported is False:
                return "numeric field not supported by cited evidence: " + path
            if (
                metric.get("free_form")
                and path == ""
                and "" not in calculated
                and not _direct_free_form_answer(child)
            ):
                return "free-form answer requires semantic review"
            if supported is True:
                continue
            # Scalar free-form QA remains the independent answer judge's job.
            enforce = _iso_date(child) is not None
            if enforce and not string_supported(child, [item["quote"] for item in by_path[path]]):
                return "string field not supported by cited evidence: " + path
    return _check_table_bindings(metric, expected, by_path, pages) or _check_evidence_rules(
        metric, expected, by_path
    )
