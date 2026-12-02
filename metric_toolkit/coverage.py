"""Required source-unit coverage for schema extraction.

A metric may declare ``coverage_units``: atomic source spans the task must account
for, such as a definition, an add-back or deduction, an exception, a cure
condition, or a cross-reference.  The response carries a separate coverage
ledger.  Coverage is validated against the exact source span, so a coarse answer
leaf or a different paragraph on the same page cannot stand in for a required
dependency or definition.
"""

import json

from .evidence import find_source_quote, normalize_text, quote_occurs

_STATUSES = {"cited", "not_relevant", "ambiguous"}
_FIELDS = {"id", "page", "text", "label", "anchor", "required", "answer_path", "finding"}


def validate_coverage_units(metric):
    """Validate the optional metric-level coverage-unit declaration."""
    units = metric.get("coverage_units")
    strict = metric.get("require_all_coverage_units", False)
    if type(strict) is not bool:
        raise ValueError("require_all_coverage_units must be boolean")
    if units is None:
        if strict:
            raise ValueError("require_all_coverage_units requires coverage_units")
        return
    if not isinstance(units, list) or not units:
        raise ValueError("coverage_units must be a nonempty list")
    seen = set()
    for unit in units:
        if not isinstance(unit, dict) or set(unit) - _FIELDS:
            raise ValueError(
                "coverage unit must use id, page, text, label, anchor, required, "
                "answer_path and finding"
            )
        unit_id = unit.get("id")
        if not isinstance(unit_id, str) or not unit_id.strip():
            raise ValueError("coverage unit requires a nonempty string id")
        if unit_id in seen:
            raise ValueError("coverage unit ids must be unique")
        seen.add(unit_id)
        page = unit.get("page")
        if type(page) is int:
            page = str(page)
        if not isinstance(page, str) or not page.strip():
            raise ValueError("coverage unit requires a string page")
        text = unit.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("coverage unit requires nonempty source text")
        for key in ("label", "anchor", "finding"):
            if key in unit and (not isinstance(unit[key], str) or not unit[key].strip()):
                raise ValueError(f"coverage unit {key} must be a nonempty string")
        if "answer_path" in unit and (
            not isinstance(unit["answer_path"], str) or not unit["answer_path"].startswith("/")
        ):
            raise ValueError("coverage unit answer_path must be a JSON Pointer")
        if "anchor" in unit and not quote_occurs(unit["anchor"], text):
            raise ValueError("coverage unit anchor must occur inside its source text")
        if "required" in unit and type(unit["required"]) is not bool:
            raise ValueError("coverage unit required must be boolean")


def prompt_coverage_units(metric, pages):
    """Return model-visible locators for units whose page is in the context.

    The full source text stays in the metric for validation.  The model sees only
    a short anchor plus an optional label, so the task is located without
    handing over the complete answer text.
    """
    units = metric.get("coverage_units")
    if not units:
        return None
    visible = []
    for unit in units:
        page = str(unit["page"])
        if page not in pages:
            continue
        item = {
            "id": unit["id"],
            "page": page,
            "required": unit.get("required", True),
        }
        if "label" in unit:
            item["label"] = unit["label"]
        if "answer_path" in unit:
            item["answer_path"] = unit["answer_path"]
        if "finding" in unit:
            item["finding"] = unit["finding"]
        visible.append(item)
    return visible


def _short(unit):
    entry = {
        "unit_id": unit["id"],
        "page": str(unit["page"]),
        "required": unit.get("required", True),
    }
    if "label" in unit:
        entry["label"] = unit["label"]
    return entry


def check_source_coverage(metric, pages, coverage, value=None):
    """Return ``(ledger, error_reason, unit_id)`` for a model coverage response.

    Every unit whose page is in the context must be cited when required (the
    default).  Optional units may be marked not_relevant or ambiguous with a
    reason.  A unit whose page is absent is recorded as not observed in context
    rather than being silently dropped or reported as absent from the document.
    """
    units = metric.get("coverage_units")
    if not units:
        return None, None, None
    available = [unit for unit in units if str(unit["page"]) in pages]
    if not available:
        ledger = [{**_short(unit), "status": "not_observed_in_context"} for unit in units]
        return _coverage_result(metric, units, pages, ledger)
    if not isinstance(coverage, list):
        return None, "source coverage: missing coverage ledger", None

    entries = {}
    for item in coverage:
        if not isinstance(item, dict):
            return None, "source coverage: invalid coverage entry", None
        unit_id = item.get("unit_id")
        if not isinstance(unit_id, str) or not unit_id.strip():
            return None, "source coverage: invalid coverage entry", None
        if unit_id in entries:
            return None, "source coverage: duplicate unit id: " + unit_id, unit_id
        entries[unit_id] = item

    known = {unit["id"]: unit for unit in units}
    for unit_id in entries:
        if unit_id not in known:
            return None, "source coverage: unknown unit id: " + unit_id, unit_id
        if str(known[unit_id]["page"]) not in pages:
            return None, "source coverage: unit is not in context: " + unit_id, unit_id

    ledger = []
    for unit in units:
        unit_id = unit["id"]
        page = str(unit["page"])
        entry = _short(unit)
        if page not in pages:
            entry["status"] = "not_observed_in_context"
            ledger.append(entry)
            continue
        item = entries.get(unit_id)
        if item is None:
            return None, "source coverage: source unit not covered: " + unit_id, unit_id
        status = item.get("status")
        if status not in _STATUSES:
            return None, "source coverage: invalid status for unit: " + unit_id, unit_id
        if status == "cited":
            if str(item.get("page")) != page:
                return (
                    None,
                    "source coverage: citation page does not match unit: " + unit_id,
                    unit_id,
                )
            quote = item.get("quote")
            if not isinstance(quote, str) or not quote.strip():
                return None, "source coverage: missing citation quote for unit: " + unit_id, unit_id
            if find_source_quote(quote, pages[page]) is None:
                return None, "source coverage: source quote not found for unit: " + unit_id, unit_id
            if not quote_occurs(quote, unit["text"]):
                return (
                    None,
                    "source coverage: citation quote is outside source unit: " + unit_id,
                    unit_id,
                )
            entry.update(status="cited", quote=quote)
            ledger.append(entry)
            continue
        if unit.get("required", True):
            return None, "source coverage: required unit is not cited: " + unit_id, unit_id
        reason = item.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            return None, "source coverage: missing reason for unit: " + unit_id, unit_id
        entry.update(status=status, reason=reason)
        ledger.append(entry)
    for unit in units:
        if "answer_path" not in unit:
            continue
        answer = _pointer_value(value, unit["answer_path"])
        if answer is None or answer == "" or answer == [] or answer == {}:
            return None, "source coverage: unit absent from answer: " + unit["id"], unit["id"]
        finding = unit.get("finding")
        if finding and normalize_text(finding) not in normalize_text(
            json.dumps(answer, ensure_ascii=False)
        ):
            return (
                None,
                "source coverage: unit finding absent from answer: " + unit["id"],
                unit["id"],
            )
    return _coverage_result(metric, units, pages, ledger)


def _coverage_result(metric, units, pages, ledger):
    summary = _summary(units, pages, ledger)
    if metric.get("require_all_coverage_units"):
        missing = [
            entry["unit_id"]
            for entry in ledger
            if entry["required"] and entry["status"] == "not_observed_in_context"
        ]
        if missing:
            summary["missing_required_units"] = missing
            return summary, "required source units not in selected context", missing[0]
    return summary, None, None


def _pointer_value(value, path):
    target = value
    for token in path.split("/")[1:]:
        token = token.replace("~1", "/").replace("~0", "~")
        if isinstance(target, dict) and token in target:
            target = target[token]
        elif isinstance(target, list) and token.isdigit() and int(token) < len(target):
            target = target[int(token)]
        else:
            return None
    return target


def _summary(units, pages, ledger):
    available = [unit for unit in units if str(unit["page"]) in pages]
    return {
        "units": len(units),
        "available": len(available),
        "cited": sum(entry.get("status") == "cited" for entry in ledger),
        "not_observed_in_context": sum(
            entry.get("status") == "not_observed_in_context" for entry in ledger
        ),
        "entries": ledger,
    }
