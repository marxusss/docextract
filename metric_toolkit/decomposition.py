"""Generic schema-driven decomposition for large document schemas.

The extractor can split one schema into bounded sub-schemas without knowing any
document category or field name.  Non-array top-level properties are grouped into chunks
of at most ``max_properties_per_request``; every top-level array gets its own
request.  Sub-results are merged and revalidated against the original schema, so
citation paths, coverage units, calculations and evidence rules keep the same
meaning as in a single request.
"""

from copy import deepcopy
from dataclasses import dataclass, replace
from functools import partial
import time

from .config import ToolkitConfig
from .contracts import has_page_content
from .extraction import (
    _complete,
    apply_semantic_review,
    extract_metric,
    validate_extraction_response,
)
from .model import request_model_json, trace_usage
from .response_schema import extraction_schema

_COMPOSITION_KEYS = {
    "allOf",
    "anyOf",
    "oneOf",
    "not",
    "if",
    "then",
    "else",
    "dependentRequired",
    "dependentSchemas",
    "dependencies",
    "unevaluatedProperties",
    "minProperties",
    "maxProperties",
}
_SCHEMA_ANNOTATIONS = {
    "$id",
    "$schema",
    "$comment",
    "title",
    "description",
    "examples",
    "default",
    "deprecated",
    "readOnly",
    "writeOnly",
}
_COVERAGE_STATUSES = {"cited", "not_relevant", "ambiguous"}


@dataclass(frozen=True)
class DecompositionGroup:
    name: str
    properties: dict
    metric: dict
    nested: bool = False


def _unescape(token):
    return token.replace("~1", "/").replace("~0", "~")


def _escape(token):
    return token.replace("~", "~0").replace("/", "~1")


def _resolve_ref(node, root):
    seen = set()
    while isinstance(node, dict) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return {}
        seen.add(ref)
        target = root
        for token in ref[2:].split("/"):
            token = _unescape(token)
            if not isinstance(target, dict) or token not in target:
                return {}
            target = target[token]
        node = target
    return node


def _definition_sections(schema):
    return {
        section: deepcopy(schema[section])
        for section in ("$defs", "definitions")
        if isinstance(schema.get(section), dict)
    }


def _local_ref(ref):
    if not isinstance(ref, str) or not ref.startswith("#/"):
        return None
    parts = ref[2:].split("/")
    if len(parts) != 2:
        return None
    section, name = (_unescape(part) for part in parts)
    if section not in {"$defs", "definitions"}:
        return None
    return section, name


def _referenced_definitions(node, definitions):
    """Return the local definitions transitively reached from ``node``."""
    found = set()
    pending = [node]
    while pending:
        current = pending.pop()
        if isinstance(current, dict):
            ref = _local_ref(current.get("$ref"))
            if ref is not None and ref not in found:
                section, name = ref
                if name in definitions.get(section, {}):
                    found.add(ref)
                    pending.append(definitions[section][name])
            pending.extend(value for key, value in current.items() if key != "$ref")
        elif isinstance(current, list):
            pending.extend(current)
    return found


def _has_unsupported_ref(node):
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and _local_ref(ref) is None:
            return True
        return any(_has_unsupported_ref(value) for key, value in node.items() if key != "$ref")
    if isinstance(node, list):
        return any(_has_unsupported_ref(value) for value in node)
    return False


def _is_array_schema(node, root):
    node = _resolve_ref(node, root)
    if not isinstance(node, dict):
        return False
    node_type = node.get("type")
    if node_type == "array" or (isinstance(node_type, list) and "array" in node_type):
        return True
    for key in ("anyOf", "oneOf"):
        for branch in node.get(key) or ():
            if _is_array_schema(branch, root):
                return True
    return False


def _schema_for_group(properties, root_schema):
    definitions = _definition_sections(root_schema)
    used = _referenced_definitions(properties, definitions)
    schema = {
        key: deepcopy(value)
        for key, value in root_schema.items()
        if key not in {"properties", "required", "$defs", "definitions"}
        and key not in _SCHEMA_ANNOTATIONS
    }
    schema["properties"] = deepcopy(properties)
    if isinstance(root_schema.get("required"), list):
        required = [name for name in root_schema["required"] if name in properties]
        if required:
            schema["required"] = required
    for section, section_definitions in definitions.items():
        schema[section] = {
            name: definition
            for found_section, name in used
            if found_section == section
            for definition in [section_definitions.get(name)]
            if definition is not None
        }
    return schema


def _first_path_property(path):
    if not isinstance(path, str) or not path.startswith("/"):
        return None
    return _unescape(path.split("/")[1])


def _filter_path_map(mapping, property_names):
    if not isinstance(mapping, dict):
        return mapping
    return {
        path: deepcopy(value)
        for path, value in mapping.items()
        if _first_path_property(path) in property_names
    }


def _group_name(base, used):
    name = base
    suffix = 1
    while name in used:
        suffix += 1
        name = base + "_" + str(suffix)
    used.add(name)
    return name


def _group_metric(metric, schema, properties, coverage_units=None):
    submetric = {
        key: deepcopy(value)
        for key, value in metric.items()
        if key
        not in {
            "schema",
            "coverage_units",
            "require_all_coverage_units",
            "evidence_rules",
            "table_bindings",
        }
    }
    submetric["schema"] = schema
    if coverage_units:
        submetric["coverage_units"] = coverage_units
        if "require_all_coverage_units" in metric:
            submetric["require_all_coverage_units"] = metric["require_all_coverage_units"]
    if isinstance(metric.get("evidence_rules"), dict):
        rules = _filter_path_map(metric["evidence_rules"], properties)
        if rules:
            submetric["evidence_rules"] = rules
    if isinstance(metric.get("table_bindings"), dict):
        bindings = _filter_path_map(metric["table_bindings"], properties)
        if bindings:
            submetric["table_bindings"] = bindings
    return submetric


def _nested_leaves(node, path):
    properties = node.get("properties") if isinstance(node, dict) else None
    allowed = {"type", "properties", "required", "additionalProperties", "title", "description"}
    if (
        not isinstance(properties, dict)
        or not properties
        or node.get("type") != "object"
        or set(node) - allowed
        or set(node.get("required") or []) != set(properties)
        or not isinstance(node.get("additionalProperties", False), bool)
    ):
        return [(path, node)]
    return [
        leaf for name, child in properties.items() for leaf in _nested_leaves(child, (*path, name))
    ]


def _project_nested(node, paths):
    if () in paths:
        return deepcopy(node)
    children = {}
    for path in paths:
        children.setdefault(path[0], []).append(path[1:])
    projected = {
        **deepcopy(node),
        "properties": {
            name: _project_nested(node["properties"][name], relative)
            for name, relative in children.items()
        },
        "required": list(children),
        "additionalProperties": False,
    }
    return projected


def _plan_nested(metric, root, limit):
    if any(metric.get(name) for name in ("coverage_units", "evidence_rules", "table_bindings")):
        return None
    properties = root["properties"]
    required = set(root.get("required") or [])
    leaves = [
        leaf
        for name, node in properties.items()
        for leaf in (_nested_leaves(node, (name,)) if name in required else [((name,), node)])
    ]
    if not any(len(path) > 1 for path, _ in leaves):
        return None
    arrays = [path for path, node in leaves if _is_array_schema(node, root)]
    scalars = [path for path, node in leaves if not _is_array_schema(node, root)]
    paths_by_group = [scalars[start : start + limit] for start in range(0, len(scalars), limit)] + [
        [path] for path in arrays
    ]
    if len(paths_by_group) <= 1:
        return None
    groups = []
    for index, paths in enumerate(paths_by_group):
        by_root = {}
        for path in paths:
            by_root.setdefault(path[0], []).append(path[1:])
        projected = {
            name: _project_nested(properties[name], relative) for name, relative in by_root.items()
        }
        schema = _schema_for_group(projected, root)
        schema["additionalProperties"] = False
        groups.append(
            DecompositionGroup(
                name=f"nested_{index}",
                properties=projected,
                metric=_group_metric(metric, schema, projected),
                nested=True,
            )
        )
    return groups


def plan_decomposition(metric, max_properties_per_request=12, *, nested_objects=False):
    """Return bounded sub-extractions for one schema metric, or None.

    The plan is purely structural.  It never looks at a field name, document category or
    threshold: array fields are split out by JSON Schema type, and the remaining
    fields are chunked in schema order.
    """
    schema = metric.get("schema")
    if not isinstance(schema, dict) or any(key in schema for key in _COMPOSITION_KEYS):
        return None
    schema_type = schema.get("type")
    if schema_type not in (None, "object") and not (
        isinstance(schema_type, list) and "object" in schema_type
    ):
        return None
    properties = schema.get("properties")
    if not isinstance(properties, dict) or not properties:
        return None
    if _has_unsupported_ref(properties):
        return None
    if not isinstance(max_properties_per_request, int) or max_properties_per_request <= 0:
        raise ValueError("max_properties_per_request must be a positive integer")

    if nested_objects:
        nested = _plan_nested(metric, schema, max_properties_per_request)
        if nested is not None:
            return nested
    arrays = []
    scalars = []
    for name, node in properties.items():
        (arrays if _is_array_schema(node, schema) else scalars).append((name, node))

    groups = []
    used_names = set()
    for index in range(0, len(scalars), max_properties_per_request):
        chunk = dict(scalars[index : index + max_properties_per_request])
        if not chunk:
            continue
        groups.append(
            (
                _group_name("scalars_" + str(index // max_properties_per_request), used_names),
                chunk,
            )
        )
    for name, node in arrays:
        groups.append((_group_name(name, used_names), {name: node}))
    if len(groups) <= 1:
        return None

    coverage_units = metric.get("coverage_units")
    coverage_by_group = [[] for _ in groups]
    if isinstance(coverage_units, list) and coverage_units:
        owner = {}
        for position, (_, chunk) in enumerate(groups):
            for name in chunk:
                owner.setdefault(name, position)
        for unit in coverage_units:
            root = _first_path_property(unit.get("answer_path")) if isinstance(unit, dict) else None
            position = owner.get(root, 0)
            coverage_by_group[position].append(deepcopy(unit))

    plan = []
    for position, (name, chunk) in enumerate(groups):
        schema_for_group = _schema_for_group(chunk, schema)
        plan.append(
            DecompositionGroup(
                name=name,
                properties=chunk,
                metric=_group_metric(
                    metric,
                    schema_for_group,
                    chunk,
                    coverage_by_group[position],
                ),
            )
        )
    return plan


def _sum_usage(usages):
    result = {}
    keys = set()
    for usage in usages:
        if isinstance(usage, dict):
            keys.update(usage)
    for key in sorted(keys):
        values = [usage.get(key) for usage in usages if isinstance(usage, dict)]
        if not values:
            continue
        if all(value is None for value in values):
            result[key] = None
        elif all(isinstance(value, int) and not isinstance(value, bool) for value in values):
            result[key] = sum(values)
        else:
            result[key] = None
    return result


def _schema_matches_value(value, node, root_schema):
    """Return whether one composition branch can describe the value.

    Composition branches only guide which ``required`` rules apply.  The branch
    is matched by JSON type (and by the presence of ``properties``/``items``)
    rather than a full validation, so local references inside the branch keep
    their meaning relative to the original schema.
    """
    node = _resolve_ref(node, root_schema)
    if not isinstance(node, dict):
        return True
    if node.get("properties") and not isinstance(value, dict):
        return False
    if node.get("items") and not isinstance(value, list):
        return False
    node_type = node.get("type")
    if node_type is None:
        return True
    types = [node_type] if isinstance(node_type, str) else node_type
    if not isinstance(types, list):
        return True
    checks = {
        "object": lambda item: isinstance(item, dict),
        "array": lambda item: isinstance(item, list),
        "string": lambda item: isinstance(item, str),
        "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
        "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
        "boolean": lambda item: isinstance(item, bool),
        "null": lambda item: item is None,
    }
    return any(checks.get(name, lambda item: True)(value) for name in types)


def _missing_required_leaves(value, schema, root_schema=None, path=""):
    """Return JSON Pointers for required leaves that are absent or null.

    ``required`` applies at every object level and to every item of an array.
    A required leaf that is present but null is reported as missing: for
    decomposition completeness a null is an abstention, not the completed
    field.  Optional properties, and nested rules under an absent optional
    parent, are not required.
    """
    root_schema = root_schema if root_schema is not None else schema
    node = _resolve_ref(schema, root_schema)
    if not isinstance(node, dict):
        return []
    missing = []
    for subschema in node.get("allOf") or ():
        missing.extend(_missing_required_leaves(value, subschema, root_schema, path))
    branches = list(node.get("anyOf") or ()) + list(node.get("oneOf") or ())
    if branches:
        matching = [
            branch for branch in branches if _schema_matches_value(value, branch, root_schema)
        ]
        for branch in matching or branches:
            missing.extend(_missing_required_leaves(value, branch, root_schema, path))
    properties = node.get("properties")
    if isinstance(value, dict) and isinstance(properties, dict):
        for name in node.get("required") or ():
            if not isinstance(name, str):
                continue
            child_path = path + "/" + _escape(name)
            if name not in value or value[name] is None:
                missing.append(child_path)
            elif name in properties:
                missing.extend(
                    _missing_required_leaves(value[name], properties[name], root_schema, child_path)
                )
    items = node.get("items")
    if isinstance(value, list) and isinstance(items, dict):
        for index, child in enumerate(value):
            missing.extend(
                _missing_required_leaves(child, items, root_schema, path + "/" + str(index))
            )
    deduplicated = []
    seen = set()
    for item in missing:
        if item not in seen:
            seen.add(item)
            deduplicated.append(item)
    return deduplicated


def _incomplete_status(reports):
    statuses = {report.get("status") for report in reports}
    if "error" in statuses:
        return "error"
    if "unreadable" in statuses:
        return "unreadable"
    return "review"


def _incomplete_reason(reports, conflicts, missing_required):
    parts = []
    failed = [
        name + " (" + str(report.get("status")) + ")"
        for report in reports
        for name in [report.get("name")]
        if report.get("status") != "extracted"
    ]
    if failed:
        parts.append("failed groups: " + ", ".join(failed))
    if conflicts:
        parts.append("conflicting values: " + ", ".join(conflicts))
    if missing_required:
        shown = missing_required[:20]
        text = ", ".join(shown)
        if len(missing_required) > len(shown):
            text += " (+" + str(len(missing_required) - len(shown)) + " more)"
        parts.append("required leaves missing or null: " + text)
    return "decomposition incomplete: " + "; ".join(parts) if parts else "decomposition incomplete"


def _merge_objects(target, incoming, conflicts, prefix=""):
    for name, child in incoming.items():
        path = prefix + "/" + _escape(name)
        if name not in target:
            target[name] = deepcopy(child)
        elif isinstance(target[name], dict) and isinstance(child, dict):
            _merge_objects(target[name], child, conflicts, path)
        elif target[name] != child:
            conflicts.append(path)


def _merge_value_and_evidence(results, groups):
    value = {}
    evidence = []
    calculations = []
    coverage = []
    candidates = {}
    candidate_citations = []
    reports = []
    failures = []
    conflicts = []
    nested = any(group.nested for group in groups)
    for group, result in zip(groups, results):
        status = result.get("status")
        report = {
            "name": group.name,
            "properties": list(group.properties),
            "status": status,
            "reason": result.get("reason"),
            "error": result.get("error"),
            "usage": result.get("usage"),
        }
        if "length_retry" in result:
            report["length_retry"] = result["length_retry"]
        reports.append(report)
        if status == "extracted" and isinstance(result.get("value"), dict):
            offset = len(evidence)
            if nested:
                _merge_objects(value, result["value"], conflicts)
            else:
                for name, child in result["value"].items():
                    if name in value and value[name] != child:
                        conflicts.append(name)
                        continue
                    value[name] = child
            evidence.extend(deepcopy(result.get("evidence") or []))
            for calculation in result.get("calculations") or []:
                calculation = deepcopy(calculation)
                for operand in calculation.get("operands") or []:
                    if isinstance(operand, dict) and isinstance(operand.get("evidence_index"), int):
                        operand["evidence_index"] += offset
                calculations.append(calculation)
            summary = result.get("source_coverage") or {}
            for entry in summary.get("entries") or []:
                if entry.get("status") in _COVERAGE_STATUSES:
                    coverage.append(
                        {
                            key: deepcopy(entry[key])
                            for key in ("unit_id", "status", "page", "quote", "reason")
                            if key in entry
                        }
                    )
        else:
            failures.append(group.name)
            candidate = result.get("unverified_candidate_value")
            if isinstance(candidate, dict):
                if nested:
                    _merge_objects(candidates, candidate, [])
                else:
                    candidates.update(candidate)
            candidate_citations.extend(result.get("candidate_source_citations") or [])
    return {
        "value": value,
        "evidence": evidence,
        "calculations": calculations,
        "coverage": coverage,
        "candidates": candidates,
        "candidate_citations": candidate_citations,
        "reports": reports,
        "failures": failures,
        "conflicts": conflicts,
    }


def _collect_trace(results, groups):
    trace = []
    for group, result in zip(groups, results):
        for entry in result.get("model_trace") or []:
            entry = dict(entry)
            entry["decomposition_group"] = group.name
            trace.append(entry)
    return trace


def merge_standard_results(
    metric,
    groups,
    results,
    *,
    pages,
    config,
    total_pages=None,
    reviewer=None,
    review_pages=None,
    include_candidate=False,
    chunk_mode=False,
    record_trace=False,
    started=None,
):
    """Merge sub-results and validate against the original full schema."""
    started = started or time.perf_counter()
    merged = _merge_value_and_evidence(results, groups)
    schema = metric.get("schema")
    missing_required = (
        _missing_required_leaves(merged["value"], schema)
        if merged["value"] and isinstance(schema, dict)
        else []
    )
    conflicts = list(merged.get("conflicts") or [])
    if merged["value"]:
        raw = {"value": merged["value"], "evidence": merged["evidence"]}
        if merged["calculations"]:
            raw["calculations"] = merged["calculations"]
        if merged["coverage"]:
            raw["coverage"] = merged["coverage"]
        result = validate_extraction_response(raw, metric, pages, financial=config.financial)
    else:
        statuses = [report["status"] for report in merged["reports"]]
        if statuses and all(status == "not_found" for status in statuses):
            result = {"status": "not_found", "value": None, "verification": "model_reported"}
        elif statuses and all(status in {"ambiguous", "not_found"} for status in statuses):
            result = {"status": "ambiguous", "value": None, "verification": "model_reported"}
        elif any(status in {"error", "unreadable"} for status in statuses):
            failed = next(
                report
                for report in merged["reports"]
                if report["status"] in {"error", "unreadable"}
            )
            result = {
                "status": failed["status"],
                "value": None,
                "reason": failed.get("reason") or "decomposition group failed",
                "verification": "not_completed",
            }
        else:
            result = {
                "status": "review",
                "value": None,
                "reason": "decomposition produced no extracted value",
                "verification": "rejected",
            }
    structured_incomplete = bool(merged["failures"] or conflicts or missing_required)
    merge_valid = result.get("status") == "extracted"
    incomplete_reason = (
        _incomplete_reason(merged["reports"], conflicts, missing_required)
        if structured_incomplete
        else None
    )
    if merge_valid and structured_incomplete:
        result = {
            "status": _incomplete_status(merged["reports"]),
            "reason": incomplete_reason,
            "verification": "rejected",
        }
        merge_valid = False
    if merged["value"] and result.get("status") != "extracted":
        result["partial_value"] = merged["value"]
        result["partial_evidence"] = merged["evidence"]
        if merged["calculations"]:
            result["partial_calculations"] = merged["calculations"]
    if not merge_valid and structured_incomplete:
        result["decomposition_validation_reason"] = result.get("reason")
        result["reason"] = incomplete_reason

    trace = _collect_trace(results, groups) if record_trace else None
    if reviewer is None and config.evaluation.require_semantic_review:
        result = apply_semantic_review(
            result,
            metric,
            pages,
            None,
            review_pages,
            total_pages,
            chunk_mode,
            trace,
        )
    elif reviewer is not None:
        result = apply_semantic_review(
            result,
            metric,
            pages,
            reviewer,
            review_pages,
            total_pages,
            chunk_mode,
            trace,
        )

    candidate = deepcopy(merged["value"])
    if any(group.nested for group in groups):
        _merge_objects(candidate, merged["candidates"], [])
    else:
        candidate.update(merged["candidates"])
    if include_candidate and candidate:
        result["unverified_candidate_value"] = candidate
        citations = list(merged["evidence"]) + merged["candidate_citations"]
        if citations:
            result["candidate_source_citations"] = citations

    usage = _sum_usage([item.get("usage") for item in results])
    if trace is not None:
        result["model_trace"] = trace
        submissions = [
            entry
            for entry in trace
            if entry.get("purpose") != "semantic_review"
            and ("parsed_response" in entry or "raw_response" in entry)
        ]
        if submissions:
            result["first_submission"] = {
                "candidate": submissions[0].get("parsed_response"),
                "validation": submissions[0].get("validation"),
            }
        result["submission_attempts"] = len(submissions)
        reviews = [entry for entry in trace if entry.get("purpose") == "semantic_review"]
        if reviews:
            result["reviewer_usage"] = trace_usage(reviews)
    result["usage"] = usage
    complete = bool(merged["value"]) and merge_valid and not structured_incomplete
    if not complete and incomplete_reason is None:
        incomplete_reason = "merged decomposition result was not accepted: " + str(
            result.get("decomposition_validation_reason")
            or result.get("reason")
            or result.get("status")
        )
    result["decomposition"] = {
        "strategy": "nested_objects"
        if any(group.nested for group in groups)
        else "top_level_properties",
        "groups": merged["reports"],
        "group_count": len(groups),
        "requests": usage.get("model_requests"),
        "failed_groups": merged["failures"],
        "failed_group_statuses": {
            report["name"]: report["status"]
            for report in merged["reports"]
            if report["status"] != "extracted"
        },
        "merge_conflicts": conflicts,
        "missing_required_leaves": missing_required,
        "complete": complete,
        "incomplete_reason": None if complete else incomplete_reason,
    }
    result["input_tokens"] = usage.get("input_tokens")
    result["input_characters"] = sum(item.get("input_characters") or 0 for item in results)
    result["pages_searched"] = list(pages)
    result["total_pages"] = total_pages
    result["complete_readable_coverage"] = not chunk_mode and _complete(pages, total_pages)
    result["unreadable_pages"] = [
        page for page, text in pages.items() if not has_page_content(text)
    ]
    result["seconds"] = time.perf_counter() - started
    return result


def _group_call(call, metric):
    """Keep a schema-bound default transport pointed at the group schema."""
    if isinstance(call, partial) and call.func is request_model_json:
        keywords = dict(call.keywords)
        if "schema" in keywords:
            keywords["schema"] = extraction_schema(metric)
        return partial(call.func, *call.args, **keywords)
    return call


def _wrap_single_property_candidate(group, result, pages, config):
    """Wrap a bare value returned for a one-property group.

    A model that sees a schema with one property sometimes returns the property's
    value directly (for example the array itself instead of ``{"rows": [...]}``).
    The shape is recoverable without another request: wrap the candidate under the
    known property name and revalidate the same checked citations with prefixed
    JSON Pointers.
    """
    if result.get("status") == "extracted" or len(group.properties) != 1:
        return result
    key = next(iter(group.properties))
    candidate = result.get("unverified_candidate_value")
    if candidate is None:
        return result
    if isinstance(candidate, dict) and set(candidate) == {key}:
        return result
    evidence = []
    for item in result.get("candidate_source_citations") or []:
        item = deepcopy(item)
        path = item.get("path")
        if not isinstance(path, str):
            return result
        item["path"] = "/" + _escape(key) + path
        evidence.append(item)
    if not evidence:
        return result
    validated = validate_extraction_response(
        {"value": {key: candidate}, "evidence": evidence},
        group.metric,
        pages,
        financial=config.financial,
    )
    if validated.get("status") != "extracted":
        return result
    details = {
        name: value
        for name, value in result.items()
        if name
        not in {
            "status",
            "reason",
            "verification",
            "value",
            "evidence",
            "unverified_candidate_value",
            "unverified_null_paths",
            "complete_extraction",
        }
    }
    details.update(validated)
    details["decomposition_wrapped_property"] = key
    return details


def _subconfig(config):
    return replace(
        config,
        decomposition=replace(
            config.decomposition, enabled=False, nested_objects=False, split_on_length=False
        ),
        evaluation=replace(
            config.evaluation,
            require_semantic_review=False,
            require_atomic_review=False,
            atomic_discovery_batch_pages=None,
        ),
    )


def _extract_group(
    group, pages, config, call, total_pages, chunk_mode, record_trace, count_messages
):
    subconfig = _subconfig(config)
    result = extract_metric(
        group.metric,
        pages,
        call=_group_call(call, group.metric),
        config=subconfig,
        total_pages=total_pages,
        include_candidate=True,
        chunk_mode=chunk_mode,
        record_trace=record_trace,
        count_messages=count_messages,
    )
    metadata = (result.get("error") or {}).get("response_metadata") or {}
    if config.decomposition.split_on_length and metadata.get("finish_reason") == "length":
        limit = max(1, len(group.properties) // 2)
        nested_plan = plan_decomposition(
            group.metric, limit, nested_objects=config.decomposition.nested_objects
        )
        if nested_plan is not None:
            retry_config = replace(
                config,
                decomposition=replace(config.decomposition, max_properties_per_request=limit),
                evaluation=subconfig.evaluation,
            )
            retried = extract_decomposed_metric(
                group.metric,
                pages,
                config=retry_config,
                call=_group_call(call, group.metric),
                total_pages=total_pages,
                include_candidate=True,
                chunk_mode=chunk_mode,
                record_trace=record_trace,
                count_messages=count_messages,
            )
            retried["length_retry"] = {
                "initial_error": result.get("error"),
                "initial_usage": result.get("usage"),
                "group_count": len(nested_plan),
            }
            retried["usage"] = _sum_usage([result.get("usage"), retried.get("usage")])
            retried["seconds"] += result.get("seconds", 0)
            if record_trace:
                retried["model_trace"] = [
                    *(result.get("model_trace") or []),
                    *(retried.get("model_trace") or []),
                ]
            result = retried
    return _wrap_single_property_candidate(group, result, pages, config)


def extract_decomposed_metric(
    metric,
    pages,
    *,
    config=None,
    call=None,
    total_pages=None,
    reviewer=None,
    review_pages=None,
    include_candidate=False,
    chunk_mode=False,
    record_trace=False,
    count_messages=None,
):
    """Extract a schema by bounded sub-schemas over already selected evidence."""
    config = config or ToolkitConfig()
    groups = plan_decomposition(
        metric,
        config.decomposition.max_properties_per_request,
        nested_objects=config.decomposition.nested_objects,
    )
    if groups is None:
        return None
    started = time.perf_counter()
    results = [
        _extract_group(
            group, pages, config, call, total_pages, chunk_mode, record_trace, count_messages
        )
        for group in groups
    ]
    return merge_standard_results(
        metric,
        groups,
        results,
        pages=pages,
        config=config,
        total_pages=total_pages,
        reviewer=reviewer,
        review_pages=review_pages,
        include_candidate=include_candidate,
        chunk_mode=chunk_mode,
        record_trace=record_trace,
        started=started,
    )


def extract_decomposed_document_metric(
    metric,
    config,
    *,
    path=None,
    pages=None,
    total_pages=None,
    reviewer=None,
    record_trace=False,
    include_candidate=False,
):
    """Decompose an agent extraction.  Group results are validated independently."""
    if config.execution != "agent":
        return None
    if reviewer is not None or config.evaluation.require_semantic_review:
        return None
    groups = plan_decomposition(
        metric,
        config.decomposition.max_properties_per_request,
        nested_objects=config.decomposition.nested_objects,
    )
    if groups is None:
        return None
    from .pipeline import extract_document_metric

    started = time.perf_counter()
    subconfig = _subconfig(config)
    results = [
        extract_document_metric(
            group.metric,
            subconfig,
            path=path,
            pages=pages,
            total_pages=total_pages,
            reviewer=None,
            record_trace=record_trace,
            include_candidate=include_candidate,
        )
        for group in groups
    ]
    merged = _merge_value_and_evidence(results, groups)
    statuses = [report["status"] for report in merged["reports"]]
    schema = metric.get("schema")
    missing_required = (
        _missing_required_leaves(merged["value"], schema)
        if merged["value"] and isinstance(schema, dict)
        else []
    )
    conflicts = list(merged.get("conflicts") or [])
    structured_incomplete = bool(merged["failures"] or conflicts or missing_required)
    incomplete_reason = (
        _incomplete_reason(merged["reports"], conflicts, missing_required)
        if structured_incomplete
        else None
    )
    all_extracted = bool(statuses) and all(status == "extracted" for status in statuses)
    if merged["value"] and all_extracted and not structured_incomplete:
        result = {
            "status": "extracted",
            "value": merged["value"],
            "evidence": merged["evidence"],
            "verification": "group_validated",
        }
        if merged["calculations"]:
            result["calculations"] = merged["calculations"]
        if merged["coverage"]:
            result["source_coverage"] = {
                "entries": merged["coverage"],
                "units": len(merged["coverage"]),
                "cited": sum(entry.get("status") == "cited" for entry in merged["coverage"]),
            }
    elif merged["value"] and all_extracted:
        result = {
            "status": "review",
            "reason": incomplete_reason,
            "verification": "rejected",
        }
    elif statuses and all(status == "not_found" for status in statuses):
        result = {"status": "not_found", "value": None, "verification": "model_reported"}
    elif statuses and all(status in {"ambiguous", "not_found"} for status in statuses):
        result = {"status": "ambiguous", "value": None, "verification": "model_reported"}
    elif any(status in {"error", "unreadable"} for status in statuses):
        failed = next(
            report for report in merged["reports"] if report["status"] in {"error", "unreadable"}
        )
        result = {
            "status": failed["status"],
            "value": None,
            "reason": failed.get("reason") or "decomposition group failed",
            "verification": "not_completed",
        }
    else:
        result = {
            "status": "review",
            "value": None,
            "reason": incomplete_reason or "decomposition groups did not all extract",
            "verification": "rejected",
        }
    if merged["value"] and result.get("status") != "extracted":
        result["partial_value"] = merged["value"]
        result["partial_evidence"] = merged["evidence"]
        if merged["calculations"]:
            result["partial_calculations"] = merged["calculations"]

    candidate = deepcopy(merged["value"])
    if any(group.nested for group in groups):
        _merge_objects(candidate, merged["candidates"], [])
    else:
        candidate.update(merged["candidates"])
    if include_candidate and candidate:
        result["unverified_candidate_value"] = candidate
        citations = list(merged["evidence"]) + merged["candidate_citations"]
        if citations:
            result["candidate_source_citations"] = citations

    usage = _sum_usage([item.get("usage") for item in results])
    result["usage"] = usage
    complete = bool(merged["value"]) and all_extracted and not structured_incomplete
    if not complete and incomplete_reason is None:
        incomplete_reason = "merged decomposition result was not accepted: " + str(
            result.get("reason") or result.get("status")
        )
    result["decomposition"] = {
        "strategy": "nested_objects"
        if any(group.nested for group in groups)
        else "top_level_properties",
        "groups": merged["reports"],
        "group_count": len(groups),
        "requests": usage.get("model_requests"),
        "failed_groups": merged["failures"],
        "failed_group_statuses": {
            report["name"]: report["status"]
            for report in merged["reports"]
            if report["status"] != "extracted"
        },
        "merge_conflicts": conflicts,
        "missing_required_leaves": missing_required,
        "complete": complete,
        "incomplete_reason": None if complete else incomplete_reason,
    }
    result["pages_searched"] = sorted(
        {page for item in results for page in item.get("pages_searched") or []},
        key=str,
    )
    result["total_pages"] = total_pages
    result["restricted_scope"] = any(item.get("restricted_scope") for item in results)
    result["input_tokens"] = usage.get("input_tokens")
    result["elapsed_seconds"] = time.perf_counter() - started
    result["seconds"] = result["elapsed_seconds"]
    if record_trace:
        result["decomposition_traces"] = {
            group.name: item.get("trace") for group, item in zip(groups, results)
        }
    return result
