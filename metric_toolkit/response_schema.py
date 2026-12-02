"""Response contract for schema-capable model servers."""

from copy import deepcopy
import math

from jsonschema import Draft202012Validator
from referencing import Registry


def _uses_resource(schema):
    if isinstance(schema, dict):
        return bool(
            {"$id", "$ref", "$dynamicRef", "$anchor", "$dynamicAnchor"} & schema.keys()
        ) or any(_uses_resource(value) for value in schema.values())
    if isinstance(schema, list):
        return any(_uses_resource(value) for value in schema)
    return False


def extraction_schema(metric):
    value = deepcopy(metric.get("schema", {"type": "number"}))
    definitions = {}
    if isinstance(value, dict) and _uses_resource(value):
        value.setdefault("$id", "urn:metric-toolkit:metric-value")
        definitions = {"$defs": {"metric_value": value}}
        value = {"$ref": "#/$defs/metric_value"}
    properties = {
        "status": {"enum": ["extracted", "not_found", "ambiguous", "unreadable"]},
        "value": {"anyOf": [value, {"type": "null"}]},
        "evidence": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "page": {"type": "string"},
                    "quote": {"type": "string"},
                    **(
                        {
                            "path": {
                                "type": "string",
                                "description": "JSON Pointer relative to the value object (no /value prefix), not the source document.",
                            }
                        }
                        if "schema" in metric
                        else {}
                    ),
                },
                "required": ["page", "quote"] + (["path"] if "schema" in metric else []),
                "additionalProperties": False,
            },
        },
    }
    if metric.get("allow_calculation"):
        properties["calculations"] = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "JSON Pointer to the calculated leaf in the returned value.",
                    },
                    "operands": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 26,
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string", "minLength": 1},
                                "value": {"type": "string"},
                                "evidence_index": {"type": "integer", "minimum": 0},
                            },
                            "required": ["value", "evidence_index"],
                            "additionalProperties": False,
                        },
                    },
                    "formula": {"type": "string", "minLength": 1},
                    "decimal_places": {"type": ["integer", "null"], "minimum": 0},
                },
                "required": ["path", "operands", "formula", "decimal_places"],
                "additionalProperties": False,
            },
        }
    if metric.get("coverage_units"):
        properties["coverage"] = {
            "type": "array",
            "description": "One entry per listed coverage unit; required units must be cited on their own page.",
            "items": {
                "type": "object",
                "properties": {
                    "unit_id": {"type": "string"},
                    "status": {"enum": ["cited", "not_relevant", "ambiguous"]},
                    "page": {"type": "string"},
                    "quote": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["unit_id", "status"],
                "additionalProperties": False,
            },
        }
    if "schema" not in metric:
        properties["unit"] = {"enum": [metric["unit"]]}
    return {
        **definitions,
        "type": "object",
        "properties": properties,
        "required": [name for name in properties if name != "coverage"],
        "additionalProperties": False,
    }


def validate_response_shape(raw, metric, status):
    """Use the wire schema after normalizing the supported JSON compatibility forms."""
    schema = extraction_schema(metric)
    schema["properties"]["value"] = {}
    schema.pop("$defs", None)
    normalized = {**raw, "status": status}
    evidence = normalized.setdefault("evidence", [])
    if isinstance(evidence, list):
        citations = []
        for item in evidence:
            if not isinstance(item, dict):
                return False
            citation = dict(item)
            if type(citation.get("page")) is int:
                citation["page"] = str(citation["page"])
            if "exact_quote" in citation:
                citation.setdefault("quote", citation.pop("exact_quote"))
            if "schema" not in metric and citation.get("path") == "":
                citation.pop("path")
            citations.append(citation)
        normalized["evidence"] = citations
    coverage = normalized.get("coverage")
    if isinstance(coverage, list):
        entries = []
        for item in coverage:
            if not isinstance(item, dict):
                return False
            entry = dict(item)
            if type(entry.get("page")) is int:
                entry["page"] = str(entry["page"])
            entries.append(entry)
        normalized["coverage"] = entries
    if metric.get("allow_calculation"):
        normalized.setdefault("calculations", [])
    if status != "extracted" and "schema" not in metric:
        normalized.setdefault("unit", metric["unit"])
    return Draft202012Validator(schema, registry=Registry()).is_valid(normalized)


def finite(value):
    if type(value) is float:
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(finite(v) for v in value.values())
    if isinstance(value, list):
        return all(finite(v) for v in value)
    return True


def leaves(value, path=""):
    """Return JSON Pointer paths for every leaf, including empty containers."""
    if isinstance(value, dict) and value:
        for key, child in value.items():
            yield from leaves(child, path + "/" + _escape(key))
    elif isinstance(value, list) and value:
        for i, child in enumerate(value):
            yield from leaves(child, path + "/" + str(i))
    else:
        yield path, value


def _escape(token):
    return token.replace("~", "~0").replace("/", "~1")


CITATION_METADATA_KEY = "x-citation-metadata"


def _resolve_local_ref(schema, root):
    """Resolve a chain of local JSON Pointer ``$ref`` values; leave others as-is."""
    seen = set()
    while isinstance(schema, dict) and isinstance(schema.get("$ref"), str):
        ref = schema["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return schema
        seen.add(ref)
        target = root
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, dict) or token not in target:
                return {}
            target = target[token]
        schema = target
    return schema


def _schema_property(node, name, root):
    properties = node.get("properties")
    if isinstance(properties, dict) and name in properties:
        return properties[name]
    for key in ("allOf", "anyOf", "oneOf"):
        for subschema in node.get(key, ()) or ():
            found = _schema_property(_resolve_local_ref(subschema, root), name, root)
            if found is not None:
                return found
    return None


def _schema_items(node, root):
    items = node.get("items")
    if items is not None:
        return items
    for key in ("allOf", "anyOf", "oneOf"):
        for subschema in node.get(key, ()) or ():
            found = _schema_items(_resolve_local_ref(subschema, root), root)
            if found is not None:
                return found
    return None


def schema_node(schema, path):
    """Return the schema node at a JSON Pointer path, following local references."""
    root = schema
    node = schema
    for token in (part for part in path.split("/") if part):
        token = token.replace("~1", "/").replace("~0", "~")
        node = _resolve_local_ref(node, root)
        if not isinstance(node, dict):
            return None
        if token.isdigit():
            items = _schema_items(node, root)
            if isinstance(items, list):
                index = int(token)
                node = items[index] if index < len(items) else None
            else:
                node = items
        else:
            node = _schema_property(node, token, root)
    return _resolve_local_ref(node, root)


def schema_description(schema, path):
    """Return the description on the schema node for a value path, or an empty string."""
    node = schema_node(schema, path)
    if isinstance(node, dict) and isinstance(node.get("description"), str):
        return node["description"]
    return ""


def has_citation_metadata(schema):
    """True when any schema node marks a field as citation metadata."""
    if isinstance(schema, dict):
        if schema.get(CITATION_METADATA_KEY):
            return True
        return any(has_citation_metadata(child) for child in schema.values())
    if isinstance(schema, list):
        return any(has_citation_metadata(child) for child in schema)
    return False


def citation_metadata_paths(schema, value):
    """Return value paths whose schema marks them as citation metadata.

    ``x-citation-metadata: true`` marks a field that restates the page, quote
    or other citation record of a sibling fact. It belongs to the citation
    contract, not to the set of independently extractable facts, so it needs
    no leaf evidence of its own.
    """
    if not isinstance(schema, dict):
        return set()
    return _citation_paths(schema, value, "", schema)


def _citation_paths(schema, value, path, root):
    if isinstance(schema, dict) and schema.get(CITATION_METADATA_KEY):
        return {path}
    schema = _resolve_local_ref(schema, root)
    if not isinstance(schema, dict):
        return set()
    found = set()
    for subschema in schema.get("allOf", ()):
        found |= _citation_paths(subschema, value, path, root)
    if isinstance(value, dict):
        properties = schema.get("properties")
        if not isinstance(properties, dict):
            properties = {}
        additional = schema.get("additionalProperties")
        for key, child in value.items():
            child_schema = properties.get(key)
            if child_schema is None and isinstance(additional, dict):
                child_schema = additional
            if child_schema is not None:
                found |= _citation_paths(child_schema, child, path + "/" + _escape(key), root)
    elif isinstance(value, list):
        items = schema.get("items")
        if isinstance(items, list):
            for index, child in enumerate(value[: len(items)]):
                found |= _citation_paths(items[index], child, path + "/" + str(index), root)
        elif isinstance(items, dict):
            for index, child in enumerate(value):
                found |= _citation_paths(items, child, path + "/" + str(index), root)
    return found
