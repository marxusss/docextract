import json
import unittest

from metric_toolkit.config import (
    DecompositionConfig,
    EvaluationConfig,
    ModelConfig,
    ToolkitConfig,
    load_config,
)
from metric_toolkit.decomposition import (
    _merge_value_and_evidence,
    plan_decomposition,
)
from metric_toolkit.extraction import extract_metric
from metric_toolkit.grounding import check_metric


PAGES = {"1": "Alpha 10. Beta 20. Gamma 30. Item A 1. Note fine."}
RECORD = {
    "id": "record",
    "description": "Extract the record.",
    "schema": {
        "type": "object",
        "properties": {
            "alpha": {"type": "number"},
            "beta": {"type": "string"},
            "gamma": {"type": "number"},
            "meta": {
                "type": "object",
                "properties": {"count": {"type": "number"}},
            },
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "amount": {"type": "number"},
                    },
                },
            },
        },
    },
}


def payload(messages):
    return json.loads(messages[1]["content"])


def fake_record_call(messages):
    properties = payload(messages)["metric"]["schema"]["properties"]
    value = {}
    evidence = []
    if "alpha" in properties:
        value["alpha"] = 10
        evidence.append({"page": "1", "quote": "Alpha 10", "path": "/alpha"})
    if "beta" in properties:
        value["beta"] = "Beta"
        evidence.append({"page": "1", "quote": "Beta 20", "path": "/beta"})
    if "gamma" in properties:
        value["gamma"] = 30
        evidence.append({"page": "1", "quote": "Gamma 30", "path": "/gamma"})
    if "meta" in properties:
        value["meta"] = {"count": 1}
        evidence.append({"page": "1", "quote": "Item A 1", "path": "/meta/count"})
    if "items" in properties:
        value["items"] = [{"name": "A", "amount": 1}]
        evidence.extend(
            [
                {"page": "1", "quote": "A", "path": "/items/0/name"},
                {"page": "1", "quote": "Item A 1", "path": "/items/0/amount"},
            ]
        )
    return {"status": "extracted", "value": value, "evidence": evidence}


class DecompositionConfigTests(unittest.TestCase):
    def test_default_is_disabled_and_defaults_are_preserved(self):
        config = ToolkitConfig()
        self.assertFalse(config.decomposition.enabled)
        self.assertEqual(config.decomposition.max_properties_per_request, 12)
        calls = []
        extract_metric(
            {"id": "one", "description": "One", "schema": {"type": "string"}},
            {"1": "Alpha"},
            call=lambda messages: (
                calls.append(messages)
                or {"value": "Alpha", "evidence": [{"page": "1", "quote": "Alpha", "path": ""}]}
            ),
        )
        self.assertEqual(len(calls), 1)

    def test_invalid_chunk_size_and_non_joint_mode_are_rejected(self):
        with self.assertRaises(ValueError):
            DecompositionConfig(max_properties_per_request=0)
        with self.assertRaises(ValueError):
            ToolkitConfig(
                extraction_mode="staged",
                decomposition=DecompositionConfig(enabled=True),
            )

    def test_load_config_accepts_decomposition_section(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(
                json.dumps(
                    {
                        "extraction_mode": "joint",
                        "decomposition": {
                            "enabled": True,
                            "max_properties_per_request": 4,
                        },
                    }
                ),
                encoding="utf-8",
            )
            config = load_config(path)
        self.assertTrue(config.decomposition.enabled)
        self.assertEqual(config.decomposition.max_properties_per_request, 4)


class PlanTests(unittest.TestCase):
    def test_partitions_scalars_and_top_level_arrays(self):
        check_metric(RECORD)
        plan = plan_decomposition(RECORD, 2)
        self.assertIsNotNone(plan)
        names = [group.name for group in plan]
        self.assertEqual(names, ["scalars_0", "scalars_1", "items"])
        self.assertEqual(list(plan[0].properties), ["alpha", "beta"])
        self.assertEqual(list(plan[1].properties), ["gamma", "meta"])
        self.assertEqual(list(plan[2].properties), ["items"])

    def test_nested_arrays_stay_with_their_object(self):
        metric = {
            "id": "nested",
            "description": "Nested object with an array",
            "schema": {
                "type": "object",
                "properties": {
                    "meta": {
                        "type": "object",
                        "properties": {
                            "rows": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {"x": {"type": "number"}},
                                },
                            }
                        },
                    },
                    "other": {"type": "number"},
                },
            },
        }
        plan = plan_decomposition(metric, 12)
        self.assertIsNone(plan)  # one scalar chunk, no top-level array

    def test_any_of_array_is_a_top_level_array(self):
        metric = {
            "id": "nullable-array",
            "description": "Nullable array",
            "schema": {
                "type": "object",
                "properties": {
                    "a": {"type": "string"},
                    "rows": {
                        "anyOf": [
                            {"type": "array", "items": {"type": "number"}},
                            {"type": "null"},
                        ]
                    },
                },
            },
        }
        plan = plan_decomposition(metric, 12)
        self.assertEqual([group.name for group in plan], ["scalars_0", "rows"])

    def test_definition_closure_and_required_are_filtered(self):
        metric = {
            "id": "refs",
            "description": "Schema refs",
            "schema": {
                "$defs": {
                    "Item": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "detail": {"$ref": "#/$defs/Detail"},
                        },
                        "required": ["name"],
                    },
                    "Detail": {"type": "object", "properties": {"x": {"type": "number"}}},
                    "Unused": {"type": "string"},
                },
                "type": "object",
                "properties": {
                    "plain": {"type": "string"},
                    "rows": {"type": "array", "items": {"$ref": "#/$defs/Item"}},
                },
                "required": ["plain", "rows"],
            },
        }
        plan = plan_decomposition(metric, 12)
        scalar_schema = plan[0].metric["schema"]
        array_schema = plan[1].metric["schema"]
        self.assertEqual(scalar_schema.get("required"), ["plain"])
        self.assertEqual(scalar_schema.get("$defs"), {})
        self.assertNotIn("title", scalar_schema)
        self.assertEqual(set(array_schema["required"]), {"rows"})
        self.assertEqual(set(array_schema["$defs"]), {"Item", "Detail"})

    def test_evidence_rules_and_table_bindings_follow_their_property(self):
        metric = {
            "id": "rules",
            "description": "Rules",
            "schema": {
                "type": "object",
                "properties": {
                    "a": {"type": "number"},
                    "b": {"type": "number"},
                    "rows": {"type": "array", "items": {"type": "number"}},
                },
            },
            "evidence_rules": {
                "/a": {"contains_all": ["Alpha"]},
                "/rows/0": {"contains_all": ["Item"]},
            },
            "table_bindings": {
                "/b": {"row": "Beta", "column": "Amount"},
            },
        }
        plan = plan_decomposition(metric, 1)
        self.assertEqual(list(plan[0].metric.get("evidence_rules", {})), ["/a"])
        self.assertNotIn("table_bindings", plan[0].metric)
        self.assertEqual(list(plan[1].metric.get("table_bindings", {})), ["/b"])
        self.assertEqual(list(plan[2].metric.get("evidence_rules", {})), ["/rows/0"])


class ConservativePlanTests(unittest.TestCase):
    def test_non_object_root_and_unsupported_refs_fall_back(self):
        self.assertIsNone(
            plan_decomposition(
                {"id": "x", "description": "x", "schema": {"type": "array", "items": {}}},
                12,
            )
        )
        self.assertIsNone(
            plan_decomposition(
                {
                    "id": "x",
                    "description": "x",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "a": {"type": "string"},
                            "b": {"$ref": "#/properties/a"},
                        },
                    },
                },
                12,
            )
        )


class MergeTests(unittest.TestCase):
    def test_calculation_evidence_indexes_are_rebased(self):
        from metric_toolkit.decomposition import DecompositionGroup

        groups = [
            DecompositionGroup("one", {"a": {}}, {}),
            DecompositionGroup("two", {"b": {}}, {}),
        ]
        results = [
            {
                "status": "extracted",
                "value": {"a": 1},
                "evidence": [{"path": "/a", "page": "1", "quote": "A 1"}],
                "calculations": [
                    {
                        "path": "/a",
                        "operands": [{"value": "1", "evidence_index": 0}],
                        "formula": "a",
                        "decimal_places": None,
                    }
                ],
            },
            {
                "status": "extracted",
                "value": {"b": 2},
                "evidence": [
                    {"path": "/b", "page": "1", "quote": "B 2"},
                    {"path": "/b", "page": "1", "quote": "B 2 again"},
                ],
                "calculations": [
                    {
                        "path": "/b",
                        "operands": [{"value": "2", "evidence_index": 1}],
                        "formula": "a",
                        "decimal_places": None,
                    }
                ],
            },
        ]
        merged = _merge_value_and_evidence(results, groups)
        self.assertEqual(merged["calculations"][0]["operands"][0]["evidence_index"], 0)
        self.assertEqual(merged["calculations"][1]["operands"][0]["evidence_index"], 2)

    def test_conflicting_duplicate_properties_are_reported(self):
        from metric_toolkit.decomposition import DecompositionGroup

        groups = [
            DecompositionGroup("one", {"a": {}}, {}),
            DecompositionGroup("two", {"a": {}}, {}),
        ]
        results = [
            {
                "status": "extracted",
                "value": {"a": 1},
                "evidence": [{"path": "/a", "page": "1", "quote": "A 1"}],
            },
            {
                "status": "extracted",
                "value": {"a": 2},
                "evidence": [{"path": "/a", "page": "1", "quote": "A 2"}],
            },
        ]
        merged = _merge_value_and_evidence(results, groups)
        self.assertEqual(merged["value"], {"a": 1})
        self.assertEqual(merged["conflicts"], ["a"])
        self.assertEqual(merged["failures"], [])


class SinglePropertyNormalizationTests(unittest.TestCase):
    def test_bare_array_for_one_property_group_is_wrapped(self):
        metric = {
            "id": "wrap",
            "description": "Wrap a bare array",
            "schema": {
                "type": "object",
                "properties": {
                    "plain": {"type": "string"},
                    "rows": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"name": {"type": "string"}},
                        },
                    },
                },
            },
        }

        def call(messages):
            properties = payload(messages)["metric"]["schema"]["properties"]
            if "rows" in properties:
                return {
                    "status": "extracted",
                    "value": [{"name": "A"}],
                    "evidence": [{"page": "1", "quote": "A", "path": "/0/name"}],
                }
            return {
                "status": "extracted",
                "value": {"plain": "ok"},
                "evidence": [{"page": "1", "quote": "ok", "path": "/plain"}],
            }

        result = extract_metric(
            metric,
            {"1": "ok A"},
            config=ToolkitConfig(
                extraction=ModelConfig(evidence_retries=0),
                decomposition=DecompositionConfig(enabled=True, max_properties_per_request=12),
            ),
            call=call,
            total_pages=1,
        )
        self.assertEqual(result["status"], "extracted")
        self.assertEqual(result["value"], {"plain": "ok", "rows": [{"name": "A"}]})
        self.assertEqual(
            {item["path"] for item in result["evidence"]},
            {"/plain", "/rows/0/name"},
        )


class DocumentDecompositionTests(unittest.TestCase):
    def test_agent_groups_run_per_document_and_merge(self):
        from unittest.mock import patch

        from metric_toolkit.decomposition import extract_decomposed_document_metric
        from metric_toolkit.config import RetrievalConfig

        config = ToolkitConfig(
            execution="agent",
            retrieval=RetrievalConfig(strategy="lexical"),
            decomposition=DecompositionConfig(enabled=True, max_properties_per_request=2),
        )
        calls = []

        def fake(metric, config, **kwargs):
            calls.append(metric)
            properties = metric["schema"]["properties"]
            value = {}
            evidence = []
            if "alpha" in properties:
                value.update(alpha=10, beta="Beta")
                evidence.extend(
                    [
                        {"page": "1", "quote": "Alpha 10", "path": "/alpha"},
                        {"page": "1", "quote": "Beta 20", "path": "/beta"},
                    ]
                )
            if "gamma" in properties:
                value.update(gamma=30, meta={"count": 1})
                evidence.extend(
                    [
                        {"page": "1", "quote": "Gamma 30", "path": "/gamma"},
                        {"page": "1", "quote": "Item A 1", "path": "/meta/count"},
                    ]
                )
            if "items" in properties:
                value["items"] = [{"name": "A", "amount": 1}]
                evidence.extend(
                    [
                        {"page": "1", "quote": "A", "path": "/items/0/name"},
                        {"page": "1", "quote": "Item A 1", "path": "/items/0/amount"},
                    ]
                )
            return {
                "status": "extracted",
                "value": value,
                "evidence": evidence,
                "usage": {"model_requests": 1, "input_tokens": 5, "output_tokens": 2},
                "pages_searched": ["1"],
                "restricted_scope": False,
            }

        with patch("metric_toolkit.pipeline.extract_document_metric", side_effect=fake):
            result = extract_decomposed_document_metric(RECORD, config, path="doc.pdf")
        self.assertEqual(len(calls), 3)
        self.assertEqual(result["status"], "extracted")
        self.assertEqual(result["verification"], "group_validated")
        self.assertEqual(result["value"]["items"], [{"name": "A", "amount": 1}])
        self.assertEqual(result["decomposition"]["group_count"], 3)
        self.assertEqual(result["usage"]["model_requests"], 3)

    def test_agent_null_required_leaf_marks_review_with_partial_value(self):
        from unittest.mock import patch

        from metric_toolkit.decomposition import extract_decomposed_document_metric
        from metric_toolkit.config import RetrievalConfig

        metric = {
            "id": "agent-nullable-required",
            "description": "Agent nullable required",
            "schema": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "rows": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "label": {"type": "string"},
                                "qty": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                            },
                            "required": ["label", "qty"],
                        },
                    },
                },
                "required": ["name", "note", "rows"],
            },
        }
        config = ToolkitConfig(
            execution="agent",
            retrieval=RetrievalConfig(strategy="lexical"),
            decomposition=DecompositionConfig(enabled=True, max_properties_per_request=2),
        )

        def fake(metric, config, **kwargs):
            properties = metric["schema"]["properties"]
            if "rows" in properties:
                value = {"rows": [{"label": "A", "qty": None}]}
                evidence = [{"page": "1", "quote": "A", "path": "/rows/0/label"}]
            else:
                value = {"name": "ok", "note": None}
                evidence = [{"page": "1", "quote": "ok", "path": "/name"}]
            return {
                "status": "extracted",
                "value": value,
                "evidence": evidence,
                "usage": {"model_requests": 1},
                "pages_searched": ["1"],
            }

        with patch("metric_toolkit.pipeline.extract_document_metric", side_effect=fake):
            result = extract_decomposed_document_metric(metric, config, path="doc.pdf")
        self.assertEqual(result["status"], "review")
        self.assertNotIn("value", result)
        self.assertEqual(result["partial_value"]["name"], "ok")
        self.assertEqual(
            result["decomposition"]["missing_required_leaves"],
            ["/note", "/rows/0/qty"],
        )
        self.assertFalse(result["decomposition"]["complete"])

    def test_agent_decomposition_falls_back_when_review_is_required(self):
        from metric_toolkit.decomposition import extract_decomposed_document_metric
        from metric_toolkit.config import RetrievalConfig

        config = ToolkitConfig(
            execution="agent",
            retrieval=RetrievalConfig(strategy="lexical"),
            decomposition=DecompositionConfig(enabled=True),
        )
        self.assertIsNone(
            extract_decomposed_document_metric(
                RECORD, config, path="doc.pdf", reviewer=lambda _: {}
            )
        )
        standard = ToolkitConfig(decomposition=DecompositionConfig(enabled=True))
        self.assertIsNone(extract_decomposed_document_metric(RECORD, standard, path="doc.pdf"))


class DecomposedExtractionTests(unittest.TestCase):
    def config(self, **changes):
        return ToolkitConfig(
            extraction=ModelConfig(evidence_retries=0),
            decomposition=DecompositionConfig(enabled=True, max_properties_per_request=2),
            **changes,
        )

    def test_merges_values_paths_and_usage(self):
        calls = []

        def call(messages):
            calls.append(payload(messages)["metric"]["schema"]["properties"])
            return fake_record_call(messages)

        result = extract_metric(
            RECORD, PAGES, config=self.config(), call=call, total_pages=1, record_trace=True
        )
        self.assertEqual(result["status"], "extracted")
        self.assertEqual(len(calls), 3)
        self.assertEqual(
            result["value"],
            {
                "alpha": 10,
                "beta": "Beta",
                "gamma": 30,
                "meta": {"count": 1},
                "items": [{"name": "A", "amount": 1}],
            },
        )
        paths = {item["path"] for item in result["evidence"]}
        self.assertEqual(
            paths,
            {
                "/alpha",
                "/beta",
                "/gamma",
                "/meta/count",
                "/items/0/name",
                "/items/0/amount",
            },
        )
        self.assertEqual(result["decomposition"]["group_count"], 3)
        self.assertEqual(result["decomposition"]["requests"], 3)
        self.assertEqual(result["decomposition"]["failed_groups"], [])
        self.assertTrue(result["decomposition"]["complete"])
        self.assertEqual(len(result["model_trace"]), 3)
        self.assertTrue(all("decomposition_group" in item for item in result["model_trace"]))
        self.assertEqual(result["pages_searched"], ["1"])
        self.assertTrue(result["complete_readable_coverage"])

    def test_rejected_group_stays_visible_and_candidate_is_kept(self):
        def call(messages):
            result = fake_record_call(messages)
            properties = payload(messages)["metric"]["schema"]["properties"]
            if "alpha" in properties:
                result["value"]["alpha"] = 999
            return result

        result = extract_metric(
            RECORD,
            PAGES,
            config=self.config(),
            call=call,
            total_pages=1,
            include_candidate=True,
        )
        self.assertEqual(result["status"], "review")
        self.assertNotIn("value", result)
        self.assertNotIn("alpha", result["partial_value"])
        self.assertEqual(result["partial_value"]["gamma"], 30)
        self.assertEqual(result["decomposition"]["failed_groups"], ["scalars_0"])
        self.assertEqual(result["decomposition"]["failed_group_statuses"], {"scalars_0": "review"})
        self.assertFalse(result["decomposition"]["complete"])
        self.assertIn("scalars_0", result["decomposition"]["incomplete_reason"])
        self.assertEqual(result["unverified_candidate_value"]["alpha"], 999)
        self.assertEqual(result["unverified_candidate_value"]["gamma"], 30)

    def test_required_group_failure_rejects_merged_value(self):
        metric = {
            **RECORD,
            "schema": {
                **RECORD["schema"],
                "required": ["alpha", "items"],
            },
        }

        def call(messages):
            result = fake_record_call(messages)
            properties = payload(messages)["metric"]["schema"]["properties"]
            if "alpha" in properties:
                return {
                    "status": "ambiguous",
                    "value": None,
                    "evidence": [],
                }
            return result

        result = extract_metric(metric, PAGES, config=self.config(), call=call, total_pages=1)
        self.assertEqual(result["status"], "review")
        self.assertIn("decomposition incomplete", result["reason"])
        self.assertIn("scalars_0 (ambiguous)", result["reason"])
        self.assertIn("/alpha", result["reason"])
        self.assertEqual(result["decomposition"]["failed_groups"], ["scalars_0"])
        self.assertEqual(result["decomposition"]["missing_required_leaves"], ["/alpha"])

    def test_null_required_leaves_make_an_extracted_merge_review(self):
        metric = {
            "id": "nullable-required",
            "description": "Nullable required leaves",
            "schema": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "rows": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "label": {"type": "string"},
                                "qty": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                            },
                            "required": ["label", "qty"],
                        },
                    },
                },
                "required": ["name", "note", "rows"],
            },
        }

        def call(messages):
            properties = payload(messages)["metric"]["schema"]["properties"]
            if "rows" in properties:
                return {
                    "status": "extracted",
                    "value": {"rows": [{"label": "A", "qty": None}]},
                    "evidence": [{"page": "1", "quote": "A", "path": "/rows/0/label"}],
                }
            return {
                "status": "extracted",
                "value": {"name": "ok", "note": None},
                "evidence": [{"page": "1", "quote": "ok", "path": "/name"}],
            }

        result = extract_metric(
            metric, {"1": "ok A"}, config=self.config(), call=call, total_pages=1
        )
        self.assertEqual(result["status"], "review")
        self.assertNotIn("value", result)
        self.assertEqual(result["partial_value"]["name"], "ok")
        self.assertEqual(result["decomposition"]["failed_groups"], [])
        self.assertEqual(
            result["decomposition"]["missing_required_leaves"],
            ["/note", "/rows/0/qty"],
        )
        self.assertFalse(result["decomposition"]["complete"])
        self.assertIn("/note", result["decomposition"]["incomplete_reason"])
        self.assertIn("/rows/0/qty", result["decomposition"]["incomplete_reason"])

    def test_optional_null_leaves_do_not_make_the_merge_incomplete(self):
        metric = {
            "id": "nullable-optional",
            "description": "Nullable optional leaves",
            "schema": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "rows": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"label": {"type": "string"}},
                            "required": ["label"],
                        },
                    },
                },
                "required": ["name", "rows"],
            },
        }

        def call(messages):
            properties = payload(messages)["metric"]["schema"]["properties"]
            if "rows" in properties:
                return {
                    "status": "extracted",
                    "value": {"rows": [{"label": "A"}]},
                    "evidence": [{"page": "1", "quote": "A", "path": "/rows/0/label"}],
                }
            return {
                "status": "extracted",
                "value": {"name": "ok", "note": None},
                "evidence": [{"page": "1", "quote": "ok", "path": "/name"}],
            }

        result = extract_metric(
            metric, {"1": "ok A"}, config=self.config(), call=call, total_pages=1
        )
        self.assertEqual(result["status"], "extracted")
        self.assertEqual(result["decomposition"]["missing_required_leaves"], [])
        self.assertTrue(result["decomposition"]["complete"])

    def test_semantic_review_runs_once_on_the_merged_candidate(self):
        reviews = []

        def reviewer(messages):
            reviews.append(json.loads(messages[1]["content"]))
            return {"accepted": True, "reason": "checked"}

        config = self.config(evaluation=EvaluationConfig(require_semantic_review=False))
        result = extract_metric(
            RECORD,
            PAGES,
            config=config,
            call=fake_record_call,
            reviewer=reviewer,
            total_pages=1,
        )
        self.assertEqual(result["verification"], "semantic_accepted")
        self.assertEqual(result["review"]["scope"], "complete_document")
        self.assertEqual(len(reviews), 1)
        self.assertEqual(reviews[0]["candidate"]["value"], result["value"])

    def test_required_reviewer_without_reviewer_marks_review(self):
        config = self.config(evaluation=EvaluationConfig(require_semantic_review=True))
        result = extract_metric(RECORD, PAGES, config=config, call=fake_record_call, total_pages=1)
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["reason"], "semantic reviewer required but not configured")

    def test_coverage_units_are_partitioned_and_merged(self):
        units = [
            {
                "id": "alpha_unit",
                "page": "1",
                "text": "Alpha 10",
                "answer_path": "/alpha",
            },
            {
                "id": "gamma_unit",
                "page": "1",
                "text": "Gamma 30",
                "answer_path": "/gamma",
            },
            {
                "id": "doc_unit",
                "page": "1",
                "text": "Note fine",
            },
        ]
        metric = {**RECORD, "coverage_units": units}

        unit_text = {unit["id"]: unit["text"] for unit in units}

        def call(messages):
            result = fake_record_call(messages)
            visible = payload(messages)["metric"].get("coverage_units") or []
            if visible:
                result["coverage"] = [
                    {
                        "unit_id": unit["id"],
                        "status": "cited",
                        "page": "1",
                        "quote": unit_text[unit["id"]],
                    }
                    for unit in visible
                ]
            return result

        result = extract_metric(metric, PAGES, config=self.config(), call=call, total_pages=1)
        self.assertEqual(result["status"], "extracted")
        self.assertEqual(result["source_coverage"]["units"], 3)
        self.assertEqual(result["source_coverage"]["cited"], 3)


if __name__ == "__main__":
    unittest.main()
