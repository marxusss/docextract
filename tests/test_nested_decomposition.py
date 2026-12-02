import json
import unittest

from metric_toolkit.config import DecompositionConfig, ModelConfig, ToolkitConfig
from metric_toolkit.decomposition import plan_decomposition
from metric_toolkit.errors import ModelError
from metric_toolkit.extraction import extract_metric


METRIC = {
    "id": "report",
    "description": "Extract report",
    "schema": {
        "type": "object",
        "properties": {
            "details": {
                "type": "object",
                "properties": {
                    "count": {"type": "number"},
                    "rows": {"type": "array", "items": {"type": "number"}},
                },
                "required": ["count", "rows"],
                "additionalProperties": False,
            },
        },
        "required": ["details"],
        "additionalProperties": False,
    },
}


class NestedDecompositionTests(unittest.TestCase):
    def test_required_nested_objects_are_projected_and_merged(self):
        groups = plan_decomposition(METRIC, nested_objects=True)
        self.assertEqual(len(groups), 2)
        self.assertTrue(all(group.nested for group in groups))

        def call(messages):
            schema = json.loads(messages[1]["content"])["metric"]["schema"]
            names = schema["properties"]["details"]["properties"]
            if "count" in names:
                return {
                    "value": {"details": {"count": 2}},
                    "evidence": [{"page": "1", "quote": "Count 2", "path": "/details/count"}],
                }
            return {
                "value": {"details": {"rows": [3]}},
                "evidence": [{"page": "1", "quote": "Row 3", "path": "/details/rows/0"}],
            }

        result = extract_metric(
            METRIC,
            {"1": "Count 2. Row 3."},
            config=ToolkitConfig(
                decomposition=DecompositionConfig(enabled=True, nested_objects=True)
            ),
            call=call,
        )
        self.assertEqual(result["status"], "extracted")
        self.assertEqual(result["value"], {"details": {"count": 2, "rows": [3]}})
        self.assertTrue(result["decomposition"]["complete"])

    def test_optional_nested_objects_are_not_split(self):
        metric = json.loads(json.dumps(METRIC))
        metric["schema"].pop("required")
        self.assertIsNone(plan_decomposition(metric, nested_objects=True))

    def test_single_initial_scalar_group_can_recover_from_length(self):
        metric = {
            "id": "two",
            "description": "Extract two values",
            "schema": {
                "type": "object",
                "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                "required": ["a", "b"],
            },
        }
        calls = []

        def call(messages):
            names = list(json.loads(messages[1]["content"])["metric"]["schema"]["properties"])
            calls.append(names)
            if len(names) > 1:
                raise ModelError("output limit", metadata={"finish_reason": "length"})
            name = names[0]
            value = {"a": 1, "b": 2}[name]
            return {
                "value": {name: value},
                "evidence": [{"page": "1", "quote": f"{name} {value}", "path": "/" + name}],
            }

        result = extract_metric(
            metric,
            {"1": "a 1. b 2."},
            config=ToolkitConfig(
                decomposition=DecompositionConfig(enabled=True, split_on_length=True),
                extraction=ModelConfig(max_output_tokens=1024),
            ),
            call=call,
        )
        self.assertEqual(result["status"], "extracted")
        self.assertEqual(calls, [["a", "b"], ["a"], ["b"]])
        self.assertIn("length_retry", result)

    def test_length_failure_splits_scalars_and_preserves_array(self):
        metric = {
            "id": "report",
            "description": "Extract report",
            "schema": {
                "type": "object",
                "properties": {
                    "a": {"type": "number"},
                    "b": {"type": "number"},
                    "rows": {"type": "array", "items": {"type": "number"}},
                },
                "required": ["a", "b", "rows"],
            },
        }
        calls = []

        def call(messages):
            names = list(json.loads(messages[1]["content"])["metric"]["schema"]["properties"])
            calls.append(names)
            if len(names) > 1:
                raise ModelError("output limit", metadata={"finish_reason": "length"})
            name = names[0]
            value = {"a": 1, "b": 2, "rows": [3]}[name]
            return {
                "value": {name: value},
                "evidence": [
                    {
                        "page": "1",
                        "quote": {"a": "A 1", "b": "B 2", "rows": "Row 3"}[name],
                        "path": "/" + name + ("/0" if name == "rows" else ""),
                    }
                ],
            }

        result = extract_metric(
            metric,
            {"1": "A 1. B 2. Row 3."},
            config=ToolkitConfig(
                decomposition=DecompositionConfig(enabled=True, split_on_length=True),
                extraction=ModelConfig(max_output_tokens=1024),
            ),
            call=call,
        )
        self.assertEqual(result["status"], "extracted")
        self.assertEqual(calls, [["a", "b"], ["a"], ["b"], ["rows"]])
        self.assertEqual(result["value"], {"a": 1, "b": 2, "rows": [3]})
        self.assertIn("length_retry", result["decomposition"]["groups"][0])
