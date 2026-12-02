"""Effective configuration must be recorded, loadable and checked against traces."""

import unittest
from unittest.mock import patch

from metric_toolkit.config import (
    AgentConfig,
    RetrievalConfig,
    ToolkitConfig,
    attach_effective_configuration,
    configuration_mismatches,
    effective_configuration,
    load_effective_configuration,
)
from metric_toolkit.contracts import MetricContext, PackedContext
from metric_toolkit.pipeline import extract_prepared_metric


class EffectiveConfigurationTests(unittest.TestCase):
    def test_recording_redacts_endpoints_and_private_cache(self):
        config = ToolkitConfig(
            retrieval=RetrievalConfig(max_pages=24, query_normalization=True),
            agent=AgentConfig(max_search_results=7, max_pages_per_read=5),
        )
        record = effective_configuration(config)
        settings = record["configuration"]
        self.assertEqual(record["version"], 1)
        self.assertEqual(len(record["digest"]), 64)
        self.assertIsNone(settings["parsing"]["cache_directory"])
        for name in ("extraction", "reviewer"):
            self.assertNotIn("base_url", settings[name])
        self.assertNotIn("base_url", settings["decision"])
        self.assertEqual(settings["retrieval"]["max_pages"], 24)
        self.assertTrue(settings["retrieval"]["query_normalization"])
        self.assertEqual(settings["agent"]["max_pages_per_read"], 5)

    def test_record_round_trips_behavior_settings(self):
        config = ToolkitConfig(
            retrieval=RetrievalConfig(strategy="dense", max_pages=24, query_normalization=True),
            agent=AgentConfig(max_search_results=11, max_pages_per_read=3),
        )
        loaded = load_effective_configuration(
            {"effective_configuration": effective_configuration(config)}
        )
        self.assertEqual(loaded.retrieval.strategy, "dense")
        self.assertEqual(loaded.retrieval.max_pages, 24)
        self.assertTrue(loaded.retrieval.query_normalization)
        self.assertEqual(loaded.agent.max_search_results, 11)
        self.assertEqual(loaded.agent.max_pages_per_read, 3)

    def test_digest_mismatch_is_rejected(self):
        record = effective_configuration(ToolkitConfig())
        record["configuration"]["retrieval"]["max_pages"] = 24
        with self.assertRaisesRegex(ValueError, "digest"):
            load_effective_configuration({"effective_configuration": record})

    def test_unknown_version_is_rejected(self):
        record = effective_configuration(ToolkitConfig())
        record["version"] = 2
        with self.assertRaisesRegex(ValueError, "version"):
            load_effective_configuration({"effective_configuration": record})

    def test_agent_all_pages_is_not_a_search_strategy(self):
        with self.assertRaisesRegex(ValueError, "explicit search strategy"):
            ToolkitConfig(execution="agent", retrieval=RetrievalConfig(strategy="all_pages"))


class ConfigurationMismatchTests(unittest.TestCase):
    def result(self, **overrides):
        value = {
            "status": "extracted",
            "pages_searched": ["1", "2", "3"],
            "total_pages": 3,
            "ranked_pages": ["1", "2", "3"],
            "dropped_pages": {},
        }
        value.update(overrides)
        return value

    def test_consistent_all_pages_trace(self):
        config = ToolkitConfig(retrieval=RetrievalConfig(strategy="all_pages"))
        self.assertEqual(configuration_mismatches(config, self.result()), [])

    def test_null_max_pages_with_page_budget_drops_is_a_mismatch(self):
        config = ToolkitConfig(retrieval=RetrievalConfig(strategy="all_pages", max_pages=None))
        result = self.result(
            pages_searched=["1", "2"],
            total_pages=4,
            ranked_pages=["1", "2", "3", "4"],
            dropped_pages={"3": "page_budget", "4": "page_budget"},
        )
        mismatches = configuration_mismatches(config, result)
        self.assertTrue(any("max_pages is null" in item for item in mismatches))
        self.assertTrue(any("page_budget" in item for item in mismatches))

    def test_character_budget_explains_a_subset_without_max_pages(self):
        config = ToolkitConfig(
            retrieval=RetrievalConfig(strategy="lexical", max_pages=None, max_characters=10)
        )
        result = self.result(
            pages_searched=["1", "2"],
            total_pages=4,
            dropped_pages={"3": "character_budget", "4": "character_budget"},
        )
        self.assertEqual(configuration_mismatches(config, result), [])

    def test_declared_max_pages_is_enforced(self):
        config = ToolkitConfig(retrieval=RetrievalConfig(strategy="dense", max_pages=2))
        mismatches = configuration_mismatches(config, self.result())
        self.assertTrue(any("max_pages=2" in item for item in mismatches))


class ResultAttachmentTests(unittest.TestCase):
    def test_extract_prepared_metric_records_effective_configuration(self):
        config = ToolkitConfig(retrieval=RetrievalConfig(strategy="lexical", max_pages=3))
        prepared = MetricContext(
            PackedContext({"1": "a", "2": "b", "3": "c"}, ("1", "2", "3"), {}),
            3,
            preparation_seconds={"index_and_rank": 0.1},
        )
        with patch(
            "metric_toolkit.pipeline.extract_selected_metric",
            return_value={"status": "extracted", "value": "x", "seconds": 0.1},
        ):
            result = extract_prepared_metric(
                {"id": "x", "description": "x", "unit": "units"}, prepared, config
            )
        self.assertEqual(
            result["effective_configuration"]["configuration"]["retrieval"]["max_pages"], 3
        )
        self.assertEqual(result["configuration_mismatches"], [])

    def test_attach_helper_is_idempotent(self):
        config = ToolkitConfig()
        result = {}
        attach_effective_configuration(config, result)
        first = result["effective_configuration"]
        attach_effective_configuration(config, result)
        self.assertIs(result["effective_configuration"], first)


if __name__ == "__main__":
    unittest.main()
