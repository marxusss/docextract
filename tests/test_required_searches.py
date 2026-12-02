import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from metric_toolkit.agent_runtime import missing_required_searches
from metric_toolkit.config import AgentConfig, load_config


class RequiredSearchesTests(unittest.TestCase):
    def test_config_loads_terms_as_a_tuple(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(
                json.dumps({"agent": {"required_searches": ["Capacity", "Equipment output"]}})
            )
            config = load_config(path)
        self.assertEqual(config.agent.required_searches, ("Capacity", "Equipment output"))

    def test_rejects_empty_or_non_string_terms(self):
        with self.assertRaisesRegex(ValueError, "non-empty strings"):
            AgentConfig(required_searches=("",))
        with self.assertRaisesRegex(ValueError, "non-empty strings"):
            AgentConfig(required_searches=("Capacity", 3))

    def test_only_terms_without_a_matching_search_are_reported(self):
        history = {
            ("rated Capacity for the test period", "lexical", "page", 0, 24): 1,
            ("Operating Mode", "lexical", "page", 0, 24): 1,
        }
        self.assertEqual(
            missing_required_searches(history, ("Capacity", "operating mode", "Serial")),
            ["Serial"],
        )

    def test_empty_requirements_are_always_satisfied(self):
        self.assertEqual(missing_required_searches({}, ()), [])
