"""Resource safety tests; no GPU or model is required."""

import os
import unittest
from dataclasses import replace
from unittest.mock import patch, Mock
from tempfile import TemporaryDirectory

from metric_toolkit.config import ToolkitConfig
from metric_toolkit.agent_tools import DocumentTools
from metric_toolkit.agent_resources import (
    auxiliary_gpu,
    cpu_auxiliary_config,
    describe_policy,
    gpu_inventory,
    isolate_cli_gpu,
)


class ResourceTests(unittest.TestCase):
    def test_auxiliary_gpu_config_is_overridden(self):
        config = ToolkitConfig()
        config = replace(
            config,
            parsing=replace(config.parsing, device="cuda"),
            embedding=replace(config.embedding, device="cuda"),
            decision=replace(config.decision, device="cuda"),
        )
        effective = cpu_auxiliary_config(config)
        self.assertEqual(effective.parsing.device, "cpu")
        self.assertEqual(effective.embedding.device, "cpu")
        self.assertEqual(effective.decision.device, "cpu")
        self.assertEqual(effective.extraction, config.extraction)
        self.assertEqual(effective.decision.precision, config.decision.precision)

    def test_external_decision_server_not_called(self):
        config = ToolkitConfig()
        config = replace(
            config, decision=replace(config.decision, backend="systemone", model="test-only")
        )
        index = Mock()
        with patch("metric_toolkit.agent_tools.parse_pdf", return_value={"1": ""}):
            tools = DocumentTools("unused", config, index_factory=Mock(return_value=index))
        with self.assertRaisesRegex(ValueError, "external decision server disabled"):
            tools.search("test", strategy="decision")
        with self.assertRaisesRegex(ValueError, "external decision server disabled"):
            tools.rerank("test", ["1"])
        index.rank.assert_not_called()
        index.decision_rank.assert_not_called()

    def test_missing_models_not_advertised(self):
        policy = describe_policy(cpu_auxiliary_config(ToolkitConfig()))
        self.assertTrue(policy["strategies"]["lexical"]["available"])
        self.assertFalse(policy["strategies"]["dense"]["available"])
        self.assertFalse(policy["strategies"]["decision"]["available"])

    def test_cli_hides_cuda(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):
            isolate_cli_gpu()
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "-1")

    def test_inventory_reports_physical_vram(self):
        with patch("metric_toolkit.agent_resources.subprocess.run") as run:
            run.return_value.stdout = "0, GPU-test, Test GPU, 32768, 24576, 8192\n"
            result = gpu_inventory()
        self.assertEqual(result["devices"][0]["free_mib"], 8192)
        self.assertEqual(result["devices"][0]["uuid"], "GPU-test")

    def test_explicit_gpu_lease_checks_selected_host_and_restores_environment(self):
        inventory = {"devices": [{"uuid": "GPU-test", "free_mib": 8192}]}
        with (
            TemporaryDirectory() as directory,
            patch("metric_toolkit.agent_resources.gpu_inventory", return_value=inventory),
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}),
        ):
            with auxiliary_gpu("GPU-test", 4096, directory):
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "GPU-test")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0")
            with self.assertRaisesRegex(RuntimeError, "insufficient"):
                with auxiliary_gpu("GPU-test", 16384, directory):
                    self.fail("oversized request")
            with self.assertRaisesRegex(RuntimeError, "not present"):
                with auxiliary_gpu("GPU-other", 4096, directory):
                    self.fail("wrong host")

    def test_inventory_does_not_invent_free_memory(self):
        with patch("metric_toolkit.agent_resources.subprocess.run", side_effect=FileNotFoundError):
            self.assertEqual(gpu_inventory()["status"], "unavailable")
