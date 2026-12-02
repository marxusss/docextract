import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import extract
from metric_toolkit.config import load_config


class GenericCliConfigTests(unittest.TestCase):
    def _run_parse_only(self, args):
        output = io.StringIO()
        errors = io.StringIO()
        with TemporaryDirectory() as directory:
            pdf = Path(directory) / args[0]
            pdf.touch()
            with patch("extract.parse_pdf", return_value={"1": "text"}) as parse:
                with redirect_stdout(output), redirect_stderr(errors):
                    self.assertEqual(extract.main([str(pdf), *args[1:]]), 0)
        return parse.call_args.args[1], json.loads(errors.getvalue())

    def test_default_cli_selects_generic_auto_profile(self):
        parsing, log = self._run_parse_only(["document.pdf", "--parse-only"])
        profile = Path(extract.__file__).resolve().parent / "configs" / "generic.json"
        config = load_config(profile)
        self.assertEqual(log["config"], str(profile.resolve()))
        self.assertEqual(config.parsing.device, "auto")
        self.assertEqual(config.parsing.ocr_backend, "auto")
        self.assertEqual(config.embedding.device, "auto")
        self.assertEqual(config.embedding.batch_size, 8)
        self.assertEqual(config.decision.device, "auto")
        self.assertEqual(parsing.device, "auto")

    def test_explicit_config_preserves_cpu_override(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "cpu.json"
            path.write_text(
                json.dumps(
                    {
                        "parsing": {"device": "cpu"},
                        "embedding": {"device": "cpu"},
                        "decision": {"device": "cpu"},
                    }
                ),
                encoding="utf-8",
            )
            config = load_config(path)
            parsing, log = self._run_parse_only(
                ["document.pdf", "--parse-only", "--config", str(path)]
            )
        self.assertEqual(log["config"], str(path.resolve()))
        self.assertEqual(config.parsing.device, "cpu")
        self.assertEqual(config.embedding.device, "cpu")
        self.assertEqual(config.decision.device, "cpu")
        self.assertEqual(parsing.device, "cpu")


if __name__ == "__main__":
    unittest.main()
