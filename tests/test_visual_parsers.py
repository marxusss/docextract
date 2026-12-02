import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from metric_toolkit.config import ParsingConfig, ToolkitConfig, load_config
from metric_toolkit.documents import parse_pdf
from metric_toolkit.visual_parsers import _validate_output, parse_visual_pdf


class VisualParserTests(unittest.TestCase):
    def test_backends_are_opt_in(self):
        self.assertEqual(ParsingConfig().backend, "native")
        for backend in ("paddleocr", "nemotron"):
            with self.subTest(backend=backend):
                config = load_config(overrides={"parsing": {"backend": backend}})
                with patch(
                    "metric_toolkit.visual_parsers.parse_visual_pdf",
                    return_value={"1": "table"},
                ) as parse:
                    self.assertEqual(parse_pdf("document.pdf", config.parsing), {"1": "table"})
                parse.assert_called_once_with("document.pdf", config.parsing)

    def test_unsupported_combinations_fail_explicitly(self):
        parsing = ParsingConfig(backend="nemotron")
        self.assertEqual(ToolkitConfig(parsing=parsing, execution="agent").execution, "agent")
        with self.assertRaisesRegex(ValueError, "full document"):
            ParsingConfig(backend="paddleocr", full_parse_limit=1)

    def test_invalid_physical_page_mapping_is_rejected(self):
        for pages in ({"2": "wrong"}, {"1": None}, {"1": "ok", "2": "extra"}):
            with self.subTest(pages=pages):
                with self.assertRaisesRegex(RuntimeError, "physical page"):
                    _validate_output(pages, 1)

    def test_worker_uses_explicit_local_assets_and_validates_page_count(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            executable = root / "python"
            executable.touch()
            config = ParsingConfig(
                backend="paddleocr",
                visual_python=str(executable),
                visual_model_dir=str(root),
                visual_layout_dir=str(root),
                visual_revision="verified-test-revision",
            )

            def run(command, *, check):
                self.assertTrue(check)
                settings = json.loads(Path(command[-2]).read_text(encoding="utf-8"))
                self.assertEqual(settings["backend"], "paddleocr")
                Path(command[-1]).write_text(
                    json.dumps({"1": "first", "2": "second"}), encoding="utf-8"
                )

            with (
                patch("metric_toolkit.visual_parsers.subprocess.run", side_effect=run),
                patch("metric_toolkit.visual_parsers._page_count", return_value=2),
            ):
                self.assertEqual(
                    parse_visual_pdf(root / "source.pdf", config),
                    {"1": "first", "2": "second"},
                )

    def test_missing_assets_do_not_launch_worker(self):
        with patch("metric_toolkit.visual_parsers.subprocess.run") as run:
            with self.assertRaisesRegex(ValueError, "visual_python"):
                parse_visual_pdf("unused.pdf", ParsingConfig(backend="nemotron"))
        run.assert_not_called()

    def test_agent_reads_configured_visual_parser_not_docling(self):
        from metric_toolkit.agent_tools import DocumentTools

        for backend in ("paddleocr", "nemotron"):
            with self.subTest(backend=backend):
                config = ToolkitConfig(parsing=ParsingConfig(backend=backend), execution="agent")
                with (
                    patch(
                        "metric_toolkit.agent_tools.parse_pdf", return_value={"1": "visual text"}
                    ) as parse,
                    patch("metric_toolkit.agent_tools.parse_structured_pdf") as docling,
                ):
                    tools = DocumentTools(
                        "source.pdf",
                        config,
                        configured_devices=True,
                        index_factory=lambda pages, settings: None,
                    )
                    self.assertEqual(tools.read("1")["text"], "visual text")
                    self.assertEqual(tools.primary_view, backend)
                    parse.assert_called_once_with("source.pdf", config.parsing)
                    docling.assert_not_called()
