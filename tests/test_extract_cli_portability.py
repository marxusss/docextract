import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import extract


class ExtractCliPortabilityTests(unittest.TestCase):
    def test_folder_preserves_relative_document_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a").mkdir()
            (root / "b").mkdir()
            for path in (root / "a" / "report.pdf", root / "b" / "report.PDF"):
                path.touch()
            (root / "ignore.txt").touch()
            self.assertEqual(
                [name for name, _ in extract.input_documents(root)],
                ["a/report.pdf", "b/report.PDF"],
            )

    def test_prompt_and_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            schema = Path(directory) / "schema.json"
            schema.write_text(json.dumps({"type": "number"}), encoding="utf-8")
            args = argparse.Namespace(metrics=None, prompt="Find debt", schema=schema)
            self.assertEqual(
                extract.metric_definitions(args),
                [{"id": "result", "description": "Find debt", "schema": {"type": "number"}}],
            )
            args.schema = None
            self.assertEqual(extract.metric_definitions(args)[0]["schema"], {"type": "string"})

    def test_folder_uses_existing_pipeline_and_keeps_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "good.pdf").touch()
            (root / "bad.pdf").touch()
            output = root / "output.json"
            with (
                patch.object(extract, "prepare_pdf_metrics") as prepare,
                patch.object(extract, "extract_prepared_metric") as run,
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                prepare.side_effect = [RuntimeError("document failure"), {"result": None}]
                run.return_value = {"status": "extracted", "value": "example"}
                code = extract.main([str(root), "--prompt", "Find debt", "--output", str(output)])
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(code, 1)
            self.assertEqual(prepare.call_count, 2)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(result["documents"]["good.pdf"]["result"]["value"], "example")
            self.assertIn("bad.pdf", result["document_errors"])

    def test_independent_public_components(self):
        from metric_toolkit.config import RetrievalConfig
        from metric_toolkit.context import pack_context
        from metric_toolkit.extraction import validate_citation
        from metric_toolkit.lexical import LexicalIndex

        pages = {"1": "Revenue 100", "2": "Debt 50"}
        ranking = LexicalIndex(pages).rank("Debt")
        packed = pack_context(ranking, pages, RetrievalConfig(max_pages=1))
        self.assertEqual(list(packed.pages), ["2"])
        self.assertEqual(
            validate_citation({"page": "2", "quote": "Debt 50"}, pages),
            {"page": "2", "quote": "Debt 50"},
        )
