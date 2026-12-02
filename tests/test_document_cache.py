import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import replace

from metric_toolkit.config import ParsingConfig
from metric_toolkit.document_cache import cached_pages


class DocumentCacheTests(unittest.TestCase):
    def test_reuse_and_invalidation_by_content_options_and_subset(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.pdf"
            path.write_bytes(b"first revision")
            cfg = ParsingConfig(backend="native", cache_directory=directory)
            calls = []

            def load():
                calls.append(1)
                return {"1": "content"}

            self.assertEqual(cached_pages(path, cfg, load), {"1": "content"})
            self.assertEqual(cached_pages(path, cfg, load), {"1": "content"})
            self.assertEqual(len(calls), 1)
            path.write_bytes(b"second revision")
            cached_pages(path, cfg, load)
            cached_pages(path, replace(cfg, table_structure=False), load)
            cached_pages(path, cfg, load, subset=["1"])
            self.assertEqual(len(calls), 4)

    def test_corrupt_cache_rebuilds_and_failed_parse_is_not_cached(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.pdf"
            path.write_bytes(b"input")
            cfg = ParsingConfig(backend="native", cache_directory=directory)

            def fail():
                raise RuntimeError("parse failed")

            with self.assertRaises(RuntimeError):
                cached_pages(path, cfg, fail)
            self.assertFalse(list(Path(directory).glob("*.json")))
            cached_pages(path, cfg, lambda: {"1": "original"})
            target = next(Path(directory).glob("*.json"))
            target.write_text("{broken", encoding="utf-8")
            self.assertEqual(cached_pages(path, cfg, lambda: {"1": "rebuilt"}), {"1": "rebuilt"})

    def test_valid_json_with_missing_tail_is_reparsed(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.pdf"
            path.write_bytes(b"input")
            cfg = ParsingConfig(backend="native", cache_directory=directory)
            pages = {"1": "first", "2": "second"}
            cached_pages(path, cfg, lambda: pages)
            target = next(Path(directory).glob("*.json"))
            data = json.loads(target.read_text(encoding="utf-8"))
            del data["pages"]["2"]
            target.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(cached_pages(path, cfg, lambda: pages), pages)
