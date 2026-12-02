import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from metric_toolkit.agent_tools import DocumentTools
from metric_toolkit.config import ParsingConfig, load_config
from metric_toolkit.documents import ParsedDocument, parse_structured_pdf


class RuntimeRegressions(unittest.TestCase):
    def test_structured_parse_cache_preserves_structure_and_invalidates(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "source.pdf"
            path.write_bytes(b"first")
            config = ParsingConfig(backend="docling", cache_directory=directory)
            original = ParsedDocument({"1": "Debt 42"}, {"tables": [{"value": 42}]})
            with patch(
                "metric_toolkit.documents._convert_structured_pdf", return_value=original
            ) as convert:
                self.assertEqual(parse_structured_pdf(path, config), original)
                self.assertEqual(parse_structured_pdf(path, config), original)
                self.assertEqual(convert.call_count, 1)
                target = next(Path(directory).glob("*.json"))
                data = json.loads(target.read_text(encoding="utf-8"))
                data["structure"]["tables"][0]["value"] = 99
                target.write_text(json.dumps(data), encoding="utf-8")
                self.assertEqual(parse_structured_pdf(path, config), original)
                self.assertEqual(convert.call_count, 2)
                path.write_bytes(b"second")
                self.assertEqual(parse_structured_pdf(path, config), original)
                self.assertEqual(convert.call_count, 3)

    def test_agent_search_uses_configured_strategy_and_paginates(self):
        config = load_config(
            overrides={
                "retrieval": {"strategy": "dense", "max_pages": 2},
                "embedding": {"model": "test-encoder"},
            }
        )
        index = Mock()
        index.rank.return_value = [{"page": str(i), "score": 1.0} for i in range(1, 5)]
        with patch("metric_toolkit.agent_tools.parse_pdf", return_value={"1": "debt"}):
            tools = DocumentTools("source.pdf", config, index_factory=lambda *args: index)
        first = tools.search("debt")
        index.rank.assert_called_once_with("debt", "dense")
        self.assertEqual(first["next_offset"], 2)
        self.assertEqual(len(first["hits"]), 2)
        second = tools.search("debt", offset=first["next_offset"])
        self.assertEqual([item["page"] for item in second["hits"]], ["3", "4"])
        self.assertIsNone(second["next_offset"])
        self.assertEqual(index.rank.call_count, 1)
        tools.search("debt", strategy="lexical", limit=4)
        index.rank.assert_called_with("debt", "lexical")

    def test_agent_chunk_search_exposes_candidate_pool(self):
        config = load_config(overrides={"chunking": {"final_chunks": 1}})
        index = Mock()
        chunks = Mock()
        candidates = [object(), object(), object()]
        chunks.retrieve_candidates.return_value = candidates
        chunks.hit_records.return_value = [{"chunk_id": str(i)} for i in range(3)]
        with patch("metric_toolkit.agent_tools.parse_pdf", return_value={"1": "debt"}):
            tools = DocumentTools("source.pdf", config, index_factory=lambda *args: index)
        tools.chunk_index = chunks
        result = tools.search("debt", index="chunk")
        self.assertEqual(result["total_hits"], 3)
        self.assertEqual(result["next_offset"], 1)
        self.assertEqual(
            tools.search("debt", index="chunk", offset=1, limit=2)["hits"],
            [{"chunk_id": "1"}, {"chunk_id": "2"}],
        )
        chunks.retrieve_candidates.assert_called_once_with("debt", "lexical")
        chunks.hit_records.assert_called_once_with(candidates)


if __name__ == "__main__":
    unittest.main()
