import importlib.util
import unittest

from metric_toolkit.config import ChunkConfig, RetrievalConfig, load_config


class RetrievalControlTests(unittest.TestCase):
    def test_default_chunk_limits_are_unbounded(self):
        config = ChunkConfig()
        self.assertIsNone(config.candidate_chunks)
        self.assertIsNone(config.final_chunks)
        self.assertEqual(ChunkConfig(candidate_chunks=20, final_chunks=5).final_chunks, 5)

    def test_invalid_tuning_parameters(self):
        for settings in (
            {"rrf_lexical_weight": 1.1},
            {"rrf_rank_limit": 0},
            {"bm25_k1": 0},
            {"bm25_b": -0.1},
            {"bm25_algorithm": "unknown"},
            {"bm25_tokenization_regex": "["},
            {"bm25_algorithm": "BM25Okapi", "bm25_delta": 0.5},
            {"bm25_algorithm": "BM25L", "bm25_epsilon": 0.25},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                RetrievalConfig(**settings)

    def test_overlap_profile_accepts_existing_native_window_controls(self):
        config = load_config(overrides={"embedding": {"overlap_tokens": 32}})
        self.assertEqual(config.embedding.overlap_tokens, 32)


@unittest.skipUnless(importlib.util.find_spec("haystack"), "install lexical extra")
class NativeHaystackControlTests(unittest.TestCase):
    def test_native_store_receives_configured_bm25_parameters(self):
        from metric_toolkit.lexical import LexicalIndex

        settings = RetrievalConfig(
            bm25_algorithm="BM25Plus", bm25_k1=1.1, bm25_b=0.4, bm25_delta=0.7
        )
        store = LexicalIndex({"1": "debt 42", "2": "revenue 19"}, settings).index
        self.assertEqual(store.bm25_algorithm, "BM25Plus")
        self.assertEqual(store.bm25_parameters, {"k1": 1.1, "b": 0.4, "delta": 0.7})

    def test_fusion_weights_and_rank_depth_change_order(self):
        from metric_toolkit.ranking import reciprocal_rank_fusion

        lexical = [{"page": "1", "score": 2}, {"page": "2", "score": 1}]
        dense = list(reversed(lexical))
        for weights, first in (([0.9, 0.1], "1"), ([0.1, 0.9], "2")):
            result = reciprocal_rank_fusion(lexical, dense, weights=weights)
            self.assertEqual(result[0]["page"], first)
        result = reciprocal_rank_fusion(lexical, dense, rank_limit=1)
        self.assertEqual({hit["page"] for hit in result}, {"1", "2"})

    def test_chunk_retrieval_has_no_implicit_five_chunk_limit(self):
        from metric_toolkit.chunk_retrieval import ChunkIndex, SourceChunk
        from metric_toolkit.documents import ParsedDocument

        pages = {str(i): "debt disclosure " + str(i) for i in range(1, 9)}
        config = load_config(
            overrides={
                "parsing": {"backend": "docling"},
                "retrieval": {"unit": "chunk"},
                "chunking": {"tokenizer": "unused-in-test"},
            }
        )
        chunks = [SourceChunk(page, content, (page,)) for page, content in pages.items()]
        index = ChunkIndex(ParsedDocument(pages, {}), config, chunks=chunks)
        self.assertEqual(len(index.retrieve("debt", "lexical")), 8)


if __name__ == "__main__":
    unittest.main()
