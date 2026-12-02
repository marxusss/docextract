import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from metric_toolkit.config import (
    load_config,
    RetrievalConfig,
    ParsingConfig,
    ChunkConfig,
    ToolkitConfig,
    ModelConfig,
)
from metric_toolkit.context import pack_context
from metric_toolkit.pipeline import prepare_text_metrics, extract_prepared_metric


class ConfigurationTests(unittest.TestCase):
    def test_boolean_controls_reject_truthy_strings_in_direct_construction(self):
        from metric_toolkit.config import AgentConfig, DecisionConfig, EvaluationConfig

        for factory, field in (
            (ModelConfig, "allow_remote"),
            (AgentConfig, "python_execution"),
            (DecisionConfig, "allow_remote"),
            (EvaluationConfig, "require_semantic_review"),
            (ParsingConfig, "ocr_fallback"),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "must be boolean"):
                factory(**{field: "false"})

    def test_text_only_input_does_not_silently_use_page_retrieval(self):
        config = ToolkitConfig(
            parsing=ParsingConfig(backend="docling"),
            retrieval=RetrievalConfig(unit="chunk"),
            chunking=ChunkConfig(tokenizer="test-tokenizer"),
        )
        with self.assertRaisesRegex(ValueError, "requires prepare_structured_metrics"):
            prepare_text_metrics(
                {"1": "text"}, [{"id": "x", "description": "x", "unit": "USD"}], config
            )

    def test_file_and_code_overrides_are_independent(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(
                json.dumps(
                    {
                        "retrieval": {"max_pages": 31, "max_characters": 900},
                        "embedding": {"batch_size": 10},
                    }
                )
            )
            config = load_config(path, overrides={"retrieval": {"max_pages": None}})
        self.assertIsNone(config.retrieval.max_pages)
        self.assertEqual(config.retrieval.max_characters, 900)
        self.assertEqual(config.embedding.batch_size, 10)
        with self.assertRaises(ValueError):
            load_config(overrides={"embedding": {"chunk_characters": 50}})
        self.assertEqual(replace(config.retrieval, max_pages=7).max_pages, 7)
        with self.assertRaises(ValueError):
            load_config(overrides={"retrieval": {"typo": 12}})
        with self.assertRaises(ValueError):
            RetrievalConfig(max_pages=0)

    def test_context_window_reserves_output_tokens(self):
        config = ToolkitConfig(extraction=ModelConfig(context_window=4096, max_output_tokens=512))
        self.assertEqual(config.retrieval.max_input_tokens, 3584)
        with self.assertRaises(ValueError):
            ToolkitConfig(
                retrieval=RetrievalConfig(max_input_tokens=4000),
                extraction=ModelConfig(context_window=4096, max_output_tokens=512),
            )

    def test_context_window_does_not_require_a_client_output_limit(self):
        config = ToolkitConfig(extraction=ModelConfig(context_window=1048576))
        self.assertIsNone(config.extraction.max_output_tokens)
        self.assertIsNone(config.retrieval.max_input_tokens)

    def test_no_implicit_twelve_page_cap(self):
        pages = {str(page): str(page) for page in range(1, 41)}
        packed = pack_context(list(pages), pages)
        self.assertEqual(packed.pages, pages)
        self.assertEqual(packed.dropped, {})

    def test_independent_candidate_page_character_and_token_budgets(self):
        pages = {"1": "long page", "2": "abc", "3": "de", "4": "f"}
        ranking = ["1", "2", "3", "4"]
        packed = pack_context(
            ranking, pages, RetrievalConfig(candidate_limit=3, max_pages=2, max_characters=5)
        )
        self.assertEqual(packed.pages, {"2": "abc", "3": "de"})
        self.assertEqual(packed.dropped, {"1": "character_budget", "4": "candidate_limit"})
        tokens = pack_context(
            ranking,
            pages,
            RetrievalConfig(max_input_tokens=6),
            count_tokens=lambda selected: 2 + sum(map(len, selected.values())),
        )
        self.assertEqual(tokens.pages, {"2": "abc", "4": "f"})
        self.assertEqual(tokens.input_tokens, 6)
        with self.assertRaises(ValueError):
            pack_context(
                ranking, pages, RetrievalConfig(max_input_tokens=1), count_tokens=lambda _: 2
            )

    def test_one_rank_per_metric_and_no_extractor_rerank(self):
        pages = {"1": "Revenue USD 100", "2": "Debt USD 50"}
        metric = {"id": "debt", "description": "Debt", "unit": "USD"}
        queries = []

        class Index:
            def __init__(self, _pages, _config):
                pass

            def rank(self, query):
                queries.append(query)
                return [{"page": "2", "score": 1}, {"page": "1", "score": 0}]

        config = ToolkitConfig(retrieval=RetrievalConfig(max_pages=1))
        contexts = prepare_text_metrics(pages, [metric], config, index_factory=Index)
        result = extract_prepared_metric(
            metric,
            contexts["debt"],
            config,
            call=lambda _: {
                "value": 50,
                "unit": "USD",
                "evidence": [{"page": "2", "quote": pages["2"]}],
            },
        )
        self.assertEqual(result["status"], "extracted")
        self.assertEqual(result["value"], 50)
        self.assertEqual(result["pages_searched"], ["2"])
        self.assertEqual(result["dropped_pages"], {"1": "page_budget"})
        self.assertEqual(len(queries), 1)


if __name__ == "__main__":
    unittest.main()
