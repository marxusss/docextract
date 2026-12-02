import importlib.util
import unittest

from metric_toolkit.chunk_retrieval import build_chunks, chunk_method
from metric_toolkit.config import ChunkConfig, ToolkitConfig
from metric_toolkit.documents import ParsedDocument
from metric_toolkit.haystack_retrieval import fuse_documents


class ChunkUnitTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("transformers"), "install structured-retrieval")
    def test_actual_token_windows_and_source_overlap(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast

        tokens = [f"word{i}" for i in range(12)]
        raw = Tokenizer(
            WordLevel({"[UNK]": 0, **{w: i + 1 for i, w in enumerate(tokens)}}, unk_token="[UNK]")
        )
        raw.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=raw, unk_token="[UNK]", model_max_length=6
        )
        text = " ".join(tokens)
        document = ParsedDocument({"1": text}, {})
        config = ToolkitConfig(chunking=ChunkConfig(method="token", max_tokens=5, split_overlap=2))
        chunks = build_chunks(document, config, tokenizer=tokenizer)
        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0].text.split(), tokens[:5])
        self.assertEqual(chunks[1].text.split()[:2], tokens[3:5])
        for chunk in chunks:
            start, end = chunk.source_span
            self.assertEqual(chunk.text, text[start:end])
            self.assertLessEqual(len(tokenizer(chunk.text)["input_ids"]), 5)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "install structured-retrieval")
    def test_subword_and_word_modes_have_distinct_units(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordPiece
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast

        raw = Tokenizer(
            WordPiece({"[UNK]": 0, "inter": 1, "##national": 2, "profit": 3, "##ability": 4})
        )
        raw.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=raw, unk_token="[UNK]", model_max_length=2
        )
        text = "international profitability"
        document = ParsedDocument({"1": text}, {"cells": []})
        token_config = ToolkitConfig(chunking=ChunkConfig(method="auto", max_tokens=2))
        token_chunks = build_chunks(document, token_config, tokenizer=tokenizer)
        word_config = ToolkitConfig(chunking=ChunkConfig(method="word", max_words=2))
        word_chunks = build_chunks(document, word_config)
        self.assertEqual(len(token_chunks), 2)
        self.assertEqual(len(word_chunks), 1)
        self.assertEqual([chunk.text for chunk in token_chunks], text.split())
        self.assertEqual(word_chunks[0].text, text)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "install structured-retrieval")
    def test_chunks_reserve_actual_encoder_prompt_and_capacity(self):
        from types import SimpleNamespace

        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast

        tokens = ["prefix", *[f"word{i}" for i in range(12)]]
        raw = Tokenizer(
            WordLevel({"[UNK]": 0, **{w: i + 1 for i, w in enumerate(tokens)}}, unk_token="[UNK]")
        )
        raw.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=raw, unk_token="[UNK]", model_max_length=20
        )
        encoder = SimpleNamespace(
            tokenizer=tokenizer, max_seq_length=5, prompts={"document": "prefix "}
        )
        text = " ".join(tokens[1:])
        config = ToolkitConfig(chunking=ChunkConfig(method="token", max_tokens=10, split_overlap=1))
        chunks = build_chunks(ParsedDocument({"1": text}, {}), config, encoder=encoder)
        self.assertEqual(chunks[0].text.split(), tokens[1:5])
        self.assertEqual(chunks[1].text.split()[0], tokens[4])
        for chunk in chunks:
            self.assertLessEqual(len(tokenizer("prefix " + chunk.text)["input_ids"]), 5)
            start, end = chunk.source_span
            self.assertEqual(text[start:end], chunk.text)

    def test_no_implicit_word_fallback(self):
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            build_chunks(ParsedDocument({"1": "some text"}, {}), ToolkitConfig())
        with self.assertRaises(ValueError):
            ChunkConfig(method="word", max_tokens=10)
        with self.assertRaises(ValueError):
            ChunkConfig(method="docling", split_overlap=2)

    def test_auto_method_uses_structure_when_available(self):
        document = ParsedDocument({"1": "text"}, {"schema_name": "DoclingDocument"})
        self.assertEqual(chunk_method(document, ChunkConfig()), "docling")
        self.assertEqual(chunk_method(document, ChunkConfig(split_overlap=2)), "token")

    def test_zero_weight_retriever_is_not_executed(self):
        from unittest.mock import Mock

        from metric_toolkit.config import RetrievalConfig
        from metric_toolkit.haystack_retrieval import configured_rrf

        for weight, active in ((0, "dense"), (1, "lexical")):
            rank = Mock(return_value=[])
            fuse = Mock(return_value=[])
            configured_rrf(RetrievalConfig(rrf_lexical_weight=weight), rank, fuse=fuse)
            rank.assert_called_once_with(active)

    def test_duplicate_chunks_merge_text_and_union_pages(self):
        from metric_toolkit.chunking import SourceChunk, merge_duplicate_chunks

        chunks = [
            SourceChunk("1", "Debt 42", ("1",), ("a",), (0, 7)),
            SourceChunk("2", "Debt  42", ("2",), ("b",), (3, 10)),
            SourceChunk("3", "Other", ("3",), ("c",), (0, 5)),
        ]
        merged = merge_duplicate_chunks(chunks)
        self.assertEqual([chunk.text for chunk in merged], ["Debt 42", "Other"])
        self.assertEqual(merged[0].pages, ("1", "2"))
        self.assertEqual(merged[0].item_refs, ("a", "b"))
        self.assertIsNone(merged[0].source_span)

    def test_zero_weight_candidates_are_excluded(self):
        from haystack import Document

        a = Document(id="a", content="first")
        b = Document(id="b", content="second")
        fused = fuse_documents([a], [b], weights=[1, 0])
        self.assertEqual([d.id for d in fused], ["a"])
        self.assertAlmostEqual(fused[0].score, 1.0)
