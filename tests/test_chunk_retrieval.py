import importlib.util
import unittest

from metric_toolkit.chunk_retrieval import ChunkIndex, SourceChunk, docling_chunks, haystack_chunks
from metric_toolkit.config import load_config
from metric_toolkit.documents import ParsedDocument


HAS_HAYSTACK = importlib.util.find_spec("haystack") is not None
HAS_DOCLING = importlib.util.find_spec("docling_core") is not None


class FakeEncoder:
    class Tokenizer:
        is_fast = True

        def __call__(self, text, **kwargs):
            return {"input_ids": text.split()}

    tokenizer = Tokenizer()
    max_seq_length = 128

    def encode_document(self, texts, **kwargs):
        return [[1.0, 0.0] if "debt" in text.lower() else [0.0, 1.0] for text in texts]

    def encode_query(self, texts, **kwargs):
        return [[1.0, 0.0] if "debt" in text.lower() else [0.0, 1.0] for text in texts]


@unittest.skipUnless(HAS_HAYSTACK, "install structured-retrieval")
class HaystackTests(unittest.TestCase):
    def setUp(self):
        self.doc = ParsedDocument(
            {"1": "Supplier", "2": "Debt 42\nUNSELECTED SECRET", "3": "Other"}, {}
        )
        self.chunks = [
            SourceChunk("intro", "Supplier Acme", ("1",)),
            SourceChunk("debt", "Debt 42", ("2",)),
            SourceChunk("other", "Other notes", ("3",)),
        ]

    def config(self, **settings):
        return load_config(
            overrides={
                "parsing": {"backend": "docling"},
                "retrieval": {"unit": "chunk"},
                "chunking": {
                    "tokenizer": "unused-in-test",
                    "candidate_chunks": 3,
                    "final_chunks": 1,
                    **settings,
                },
            }
        )

    def test_real_bm25_and_rrf(self):
        index = ChunkIndex(self.doc, self.config(), chunks=self.chunks, encoder=FakeEncoder())
        self.assertEqual(index.rank("debt", "lexical")[0]["page"], "2")
        self.assertEqual(index.rank("debt", "dense")[0]["page"], "2")
        self.assertEqual(index.rank("debt", "rrf")[0]["page"], "2")
        self.assertEqual(index.last_hits["rrf"][0]["chunk_id"], "debt")

    def test_page_and_chunk_retrieval_agree_on_identical_units(self):
        from metric_toolkit.ranking import DocumentIndex

        pages = {"1": "Supplier Acme", "2": "Debt 42", "3": "Other notes"}
        document = ParsedDocument(pages, {})
        index = ChunkIndex(
            document, self.config(final_chunks=3), chunks=self.chunks, encoder=FakeEncoder()
        )
        page_index = DocumentIndex(pages, encoder=FakeEncoder())
        for strategy in ("lexical", "dense", "rrf"):
            self.assertEqual(
                page_index.rank("debt", strategy)[0]["page"],
                index.rank("debt", strategy)[0]["page"],
            )
            self.assertEqual(
                page_index.rank("debt", strategy)[0]["score"],
                index.rank("debt", strategy)[0]["score"],
            )

    def test_pinned_preamble_and_reranker(self):
        index = ChunkIndex(
            self.doc,
            self.config(final_chunks=2, preamble_chunks=1),
            chunks=self.chunks,
            encoder=FakeEncoder(),
            predictor=lambda pairs: [float("debt" in t.lower()) for _, t in pairs],
        )
        hits = index.retrieve("debt", "rrf_decision")
        self.assertEqual([hit.id for hit in hits], ["intro", "debt"])
        result = index.rank("debt", "rrf_decision")
        self.assertEqual([h["page"] for h in result], ["2", "1", "3"])

    def test_budget_counts_physical_pages_not_chunk_ids(self):
        from metric_toolkit.chunk_context import pack_chunks
        from dataclasses import replace

        config = self.config(final_chunks=3)
        index = ChunkIndex(
            self.doc,
            config,
            chunks=[
                SourceChunk("a", "Debt 42", ("2",)),
                SourceChunk("b", "Debt note", ("2",)),
                SourceChunk("c", "Cross-page", ("2", "3")),
            ],
        )
        settings = replace(config.retrieval, max_pages=1)
        packed, sources = pack_chunks(index.documents, settings)
        self.assertEqual(list(packed.pages), ["1", "2"])
        self.assertEqual(list(sources), ["1", "2"])
        self.assertEqual(packed.dropped, {"3": "page_budget"})

    def test_fully_covered_source_intervals_do_not_consume_context_budget(self):
        from metric_toolkit.chunk_context import pack_chunks

        text = "Debt 42 and Revenue 80"
        document = ParsedDocument({"1": text, "2": "Debt 42"}, {})
        index = ChunkIndex(
            document,
            self.config(final_chunks=3),
            chunks=[
                SourceChunk("whole", text, ("1",), (), (0, len(text))),
                SourceChunk("contained", "Debt 42", ("1",), (), (0, 7)),
                SourceChunk("other_page", "Debt 42", ("2",), (), (0, 7)),
            ],
        )
        packed, sources = pack_chunks(index.documents, index.config.retrieval)
        self.assertEqual(list(packed.pages), ["1", "3"])
        self.assertEqual(packed.dropped, {"2": "redundant_context"})
        self.assertEqual(list(sources), ["1", "3"])

    def test_neighbor_chunks_are_explicit_and_bounded(self):
        index = ChunkIndex(
            self.doc,
            self.config(final_chunks=2, neighbor_chunks=1),
            chunks=self.chunks,
        )
        hits = index.retrieve("debt", "lexical")
        self.assertEqual([h.id for h in hits], ["debt", self.chunks[0].id])
        self.assertEqual(len(hits), 2)

    def test_multipage_provenance(self):
        index = ChunkIndex(
            self.doc,
            self.config(),
            chunks=[
                SourceChunk("cross-page", "Debt 42", ("1", "2"), ("#/texts/0",)),
            ],
        )
        self.assertEqual([h["page"] for h in index.rank("debt")], ["1", "2"])

    def test_existing_pipeline_accepts_chunk_ranker(self):
        from metric_toolkit.pipeline import prepare_structured_metrics

        config = self.config()
        result = prepare_structured_metrics(
            self.doc,
            [{"id": "debt", "description": "Debt", "unit": "USD"}],
            config,
            index_factory=lambda pages, cfg: ChunkIndex(self.doc, cfg, chunks=self.chunks),
        )
        prepared = result["debt"]
        self.assertEqual(prepared.context.pages, {"1": "Debt 42"})
        from metric_toolkit.pipeline import extract_prepared_metric

        def call(messages):
            self.assertNotIn("UNSELECTED SECRET", str(messages))
            self.assertIn("chunk IDs", str(messages))
            return {"value": 42, "unit": "USD", "evidence": [{"page": "1", "quote": "Debt 42"}]}

        extracted = extract_prepared_metric(
            {"id": "debt", "description": "Debt", "unit": "USD"}, prepared, config, call=call
        )
        self.assertEqual(extracted["status"], "extracted")
        self.assertEqual(extracted["evidence"][0]["page"], "2")
        self.assertEqual(extracted["evidence"][0]["chunk_id"], "debt")
        self.assertFalse(extracted["complete_readable_coverage"])


@unittest.skipUnless(HAS_DOCLING, "install structured-retrieval")
class DoclingTests(unittest.TestCase):
    def test_real_tokenizer_overflow_for_dense_and_query_pair(self):
        from metric_toolkit.passages import token_windows
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast

        words = "alpha beta gamma delta epsilon zeta eta theta".split()
        vocab = {word: i + 1 for i, word in enumerate(words)}
        vocab["[UNK]"] = 0
        raw = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        raw.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=raw, unk_token="[UNK]", model_max_length=4
        )
        text = " ".join(words)
        for query in (None, "alpha"):
            windows = token_windows(tokenizer, text, 4, query=query)
            self.assertGreater(len(windows), 1)
            self.assertEqual(" ".join(windows), text)
            for window in windows:
                args = (window,) if query is None else (query, window)
                self.assertLessEqual(len(tokenizer(*args)["input_ids"]), 4)
        self.assertEqual(
            token_windows(tokenizer, text, 4, overlap_tokens=2),
            ["alpha beta gamma delta", "gamma delta epsilon zeta", "epsilon zeta eta theta"],
        )
        self.assertEqual(
            token_windows(tokenizer, text, 4, query="alpha", overlap_tokens=1)[1],
            "gamma delta epsilon",
        )
        with self.assertRaises(ValueError):
            token_windows(tokenizer, text, 4, query="alpha", overlap_tokens=3)
        with self.assertRaises(ValueError):
            token_windows(tokenizer, text, 4, query="alpha beta gamma delta")

        prefixed = token_windows(tokenizer, text, 4, prefix="alpha ")
        self.assertEqual(" ".join(prefixed), text)
        for window in prefixed:
            self.assertLessEqual(len(tokenizer("alpha " + window)["input_ids"]), 4)

    def test_chat_template_counts_tokens_not_encoding_fields(self):
        from unittest.mock import patch
        from metric_toolkit.context import model_token_counter
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast

        words = "alpha beta gamma delta epsilon".split()
        raw = Tokenizer(
            WordLevel({"[UNK]": 0, **{w: i + 1 for i, w in enumerate(words)}}, unk_token="[UNK]")
        )
        raw.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]")
        tokenizer.chat_template = (
            "{% for message in messages %}{{ message['content'] }} {% endfor %}"
        )
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer):
            counter = model_token_counter("offline-chat-counter-test")
        self.assertEqual(counter([{"role": "user", "content": " ".join(words)}]), 5)

    def test_native_chunker_with_offline_tokenizer(self):
        from docling_core.types.doc import (
            BoundingBox,
            DocItemLabel,
            DoclingDocument,
            ProvenanceItem,
        )
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast

        native = DoclingDocument(name="example")
        text = "Debt is 42"
        native.add_text(
            label=DocItemLabel.TEXT,
            text=text,
            prov=ProvenanceItem(
                page_no=1,
                bbox=BoundingBox(l=0, t=10, r=100, b=0),
                charspan=(0, len(text)),
            ),
        )
        raw = Tokenizer(WordLevel({"[UNK]": 0, "Debt": 1, "is": 2, "42": 3}, unk_token="[UNK]"))
        raw.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=raw, unk_token="[UNK]", model_max_length=32
        )
        result = docling_chunks(ParsedDocument({"1": text}, native.export_to_dict()), tokenizer, 32)
        self.assertTrue(result)
        self.assertEqual(result[0].pages, ("1",))
        self.assertIn("Debt", result[0].text)
        self.assertTrue(result[0].item_refs)

    def test_long_section_header_is_emitted_as_text(self):
        from docling_core.types.doc import (
            BoundingBox,
            DocItemLabel,
            DoclingDocument,
            ProvenanceItem,
        )
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast

        native = DoclingDocument(name="misclassified-heading")
        heading = " ".join(f"term{index}" for index in range(40))
        body = "Debt is 42"
        for text, label in ((heading, DocItemLabel.SECTION_HEADER), (body, DocItemLabel.TEXT)):
            native.add_text(
                label=label,
                text=text,
                prov=ProvenanceItem(
                    page_no=1,
                    bbox=BoundingBox(l=0, t=10, r=100, b=0),
                    charspan=(0, len(text)),
                ),
            )
        raw = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        raw.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=raw, unk_token="[UNK]", model_max_length=16
        )
        chunks = docling_chunks(
            ParsedDocument({"1": heading + "\n" + body}, native.export_to_dict()),
            tokenizer,
            16,
        )
        joined = " ".join(" ".join(chunk.text.split()) for chunk in chunks)
        self.assertIn(heading, joined)
        self.assertTrue(all(chunk.pages == ("1",) for chunk in chunks))

    def test_placeholder_pages_do_not_become_chunks(self):
        from metric_toolkit.chunking import build_chunks
        from metric_toolkit.config import ChunkConfig, ToolkitConfig
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast

        raw = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        raw.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=raw, unk_token="[UNK]", model_max_length=16
        )
        document = ParsedDocument({"1": "<!-- image -->", "2": "Debt 42"}, {})
        chunks = build_chunks(
            document,
            ToolkitConfig(chunking=ChunkConfig(method="token", max_tokens=16)),
            tokenizer=tokenizer,
        )
        self.assertTrue(chunks)
        self.assertTrue(all(chunk.pages == ("2",) for chunk in chunks))

    def test_page_missing_from_structure_still_gets_chunks(self):
        from docling_core.types.doc import (
            BoundingBox,
            DocItemLabel,
            DoclingDocument,
            ProvenanceItem,
        )
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast

        native = DoclingDocument(name="missing-page")
        text = "Debt is 42"
        native.add_text(
            label=DocItemLabel.TEXT,
            text=text,
            prov=ProvenanceItem(
                page_no=1,
                bbox=BoundingBox(l=0, t=10, r=100, b=0),
                charspan=(0, len(text)),
            ),
        )
        raw = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        raw.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=raw, unk_token="[UNK]", model_max_length=16
        )
        chunks = docling_chunks(
            ParsedDocument(
                {"1": text, "2": "Page two has requirements and definitions."},
                native.export_to_dict(),
            ),
            tokenizer,
            16,
        )
        page_two = [chunk for chunk in chunks if chunk.pages == ("2",)]
        self.assertTrue(page_two)
        self.assertIn("requirements", " ".join(chunk.text for chunk in page_two))

    def test_native_table_provenance_survives_chunking(self):
        from docling_core.types.doc import (
            BoundingBox,
            DoclingDocument,
            ProvenanceItem,
            TableCell,
            TableData,
        )
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast

        native = DoclingDocument(name="financial-table")
        labels = ["Metric", "2025", "Debt", "42"]
        cells = [
            TableCell(
                text=label,
                row_span=1,
                col_span=1,
                start_row_offset_idx=i // 2,
                end_row_offset_idx=i // 2 + 1,
                start_col_offset_idx=i % 2,
                end_col_offset_idx=i % 2 + 1,
                column_header=i < 2,
                row_header=i == 2,
                bbox=BoundingBox(l=i % 2 * 50, t=20, r=i % 2 * 50 + 50, b=10),
            )
            for i, label in enumerate(labels)
        ]
        table = native.add_table(
            data=TableData(num_rows=2, num_cols=2, table_cells=cells),
            prov=ProvenanceItem(
                page_no=1,
                bbox=BoundingBox(l=0, t=20, r=100, b=0),
                charspan=(0, 0),
            ),
        )
        raw = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        raw.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=raw, unk_token="[UNK]", model_max_length=128
        )
        structure = native.export_to_dict()
        parsed = ParsedDocument({"1": native.export_to_markdown()}, structure)
        from metric_toolkit.chunk_retrieval import build_chunks
        from metric_toolkit.config import ChunkConfig, ToolkitConfig

        chunks = build_chunks(
            parsed,
            ToolkitConfig(chunking=ChunkConfig(method="auto", max_tokens=128)),
            tokenizer=tokenizer,
        )
        self.assertTrue(any(table.self_ref in c.item_refs and c.pages == ("1",) for c in chunks))
        restored = DoclingDocument.model_validate(structure)
        cell = restored.tables[0].data.grid[1][1]
        self.assertEqual(cell.text, "42")
        self.assertEqual(cell.bbox, cells[3].bbox)
        self.assertEqual(restored.tables[0].prov[0].page_no, 1)


class ConfigTests(unittest.TestCase):
    def test_haystack_chunks_preserve_page_and_overlap(self):
        from metric_toolkit.config import ChunkConfig
        from metric_toolkit.documents import ParsedDocument

        document = ParsedDocument(
            {"1": " ".join(f"word{i}" for i in range(200)), "2": "tail " * 40}, {}
        )
        chunks = haystack_chunks(
            document, ChunkConfig(method="word", max_words=50, split_overlap=10)
        )
        self.assertTrue(chunks)
        self.assertTrue(all(c.pages for c in chunks))
        self.assertTrue(all(c.pages[0] in {"1", "2"} for c in chunks))
        self.assertTrue(any(c.pages == ("1",) for c in chunks))
        self.assertTrue(any(c.pages == ("2",) for c in chunks))
        first, second = [c for c in chunks if c.pages == ("1",)][:2]
        self.assertEqual(first.text.split()[-10:], second.text.split()[:10])
        self.assertEqual(
            first.source_span[1] - second.source_span[0],
            len(" ".join(first.text.split()[-10:]) + " "),
        )

    def test_chunk_mode_uses_haystack_without_docling(self):
        config = load_config(
            overrides={
                "retrieval": {"unit": "chunk"},
                "chunking": {"max_tokens": 256, "split_overlap": 32},
            }
        )
        self.assertEqual(config.retrieval.unit, "chunk")
        self.assertEqual(config.chunking.split_overlap, 32)
        defaulted = load_config(
            overrides={"retrieval": {"unit": "chunk"}, "chunking": {"max_tokens": None}}
        )
        self.assertIsNone(defaulted.chunking.max_tokens)


class ChunkCitationTests(unittest.TestCase):
    def test_ambiguous_page_never_counts_as_valid_citation(self):
        from metric_toolkit.chunk_context import extract_chunks

        metric = {"id": "debt", "description": "Debt", "unit": "USD"}
        texts = {"1": "Debt 42"}
        sources = {"1": {"chunk_id": "a", "pages": ["1", "2"], "item_refs": []}}
        result = extract_chunks(
            metric,
            texts,
            sources,
            {"1": "Debt 42", "2": "Debt 42"},
            call=lambda _: {
                "value": 42,
                "unit": "USD",
                "evidence": [{"page": "1", "quote": "Debt 42"}],
            },
        )
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["evidence"], [])
        self.assertEqual(result["unresolved_chunk_citations"][0]["matching_pages"], ["1", "2"])
        absent = extract_chunks(
            metric,
            texts,
            sources,
            {"1": "Debt 42", "2": "Debt 42"},
            call=lambda _: {"status": "not_found", "value": None, "evidence": []},
        )
        self.assertEqual(absent["status"], "ambiguous")
