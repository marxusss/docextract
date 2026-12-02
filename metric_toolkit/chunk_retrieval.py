"""Rank existing source chunks using Haystack and optional reranking."""

import math

from .config import requires_dense
from .query import interleave_rankings, prepare_query
from .chunking import (
    SourceChunk as SourceChunk,
    build_chunks,
    chunk_method as chunk_method,
    docling_chunks as docling_chunks,
    haystack_chunks as haystack_chunks,
    source_regions as source_regions,
)

from .haystack_retrieval import (
    document_store,
    lexical_documents,
    embed_documents,
    dense_documents,
    fuse_documents,
    configured_rrf,
)


def chunk_encoder(config, strategy, encoder=None):
    if encoder is not None or config.chunking.method == "word":
        return encoder
    if requires_dense(strategy, config.retrieval.rrf_lexical_weight) and config.embedding.model:
        from .dense import load_encoder

        return load_encoder(config.embedding)
    return None


def rank_source_pages(documents):
    """Project chunk hits to source page IDs for coarse retrieval diagnostics only."""
    seen, result = set(), []
    for document in documents:
        for page in document.meta["pages"]:
            if page not in seen:
                result.append({"page": page, "score": document.score, "chunk_id": document.id})
                seen.add(page)
    return result


class ChunkIndex:
    """Replaceable retrieval component; actual Haystack BM25, dense and RRF."""

    retrieval_unit = "chunk"

    def __init__(self, document, config, *, encoder=None, predictor=None, chunks=None):
        from haystack import Document

        self.config = config
        self.encoder, self.predictor = encoder, predictor
        self.pages = document.pages
        self.build_seconds = {}
        self.last_hits = {}
        self.last_candidates = {}
        if chunks is None:
            self.encoder = chunk_encoder(config, config.retrieval.strategy, encoder)
            chunks = build_chunks(document, config, encoder=self.encoder)
        self.chunks = list(chunks)
        if not self.chunks:
            raise ValueError("no readable source chunks")
        if len({c.id for c in self.chunks}) != len(self.chunks):
            raise ValueError("duplicate chunk IDs")
        if any(not c.pages or not set(c.pages) <= self.pages.keys() for c in self.chunks):
            raise ValueError("invalid chunk provenance")
        self.documents = [
            Document(
                id=c.id,
                content=c.text,
                meta={
                    "pages": list(c.pages),
                    "item_refs": list(c.item_refs),
                    "source_id": "document",
                    "split_id": position,
                    "source_span": c.source_span,
                },
            )
            for position, c in enumerate(self.chunks)
        ]
        self.store = document_store(self.documents, config.retrieval)
        self.embedded = False

    def _lexical(self, query):
        return lexical_documents(
            self.store, query, self.config.chunking.candidate_chunks or len(self.documents)
        )

    def _dense(self, query):
        from .dense import load_encoder

        if self.encoder is None:
            self.encoder = load_encoder(self.config.embedding)
        if not self.embedded:
            embed_documents(
                self.store, self.documents, self.encoder, self.config.embedding.batch_size
            )
            self.embedded = True
        return dense_documents(
            self.store,
            query,
            self.encoder,
            self.config.chunking.candidate_chunks or len(self.documents),
        )

    def _rerank(self, query, documents):
        from dataclasses import replace
        from .typed_decision import load_predictor

        if self.predictor is None:
            self.predictor = load_predictor(self.config.decision)
        scores = list(self.predictor([(query, d.content) for d in documents]))
        if len(scores) != len(documents) or any(not math.isfinite(float(s)) for s in scores):
            raise ValueError("invalid reranker scores")
        return sorted(
            [replace(d, score=float(s)) for d, s in zip(documents, scores)],
            key=lambda d: -d.score,
        )

    def retrieve_candidates(self, query, strategy=None, *, rankings=None):
        """Return ranked chunks at candidate depth, before final context selection."""
        strategy = strategy or self.config.retrieval.strategy
        query = prepare_query(query, self.config.retrieval)
        settings = self.config.chunking
        if strategy in {"lexical", "bm25_decision"}:
            documents = self._lexical(query)
        elif strategy == "dense":
            documents = self._dense(query)
        elif strategy in {"rrf", "rrf_decision"}:

            def rank(name):
                if rankings is not None and name in rankings:
                    return rankings[name]
                return self._lexical(query) if name == "lexical" else self._dense(query)

            documents = configured_rrf(
                self.config.retrieval, rank, fuse=fuse_documents, top_k=settings.candidate_chunks
            )
        elif strategy == "decision":
            documents = self.documents
        else:
            raise ValueError("unsupported chunk strategy: " + strategy)
        if strategy in {"bm25_decision", "rrf_decision"}:
            documents = documents[: self.config.retrieval.rerank_pool_limit]
        if strategy in {"decision", "bm25_decision", "rrf_decision"}:
            documents = self._rerank(query, documents)
        self.last_candidates[strategy] = documents
        return documents

    @staticmethod
    def hit_records(documents):
        return [
            {
                "chunk_id": d.id,
                "pages": d.meta["pages"],
                "item_refs": d.meta["item_refs"],
                "score": d.score,
            }
            for d in documents
        ]

    def retrieve(self, query, strategy=None):
        """Return the final context chunks with chunk IDs and source provenance."""
        strategy = strategy or self.config.retrieval.strategy
        documents = self.retrieve_candidates(query, strategy)
        return self.select_ranked(documents, strategy)

    def retrieve_queries(self, queries, strategy=None):
        """Combine independent query rankings before final context selection."""
        strategy = strategy or self.config.retrieval.strategy
        rankings = [self.retrieve_candidates(query, strategy) for query in queries]
        if self.config.retrieval.schema_query_mode == "balanced_fields":
            documents = interleave_rankings(rankings, key=lambda document: document.id)
        else:
            documents = fuse_documents(
                *rankings,
                k=self.config.retrieval.rrf_k,
                rank_limit=self.config.retrieval.rrf_rank_limit,
            )
        return self.select_ranked(documents, strategy)

    def select_ranked(self, documents, strategy):
        self.last_candidates[strategy] = documents
        settings = self.config.chunking
        pinned = self.documents[: settings.preamble_chunks]
        selected = list(pinned)
        seen = {d.id for d in selected}
        if settings.neighbor_chunks:
            from haystack.components.retrievers import SentenceWindowRetriever

            window = SentenceWindowRetriever(self.store, window_size=settings.neighbor_chunks)
        else:
            window = None
        for hit in documents:
            if settings.final_chunks is not None and len(selected) >= settings.final_chunks:
                break
            neighbors = window.run(retrieved_documents=[hit])["context_documents"] if window else []
            for candidate in [hit, *neighbors]:
                if settings.final_chunks is not None and len(selected) >= settings.final_chunks:
                    break
                if candidate.id not in seen:
                    selected.append(candidate)
                    seen.add(candidate.id)
        self.last_hits[strategy] = self.hit_records(selected)
        return selected

    def rank(self, query, strategy=None):
        """Project candidate-depth chunks to pages; final context selection is unchanged."""
        if (strategy or self.config.retrieval.strategy) == "all_pages":
            return [{"page": p, "score": None} for p in sorted(self.pages, key=int)]
        strategy = strategy or self.config.retrieval.strategy
        self.retrieve(query, strategy)
        return rank_source_pages(self.last_candidates[strategy])
