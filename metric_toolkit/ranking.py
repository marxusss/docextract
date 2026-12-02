"""Compose reusable document indexes and relevance strategies."""

import time

from .config import ToolkitConfig
from .contracts import validate_pages
from .decision import rank_pages
from .typed_decision import load_predictor
from .dense import DenseIndex, load_encoder
from .lexical import LexicalIndex
from .page_review import classify_pages
from .haystack_retrieval import configured_rrf, fuse_documents
from .query import prepare_query


def reciprocal_rank_fusion(*rankings, k=60, weights=None, rank_limit=None):
    from haystack import Document

    inputs, unscored = [], set()
    for ranking in rankings:
        unique = {}
        for hit in ranking:
            unique.setdefault(hit["page"], hit["score"])
        unscored.update(page for page, score in unique.items() if score is None)
        inputs.append(
            [
                Document(id=page, content=page, score=score)
                for page, score in unique.items()
                if score is not None
            ]
        )
    fused = fuse_documents(*inputs, k=k, weights=weights, rank_limit=rank_limit)
    scored = {doc.id for doc in fused}
    return [
        {"page": doc.id, "score": doc.score}
        for doc in sorted(fused, key=lambda doc: (-doc.score, int(doc.id)))
    ] + [{"page": page, "score": None} for page in sorted(unscored - scored, key=int)]


def candidate_pool(ranking, pages, limit=None):
    """Select the first unique ranked pages before reranking, preserving provenance."""
    ids = list(dict.fromkeys(hit["page"] for hit in ranking))
    return {page: pages[page] for page in ids[:limit]}


def metric_query(metric):
    def schema_terms(node):
        if isinstance(node, dict):
            for name, child in node.get("properties", {}).items():
                yield name.replace("_", " ")
                yield from schema_terms(child)
            for name in ("title", "description"):
                if isinstance(node.get(name), str):
                    yield node[name]
            for name in ("items", "$defs", "definitions", "anyOf", "allOf", "oneOf"):
                if name in node:
                    value = node[name]
                    if name in {"$defs", "definitions"} and isinstance(value, dict):
                        value = list(value.values())
                    yield from schema_terms(value)
        elif isinstance(node, list):
            for child in node:
                yield from schema_terms(child)

    return " ".join(
        filter(
            None,
            [
                metric.get("id", "").replace("_", " "),
                metric["description"],
                *metric.get("aliases", []),
                *schema_terms(metric.get("schema", {})),
            ],
        )
    )


def metric_queries(metric, settings):
    """Prepare combined or independent top-level property queries."""
    combined = metric_query(metric)
    properties = metric.get("schema", {}).get("properties", {})
    if settings.schema_query_mode in {"combined", "planned"} or len(properties) < 2:
        return [combined]
    queries = [
        metric_query(
            {
                **metric,
                "schema": {"properties": {name: definition}},
            }
        )
        for name, definition in properties.items()
    ]
    if settings.schema_query_mode == "balanced_fields":
        return list(dict.fromkeys([combined, *queries]))
    return queries


class DocumentIndex:
    def __init__(self, pages, config=None, *, encoder=None, predictor=None, sweep_call=None):
        validate_pages(pages)
        self.pages = pages
        self.config = config or ToolkitConfig()
        self.encoder = encoder
        self.predictor = predictor
        self.sweep_call = sweep_call
        self.lexical = None
        self.dense = None
        self.build_seconds = {}

    def lexical_rank(self, question, minimum_score=None):
        question = prepare_query(question, self.config.retrieval)
        if self.lexical is None:
            started = time.perf_counter()
            self.lexical = LexicalIndex(self.pages, self.config.retrieval)
            self.build_seconds["lexical"] = time.perf_counter() - started
        return self.lexical.rank(question, minimum_score)

    def dense_rank(self, question):
        question = prepare_query(question, self.config.retrieval)
        if self.dense is None:
            started = time.perf_counter()
            if self.encoder is None:
                self.encoder = load_encoder(self.config.embedding)
            self.dense = DenseIndex(self.encoder, self.pages, self.config.embedding)
            self.build_seconds["dense"] = time.perf_counter() - started
        return self.dense.rank(question)

    def decision_rank(self, question, pages):
        question = prepare_query(question, self.config.retrieval)
        if self.predictor is None:
            started = time.perf_counter()
            self.predictor = load_predictor(self.config.decision)
            self.build_seconds["decision_model"] = time.perf_counter() - started
        return rank_pages(question, pages, self.predictor)

    def rank(self, question, strategy=None):
        settings = self.config.retrieval
        strategy = strategy or settings.strategy
        if strategy == "lexical":
            return self.lexical_rank(question, settings.minimum_lexical_score)
        if strategy == "dense":
            return self.dense_rank(question)
        if strategy == "rrf":
            return configured_rrf(
                settings, lambda name: self.rank(question, name), fuse=reciprocal_rank_fusion
            )
        if strategy == "decision":
            return self.decision_rank(question, self.pages)
        if strategy in {"bm25_decision", "rrf_decision"}:
            source = "lexical" if strategy == "bm25_decision" else "rrf"
            ranking = self.rank(question, source)
            return self.decision_rank(
                question, candidate_pool(ranking, self.pages, settings.rerank_pool_limit)
            )
        if strategy == "text_sweep":
            if self.config.sweep.vision:
                raise ValueError("text_sweep only supports text; use page_sweep for vision")
            if self.sweep_call is None:
                raise ValueError("text_sweep requires a reviewer callable")
            decisions = list(
                classify_pages(
                    ((page, text, None) for page, text in self.pages.items()),
                    prepare_query(question, settings),
                    self.sweep_call,
                )
            )
            scores = {"relevant": 1, "uncertain": 0, "irrelevant": -1}
            ranked = [
                {
                    "page": row["page"],
                    "score": scores[row["decision"]],
                    "decision": row["decision"],
                    **({"error": row["error"]} if "error" in row else {}),
                }
                for row in decisions
                if row["decision"] != "irrelevant" or self.config.sweep.retain_irrelevant
            ]
            return sorted(ranked, key=lambda hit: (-hit["score"], int(hit["page"])))
        if strategy == "all_pages":
            return [{"page": page, "score": None} for page in sorted(self.pages, key=int)]
        raise ValueError(f"unknown retrieval strategy: {strategy}")
