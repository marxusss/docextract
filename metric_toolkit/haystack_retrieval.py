"""Shared Haystack ranking operations for page and structural evidence units."""

from dataclasses import replace
import logging
import math


def encoder_prompt(encoder, *, query=False):
    """Match the upstream encode_query/encode_document prompt selection."""
    prompts = getattr(encoder, "prompts", {}) or {}
    keys = ("query",) if query else ("document", "passage", "corpus")
    return next((prompts[key] for key in keys if key in prompts), "")


def check_encoder_input(encoder, text, *, query=False):
    tokenizer = getattr(encoder, "tokenizer", None)
    limit = getattr(encoder, "max_seq_length", None)
    if tokenizer is not None and limit is not None:
        prompt = encoder_prompt(encoder, query=query)
        if len(tokenizer(prompt + text, truncation=False)["input_ids"]) > limit:
            raise ValueError("embedding input exceeds model limit including prompt")


def document_store(documents, settings=None):
    from haystack.document_stores.in_memory import InMemoryDocumentStore

    options = {}
    if settings is not None:
        parameters = {"k1": settings.bm25_k1, "b": settings.bm25_b}
        for name in ("delta", "epsilon"):
            value = getattr(settings, "bm25_" + name)
            if value is not None:
                parameters[name] = value
        options = {
            "bm25_algorithm": settings.bm25_algorithm,
            "bm25_tokenization_regex": settings.bm25_tokenization_regex,
            "bm25_parameters": parameters,
        }
    store = InMemoryDocumentStore(embedding_similarity_function="cosine", **options)
    if documents:
        store.write_documents(documents)
    return store


def lexical_documents(store, query, top_k):
    from haystack.components.retrievers.in_memory import InMemoryBM25Retriever

    if not top_k:
        return []
    return InMemoryBM25Retriever(document_store=store, top_k=top_k, scale_score=False).run(
        query=query
    )["documents"]


_logger = logging.getLogger(__name__)


def _empty_cuda_cache():
    try:
        import torch

        torch.cuda.empty_cache()
    except (ImportError, RuntimeError):
        return


def _encode_documents(encoder, texts, batch_size):
    effective_batch_size = batch_size
    while True:
        try:
            return encoder.encode_document(
                texts,
                normalize_embeddings=True,
                batch_size=effective_batch_size,
                show_progress_bar=False,
            )
        except RuntimeError as exc:
            cuda_model = "cuda" in str(getattr(encoder, "device", "")).lower()
            if (
                not cuda_model
                or "out of memory" not in str(exc).lower()
                or effective_batch_size <= 1
            ):
                raise
            effective_batch_size = max(1, effective_batch_size // 2)
            _logger.warning("Embedding CUDA OOM; retrying with batch_size=%s", effective_batch_size)
            _empty_cuda_cache()


def embed_documents(store, documents, encoder, batch_size):
    from haystack.document_stores.types import DuplicatePolicy

    if not documents:
        return
    for document in documents:
        check_encoder_input(encoder, document.content)
    vectors = _encode_documents(encoder, [document.content for document in documents], batch_size)
    if len(vectors) != len(documents):
        raise ValueError("embedding count mismatch")
    embeddings = [list(map(float, vector)) for vector in vectors]
    if any(not all(map(math.isfinite, vector)) for vector in embeddings):
        raise ValueError("nonfinite embedding")
    store.write_documents(
        [replace(document, embedding=vector) for document, vector in zip(documents, embeddings)],
        policy=DuplicatePolicy.OVERWRITE,
    )


def dense_documents(store, query, encoder, top_k):

    if not top_k:
        return []
    check_encoder_input(encoder, query, query=True)
    vector = encoder.encode_query([query], normalize_embeddings=True, show_progress_bar=False)[0]
    return dense_vector_documents(store, vector, top_k)


def dense_vector_documents(store, vector, top_k):
    from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever

    if not top_k:
        return []
    vector = list(map(float, vector))
    if not all(map(math.isfinite, vector)):
        raise ValueError("nonfinite query embedding")
    return InMemoryEmbeddingRetriever(document_store=store, top_k=top_k, scale_score=False).run(
        query_embedding=vector
    )["documents"]


def configured_rrf(settings, rank, *, fuse, **kwargs):
    weight = settings.rrf_lexical_weight
    return fuse(
        rank("lexical") if weight > 0 else [],
        rank("dense") if weight < 1 else [],
        k=settings.rrf_k,
        weights=[weight, 1 - weight],
        rank_limit=settings.rrf_rank_limit,
        **kwargs,
    )


def fuse_documents(*rankings, top_k=None, k=60, weights=None, rank_limit=None):
    from haystack.components.joiners import DocumentJoiner

    # Haystack 2.31 uses the original paper's fixed k=60 and normalized scores.
    if k != 60:
        raise ValueError("Haystack reciprocal rank fusion requires rrf_k=60")
    if not rankings:
        return []
    if weights is not None:
        if len(weights) != len(rankings) or any(not math.isfinite(w) or w < 0 for w in weights):
            raise ValueError("invalid fusion weights")
        active = [(ranking, weight) for ranking, weight in zip(rankings, weights) if weight > 0]
        if not active:
            raise ValueError("fusion weights must not all be zero")
        rankings, weights = zip(*active)
        weights = list(weights)
    return DocumentJoiner(join_mode="reciprocal_rank_fusion", top_k=top_k, weights=weights).run(
        documents=[ranking[:rank_limit] for ranking in rankings]
    )["documents"]
