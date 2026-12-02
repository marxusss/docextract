"""Independent index preparation, embedding persistence and batched query retrieval."""

from pathlib import Path

from .chunk_retrieval import ChunkIndex
from .haystack_retrieval import embed_documents


def build_index(document, config, encoder, chunks):
    index = ChunkIndex(document, config, encoder=encoder, chunks=chunks)
    if encoder is not None:
        embed_documents(index.store, index.documents, encoder, config.embedding.batch_size)
        index.embedded = True
    return index


def persist_embeddings(store, chunks, path):
    import numpy as np

    by_id = {document.id: document.embedding for document in store.filter_documents({})}
    missing = [chunk.id for chunk in chunks if by_id.get(chunk.id) is None]
    if missing:
        raise ValueError("chunks without embeddings: " + ", ".join(missing[:3]))
    matrix = np.asarray([by_id[chunk.id] for chunk in chunks], dtype="float32")
    if matrix.ndim != 2 or matrix.shape[0] != len(chunks) or not np.isfinite(matrix).all():
        raise ValueError("invalid embedding matrix")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, matrix, allow_pickle=False)
    temporary.replace(path)
    return [int(matrix.shape[0]), int(matrix.shape[1])]


def batched_dense_candidates(index, queries):
    """Batch query encoding, then use the same Haystack vector retriever as live search."""
    from .haystack_retrieval import check_encoder_input
    from .haystack_retrieval import dense_vector_documents
    from .query import prepare_query

    if not queries:
        return []
    settings = index.config
    prepared = [prepare_query(query, settings.retrieval) for query in queries]
    for query in prepared:
        check_encoder_input(index.encoder, query, query=True)
    vectors = index.encoder.encode_query(
        prepared,
        normalize_embeddings=True,
        batch_size=settings.embedding.batch_size,
        show_progress_bar=False,
    )
    if len(vectors) != len(prepared):
        raise ValueError("query embedding count mismatch")
    top_k = settings.chunking.candidate_chunks or len(index.documents)
    return [dense_vector_documents(index.store, vector, top_k) for vector in vectors]
