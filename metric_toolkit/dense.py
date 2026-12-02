"""Native-text page retrieval using the embedding model tokenizer for segmentation."""

from functools import lru_cache
import math
from threading import RLock

from .config import EmbeddingConfig
from .contracts import validate_pages
from .passages import token_windows
from .haystack_retrieval import document_store, embed_documents, dense_documents, encoder_prompt


class DenseIndex:
    def __init__(self, encoder, pages, config=None):
        config = config or EmbeddingConfig()
        validate_pages(pages)
        self.encoder = encoder
        self.config = config
        self.pages = pages
        self.page_ids, chunks = [], []
        tokenizer = getattr(encoder, "tokenizer", None)
        max_length = getattr(encoder, "max_seq_length", None)
        prefix = encoder_prompt(encoder)
        for page, text in pages.items():
            if not text.strip():
                continue
            for piece in token_windows(
                tokenizer, text, max_length, prefix=prefix, overlap_tokens=config.overlap_tokens
            ):
                chunks.append(piece)
                self.page_ids.append(page)
        from haystack import Document

        self.documents = [
            Document(id=str(i), content=text, meta={"page": page})
            for i, (text, page) in enumerate(zip(chunks, self.page_ids))
        ]
        self.store = document_store(self.documents)
        embed_documents(self.store, self.documents, encoder, config.batch_size)

    def rank(self, question):
        scores = {}
        for hit in dense_documents(self.store, question, self.encoder, len(self.documents)):
            page = hit.meta["page"]
            score = float(hit.score)
            if not math.isfinite(score):
                raise ValueError("nonfinite embedding similarity")
            scores[page] = max(scores.get(page, float("-inf")), score)
        ranking = [
            {"page": page, "score": score}
            for page, score in sorted(scores.items(), key=lambda item: (-item[1], int(item[0])))
        ]
        return ranking + [
            {"page": page, "score": None} for page in self.pages if page not in scores
        ]


def _resolve_device(device):
    if device == "cpu":
        return device
    import torch

    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for embeddings but is unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested for embeddings but is unavailable")
    return device


_encoder_cache_lock = RLock()


@lru_cache(maxsize=1)
def _load_encoder_cached(model, revision, device):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        model,
        revision=revision,
        device=device,
        trust_remote_code=False,
        model_kwargs={"dtype": "auto"},
    )


def load_encoder(config):
    if not config.model:
        raise ValueError("embedding model must be configured")
    with _encoder_cache_lock:
        return _load_encoder_cached(config.model, config.revision, _resolve_device(config.device))
