"""Specialized cross-encoder relevance scoring; not generative extraction."""

import math

from .config import DecisionConfig
from .contracts import has_page_content, validate_pages
from .passages import finite_token_limit, token_windows


def rank_pages(question, pages, predict):
    validate_pages(pages)
    pairs = [(page, text) for page, text in pages.items() if has_page_content(text)]
    scores = list(predict([(question, text) for _, text in pairs])) if pairs else []
    if len(scores) != len(pairs):
        raise ValueError("reranker score count mismatch")
    ranked = []
    for (page, _), score in zip(pairs, scores):
        score = float(score)
        if not math.isfinite(score):
            raise ValueError("nonfinite reranker score")
        ranked.append({"page": page, "score": score})
    ranked.sort(key=lambda hit: (-hit["score"], int(hit["page"])))
    return ranked + [
        {"page": page, "score": None} for page, text in pages.items() if not has_page_content(text)
    ]


class LocalReranker:
    def __init__(self, config=None):
        config = config or DecisionConfig()
        if not config.model:
            raise ValueError("decision model must be configured")
        import torch
        from sentence_transformers import CrossEncoder
        from .dense import _resolve_device

        self.config = config
        self.model = CrossEncoder(
            config.model,
            revision=config.revision,
            device=_resolve_device(config.device),
            max_length=config.max_length,
            model_kwargs={"torch_dtype": getattr(torch, config.precision)},
            **(
                {"prompts": {"relevance": config.instruction}, "default_prompt_name": "relevance"}
                if config.instruction
                else {}
            ),
            trust_remote_code=False,
        )

    def __call__(self, pairs):
        tokenizer = self.model.tokenizer
        limit = self.config.max_length or getattr(self.model, "max_length", None)
        if not finite_token_limit(limit):
            raise ValueError("configure a finite reranker context limit")
        passages, owners = [], []
        prompt = self.config.instruction or getattr(self.model, "prompts", {}).get(
            getattr(self.model, "default_prompt_name", None), ""
        )
        processing = {"text": {"truncation": False}, "chat_template": {"truncation": False}}

        def count(pair):
            features = self.model.preprocess([pair], prompt=prompt, processing_kwargs=processing)
            return int(features["input_ids"].shape[-1])

        def fit(query, piece):
            if count((query, piece)) <= limit:
                yield piece
                return
            if len(piece) <= 1:
                raise ValueError("reranker template leaves no room for source text")
            middle = len(piece) // 2
            yield from fit(query, piece[:middle])
            yield from fit(query, piece[middle:])

        for index, (query, text) in enumerate(pairs):
            if count((query, "")) >= limit:
                raise ValueError("reranker query and template leave no room for source tokens")
            prompt_query = prompt + query
            for piece in token_windows(
                tokenizer,
                text,
                limit,
                query=prompt_query,
                overlap_tokens=self.config.overlap_tokens,
            ):
                for fitted in fit(query, piece):
                    passages.append((query, fitted))
                    owners.append(index)
        if not passages:
            return []
        scores = self.model.predict(
            passages,
            prompt=prompt,
            processing_kwargs=processing,
            batch_size=self.config.batch_size,
            show_progress_bar=False,
        )
        if len(scores) != len(owners):
            raise ValueError("reranker score count mismatch")
        best = [float("-inf")] * len(pairs)
        for owner, score in zip(owners, scores):
            score = float(score)
            if not math.isfinite(score):
                raise ValueError("nonfinite reranker score")
            best[owner] = max(best[owner], score)
        return best
