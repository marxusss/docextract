"""Reusable Haystack BM25 index over physical pages."""

import math

from .contracts import validate_pages
from .haystack_retrieval import document_store, lexical_documents


class LexicalIndex:
    def __init__(self, pages, settings=None):
        from haystack import Document

        validate_pages(pages)
        self.pages = pages
        self.keys = list(pages)
        self.index = (
            document_store(
                [Document(id=page, content=text) for page, text in pages.items()], settings
            )
            if self.keys and any(text.strip() for text in pages.values())
            else None
        )

    def rank(self, question, minimum_score=None):
        if self.index is None:
            return [{"page": page, "score": None} for page in self.keys]
        ranking = []
        for document in lexical_documents(self.index, question, len(self.keys)):
            score = float(document.score)
            if not math.isfinite(score):
                raise ValueError("nonfinite lexical score")
            if minimum_score is None or score >= minimum_score:
                ranking.append({"page": document.id, "score": score})
        return sorted(ranking, key=lambda hit: (-hit["score"], int(hit["page"])))
