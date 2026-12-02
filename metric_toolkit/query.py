"""Optional retrieval-query preparation for natural-language financial questions.

Natural-language questions can wrap the actual question in analyst-role framing and
answer-format instructions. Lexical retrieval scores those words as content, so
they can outrank the statement page that holds the answer. The rules below are
general: they drop the instruction wrapper, keep company and statement terms,
and normalize common financial abbreviations. The rules are independent of any
individual document.
"""

import re

_ROLE_FRAMING = re.compile(
    r"^\s*(?:assume (?:that )?you are|you are|act as|imagine (?:that )?you are)\b"
    r"[^.!?]*[.!?]\s*",
    re.IGNORECASE,
)
# "Answer ... by primarily using information that is shown in the balance sheet"
# becomes "balance sheet", retaining the statement reference without the wrapper.
_INSTRUCTION = re.compile(
    r"\b(?:answer(?: the following question)?|respond|give a response(?: to the question)?)\b"
    r"[^:.!?]*?\b(?:using|relying on|based on)\b[^:.!?]*?\b"
    r"(?:shown|presented|reported|disclosed|found|included)\s+in\s+(?:the\s+)?"
    r"(?P<target>[^:.!?]+)",
    re.IGNORECASE,
)
_ANSWER_FORMAT = re.compile(r"\bAnswer in [^.!?]*(?:[.!?]|$)", re.IGNORECASE)

_STATEMENT_TERMS = (
    (
        re.compile(r"\bcash[- ]flow statements?\b", re.IGNORECASE),
        "consolidated statement of cash flows",
    ),
    (
        re.compile(r"(?<!consolidated )\bbalance sheets?\b", re.IGNORECASE),
        "consolidated balance sheet",
    ),
    (
        re.compile(r"\b(?:income statements?|statements? of operations?)\b", re.IGNORECASE),
        "consolidated statement of income",
    ),
)
_TERMS = (
    (re.compile(r"\bnet ppne\b", re.IGNORECASE), "net property plant and equipment"),
    (re.compile(r"\bppne\b", re.IGNORECASE), "property plant and equipment"),
    (re.compile(r"\bpp&e\b|\bppe\b", re.IGNORECASE), "property plant and equipment"),
    (re.compile(r"\bcapex\b|\bcapital expenditures?\b", re.IGNORECASE), "capital expenditures"),
)


def prepare_query(text, settings=None):
    """Return a retrieval query with instruction framing removed.

    ``settings`` is a :class:`RetrievalConfig`; preparation is skipped unless its
    ``query_normalization`` flag is on. Passing no settings returns ``text``.
    """
    if (
        not isinstance(text, str)
        or settings is None
        or not getattr(settings, "query_normalization", False)
    ):
        return text
    query = " ".join(text.split())
    query = _ROLE_FRAMING.sub("", query)
    query = _INSTRUCTION.sub(lambda match: match.group("target").strip(), query)
    query = _ANSWER_FORMAT.sub("", query)
    for pattern, replacement in _STATEMENT_TERMS + _TERMS:
        query = pattern.sub(replacement, query)
    query = re.sub(r"\s+([?:;,])", r"\1", query)
    return " ".join(query.split()).strip()


def interleave_rankings(rankings, key):
    """Select one unseen result per query per round, preserving local rank order."""
    active = [iter(ranking) for ranking in rankings]
    seen, ordered = set(), []
    while active:
        remaining = []
        for ranking in active:
            for hit in ranking:
                identity = key(hit)
                if identity not in seen:
                    seen.add(identity)
                    ordered.append(hit)
                    remaining.append(ranking)
                    break
        active = remaining
    return ordered
