"""Verbatim source windows using Hugging Face tokenizer overflow and offsets."""

import sys


def finite_token_limit(limit):
    """Reject unbounded tokenizer sentinels and lengths not representable on this platform."""
    return type(limit) is int and 0 < limit <= sys.maxsize


def token_windows(
    tokenizer, text, limit, *, query=None, prefix="", overlap_tokens=0, return_spans=False
):
    if not getattr(tokenizer, "is_fast", False) or not finite_token_limit(limit):
        raise ValueError("a fast tokenizer and finite model input limit are required")
    if type(overlap_tokens) is not int or overlap_tokens < 0:
        raise ValueError("overlap_tokens must be a nonnegative integer")
    if prefix and query is not None:
        raise ValueError("prefix and query pair are mutually exclusive")

    def count(piece):
        args = (prefix + piece,) if query is None else (query, piece)
        return len(tokenizer(*args, truncation=False)["input_ids"])

    if count(text) <= limit:
        return [(0, len(text))] if return_spans else [text]
    available = limit - count("")
    if available <= 0:
        raise ValueError("query or prompt alone leaves no room for source tokens")
    if overlap_tokens >= available:
        raise ValueError("overlap must be smaller than available source token capacity")
    inputs = (text,) if query is None else (query, text)
    # Reserve the prefix before native overflow, then verify the actual joined input.
    window_limit = limit
    if prefix:
        window_limit -= count("") - len(tokenizer("", truncation=False)["input_ids"])
    encoded = tokenizer(
        *inputs,
        truncation=True if query is None else "only_second",
        max_length=window_limit,
        stride=overlap_tokens,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
    )
    ranges = []

    def fit(start, end):
        if count(text[start:end]) <= limit:
            ranges.append((start, end))
            return
        if end - start <= 1:
            raise ValueError("source character cannot fit model input limit")
        # Retokenizing a substring may change its boundary tokens. Split rather
        # than trim; both halves must survive.
        middle = (start + end) // 2
        fit(start, middle)
        fit(middle, end)

    for index, offsets in enumerate(encoded["offset_mapping"]):
        sequence = 0 if query is None else 1
        spans = [
            (start, end)
            for (start, end), owner in zip(offsets, encoded.sequence_ids(index))
            if owner == sequence and end > start
        ]
        if spans:
            fit(spans[0][0], spans[-1][1])
    if not ranges:
        raise ValueError("tokenizer returned no source windows")
    # Verify coverage against the original tokenizer's source offsets, not
    # against token counts from independently retokenized substrings.
    covered = []
    for start, end in sorted(ranges):
        if covered and start <= covered[-1][1]:
            covered[-1][1] = max(covered[-1][1], end)
        else:
            covered.append([start, end])
    original = tokenizer(
        text, add_special_tokens=False, truncation=False, return_offsets_mapping=True
    )
    cursor = 0
    for start, end in original["offset_mapping"]:
        if end <= start:
            continue
        while cursor < len(covered) and covered[cursor][1] <= start:
            cursor += 1
        if cursor == len(covered) or not covered[cursor][0] <= start < end <= covered[cursor][1]:
            raise ValueError("source token coverage incomplete")
    return ranges if return_spans else [text[start:end] for start, end in ranges]
