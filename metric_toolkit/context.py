"""Rank ordering, candidate limits and context limits are independent."""

from functools import cache

from .config import RetrievalConfig
from .contracts import PackedContext, validate_pages


def expand_neighbors(ranked_pages, pages, radius=0, seed_limit=None):
    seeds = list(dict.fromkeys(ranked_pages))
    if not radius:
        return seeds
    chosen = seeds if seed_limit is None else seeds[:seed_limit]
    expanded = list(chosen)
    for page in chosen:
        for offset in range(-radius, radius + 1):
            adjacent = str(int(page) + offset)
            if offset and adjacent in pages:
                expanded.append(adjacent)
    expanded.extend(seeds)
    return list(dict.fromkeys(expanded))


def pack_context(
    ranking, pages, config=None, *, count_tokens=None, source_pages=None, redundant=None
):
    config = config or RetrievalConfig()
    validate_pages(pages)
    if source_pages is not None and (
        set(source_pages) != set(pages) or any(not ids for ids in source_pages.values())
    ):
        raise ValueError("source-page mapping must cover every context item")
    if config.max_input_tokens is not None and count_tokens is None:
        raise ValueError("a model-specific token counter is required for max_input_tokens")
    if config.max_input_tokens is not None and count_tokens({}) > config.max_input_tokens:
        raise ValueError("prompt alone exceeds the configured input token budget")
    order = list(dict.fromkeys(hit["page"] if isinstance(hit, dict) else hit for hit in ranking))
    if any(page not in pages for page in order):
        raise ValueError("ranking contains an unknown page ID")
    order = expand_neighbors(order, pages, config.neighbor_radius, config.neighbor_seed_limit)
    preamble = [str(i) for i in range(1, config.preamble_pages + 1) if str(i) in pages]
    order = list(dict.fromkeys(preamble + order))
    chosen, dropped = {}, {}
    physical_pages = set()
    used = 0
    for index, page in enumerate(order):
        if config.candidate_limit is not None and index >= config.candidate_limit:
            dropped[page] = "candidate_limit"
            continue
        if redundant is not None and redundant(page, chosen):
            dropped[page] = "redundant_context"
            continue
        text = pages[page]
        physical = {page} if source_pages is None else set(source_pages[page])
        if config.max_pages is not None and len(physical_pages | physical) > config.max_pages:
            dropped[page] = "page_budget"
            continue
        if config.max_characters is not None and used + len(text) > config.max_characters:
            dropped[page] = "character_budget"
            continue
        candidate = {**chosen, page: text}
        if config.max_input_tokens is not None:
            ordered = dict(sorted(candidate.items(), key=lambda item: int(item[0])))
            if count_tokens(ordered) > config.max_input_tokens:
                dropped[page] = "token_budget"
                continue
        chosen = candidate
        physical_pages.update(physical)
        used += len(text)
    chosen = dict(sorted(chosen.items(), key=lambda item: int(item[0])))
    for page in pages:
        if page not in chosen and page not in dropped:
            dropped[page] = "not_ranked"
    tokens = count_tokens(chosen) if count_tokens is not None else None
    return PackedContext(chosen, tuple(order), dropped, tokens)


@cache
def model_token_counter(tokenizer_name):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=False)

    def count_messages(messages):
        return len(
            tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=False
            )
        )

    return count_messages
