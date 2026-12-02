"""Pack actual selected chunks; resolve validated quotes to physical source pages."""

from dataclasses import replace
from hashlib import sha256

from .context import pack_context
from .contracts import validate_pages
from .evidence import find_source_quote
from .extraction import extract_metric


def pack_chunks(hits, settings, *, count_tokens=None):
    # Numeric evidence IDs are local to this selection, never physical page IDs.
    texts, sources, spans = {}, {}, {}
    for index, hit in enumerate(hits, 1):
        key = str(index)
        texts[key] = hit.content
        span = hit.meta.get("source_span")
        if (
            len(hit.meta["pages"]) == 1
            and isinstance(span, (tuple, list))
            and len(span) == 2
            and all(type(offset) is int for offset in span)
            and span[0] >= 0
            and span[1] - span[0] == len(hit.content)
        ):
            spans[key] = tuple(span)
        sources[key] = {
            "chunk_id": hit.id,
            "pages": list(hit.meta["pages"]),
            "item_refs": list(hit.meta["item_refs"]),
            "text_sha256": sha256(hit.content.encode("utf-8")).hexdigest(),
        }

    def redundant(key, chosen):
        source = sources[key]
        span = spans.get(key)
        for other, text in chosen.items():
            prior = sources[other]
            if source["pages"] != prior["pages"] or source["item_refs"] != prior["item_refs"]:
                continue
            prior_span = spans.get(other)
            if span is not None and prior_span is not None:
                start, end = span
                left, right = prior_span
                if left <= start <= end <= right and text[start - left : end - left] == texts[key]:
                    return True
            elif span is None and prior_span is None and source["item_refs"] and text == texts[key]:
                return True
        return False

    settings = replace(settings, neighbor_radius=0, preamble_pages=0, candidate_limit=None)
    packed = pack_context(
        list(texts),
        texts,
        settings,
        count_tokens=count_tokens,
        source_pages={key: source["pages"] for key, source in sources.items()},
        redundant=redundant,
    )
    return packed, {key: sources[key] for key in packed.pages}


def restore_chunks(index, sources):
    """Reconstruct precisely the saved chunks from the same pinned source document."""
    if not isinstance(sources, dict):
        raise ValueError("missing chunk provenance")
    by_id = {d.id: d for d in index.documents}
    texts = {}
    for key, source in sources.items():
        doc = by_id[source["chunk_id"]]
        if (
            source["text_sha256"] != sha256(doc.content.encode("utf-8")).hexdigest()
            or source["pages"] != doc.meta["pages"]
            or source["item_refs"] != doc.meta["item_refs"]
        ):
            raise ValueError("saved chunk provenance differs from current document")
        texts[key] = doc.content
    return texts


def source_page_ids(sources):
    return sorted({page for source in sources.values() for page in source["pages"]}, key=int)


def _boundary_matches(quote, source_pages, original_pages):
    """Resolve only exact word sequences crossing consecutive page boundaries.

    Do not remove headers, infer missing words, or concatenate distant pages.
    """
    words = quote.split()
    normalized = [word.casefold() for word in words]
    if len(words) < 2:
        return []
    page_words = {page: original_pages[page].split() for page in source_pages}
    hits = []
    for page in source_pages:
        tokens = page_words[page]
        for length in range(1, min(len(tokens), len(words) - 1) + 1):
            tail = tokens[-length:]
            if [word.casefold() for word in tail] != normalized[:length]:
                continue
            parts = [(page, " ".join(tail))]
            consumed = length
            next_id = int(page) + 1
            while consumed < len(words):
                following = str(next_id)
                tokens_next = page_words.get(following, [])
                take = min(len(tokens_next), len(words) - consumed)
                if (
                    not take
                    or [w.casefold() for w in tokens_next[:take]]
                    != normalized[consumed : consumed + take]
                ):
                    break
                parts.append((following, " ".join(tokens_next[:take])))
                consumed += take
                next_id += 1
            if consumed == len(words) and all(
                find_source_quote(part, original_pages[pid]) is not None for pid, part in parts
            ):
                hits.append(parts)
    return hits


def validate_chunk_sources(texts, sources, original_pages):
    """Require nonempty canonical source page IDs at the extraction boundary."""
    validate_pages(original_pages)
    if set(texts) != set(sources):
        raise ValueError("chunk text and provenance IDs differ")
    for source in sources.values():
        pages = source.get("pages")
        if (
            not isinstance(pages, (list, tuple))
            or not pages
            or any(not isinstance(page, str) or page not in original_pages for page in pages)
            or len(set(pages)) != len(pages)
        ):
            raise ValueError("chunk requires distinct original physical page IDs")


def resolve_chunk_citations(citations, sources, original_pages):
    resolved, unresolved = [], []
    for citation in citations:
        source = sources[citation["page"]]
        matches = {
            page: match
            for page in source["pages"]
            if (match := find_source_quote(citation["quote"], original_pages[page])) is not None
        }
        entry = {
            **citation,
            "chunk_id": source["chunk_id"],
            "source_pages": source["pages"],
            "item_refs": source["item_refs"],
        }
        boundaries = _boundary_matches(citation["quote"], source["pages"], original_pages)
        if len(matches) == 1 and not boundaries:
            page, match = next(iter(matches.items()))
            entry.pop("source_quote", None)
            entry.pop("match_method", None)
            if match["match_method"] != "literal":
                entry.update(match)
            resolved.append({**entry, "page": page})
        elif not matches and len(boundaries) == 1:
            for page, fragment in boundaries[0]:
                part = {**entry, "page": page, "quote": fragment}
                part.pop("source_quote", None)
                part.pop("match_method", None)
                part["cross_page_quote"] = citation["quote"]
                resolved.append(part)
        else:
            entry.pop("page")
            unresolved.append(
                {
                    **entry,
                    "matching_pages": list(matches),
                    "matching_page_sequences": [[page for page, _ in hit] for hit in boundaries],
                }
            )
    return resolved, unresolved


def extract_chunks(
    metric,
    texts,
    sources,
    original_pages,
    *,
    config=None,
    call=None,
    reviewer=None,
    include_candidate=False,
    record_trace=False,
    count_messages=None,
):
    validate_chunk_sources(texts, sources, original_pages)
    result = extract_metric(
        metric,
        texts,
        config=config,
        call=call,
        reviewer=reviewer,
        total_pages=len(texts),
        include_candidate=include_candidate,
        record_trace=record_trace,
        chunk_mode=True,
        count_messages=count_messages,
    )
    return resolve_chunk_result(result, sources, original_pages)


def resolve_chunk_result(result, sources, original_pages):
    """Translate chunk-local evidence and aligned facts to original page provenance."""
    for fact in result.get("facts") or []:
        key = fact.pop("page")
        fact["context_id"] = key
        fact["chunk_id"] = sources[key]["chunk_id"]
        fact["source_pages"] = sources[key]["pages"]
    for unit in (result.get("atomic_review") or {}).get("units", []):
        key = unit.pop("page")
        unit["context_id"] = key
        unit["chunk_id"] = sources[key]["chunk_id"]
        unit["source_pages"] = sources[key]["pages"]
    unresolved = []
    # Arithmetic proofs index the original validated chunk citations. Physical-page
    # resolution can split one citation into several entries, so preserve that index space.
    if result.get("calculations"):
        result["calculation_evidence"] = result["evidence"]
        result["calculation_evidence_scope"] = "selected_chunks"
    for field in ("evidence", "candidate_source_citations"):
        if field in result:
            result[field], missing = resolve_chunk_citations(result[field], sources, original_pages)
            if field == "evidence":
                unresolved.extend(missing)
            elif missing:
                result["unresolved_candidate_citations"] = missing
    if unresolved:
        if "value" in result and result["value"] is not None:
            result["unverified_candidate_value"] = result["value"]
        result.update(
            status="review",
            verification="unresolved_source_page",
            reason="chunk citation cannot be uniquely resolved to a source page",
            unresolved_chunk_citations=unresolved,
        )
    return {
        **result,
        "pages_searched": [] if result.get("status") == "not_run" else source_page_ids(sources),
        "total_pages": len(original_pages),
        "complete_readable_coverage": False,
        "selected_chunks": list(sources.values()),
    }
