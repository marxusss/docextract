"""Document search, reading, table and evidence tools for agent execution."""

from dataclasses import replace
from functools import partial
import re
from typing import Literal

from metric_toolkit.config import ToolkitConfig
from metric_toolkit.context import expand_neighbors
from metric_toolkit.langextract_facts import extract_facts
from metric_toolkit.documents import (
    ParsedDocument,
    parse_pdf,
    parse_pdf_subset,
    parse_structured_pdf,
)
from metric_toolkit.contracts import validate_pages
from metric_toolkit.endpoints import resolve_local_endpoint
from metric_toolkit.ranking import DocumentIndex
from .agent_resources import cpu_auxiliary_config, describe_policy, strategy_available

Strategy = Literal["lexical", "dense", "rrf", "decision", "bm25_decision", "rrf_decision"]
STRATEGIES = ("lexical", "dense", "rrf", "decision", "bm25_decision", "rrf_decision")


def bounded_int(value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError("integer outside tool bounds")
    return value


def unread_ranges(start, end, seen):
    """Subtract previously returned character intervals without discarding unread gaps."""
    result = []
    cursor = start
    for left, right in sorted(seen):
        if right <= cursor:
            continue
        if left >= end:
            break
        if left > cursor:
            result.append((cursor, min(left, end)))
        cursor = max(cursor, right)
        if cursor >= end:
            break
    if cursor < end:
        result.append((cursor, end))
    return result


def merge_spans(spans):
    """Merge returned intervals for compact ledger metadata."""
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


def page_preview(text, query, limit=200):
    """Return a short query-centered excerpt so search hits can be ranked before reading."""
    compact = " ".join(text.split())
    if not compact:
        return ""
    lowered = compact.casefold()
    tokens = [token for token in re.findall(r"\w+", query.casefold()) if len(token) >= 3]
    positions = [lowered.find(token) for token in tokens if lowered.find(token) >= 0]
    position = min(positions) if positions else 0
    start = max(0, position - limit // 3)
    excerpt = compact[start : start + limit]
    if start:
        excerpt = "…" + excerpt
    if start + limit < len(compact):
        excerpt += "…"
    return excerpt


class DocumentTools:
    def __init__(
        self,
        path,
        config=None,
        *,
        index_factory=DocumentIndex,
        configured_devices=False,
        allow_external_decision=False,
        allowed_pages=None,
        pages=None,
        structured=None,
    ):
        self.path = path
        config = config or ToolkitConfig()
        self.config = config if configured_devices else cpu_auxiliary_config(config)
        self.allow_external_decision = allow_external_decision
        self.resource_policy = describe_policy(
            self.config,
            configured_devices=configured_devices,
            allow_external_decision=allow_external_decision,
        )
        self.structured = structured
        backend = self.config.parsing.backend
        self.primary_view = (
            ("ocr" if self.config.parsing.ocr else "layout") if backend == "docling" else backend
        )
        if pages is not None:
            all_pages = pages
            if path is None:
                self.primary_view = "native"
        elif backend != "docling":
            all_pages = parse_pdf(path, self.config.parsing)
        else:
            self.structured = structured or parse_structured_pdf(
                path, replace(self.config.parsing, backend="docling")
            )
            all_pages = self.structured.pages
        validate_pages(all_pages)
        self.full_page_ids = set(all_pages)
        self.restricted_scope = allowed_pages is not None
        if self.restricted_scope:
            allowed = {str(page) for page in allowed_pages}
            if not allowed or not allowed <= self.full_page_ids:
                raise ValueError("invalid restricted source page selection")
            self.pages = {page: text for page, text in all_pages.items() if page in allowed}
        else:
            self.pages = all_pages
        self.index = index_factory(self.pages, self.config)
        self.chunk_index = None
        self.views = {(page, self.primary_view): text for page, text in self.pages.items()}
        self.seen = {}
        self.read_tables = set()
        self.read_structural_chunks = set()
        self.rankings = {}
        self.search_history = {}
        self.fact_trace = []

    def search(
        self,
        query: str,
        strategy: Strategy | None = None,
        offset: int = 0,
        limit: int | None = None,
        index: Literal["page", "chunk"] | None = None,
    ):
        """Rank evidence using the configured strategy unless explicitly overridden."""
        if strategy is None:
            strategy = self.config.retrieval.strategy
            if strategy not in STRATEGIES:
                raise ValueError("agent search does not support retrieval strategy: " + strategy)
        if not isinstance(query, str) or not query.strip():
            raise ValueError("invalid search query")
        if strategy not in STRATEGIES:
            raise ValueError("unknown search strategy")
        strategy_available(
            self.config, strategy, allow_external_decision=self.allow_external_decision
        )
        index = index or self.config.retrieval.unit
        if index not in {"page", "chunk"}:
            raise ValueError("unknown index")
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("limit must be positive")
        key = (query, strategy, index)
        if key not in self.rankings:
            if index == "page":
                self.rankings[key] = self.index.rank(query, strategy)
            else:
                if self.chunk_index is None:
                    from metric_toolkit.chunk_retrieval import (
                        ChunkIndex,
                        build_chunks,
                        chunk_encoder,
                    )

                    if self.path is None or self.config.parsing.backend != "docling":
                        structure = self.structured.structure if self.structured else {}
                        scoped = ParsedDocument(self.pages, structure)
                    else:
                        scoped = self._structured()
                    encoder = chunk_encoder(self.config, strategy)
                    chunks = [
                        chunk
                        for chunk in build_chunks(scoped, self.config, encoder=encoder)
                        if set(chunk.pages) <= self.pages.keys()
                    ]
                    self.chunk_index = ChunkIndex(
                        ParsedDocument(self.pages, scoped.structure),
                        self.config,
                        chunks=chunks,
                        encoder=encoder,
                    )
                candidates = self.chunk_index.retrieve_candidates(query, strategy)
                self.rankings[key] = self.chunk_index.hit_records(candidates)
        hits = self.rankings[key]
        bounded_int(offset, 0, len(hits))
        if limit is None:
            limit = (
                self.config.retrieval.max_pages
                if index == "page"
                else self.config.chunking.final_chunks
            )
        maximum = self.config.agent.max_search_results
        if maximum is not None:
            limit = maximum if limit is None else min(limit, maximum)
        end = len(hits) if limit is None else min(len(hits), offset + limit)
        page_index = index == "page"
        unread_hits = None
        if page_index:
            selected = []
            unread_hits = 0
            for hit in hits[offset:end]:
                item = dict(hit)
                page = str(item.get("page"))
                text = self.pages.get(page)
                if text is not None:
                    item["preview"] = page_preview(text, query)
                    spans = self._seen_ranges(page)
                    item["read"] = bool(spans)
                    item["read_characters"] = sum(stop - start for start, stop in spans)
                    if not spans:
                        unread_hits += 1
                selected.append(item)
        else:
            selected = hits[offset:end]
        result = {
            "hits": selected,
            "total_hits": len(hits),
            "next_offset": end if end < len(hits) else None,
        }
        if page_index:
            result["unread_hits"] = unread_hits
            repeat_key = (query, strategy, index, offset, end)
            repeat = self.search_history.get(repeat_key, 0)
            self.search_history[repeat_key] = repeat + 1
            if repeat:
                result["repeat"] = repeat
        return result

    def _seen_ranges(self, page):
        text = self.views.get((page, self.primary_view))
        spans = []
        for (pid, view), ranges in self.seen.items():
            if pid != page or (text is not None and self.views.get((pid, view)) != text):
                continue
            spans.extend(ranges)
        return merge_spans(spans)

    def _structured(self):
        if self.structured is None:
            if self.path is None:
                raise ValueError("structured inspection requires a PDF")
            settings = replace(self.config.parsing, backend="docling")
            self.structured = parse_structured_pdf(self.path, settings)
        if set(self.structured.pages) != self.full_page_ids:
            raise ValueError("structured page mapping differs from source")
        return self.structured

    def read(
        self,
        page: str,
        offset: int = 0,
        length: int | None = None,
        view: Literal["configured", "native", "layout", "ocr"] = "configured",
    ):
        """Read a physical page or an explicit character slice, with source offsets."""
        page = str(page)
        view = self.primary_view if view == "configured" else view
        if page not in self.pages or view not in {"native", "layout", "ocr", self.primary_view}:
            raise ValueError("unknown page or view")
        key = (page, view)
        if key not in self.views:
            if self.path is None:
                raise ValueError("alternate page views require a PDF")
            settings = replace(
                self.config.parsing,
                backend="native" if view == "native" else "docling",
                ocr=view == "ocr",
                ocr_fallback=False,
                cache_directory=None,
            )
            self.views[key] = parse_pdf_subset(
                self.path, [page], partial(parse_pdf, config=settings)
            )[page]
        text = self.views[key]
        bounded_int(offset, 0, len(text))
        if length is not None and (type(length) is not int or length < 1):
            raise ValueError("length must be positive")
        end = len(text) if length is None else min(offset + length, len(text))
        prior = [
            span
            for (pid, other_view), spans in self.seen.items()
            if pid == page and self.views[(pid, other_view)] == text
            for span in spans
        ]
        unseen = unread_ranges(offset, end, prior)
        if not unseen:
            seen = merge_spans(prior)
            return {
                "page": page,
                "view": view,
                "status": "already_read",
                "text": "",
                "offset": offset,
                "end": end,
                "total_characters": len(text),
                "seen_ranges": seen,
                "note": "Requested range was already returned; use the earlier text in the history.",
            }
        self.seen.setdefault(key, []).extend(unseen)
        slices = [
            {
                "page": page,
                "view": view,
                "offset": start,
                "end": stop,
                "total_characters": len(text),
                "text": text[start:stop],
            }
            for start, stop in unseen
        ]
        if len(slices) == 1:
            return slices[0]
        return {"page": page, "view": view, "slices": slices}

    def _check_read_batch(self, pages):
        maximum = self.config.agent.max_pages_per_read
        if maximum is not None and len(pages) > maximum:
            raise ValueError(
                f"read at most {maximum} distinct pages per call; "
                "request the remaining pages in subsequent calls"
            )

    def read_pages(
        self,
        pages: list[str],
        view: Literal["configured", "native", "layout", "ocr"] = "configured",
        max_characters: int | None = None,
    ):
        """Read multiple pages; optionally supply a total character budget."""
        if not isinstance(pages, list) or not pages:
            raise ValueError("choose at least one page")
        pages = list(dict.fromkeys(str(p) for p in pages))
        self._check_read_batch(pages)
        if any(p not in self.pages for p in pages):
            raise ValueError("unknown page")
        if max_characters is not None and (type(max_characters) is not int or max_characters < 1):
            raise ValueError("max_characters must be positive")
        remaining = max_characters
        slices, pending, already_read, already_details = [], [], [], []
        previous = {key: list(ranges) for key, ranges in self.seen.items()}
        try:
            for page in pages:
                if remaining is not None and remaining <= 0:
                    pending.append(page)
                    continue
                effective = self.primary_view if view == "configured" else view
                key = (page, effective)
                text = self.views.get(key)
                if text is not None:
                    prior = [
                        span
                        for (pid, other), spans in self.seen.items()
                        if pid == page and self.views[(pid, other)] == text
                        for span in spans
                    ]
                    ranges = unread_ranges(0, len(text), prior)
                    if not ranges:
                        already_read.append(page)
                        already_details.append(
                            {
                                "page": page,
                                "view": effective,
                                "total_characters": len(text),
                                "seen_ranges": merge_spans(prior),
                            }
                        )
                        continue
                    for start, end in ranges:
                        if remaining is not None and remaining <= 0:
                            pending.append(page)
                            break
                        length = end - start if remaining is None else min(end - start, remaining)
                        result = self.read(page, offset=start, length=length, view=view)
                        slices.extend(result.get("slices", [result]))
                        if remaining is not None:
                            remaining -= length
                        if start + length < end:
                            pending.append(page)
                            break
                else:
                    result = self.read(page, length=remaining, view=view)
                    if result.get("status") == "already_read":
                        already_read.append(page)
                        already_details.append(result)
                    else:
                        returned = result.get("slices", [result])
                        slices.extend(returned)
                        if remaining is not None:
                            remaining -= sum(len(item["text"]) for item in returned)
                        if returned[-1]["end"] < returned[-1]["total_characters"]:
                            pending.append(page)
        except Exception:
            self.seen = previous
            raise
        result = {"slices": slices, "pending_pages": pending, "already_read_pages": already_read}
        if already_details:
            result["already_read_details"] = already_details
        return result

    def read_neighbors(
        self,
        page: str,
        radius: int,
        view: Literal["configured", "native", "layout", "ocr"] = "configured",
        max_characters: int | None = None,
    ):
        """Read a page and adjacent available physical pages using the existing read tool."""
        page = str(page)
        if page not in self.pages or type(radius) is not int or radius < 0:
            raise ValueError("invalid page or neighbor radius")
        radius = min(radius, max(abs(int(page) - int(other)) for other in self.pages))
        selected = expand_neighbors([page], self.pages, radius=radius)
        return self.read_pages(sorted(selected, key=int), view, max_characters)

    def read_chunk(self, chunk_id: str):
        """Read a chunk through the same physical source-range ledger as page reads."""
        if self.chunk_index is None:
            raise ValueError("search the chunk index before reading chunks")
        for chunk in self.chunk_index.chunks:
            if chunk.id != chunk_id:
                continue
            structured = (
                self._structured()
                if self.path is not None and self.config.parsing.backend == "docling"
                else ParsedDocument(self.pages, {})
            )
            matches = []
            for page in chunk.pages:
                if page not in self.pages:
                    raise ValueError("chunk outside allowed source scope")
                text = structured.pages[page]
                if chunk.source_span is not None:
                    start, end = chunk.source_span
                    if text[start:end] != chunk.text:
                        raise ValueError("chunk source interval does not match")
                    matches.append((page, start, text))
                else:
                    start = text.find(chunk.text)
                    if start >= 0 and text.find(chunk.text, start + 1) < 0:
                        matches.append((page, start, text))
            if len(matches) != 1:
                if chunk_id in self.read_structural_chunks:
                    return {"chunk_id": chunk_id, "status": "already_read"}
                self.read_structural_chunks.add(chunk_id)
                return {
                    "chunk_id": chunk_id,
                    "pages": list(chunk.pages),
                    "item_refs": list(chunk.item_refs),
                    "text": chunk.text,
                    "status": "structural_view",
                    "note": "Contextualized chunk; read physical pages for verbatim citations.",
                }
            page, start, text = matches[0]
            view = self.primary_view
            self.views[(page, view)] = text
            result = self.read(page, offset=start, length=len(chunk.text), view=view)
            return {"chunk_id": chunk_id, "item_refs": list(chunk.item_refs), **result}
        raise ValueError("unknown chunk ID")

    def list_tables(self, pages: list[str]):
        """List Docling table IDs, physical pages and dimensions without repeating cells."""
        if not pages or any(page not in self.pages for page in pages):
            raise ValueError("provide allowed physical page IDs")
        tables = []
        for table in self._structured().structure.get("tables", []):
            source = {str(prov["page_no"]) for prov in table.get("prov", [])}
            if source and source <= self.pages.keys() and source.intersection(pages):
                data = table["data"]
                tables.append(
                    {
                        "table_id": table["self_ref"],
                        "pages": sorted(source, key=int),
                        "rows": data["num_rows"],
                        "columns": data["num_cols"],
                    }
                )
        return tables

    def read_table(self, table_id: str):
        """Read Docling's original cell offsets, header flags and spans once per table."""
        tables = {
            table["self_ref"]: table for table in self._structured().structure.get("tables", [])
        }
        table = tables.get(table_id)
        if table is None:
            raise ValueError("unknown table ID")
        source = {str(prov["page_no"]) for prov in table.get("prov", [])}
        if not source or not source <= self.pages.keys():
            raise ValueError("table outside allowed source scope")
        if table_id in self.read_tables:
            return {"table_id": table_id, "status": "already_read"}
        self.read_tables.add(table_id)
        return {
            "table_id": table_id,
            "pages": sorted(source, key=int),
            "data": table["data"],
            "note": "Cell geometry is a distinct view; use a physical page read for quote citations.",
        }

    def find_facts(self, query: str, pages: list[str]):
        """Locate verbatim facts on native pages. Unaligned results are not evidence."""
        if not query.strip() or not pages or any(page not in self.pages for page in pages):
            raise ValueError("provide a query and available page IDs")
        pages = list(dict.fromkeys(pages))
        self._check_read_batch(pages)
        resolve_local_endpoint(self.config.extraction)
        chosen = {
            page: self.pages[page]
            for page in pages
            if unread_ranges(0, len(self.pages[page]), self.seen.get((page, self.primary_view), []))
        }
        if not chosen:
            return {"facts": [], "unaligned": [], "status": "already_read"}
        receipt = extract_facts(
            {"id": "facts", "description": query, "schema": {"type": "string"}},
            chosen,
            self.config,
            trace=self.fact_trace,
        )
        fresh = []
        for fact in receipt["facts"]:
            key = (fact["page"], self.primary_view)
            prior = self.seen.setdefault(key, [])
            spans = unread_ranges(fact["start"], fact["end"], prior)
            for start, end in spans:
                fresh.append(
                    {**fact, "start": start, "end": end, "quote": self.pages[key[0]][start:end]}
                )
            prior.extend(spans)
        return {**receipt, "facts": fresh}

    def rerank(self, query: str, pages: list[str]):
        """Score selected original physical pages using the configured decision model."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("invalid query")
        if not isinstance(pages, list) or not pages:
            raise ValueError("choose at least one page")
        strategy_available(
            self.config, "decision", allow_external_decision=self.allow_external_decision
        )
        chosen = {str(p): self.pages[str(p)] for p in pages}
        return {"hits": self.index.decision_rank(query, chosen)}

    def observed(self):
        """Merge contiguous observed ranges per source view; never fill unseen gaps."""
        fragments, complete = {}, set()
        for (page, view), ranges in self.seen.items():
            text = self.views[(page, view)]
            merged = []
            for start, end in sorted(ranges):
                if merged and start <= merged[-1][1]:
                    merged[-1][1] = max(end, merged[-1][1])
                else:
                    merged.append([start, end])
            fragments.setdefault(page, []).extend(text[a:b] for a, b in merged)
            if text.strip() and merged == [[0, len(text)]]:
                complete.add(page)
        return fragments, complete
