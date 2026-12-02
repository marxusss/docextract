"""Construct source-grounded chunks independently of ranking."""

from dataclasses import dataclass
from functools import cache

from .contracts import has_page_content
from .passages import finite_token_limit, token_windows


@dataclass(frozen=True)
class SourceChunk:
    id: str
    text: str
    pages: tuple[str, ...]
    item_refs: tuple[str, ...] = ()
    source_span: tuple[int, int] | None = None


def source_regions(document, text):
    units = document.structure.get("source_units") if len(document.pages) == 1 else None
    regions = [tuple(unit["source_span"]) for unit in units.values()] if units else [(0, len(text))]
    if any(not 0 <= start <= stop <= len(text) for start, stop in regions):
        raise ValueError("invalid supplied-context source interval")
    return regions


def merge_duplicate_chunks(chunks):
    """Merge chunks with identical text, preserving every source page.

    Repeated headers, redaction notices and duplicated exhibits otherwise become
    separate retrieval units with the same content. One unit per distinct text is
    enough; the page set keeps all provenance.
    """
    merged, order = {}, []
    for chunk in chunks:
        key = " ".join(chunk.text.split())
        if key not in merged:
            merged[key] = chunk
            order.append(key)
            continue
        previous = merged[key]
        pages = tuple(sorted({*previous.pages, *chunk.pages}, key=int))
        refs = tuple(dict.fromkeys((*previous.item_refs, *chunk.item_refs)))
        span = (
            previous.source_span
            if previous.pages == chunk.pages and previous.source_span == chunk.source_span
            else None
        )
        merged[key] = SourceChunk(previous.id, previous.text, pages, refs, span)
    return [merged[key] for key in order]


def haystack_chunks(document, config):
    """Explicit word-count baseline using Haystack DocumentSplitter."""
    if config.method != "word" or config.max_words is None:
        raise ValueError("select word chunking and configure max_words")
    from haystack import Document
    from haystack.components.preprocessors import DocumentSplitter

    splitter = DocumentSplitter(
        split_by="word",
        split_length=config.max_words,
        split_overlap=config.split_overlap,
    )
    page_documents = [
        Document(content=text[start:stop], meta={"page": page, "origin": start})
        for page, text in document.pages.items()
        for start, stop in source_regions(document, text)
        if has_page_content(text[start:stop])
    ]
    split = splitter.run(documents=page_documents)["documents"]
    chunks = []
    for index, item in enumerate(split):
        page = str(item.meta["page"])
        if page not in document.pages or not has_page_content(item.content):
            continue
        start = item.meta["split_idx_start"] + item.meta["origin"]
        end = start + len(item.content)
        if document.pages[page][start:end] != item.content:
            raise ValueError("Haystack split does not match its original source interval")
        chunks.append(SourceChunk(str(index + 1), item.content, (page,), (), (start, end)))
    return merge_duplicate_chunks(chunks)


def docling_chunks(
    document,
    tokenizer,
    max_tokens=None,
    *,
    merge_peers=True,
    repeat_table_header=True,
    prefix="",
):
    """Use the actual upstream chunker; retain every contributing source page."""
    from docling_core.types.doc import DoclingDocument
    from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer

    native = DoclingDocument.model_validate(document.structure)
    budget = HuggingFaceTokenizer(tokenizer=tokenizer, max_tokens=max_tokens)
    input_limit = budget.max_tokens
    budget.max_tokens -= len(tokenizer(prefix, truncation=False)["input_ids"])
    if budget.max_tokens <= 0:
        raise ValueError("chunk budget leaves no room for source tokens")
    chunker = HybridChunker(
        tokenizer=budget, merge_peers=merge_peers, repeat_table_header=repeat_table_header
    )
    chunks = []
    for i, item in enumerate(chunker.chunk(dl_doc=native)):
        pages = {str(p.page_no) for element in item.meta.doc_items for p in element.prov}
        text = chunker.contextualize(item)
        if not has_page_content(text):
            continue
        if not pages or not pages <= document.pages.keys():
            raise ValueError("chunk lacks valid source-page provenance")
        if (
            budget.count_tokens(text) > budget.get_max_tokens()
            or len(tokenizer(prefix + text, truncation=False)["input_ids"]) > input_limit
        ):
            raise ValueError("Docling chunk exceeds tokenizer budget")
        chunks.append(
            SourceChunk(
                str(i + 1),
                text,
                tuple(sorted(pages, key=int)),
                tuple(element.self_ref for element in item.meta.doc_items),
            )
        )
    chunks.extend(_unrepresented_headings(native, document, chunks, tokenizer, budget, prefix))
    chunks.extend(_unrepresented_pages(document, chunks, tokenizer, budget, prefix))
    return merge_duplicate_chunks(chunks)


def _unrepresented_headings(native, document, chunks, tokenizer, budget, prefix):
    """Recover heading text the upstream chunker silently drops.

    A layout parser can mislabel a body paragraph as a section header. The
    chunker then keeps that text only as heading context. When the heading is
    too long for a chunk's remaining budget, the library omits it entirely, so
    none of the text reaches any chunk. Emit any section header whose text is
    absent from every chunk as source text, split on the same token budget.
    """
    from docling_core.types.doc import SectionHeaderItem

    emitted = " ".join(" ".join(chunk.text.split()) for chunk in chunks)
    next_id = max((int(chunk.id) for chunk in chunks), default=0) + 1
    limit = budget.get_max_tokens()
    extra = []
    for item in native.texts:
        if not isinstance(item, SectionHeaderItem):
            continue
        text = item.text or ""
        normalised = " ".join(text.split())
        if not normalised or normalised in emitted:
            continue
        pages = tuple(sorted({str(p.page_no) for p in item.prov or []}, key=int))
        if not pages or not set(pages) <= document.pages.keys():
            continue
        for start, stop in token_windows(tokenizer, text, limit, prefix=prefix, return_spans=True):
            piece = text[start:stop]
            if not has_page_content(piece):
                continue
            extra.append(SourceChunk(str(next_id), piece, pages, (item.self_ref,)))
            next_id += 1
    return extra


def _unrepresented_pages(document, chunks, tokenizer, budget, prefix):
    """Emit page text that the upstream chunker never attached to any chunk.

    Layout conversion can leave a page with no Docling items even though the
    page has a native text layer or OCR text. Without this, repairing page text
    would not repair retrieval chunks.
    """
    represented = {page for chunk in chunks for page in chunk.pages}
    next_id = max((int(chunk.id) for chunk in chunks), default=0) + 1
    limit = budget.get_max_tokens()
    extra = []
    for page, text in sorted(document.pages.items(), key=lambda item: int(item[0])):
        if page in represented or not has_page_content(text):
            continue
        for start, stop in token_windows(tokenizer, text, limit, prefix=prefix, return_spans=True):
            piece = text[start:stop]
            if not has_page_content(piece):
                continue
            extra.append(SourceChunk(str(next_id), piece, (page,), (), (start, stop)))
            next_id += 1
    return extra


@cache
def _load_tokenizer(name, revision):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name, revision=revision, trust_remote_code=False)


def chunk_method(document, settings):
    if settings.method != "auto":
        return settings.method
    if document.structure.get("schema_name") == "DoclingDocument" and not settings.split_overlap:
        return "docling"
    return "token"


def build_chunks(document, config, *, encoder=None, tokenizer=None):
    """One configured chunk builder for preprocessing, replay and extraction."""
    settings = config.chunking
    method = chunk_method(document, settings)
    if method == "word":
        return haystack_chunks(document, settings)
    name = settings.tokenizer or config.embedding.model
    encoder_tokenizer = getattr(encoder, "tokenizer", None)
    if tokenizer is None:
        if encoder_tokenizer is not None and (
            settings.tokenizer is None or settings.tokenizer == config.embedding.model
        ):
            tokenizer = encoder_tokenizer
        elif name:
            revision = config.embedding.revision if name == config.embedding.model else None
            tokenizer = _load_tokenizer(name, revision)
        else:
            raise ValueError("token chunking requires an embedding model or explicit tokenizer")
    from .haystack_retrieval import check_encoder_input, encoder_prompt

    prefix = ""
    limits = [settings.max_tokens, getattr(tokenizer, "model_max_length", None)]
    if encoder_tokenizer is tokenizer:
        limits.append(getattr(encoder, "max_seq_length", None))
        prefix = encoder_prompt(encoder)
    limits = [value for value in limits if finite_token_limit(value)]
    if not limits:
        raise ValueError("configure max_tokens: tokenizer has no finite model limit")
    limit = min(limits)
    if method == "docling":
        if document.structure.get("schema_name") != "DoclingDocument":
            raise ValueError("Docling chunking requires a DoclingDocument")
        chunks = docling_chunks(
            document,
            tokenizer,
            limit,
            merge_peers=settings.merge_peers,
            repeat_table_header=settings.repeat_table_header,
            prefix=prefix,
        )
        if encoder is not None:
            for chunk in chunks:
                check_encoder_input(encoder, chunk.text)
        return chunks
    chunks = []
    for page, text in sorted(document.pages.items(), key=lambda item: int(item[0])):
        if not has_page_content(text):
            continue
        for origin, stop in source_regions(document, text):
            if not has_page_content(text[origin:stop]):
                continue
            spans = token_windows(
                tokenizer,
                text[origin:stop],
                limit,
                prefix=prefix,
                overlap_tokens=settings.split_overlap,
                return_spans=True,
            )
            for start, end in spans:
                start, end = origin + start, origin + end
                chunks.append(
                    SourceChunk(str(len(chunks) + 1), text[start:end], (page,), (), (start, end))
                )
    if encoder is not None:
        for chunk in chunks:
            check_encoder_input(encoder, chunk.text)
    return merge_duplicate_chunks(chunks)
