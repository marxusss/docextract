"""Composition: parse or index once, rank once per metric, pack, extract."""

from dataclasses import replace
from functools import partial
from time import perf_counter

from .config import ToolkitConfig, attach_effective_configuration
from .context import expand_neighbors, model_token_counter, pack_context
from .contracts import MetricContext, PackedContext, validate_pages
from .documents import parse_pdf, parse_pdf_subset, parse_structured_pdf
from .document_cache import cached_pages
from .errors import error_info
from .extraction import extract_metric
from .staged import packing_messages, staged_answer
from .grounding import check_metric
from .model import request_model_json
from .ranking import DocumentIndex, metric_queries, reciprocal_rank_fusion
from .retrieval_plan import execute_retrieval_plan
from .query import interleave_rankings
from .section_index import SectionIndex


def _validate_metrics(metrics):
    if not metrics:
        raise ValueError("at least one metric is required")
    for metric in metrics:
        check_metric(metric)
    ids = [metric["id"] for metric in metrics]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate metric IDs")


def _counter(config, count_messages):
    if config.retrieval.max_input_tokens is None:
        return count_messages
    if count_messages is not None:
        return count_messages
    if not config.retrieval.tokenizer:
        raise ValueError("configure tokenizer or supply a message token counter")
    return model_token_counter(config.retrieval.tokenizer)


def _rank_metrics(pages, metrics, config, index_factory, count_messages=None):
    index = index_factory(pages, config)
    sections = SectionIndex(pages) if config.retrieval.section_reference_routing else None
    rankings, errors, plans = {}, {}, {}
    for metric in metrics:
        metric_id = metric["id"]
        try:
            if config.retrieval.schema_query_mode == "planned":
                routes = {}

                def preview(hits, max_pages):
                    count = (
                        (
                            lambda selected: count_messages(
                                packing_messages(metric, selected, config)
                            )
                        )
                        if count_messages is not None
                        else None
                    )
                    settings = replace(
                        config.retrieval, max_pages=max_pages, planner_initial_max_pages=None
                    )
                    return pack_context(hits, pages, settings, count_tokens=count).pages

                def rank_query(query):
                    hits = index.rank(query)
                    if any("error" in hit for hit in hits):
                        raise ValueError("planned retrieval returned ranking errors")
                    if sections is not None:
                        hits, references = sections.route(query, hits)
                        if references:
                            routes[query] = references
                    return hits

                rankings[metric_id], plans[metric_id] = execute_retrieval_plan(
                    metric, config, rank_query, lambda hit: hit["page"], preview
                )
                if sections is not None:
                    plans[metric_id]["section_routes"] = routes
                continue
            queries = metric_queries(metric, config.retrieval)
            if config.retrieval.strategy == "all_pages":
                queries = queries[:1]
            rankings_for_fields = [index.rank(query) for query in queries]
            if len(queries) == 1 or config.retrieval.strategy == "all_pages":
                rankings[metric_id] = rankings_for_fields[0]
            else:
                if any("error" in hit for ranking in rankings_for_fields for hit in ranking):
                    raise ValueError("field retrieval returned ranking errors")
                if config.retrieval.schema_query_mode == "balanced_fields":
                    rankings[metric_id] = interleave_rankings(
                        rankings_for_fields, key=lambda hit: hit["page"]
                    )
                else:
                    rankings[metric_id] = reciprocal_rank_fusion(
                        *rankings_for_fields,
                        k=config.retrieval.rrf_k,
                        rank_limit=config.retrieval.rrf_rank_limit,
                    )
        except Exception as exc:
            errors[metric_id] = error_info("retrieval", exc)
    return rankings, errors, plans


def _pack_metrics(
    pages,
    metrics,
    rankings,
    errors,
    config,
    total_pages,
    count_messages,
    *,
    preselected=False,
    native_ids=None,
    original_rankings=None,
    plans=None,
):
    results = {}
    native_ids = native_ids if native_ids is not None else list(pages)
    for metric in metrics:
        metric_id = metric["id"]
        if metric_id in errors:
            results[metric_id] = MetricContext(
                PackedContext({}, (), {}), total_pages, errors[metric_id]
            )
            continue
        ranking = rankings[metric_id]
        ranking_errors = tuple(
            hit["error"] for hit in (original_rankings or rankings)[metric_id] if "error" in hit
        )
        settings = config.retrieval
        plan = (plans or {}).get(metric_id)
        if plan is not None:
            settings = replace(
                settings, max_pages=plan["effective_max_pages"], planner_initial_max_pages=None
            )
        if preselected:
            settings = replace(settings, neighbor_radius=0, candidate_limit=None)

        def count_selected(selected, metric=metric):
            return count_messages(packing_messages(metric, selected, config))

        count = count_selected if count_messages is not None else None
        try:
            packed = pack_context(ranking, pages, settings, count_tokens=count)
            dropped = {**packed.dropped}
            for page in native_ids:
                if page not in packed.pages and page not in dropped:
                    dropped[page] = "not_in_candidate_pool"
            if original_rankings is not None:
                original_order = tuple(hit["page"] for hit in original_rankings[metric_id])
                selected_order = {hit["page"] for hit in ranking}
                for page in original_order:
                    if page not in selected_order:
                        dropped[page] = "candidate_limit"
                packed = replace(packed, ranked_pages=original_order, dropped=dropped)
            else:
                packed = replace(packed, dropped=dropped)
            results[metric_id] = MetricContext(
                packed,
                total_pages,
                ranking_errors=ranking_errors,
                retrieval_plan=plan,
            )
        except Exception as exc:
            results[metric_id] = MetricContext(
                PackedContext({}, (), {}),
                total_pages,
                error_info("context_packing", exc),
                ranking_errors,
            )
    return results


def prepare_text_metrics(
    pages, metrics, config=None, *, index_factory=None, count_messages=None, total_pages=None
):
    config = config or ToolkitConfig()
    if config.retrieval.unit == "chunk" and config.retrieval.strategy != "all_pages":
        raise ValueError("chunk retrieval requires prepare_structured_metrics")
    validate_pages(pages)
    _validate_metrics(metrics)
    count_messages = _counter(config, count_messages)
    index_factory = index_factory or _configured_index_factory(config)
    validate_pages(pages, total_pages)
    rankings, errors, plans = _rank_metrics(pages, metrics, config, index_factory, count_messages)
    return _pack_metrics(
        pages, metrics, rankings, errors, config, total_pages, count_messages, plans=plans
    )


def prepare_structured_metrics(document, metrics, config=None, **kwargs):
    """Prepare the page projection without reparsing; retain original structure on document."""
    config = config or ToolkitConfig()
    if config.retrieval.unit != "chunk" or config.retrieval.strategy == "all_pages":
        return prepare_text_metrics(document.pages, metrics, config, **kwargs)
    from .chunk_retrieval import ChunkIndex
    from .chunk_context import pack_chunks

    _validate_metrics(metrics)
    counter = _counter(config, kwargs.get("count_messages"))
    factory = kwargs.get("index_factory")
    index = (factory or ChunkIndex)(document, config)
    results = {}
    for metric in metrics:
        try:
            count = (
                (
                    lambda selected: counter(
                        packing_messages(metric, selected, config, chunk_mode=True)
                    )
                )
                if counter
                else None
            )
            plan = None
            if config.retrieval.schema_query_mode == "planned":
                strategy = config.retrieval.strategy

                def preview(hits, max_pages):
                    settings = replace(
                        config.retrieval, max_pages=max_pages, planner_initial_max_pages=None
                    )
                    return pack_chunks(
                        index.select_ranked(hits, strategy), settings, count_tokens=count
                    )[0].pages

                ranked, plan = execute_retrieval_plan(
                    metric, config, index.retrieve_candidates, lambda hit: hit.id, preview
                )
                hits = index.select_ranked(ranked, strategy)
            else:
                queries = metric_queries(metric, config.retrieval)
                hits = (
                    index.retrieve_queries(queries)
                    if len(queries) > 1
                    else index.retrieve(queries[0])
                )
            settings = config.retrieval
            if plan is not None:
                settings = replace(
                    settings, max_pages=plan["effective_max_pages"], planner_initial_max_pages=None
                )
            packed, sources = pack_chunks(hits, settings, count_tokens=count)
            results[metric["id"]] = MetricContext(
                packed,
                len(document.pages),
                chunk_sources=sources,
                original_pages=document.pages,
                retrieval_plan=plan,
            )
        except Exception as exc:
            results[metric["id"]] = MetricContext(
                PackedContext({}, (), {}), len(document.pages), error_info("chunk_retrieval", exc)
            )
    return results


def prepare_pdf_metrics(
    path, metrics, config=None, *, parser=None, index_factory=None, count_messages=None
):
    config = config or ToolkitConfig()
    if parser is not None and config.parsing.backend != "docling":
        raise ValueError("a custom parser requires parsing.backend='docling'")
    _validate_metrics(metrics)
    count_messages = _counter(config, count_messages)
    index_factory_override = index_factory
    index_factory = index_factory or _configured_index_factory(config)
    if config.retrieval.unit == "chunk":
        if parser is not None:
            raise ValueError("use prepare_structured_metrics with a custom structured parser")
        from .documents import ParsedDocument

        document = (
            parse_structured_pdf(path, config.parsing)
            if config.parsing.backend == "docling"
            else ParsedDocument(parse_pdf(path, config.parsing), {})
        )
        return prepare_structured_metrics(
            document,
            metrics,
            config,
            count_messages=count_messages,
            index_factory=index_factory_override,
            total_pages=len(document.pages),
        )
    timings = {}
    started = perf_counter()
    native_config = replace(
        config.parsing,
        backend="native",
        ocr=False,
        ocr_fallback=config.parsing.ocr_fallback and config.parsing.backend == "native",
    )
    native = parse_pdf(path, native_config)
    timings["native_parse"] = perf_counter() - started
    total_pages = len(native)
    parse = parser or partial(parse_pdf, config=replace(config.parsing, cache_directory=None))
    parse_all = (
        config.parsing.full_parse_limit is None
        or total_pages <= config.parsing.full_parse_limit
        or config.parsing.ocr
    )

    def rank(pages):
        started = perf_counter()
        result = _rank_metrics(pages, metrics, config, index_factory, count_messages)
        timings["index_and_rank"] = perf_counter() - started
        return result

    def pack(pages, rankings, errors, plans, **kwargs):
        started = perf_counter()
        results = _pack_metrics(
            pages,
            metrics,
            rankings,
            errors,
            config,
            total_pages,
            count_messages,
            plans=plans,
            **kwargs,
        )
        timings["context_pack"] = perf_counter() - started
        return {
            key: replace(value, preparation_seconds=dict(timings)) for key, value in results.items()
        }

    if config.parsing.backend == "native":
        rankings, errors, plans = rank(native)
        return pack(native, rankings, errors, plans)
    if parse_all:
        started = perf_counter()
        pages = parse(path) if parser else parse_pdf(path, config.parsing)
        timings["document_parse"] = perf_counter() - started
        if set(pages) != set(native):
            raise ValueError("parsed page IDs do not match original PDF")
        rankings, errors, plans = rank(pages)
        return pack(pages, rankings, errors, plans)
    rankings, errors, plans = rank(native)
    selected, all_candidates = {}, set()
    for metric_id, ranking in rankings.items():
        hits = {hit["page"]: hit for hit in ranking}
        order = expand_neighbors(
            hits, native, config.retrieval.neighbor_radius, config.retrieval.neighbor_seed_limit
        )
        preamble = [
            str(i) for i in range(1, config.retrieval.preamble_pages + 1) if str(i) in native
        ]
        order = list(dict.fromkeys(preamble + order))
        if config.retrieval.candidate_limit is not None:
            order = order[: config.retrieval.candidate_limit]
        selected[metric_id] = [hits.get(page, {"page": page, "score": None}) for page in order]
        all_candidates.update(order)
    started = perf_counter()

    def parse_selected():
        return parse_pdf_subset(path, all_candidates, parse)

    pages = (
        parse_selected()
        if parser
        else cached_pages(path, config.parsing, parse_selected, subset=all_candidates)
    )
    timings["document_parse"] = perf_counter() - started
    return pack(
        pages,
        selected,
        errors,
        plans,
        preselected=True,
        native_ids=list(native),
        original_rankings=rankings,
    )


def extract_selected_metric(
    metric,
    pages,
    config=None,
    *,
    total_pages=None,
    call=None,
    reviewer=None,
    review_pages=None,
    record_trace=False,
    include_candidate=False,
    count_messages=None,
    chunk_sources=None,
    original_pages=None,
    mode=None,
):
    """Shared extraction dispatch over prepared evidence, without reranking."""
    config = config or ToolkitConfig()
    mode = mode or config.extraction_mode
    if mode == "joint":
        if chunk_sources is not None:
            from .chunk_context import extract_chunks

            return extract_chunks(
                metric,
                pages,
                chunk_sources,
                original_pages,
                config=config,
                call=call,
                reviewer=reviewer,
                include_candidate=include_candidate,
                record_trace=record_trace,
                count_messages=count_messages,
            )
        return extract_metric(
            metric,
            pages,
            config=config,
            total_pages=total_pages,
            call=call,
            reviewer=reviewer,
            review_pages=review_pages,
            include_candidate=include_candidate,
            record_trace=record_trace,
            count_messages=count_messages,
        )
    if reviewer is not None or config.evaluation.require_semantic_review:
        raise ValueError("staged modes do not execute an independent source reviewer")
    if chunk_sources is not None:
        from .chunk_context import validate_chunk_sources

        validate_chunk_sources(pages, chunk_sources, original_pages)
    result = staged_answer(
        metric, pages, config, mode=mode, call=call, count_messages=count_messages
    )
    if chunk_sources is not None:
        from .chunk_context import resolve_chunk_result

        result = resolve_chunk_result(result, chunk_sources, original_pages)
    elif total_pages is not None:
        result["total_pages"] = total_pages
    if not record_trace:
        result.pop("model_trace", None)
    return result


def extract_prepared_metric(
    metric,
    prepared,
    config=None,
    *,
    call=None,
    reviewer=None,
    review_pages=None,
    record_trace=False,
    include_candidate=False,
    count_messages=None,
    mode=None,
):
    config = config or ToolkitConfig()
    if prepared.error:
        return attach_effective_configuration(
            config,
            {
                "status": "error",
                "reason": "document preparation failed",
                "error": prepared.error,
                "pages_searched": [],
                "total_pages": prepared.total_pages,
                "seconds": 0,
            },
        )
    result = extract_selected_metric(
        metric,
        prepared.context.pages,
        config,
        total_pages=prepared.total_pages,
        call=call,
        reviewer=reviewer,
        review_pages=review_pages,
        record_trace=record_trace,
        include_candidate=include_candidate,
        count_messages=count_messages,
        chunk_sources=prepared.chunk_sources,
        original_pages=prepared.original_pages,
        mode=mode,
    )
    if prepared.retrieval_plan is not None:
        result["retrieval_plan"] = prepared.retrieval_plan
    if prepared.chunk_sources is not None:
        return attach_effective_configuration(
            config,
            {
                **result,
                "input_tokens": result.get("input_tokens")
                if result.get("input_tokens") is not None
                else prepared.context.input_tokens,
                "dropped_chunks": prepared.context.dropped,
                "preparation_seconds": prepared.preparation_seconds,
            },
        )
    return attach_effective_configuration(
        config,
        {
            **result,
            "ranked_pages": list(prepared.context.ranked_pages),
            "dropped_pages": prepared.context.dropped,
            "input_tokens": result.get("input_tokens")
            if result.get("input_tokens") is not None
            else prepared.context.input_tokens,
            "ranking_errors": list(prepared.ranking_errors),
            "preparation_seconds": prepared.preparation_seconds,
        },
    )


def extract_document_metric(
    metric,
    config=None,
    *,
    path=None,
    pages=None,
    total_pages=None,
    reviewer=None,
    call=None,
    record_trace=False,
    include_candidate=False,
):
    """Use the configured standard or agent execution over a document."""
    config = config or ToolkitConfig()
    if (path is None) == (pages is None):
        raise ValueError("provide exactly one document path or page mapping")
    if config.decomposition.enabled:
        from .decomposition import extract_decomposed_document_metric

        decomposed = extract_decomposed_document_metric(
            metric,
            config,
            path=path,
            pages=pages,
            total_pages=total_pages,
            reviewer=reviewer,
            record_trace=record_trace,
            include_candidate=include_candidate,
        )
        if decomposed is not None:
            return attach_effective_configuration(config, decomposed)
    if config.execution == "agent":
        from .agent_runtime import run_configured_agent

        if call is not None:
            raise ValueError("agent execution requires a Pydantic AI model, not a JSON callback")
        return attach_effective_configuration(
            config,
            run_configured_agent(
                metric,
                config,
                path=path,
                pages=pages,
                reviewer=reviewer,
                record_trace=record_trace,
            ),
        )
    if path is not None:
        prepared = prepare_pdf_metrics(path, [metric], config)
    elif config.retrieval.unit == "chunk":
        from .documents import ParsedDocument

        prepared = prepare_structured_metrics(
            ParsedDocument(pages, {}),
            [metric],
            config,
            total_pages=total_pages if total_pages is not None else len(pages),
        )
    else:
        prepared = prepare_text_metrics(
            pages,
            [metric],
            config,
            total_pages=total_pages if total_pages is not None else len(pages),
        )
    return extract_prepared_metric(
        metric,
        prepared[metric["id"]],
        config,
        reviewer=reviewer,
        call=call,
        record_trace=record_trace,
        include_candidate=include_candidate,
    )


def _configured_index_factory(config):
    return partial(DocumentIndex, sweep_call=partial(request_model_json, config=config.reviewer))


def configured_reviewer(config, enabled=False):
    if enabled or config.evaluation.require_semantic_review:
        return partial(request_model_json, config=config.reviewer)
    return None
