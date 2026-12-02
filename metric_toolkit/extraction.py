"""Extract from already packed evidence. This module never performs retrieval."""

from difflib import SequenceMatcher
from functools import partial
import time
import json

from .config import ToolkitConfig
from .contracts import has_page_content, validate_pages
from .context import model_token_counter
from .coverage import check_source_coverage
from .errors import error_info
from .evidence import (
    describe_quote_mismatch,
    find_source_quote,
    normalize_text,
    quote_mismatch,
)
from .grounding import check_metric, check_value
from .model import request_model_json, trace_usage, traced_call
from .prompts import extraction_messages, review_messages
from .response_schema import extraction_schema, leaves, validate_response_shape


def _rejected(reason):
    return {"status": "review", "reason": reason, "verification": "rejected"}


def _citation_rejection(reason, item, page=None):
    """A rejection that names the failed citation so a repair call can target it."""
    result = _rejected(reason)
    if page is not None:
        result["citation_page"] = page
    if isinstance(item, dict):
        quote = item.get("quote", item.get("exact_quote"))
        if isinstance(quote, str) and quote.strip():
            result["citation_quote"] = quote
        if "path" in item:
            from .grounding import normalize_evidence_path

            result["citation_path"] = normalize_evidence_path(item["path"])
    return result


def validate_citation(item, pages):
    """Return one checked source citation or a validation rejection."""
    if not isinstance(item, dict):
        return _citation_rejection("invalid evidence", item)
    page = str(item.get("page"))
    if page not in pages:
        return _citation_rejection("source page not selected", item, page)
    quote_fields = [item[key] for key in ("quote", "exact_quote") if key in item]
    if not quote_fields or any(not isinstance(q, str) or not q.strip() for q in quote_fields):
        return _citation_rejection("missing or invalid quote field", item, page)
    if len({normalize_text(q) for q in quote_fields}) != 1:
        return _citation_rejection("conflicting quote fields", item, page)
    quote = quote_fields[0]
    match = find_source_quote(quote, pages[page])
    if match is None:
        rejected = _citation_rejection("source quote not found", item, page)
        detail = quote_mismatch(quote, pages[page])
        if detail:
            rejected["quote_mismatch"] = detail
            rejected["mismatch"] = describe_quote_mismatch(detail)
        return rejected
    entry = {"page": page, "quote": quote}
    if match["match_method"] != "literal":
        entry.update(match)
    if "path" in item:
        from .grounding import normalize_evidence_path

        entry["path"] = normalize_evidence_path(item["path"])
    return entry


def validate_extraction_response(raw, metric, pages, *, financial=None):
    if not isinstance(raw, dict) or "value" not in raw:
        return _rejected("invalid extraction response")
    value = raw["value"]
    status = raw.get("status", "ambiguous" if value is None else "extracted")
    if not isinstance(status, str) or status not in {
        "extracted",
        "not_found",
        "ambiguous",
        "unreadable",
    }:
        return _rejected("invalid extraction status")
    if status != "extracted":
        if value is not None:
            return _rejected("non-extracted status contains a value")
        if not validate_response_shape(raw, metric, status):
            return _rejected("invalid extraction response shape")
        return {"status": status, "value": None, "verification": "model_reported"}
    if value is None:
        return _rejected("extracted status contains null value")
    if "schema" not in metric and raw.get("unit") != metric["unit"]:
        return _rejected("invalid unit")
    evidence = raw.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        return _rejected("no source evidence")
    checked = []
    for item in evidence:
        citation = validate_citation(item, pages)
        if citation.get("status") == "review":
            return citation
        checked.append(citation)
    coverage, coverage_reason, coverage_unit = check_source_coverage(
        metric, pages, raw.get("coverage"), value
    )
    if coverage_reason:
        rejected = _rejected(coverage_reason)
        if coverage_unit:
            rejected["coverage_unit"] = coverage_unit
        if coverage is not None:
            rejected["source_coverage"] = coverage
        return rejected
    reason = check_value(
        value, metric, checked, pages, calculations=raw.get("calculations"), financial=financial
    )
    if reason:
        return _rejected(reason)
    if not validate_response_shape(raw, metric, status):
        return _rejected("invalid extraction response shape")
    result = {
        "status": "extracted",
        "value": value,
        "evidence": checked,
        "verification": "structural_only",
    }
    if raw.get("calculations"):
        result["calculations"] = raw["calculations"]
        result["arithmetic_verified"] = True
    if coverage is not None:
        result["source_coverage"] = coverage
    if "schema" in metric:
        null_paths = [path for path, child in leaves(value) if child is None]
        if null_paths:
            result["unverified_null_paths"] = null_paths
        result["complete_extraction"] = not null_paths
    else:
        result["unit"] = metric["unit"]
    return result


def _citation_excerpt(pages, failed, limit=1200):
    """A bounded source window around the failed citation, if the page is available."""
    page = failed.get("citation_page")
    quote = failed.get("citation_quote")
    if page is None or not isinstance(quote, str) or page not in pages:
        return None
    text = pages[page]
    if not isinstance(text, str) or not text.strip():
        return None
    match = SequenceMatcher(None, quote, text, autojunk=False).find_longest_match(
        0, len(quote), 0, len(text)
    )
    if match.size >= 12:
        start = max(0, match.b - match.a - 200)
        return text[start : start + limit]
    return text[:limit]


def _complete(pages, total_pages):
    return (
        total_pages is not None
        and set(pages) == {str(index + 1) for index in range(total_pages)}
        and all(has_page_content(text) for text in pages.values())
    )


def apply_semantic_review(
    result,
    metric,
    pages,
    reviewer,
    review_pages=None,
    total_pages=None,
    chunk_mode=False,
    trace=None,
):
    """Apply the optional independent source review to an extraction result."""
    if result["status"] not in {"extracted", "not_found"}:
        return result
    if reviewer is None:
        return {
            **result,
            "status": "review",
            "reason": "semantic reviewer required but not configured",
        }
    review_pages = pages if review_pages is None else review_pages
    validate_pages(review_pages, None if chunk_mode else total_pages)
    review_complete = not chunk_mode and _complete(review_pages, total_pages)
    try:
        decision = traced_call(
            reviewer,
            review_messages(metric, result, review_pages, review_complete, chunk_mode=chunk_mode),
            trace,
            "semantic_review",
        )
        if (
            not isinstance(decision, dict)
            or type(decision.get("accepted")) is not bool
            or not isinstance(decision.get("reason"), str)
            or not decision["reason"].strip()
        ):
            raise ValueError("invalid semantic review response")
        result["review"] = {
            "accepted": decision["accepted"],
            "reason": decision["reason"],
            "scope": "complete_document" if review_complete else "selected_pages",
        }
        if decision["accepted"]:
            result["verification"] = "semantic_accepted"
        else:
            result.update(
                status="review",
                reason="semantic reviewer rejected",
                verification="semantic_rejected",
            )
    except Exception as exc:
        result.update(
            status="error",
            reason="semantic review failed",
            error=error_info("semantic_review", exc),
        )
    return result


def attach_candidate(result, raw, pages, include_candidate=False):
    """Record a model candidate value even when extraction validation rejected it."""
    if (
        include_candidate
        and isinstance(raw, dict)
        and raw.get("value") is not None
        and raw.get("status", "extracted") == "extracted"
    ):
        result["unverified_candidate_value"] = raw["value"]
        if isinstance(raw.get("evidence"), list):
            result["candidate_source_citations"] = [
                citation
                for item in raw["evidence"]
                if (citation := validate_citation(item, pages)).get("status") != "review"
            ]
    return result


def extract_metric(
    metric,
    pages,
    *,
    call=None,
    config=None,
    total_pages=None,
    reviewer=None,
    review_pages=None,
    include_candidate=False,
    chunk_mode=False,
    record_trace=False,
    count_messages=None,
):
    config = config or ToolkitConfig()
    if not config.evaluation.require_atomic_review:
        return _extract_metric(
            metric,
            pages,
            call=call,
            config=config,
            total_pages=total_pages,
            reviewer=reviewer,
            review_pages=review_pages,
            include_candidate=include_candidate,
            chunk_mode=chunk_mode,
            record_trace=record_trace,
            count_messages=count_messages,
        )
    from .atomic_review import discover_units, verify_units

    check_metric(metric)
    validate_pages(pages, None if chunk_mode else total_pages)
    atomic_call = reviewer or partial(request_model_json, config=config.reviewer)
    trace = []
    try:
        units = discover_units(metric, pages, config, atomic_call, trace)
    except Exception as exc:
        return {
            "status": "error",
            "reason": "atomic source discovery failed",
            "error": error_info("atomic_discovery", exc),
            "pages_searched": list(pages),
            "total_pages": total_pages,
            "atomic_review": {"usage": trace_usage(trace), "scope": "selected_context"},
            **({"atomic_review_trace": trace} if record_trace else {}),
        }
    result = _extract_metric(
        metric,
        pages,
        call=call,
        config=config,
        total_pages=total_pages,
        reviewer=reviewer if config.evaluation.require_semantic_review else None,
        review_pages=review_pages,
        include_candidate=include_candidate,
        chunk_mode=chunk_mode,
        record_trace=record_trace,
        count_messages=count_messages,
    )
    receipt = {"units": units, "scope": "selected_context"}
    if result.get("status") == "extracted":
        try:
            decision = verify_units(metric, pages, units, result, atomic_call, trace)
            receipt.update(decision)
            if not decision["accepted"]:
                result.update(
                    status="review",
                    reason="atomic completeness review rejected",
                    verification="atomic_review_rejected",
                )
            else:
                result["verification"] = "atomic_review_accepted"
        except Exception as exc:
            result.update(
                status="error",
                reason="atomic completeness review failed",
                error=error_info("atomic_review", exc),
            )
    else:
        receipt["accepted"] = False
        receipt["reason"] = "extraction not accepted"
    receipt["usage"] = trace_usage(trace)
    result["atomic_review"] = receipt
    if record_trace:
        result["atomic_review_trace"] = trace
    return result


def _extract_metric(
    metric,
    pages,
    *,
    call=None,
    config=None,
    total_pages=None,
    reviewer=None,
    review_pages=None,
    include_candidate=False,
    chunk_mode=False,
    record_trace=False,
    count_messages=None,
):
    config = config or ToolkitConfig()
    check_metric(metric)
    if chunk_mode and metric.get("require_all_coverage_units"):
        raise ValueError("strict source coverage requires physical page context")
    validate_pages(pages)
    if total_pages is not None and (type(total_pages) is not int or total_pages < len(pages)):
        raise ValueError("invalid total page count")
    if not chunk_mode:
        validate_pages(pages, total_pages)
    if config.decomposition.enabled:
        from .decomposition import extract_decomposed_metric

        decomposed = extract_decomposed_metric(
            metric,
            pages,
            config=config,
            call=call,
            total_pages=total_pages,
            reviewer=reviewer,
            review_pages=review_pages,
            include_candidate=include_candidate,
            chunk_mode=chunk_mode,
            record_trace=record_trace,
            count_messages=count_messages,
        )
        if decomposed is not None:
            return decomposed
    settings = config.retrieval
    if settings.max_input_tokens is not None and count_messages is None:
        if not settings.tokenizer:
            raise ValueError("answer context token limit requires the actual tokenizer")
        count_messages = model_token_counter(settings.tokenizer)
    messages = extraction_messages(metric, pages, chunk_mode=chunk_mode)
    characters = sum(map(len, pages.values()))
    tokens = count_messages(messages) if count_messages is not None else None
    context_overflow = (
        settings.max_characters is not None and characters > settings.max_characters
    ) or (settings.max_input_tokens is not None and tokens > settings.max_input_tokens)
    if context_overflow:
        return {
            "status": "not_run",
            "reason": "context_budget_exceeded",
            "context_budget": {
                "characters": characters,
                "max_characters": settings.max_characters,
                "tokens": tokens,
                "max_input_tokens": settings.max_input_tokens,
            },
            "input_characters": characters,
            "input_tokens": tokens,
            "pages_searched": [],
            "total_pages": total_pages,
            "complete_readable_coverage": False,
            "seconds": 0,
        }
    raw = None
    trace = [] if record_trace else None
    started = time.perf_counter()
    complete = not chunk_mode and _complete(pages, total_pages)
    call = call or partial(
        request_model_json, config=config.extraction, schema=extraction_schema(metric)
    )
    if not pages:
        result = _rejected("no pages selected for extraction")
    elif not any(has_page_content(text) for text in pages.values()):
        result = {
            "status": "unreadable",
            "value": None,
            "reason": "selected pages contain no readable text",
            "verification": "not_attempted",
        }
    else:
        try:
            raw = traced_call(call, messages, trace, "extraction")
            result = validate_extraction_response(raw, metric, pages, financial=config.financial)
            if trace is not None:
                trace[-1]["validation"] = dict(result)
            repair_reasons = []
            for _ in range(config.extraction.evidence_retries):
                if result.get("reason") not in {
                    "source quote not found",
                    "source page not selected",
                    "missing or invalid quote field",
                    "conflicting quote fields",
                    "no source evidence",
                    "numeric value not supported by cited evidence",
                    "value does not satisfy requested schema",
                } and not str(result.get("reason", "")).startswith(
                    (
                        "missing field evidence:",
                        "numeric field not supported by cited evidence:",
                        "string field not supported by cited evidence:",
                        "source coverage:",
                    )
                ):
                    break
                failed = {
                    name: result[name]
                    for name in (
                        "citation_page",
                        "citation_quote",
                        "citation_path",
                        "mismatch",
                    )
                    if result.get(name) is not None
                }
                excerpt = _citation_excerpt(pages, failed)
                if excerpt is not None:
                    failed["source_excerpt"] = excerpt
                repair_lines = [
                    "The previous extraction failed validation: " + str(result["reason"]) + ".",
                ]
                if failed:
                    repair_lines.append(
                        "Failed citation: " + json.dumps(failed, ensure_ascii=False) + "."
                    )
                if result.get("coverage_unit"):
                    repair_lines.append("Coverage unit: " + str(result["coverage_unit"]) + ".")
                repair_lines.extend(
                    [
                        "Previous candidate:",
                        "```json",
                        json.dumps(raw, ensure_ascii=False),
                        "```",
                        "Re-extract from the original document_pages. Use short verbatim "
                        "contiguous quotes with the exact original spelling, punctuation, "
                        "table separators and source page ID; do not expand or paraphrase. "
                        "Correct the citation named above using mismatch and the supplied "
                        "source_excerpt when present. Complete the coverage ledger: every required "
                        "coverage unit needs status cited with a verbatim page quote inside that "
                        "unit's span; a quote from another part of the same page does not satisfy "
                        "the unit. Copy an exact contiguous source substring; do not insert, remove "
                        "or correct characters, even where the source looks irregular. Correct the "
                        "candidate value if necessary; abstain if "
                        "unsupported.",
                        "Return exactly one new JSON object in the extraction response schema. "
                        "Do not repeat this instruction or the previous candidate, and do not add "
                        "validation_error, citation_page, failed_citation, instruction, or "
                        "previous_candidate fields.",
                    ]
                )
                repair_messages = [
                    *messages,
                    {"role": "user", "content": "\n".join(repair_lines)},
                ]
                if (
                    settings.max_input_tokens is not None
                    and count_messages(repair_messages) > settings.max_input_tokens
                ):
                    result["evidence_repair_skipped"] = "context_budget_exceeded"
                    break
                repair_reasons.append(result["reason"])
                raw = traced_call(call, repair_messages, trace, "evidence_repair")
                result = validate_extraction_response(
                    raw, metric, pages, financial=config.financial
                )
                if trace is not None:
                    trace[-1]["validation"] = dict(result)
            if repair_reasons:
                result["evidence_repair_reasons"] = repair_reasons
        except Exception as exc:
            result = {
                "status": "error",
                "reason": "extraction request failed",
                "error": error_info("extraction", exc),
                "verification": "not_completed",
            }
    metadata = (result.get("error") or {}).get("response_metadata") or {}
    if config.decomposition.split_on_length and metadata.get("finish_reason") == "length":
        from dataclasses import replace
        from .decomposition import extract_decomposed_metric, _sum_usage

        retry_config = replace(
            config, decomposition=replace(config.decomposition, max_properties_per_request=1)
        )
        retried = extract_decomposed_metric(
            metric,
            pages,
            config=retry_config,
            call=call,
            total_pages=total_pages,
            reviewer=reviewer,
            review_pages=review_pages,
            include_candidate=include_candidate,
            chunk_mode=chunk_mode,
            record_trace=record_trace,
            count_messages=count_messages,
        )
        if retried is not None:
            initial_usage = trace_usage(trace) if trace is not None else None
            retried["length_retry"] = {
                "initial_error": result.get("error"),
                "initial_usage": initial_usage,
            }
            retried["usage"] = _sum_usage([initial_usage, retried.get("usage")])
            retried["seconds"] = time.perf_counter() - started
            if trace is not None:
                retried["model_trace"] = [*trace, *(retried.get("model_trace") or [])]
            return retried
    if result["status"] == "not_found" and not complete:
        result = {
            "status": "ambiguous",
            "value": None,
            "reason": "complete readable document coverage not established",
            "verification": "model_reported",
        }
    if reviewer is None and config.evaluation.require_semantic_review:
        result = apply_semantic_review(
            result, metric, pages, None, review_pages, total_pages, chunk_mode, trace
        )
    elif reviewer is not None:
        result = apply_semantic_review(
            result,
            metric,
            pages,
            reviewer,
            review_pages,
            total_pages,
            chunk_mode,
            trace,
        )
    result = attach_candidate(result, raw, pages, include_candidate)
    if trace is not None:
        result["model_trace"] = trace
        submissions = [
            entry
            for entry in trace
            if entry["purpose"] != "semantic_review"
            and ("parsed_response" in entry or "raw_response" in entry)
        ]
        if submissions:
            result["first_submission"] = {
                "candidate": submissions[0].get("parsed_response"),
                "validation": submissions[0].get("validation"),
            }
        result["submission_attempts"] = len(submissions)
        result["usage"] = trace_usage(
            [entry for entry in trace if entry["purpose"] != "semantic_review"]
        )
        reviews = [entry for entry in trace if entry["purpose"] == "semantic_review"]
        if reviews:
            result["reviewer_usage"] = trace_usage(reviews)
    return {
        **result,
        "pages_searched": list(pages),
        "input_characters": characters,
        "input_tokens": tokens,
        "total_pages": total_pages,
        "complete_readable_coverage": complete,
        "unreadable_pages": [page for page, text in pages.items() if not has_page_content(text)],
        "seconds": time.perf_counter() - started,
    }
