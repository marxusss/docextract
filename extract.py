"""Extract user-defined metrics from a PDF or directory of PDFs."""

import argparse
import json
import sys
from pathlib import Path
from dataclasses import replace

from jsonschema.exceptions import SchemaError

from metric_toolkit.config import load_config
from metric_toolkit.documents import parse_pdf
from metric_toolkit.errors import error_info
from metric_toolkit.grounding import check_metric
from metric_toolkit.pipeline import (
    prepare_pdf_metrics,
    extract_prepared_metric,
    configured_reviewer,
    extract_document_metric,
)


def input_documents(path):
    if path.is_file() and path.suffix.lower() == ".pdf":
        return [(path.name, path)]
    if path.is_dir():
        return sorted(
            (pdf.relative_to(path).as_posix(), pdf)
            for pdf in path.rglob("*")
            if pdf.is_file() and pdf.suffix.lower() == ".pdf"
        )
    return []


def metric_definitions(args):
    if args.metrics:
        if args.prompt is not None or args.schema:
            raise ValueError("--metrics cannot be combined with --prompt or --schema")
        metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    elif args.prompt is not None or args.schema:
        schema = (
            json.loads(args.schema.read_text(encoding="utf-8"))
            if args.schema
            else {"type": "string"}
        )
        description = args.prompt
        if description is None:
            description = (
                schema.get("description") or schema.get("title")
                if isinstance(schema, dict)
                else None
            )
            description = description or "Extract the information defined by the supplied schema."
        metrics = [{"id": "result", "description": description, "schema": schema}]
    else:
        raise ValueError("--metrics, --prompt or --schema is required for extraction")
    if not isinstance(metrics, list) or not metrics:
        raise ValueError("metrics must be a nonempty list")
    for metric in metrics:
        check_metric(metric)
    if len({metric["id"] for metric in metrics}) != len(metrics):
        raise ValueError("duplicate metric IDs")
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="PDF file or directory of PDFs")
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--schema", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--parse-only", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--decompose",
        action="store_true",
        help="Extract large schemas as bounded sub-schemas and merge the results",
    )
    parser.add_argument(
        "--decomposition-chunk-size",
        type=int,
        help="Maximum non-array top-level properties per decomposition request (default 12)",
    )
    parser.add_argument(
        "--trace", action="store_true", help="Save private model exchanges to output"
    )
    args = parser.parse_args(argv)
    if args.trace and not args.output:
        parser.error("--trace requires --output; traces can contain confidential text")
    documents = input_documents(args.pdf)
    if not documents:
        parser.error("input must be a PDF or a directory containing PDFs")
    config_path = args.config or Path(__file__).resolve().parent / "configs/generic.json"
    config = load_config(config_path)
    if args.decompose or args.decomposition_chunk_size is not None:
        config = replace(
            config,
            decomposition=replace(
                config.decomposition,
                enabled=args.decompose
                or args.decomposition_chunk_size is not None
                or config.decomposition.enabled,
                **(
                    {"max_properties_per_request": args.decomposition_chunk_size}
                    if args.decomposition_chunk_size is not None
                    else {}
                ),
            ),
        )
    if not args.parse_only:
        try:
            metrics = metric_definitions(args)
        except (OSError, ValueError, SchemaError) as exc:
            parser.error(str(exc))
        if args.judge:
            config = replace(
                config, evaluation=replace(config.evaluation, require_semantic_review=True)
            )
        reviewer = configured_reviewer(config, args.judge)
    print(
        json.dumps(
            {
                "config": str(config_path.resolve()),
                "execution": config.execution,
                "retrieval": config.retrieval.strategy,
                "unit": config.retrieval.unit,
                "max_pages": config.retrieval.max_pages,
                "embedding_model": config.embedding.model,
                "embedding_device": config.embedding.device,
                "max_output_tokens": config.extraction.max_output_tokens,
                "decomposition": config.decomposition.enabled,
            }
        ),
        file=sys.stderr,
        flush=True,
    )
    results, failures = {}, {}
    for name, pdf in documents:
        try:
            if args.parse_only:
                results[name] = parse_pdf(pdf, config.parsing)
            elif config.execution == "agent":
                results[name] = {
                    metric["id"]: extract_document_metric(
                        metric, config, path=pdf, reviewer=reviewer, record_trace=args.trace
                    )
                    for metric in metrics
                }
            else:
                prepared = prepare_pdf_metrics(pdf, metrics, config)
                results[name] = {
                    metric["id"]: extract_prepared_metric(
                        metric,
                        prepared[metric["id"]],
                        config,
                        reviewer=reviewer,
                        record_trace=args.trace,
                    )
                    for metric in metrics
                }
        except Exception as exc:
            failures[name] = error_info("document", exc)
    output = {"documents": results}
    if failures:
        output["document_errors"] = failures
    serialized = json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False)
    if not args.trace:
        print(serialized)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    return int(
        bool(failures)
        or (
            not args.parse_only
            and any(
                result["status"] == "error"
                for document in results.values()
                for result in document.values()
            )
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
