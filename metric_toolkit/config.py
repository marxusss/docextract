"""Configuration is optional; callers can instantiate or replace any policy directly."""

from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Optional
import hashlib
import json
import math
import re
from string import ascii_lowercase


def positive(value, name, *, optional=False):
    if value is None and optional:
        return
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def validate_boolean_fields(config):
    for item in fields(config):
        if item.type is bool and type(getattr(config, item.name)) is not bool:
            raise ValueError(f"{item.name} must be boolean")


def requires_dense(strategy, lexical_weight):
    return strategy == "dense" or (strategy in {"rrf", "rrf_decision"} and lexical_weight < 1)


@dataclass(frozen=True)
class RetrievalConfig:
    strategy: str = "lexical"
    unit: str = "page"
    candidate_limit: Optional[int] = None
    rerank_pool_limit: Optional[int] = None
    max_pages: Optional[int] = None
    max_characters: Optional[int] = None
    max_input_tokens: Optional[int] = None
    minimum_lexical_score: Optional[float] = None
    neighbor_radius: int = 0
    preamble_pages: int = 0
    neighbor_seed_limit: Optional[int] = None
    rrf_k: int = 60
    rrf_lexical_weight: float = 0.5
    rrf_rank_limit: Optional[int] = None
    bm25_algorithm: str = "BM25L"
    bm25_tokenization_regex: str = r"(?u)\b\w+\b"
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    bm25_delta: Optional[float] = None
    bm25_epsilon: Optional[float] = None
    tokenizer: Optional[str] = None
    query_normalization: bool = False
    schema_query_mode: str = "combined"
    planner_max_queries: Optional[int] = None
    planner_refinement_rounds: int = 0
    planner_initial_max_pages: Optional[int] = None
    section_reference_routing: bool = False

    def __post_init__(self):
        validate_boolean_fields(self)
        if self.schema_query_mode not in {"combined", "fields", "balanced_fields", "planned"}:
            raise ValueError("unknown schema_query_mode")
        positive(self.planner_max_queries, "planner_max_queries", optional=True)
        if type(self.planner_refinement_rounds) is not int or self.planner_refinement_rounds < 0:
            raise ValueError("planner_refinement_rounds must be a nonnegative integer")
        if self.schema_query_mode == "planned" and self.planner_max_queries is None:
            raise ValueError("planned retrieval requires planner_max_queries")
        if self.schema_query_mode != "planned" and self.planner_refinement_rounds:
            raise ValueError("planner_refinement_rounds requires planned retrieval")
        positive(self.planner_initial_max_pages, "planner_initial_max_pages", optional=True)
        if self.planner_initial_max_pages is not None and (
            self.schema_query_mode != "planned"
            or not self.planner_refinement_rounds
            or self.max_pages is None
            or self.planner_initial_max_pages > self.max_pages
        ):
            raise ValueError("initial page budget requires planned refinement and a page ceiling")
        if self.section_reference_routing and (
            self.schema_query_mode != "planned" or self.unit != "page"
        ):
            raise ValueError("section reference routing requires planned page retrieval")
        if self.unit not in {"page", "chunk"}:
            raise ValueError("retrieval unit must be page or chunk")
        if self.strategy not in {
            "lexical",
            "dense",
            "rrf",
            "decision",
            "bm25_decision",
            "rrf_decision",
            "text_sweep",
            "all_pages",
        }:
            raise ValueError("unknown retrieval strategy")
        for name in (
            "candidate_limit",
            "rerank_pool_limit",
            "max_pages",
            "max_characters",
            "max_input_tokens",
            "neighbor_seed_limit",
            "rrf_rank_limit",
        ):
            positive(getattr(self, name), name, optional=True)
        if type(self.rrf_k) is not int or self.rrf_k != 60:
            raise ValueError("Haystack RRF uses k=60")
        if self.bm25_algorithm not in {"BM25L", "BM25Okapi", "BM25Plus"}:
            raise ValueError("unknown BM25 algorithm")
        try:
            re.compile(self.bm25_tokenization_regex)
        except (TypeError, re.error) as exc:
            raise ValueError("invalid BM25 tokenization regex") from exc
        for name, lower, upper in (
            ("rrf_lexical_weight", 0, 1),
            ("bm25_k1", 0, math.inf),
            ("bm25_b", 0, 1),
            ("bm25_delta", 0, math.inf),
            ("bm25_epsilon", 0, math.inf),
        ):
            value = getattr(self, name)
            if value is None and name in {"bm25_delta", "bm25_epsilon"}:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be numeric")
            if not math.isfinite(value) or not lower <= value <= upper:
                raise ValueError(f"invalid {name}")
        if self.bm25_k1 <= 0:
            raise ValueError("bm25_k1 must be positive")
        if self.bm25_delta is not None and self.bm25_algorithm == "BM25Okapi":
            raise ValueError("delta applies to BM25L and BM25Plus")
        if self.bm25_epsilon is not None and self.bm25_algorithm != "BM25Okapi":
            raise ValueError("epsilon applies to BM25Okapi")
        if type(self.preamble_pages) is not int or self.preamble_pages < 0:
            raise ValueError("preamble_pages must be a nonnegative integer")
        if type(self.neighbor_radius) is not int or self.neighbor_radius < 0:
            raise ValueError("neighbor_radius must be a nonnegative integer")
        if self.minimum_lexical_score is not None and (
            isinstance(self.minimum_lexical_score, bool)
            or not math.isfinite(self.minimum_lexical_score)
        ):
            raise ValueError("minimum_lexical_score must be finite")


@dataclass(frozen=True)
class ParsingConfig:
    backend: str = "native"
    native_engine: str = "pdfium"
    ocr: bool = False
    ocr_fallback: bool = False
    table_structure: bool = True
    device: str = "cpu"
    ocr_backend: Optional[str] = None
    visual_python: Optional[str] = None
    visual_model_dir: Optional[str] = None
    visual_layout_dir: Optional[str] = None
    visual_revision: Optional[str] = None
    visual_dpi: Optional[int] = None
    full_parse_limit: Optional[int] = None
    cache_directory: Optional[str] = None

    def __post_init__(self):
        validate_boolean_fields(self)
        if self.native_engine not in {"pdfium", "pypdf"}:
            raise ValueError("unknown native parser engine")
        if self.backend not in {"docling", "native", "paddleocr", "nemotron"}:
            raise ValueError("unknown parsing backend")
        if self.device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("unknown parsing device")
        if self.ocr_backend not in {None, "auto", "onnxruntime", "torch"}:
            raise ValueError("unknown OCR backend")
        if self.backend == "native" and self.ocr:
            raise ValueError("native PDF text extraction does not support OCR")
        if self.backend in {"paddleocr", "nemotron"}:
            if self.device not in {"cpu", "cuda"}:
                raise ValueError("visual parsers require explicit cpu or cuda")
            if self.full_parse_limit is not None:
                raise ValueError("visual parser comparison requires full document parsing")
        for name in ("visual_python", "visual_model_dir", "visual_layout_dir", "visual_revision"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a nonempty string or null")
        positive(self.visual_dpi, "visual_dpi", optional=True)
        positive(self.full_parse_limit, "full_parse_limit", optional=True)
        if self.cache_directory is not None and not isinstance(self.cache_directory, str):
            raise ValueError("cache_directory must be a path string or null")


@dataclass(frozen=True)
class ModelConfig:
    base_url: Optional[str] = None
    model: Optional[str] = None
    revision: Optional[str] = None
    timeout: float = 180
    max_output_tokens: Optional[int] = None
    reasoning_budget_tokens: Optional[int] = None
    reasoning_effort: Optional[str] = None
    context_window: Optional[int] = None
    tokenizer: Optional[str] = None
    temperature: float = 0
    retries: int = 1
    evidence_retries: int = 1
    retry_delay: float = 1
    allow_remote: bool = False
    structured_outputs: bool = False
    api_key_env: str = "LLM_API_KEY"
    base_url_env: str = "LLM_BASE_URL"
    model_env: str = "LLM_MODEL"

    def __post_init__(self):
        validate_boolean_fields(self)
        positive(self.max_output_tokens, "max_output_tokens", optional=True)
        if self.reasoning_budget_tokens is not None and (
            type(self.reasoning_budget_tokens) is not int or self.reasoning_budget_tokens < 0
        ):
            raise ValueError("reasoning_budget_tokens must be nonnegative")
        if (
            self.reasoning_budget_tokens is not None
            and self.max_output_tokens is not None
            and self.reasoning_budget_tokens > self.max_output_tokens
        ):
            raise ValueError("reasoning budget exceeds output budget")
        if self.reasoning_effort is not None and self.reasoning_effort not in {
            "none",
            "minimal",
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        }:
            raise ValueError("unknown reasoning effort")
        positive(self.context_window, "context_window", optional=True)
        if (
            self.context_window is not None
            and self.max_output_tokens is not None
            and self.context_window <= self.max_output_tokens
        ):
            raise ValueError("context window must exceed output reservation")
        if type(self.retries) is not int or self.retries < 0:
            raise ValueError("retries must be a nonnegative integer")
        if type(self.evidence_retries) is not int or self.evidence_retries < 0:
            raise ValueError("evidence_retries must be a nonnegative integer")
        for name in ("timeout", "retry_delay", "temperature"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid {name}")
        if not self.timeout:
            raise ValueError("timeout must be positive")


@dataclass(frozen=True)
class EmbeddingConfig:
    model: Optional[str] = None
    revision: Optional[str] = None
    device: str = "cpu"
    batch_size: int = 16
    overlap_tokens: int = 0

    def __post_init__(self):
        if self.device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("unknown embedding device")
        positive(self.batch_size, "batch_size")
        if type(self.overlap_tokens) is not int or self.overlap_tokens < 0:
            raise ValueError("overlap_tokens must be a nonnegative integer")


@dataclass(frozen=True)
class DecisionConfig:
    backend: str = "cross_encoder"
    base_url: Optional[str] = None
    allow_remote: bool = False
    timeout: float = 180
    model: Optional[str] = None
    revision: Optional[str] = None
    device: str = "cuda"
    batch_size: int = 4
    overlap_tokens: int = 0
    max_length: Optional[int] = None
    precision: str = "bfloat16"
    instruction: Optional[str] = None

    def __post_init__(self):
        validate_boolean_fields(self)
        positive(self.batch_size, "batch_size")
        positive(self.max_length, "max_length", optional=True)
        if type(self.overlap_tokens) is not int or self.overlap_tokens < 0:
            raise ValueError("overlap_tokens must be a nonnegative integer")
        if self.backend == "systemone" and self.overlap_tokens:
            raise ValueError("overlap_tokens is supported only for cross_encoder")
        if self.backend not in {"cross_encoder", "systemone"}:
            raise ValueError("unknown decision backend")
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("decision timeout must be positive")
        if self.precision not in {"bfloat16", "float16", "float32"}:
            raise ValueError("unsupported inference precision")
        if self.device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("unknown decision device")


@dataclass(frozen=True)
class SweepConfig:
    dpi: int = 180
    vision: bool = False
    retain_irrelevant: bool = False

    def __post_init__(self):
        validate_boolean_fields(self)
        positive(self.dpi, "dpi")


@dataclass(frozen=True)
class EvaluationConfig:
    require_semantic_review: bool = False
    require_atomic_review: bool = False
    atomic_discovery_batch_pages: Optional[int] = None

    def __post_init__(self):
        validate_boolean_fields(self)
        positive(self.atomic_discovery_batch_pages, "atomic_discovery_batch_pages", optional=True)
        if self.atomic_discovery_batch_pages is not None and not self.require_atomic_review:
            raise ValueError("atomic_discovery_batch_pages requires atomic review")


@dataclass(frozen=True)
class FinancialConfig:
    precision: int = 34
    rounding: str = "ROUND_HALF_EVEN"
    allow_negative_denominator: bool = False
    arithmetic_max_bits: int = 4096
    max_calculation_operands: int = len(ascii_lowercase)

    def __post_init__(self):
        validate_boolean_fields(self)
        import decimal

        positive(self.precision, "precision")
        positive(self.arithmetic_max_bits, "arithmetic_max_bits")
        positive(self.max_calculation_operands, "max_calculation_operands")
        if self.max_calculation_operands > len(ascii_lowercase):
            raise ValueError("calculation operands must fit the single-letter formula protocol")
        if self.rounding not in {name for name in dir(decimal) if name.startswith("ROUND_")}:
            raise ValueError("unsupported Decimal rounding mode")


@dataclass(frozen=True)
class ChunkConfig:
    method: str = "auto"
    max_words: Optional[int] = None
    tokenizer: Optional[str] = None
    max_tokens: Optional[int] = None
    split_overlap: int = 0
    candidate_chunks: Optional[int] = None
    final_chunks: Optional[int] = None
    merge_peers: bool = True
    repeat_table_header: bool = True
    preamble_chunks: int = 0
    neighbor_chunks: int = 0

    def __post_init__(self):
        validate_boolean_fields(self)
        if self.method not in {"auto", "token", "docling", "word"}:
            raise ValueError("unknown chunk method")
        positive(self.max_words, "chunk max_words", optional=True)
        positive(self.max_tokens, "chunk max_tokens", optional=True)
        if type(self.split_overlap) is not int or self.split_overlap < 0:
            raise ValueError("chunk split_overlap must be a nonnegative integer")
        if self.method == "word":
            if self.max_words is None or self.max_tokens is not None:
                raise ValueError("word chunking requires max_words, not max_tokens")
            if self.split_overlap >= self.max_words:
                raise ValueError("word overlap must be smaller than max_words")
        elif self.max_words is not None:
            raise ValueError("max_words applies only to word chunking")
        if self.method == "docling" and self.split_overlap:
            raise ValueError("Docling HybridChunker does not implement sliding token overlap")
        if self.max_tokens is not None and self.split_overlap >= self.max_tokens:
            raise ValueError("chunk split_overlap must be smaller than max_tokens")
        positive(self.candidate_chunks, "candidate_chunks", optional=True)
        positive(self.final_chunks, "final_chunks", optional=True)
        if (
            type(self.preamble_chunks) is not int
            or self.preamble_chunks < 0
            or (self.final_chunks is not None and self.preamble_chunks > self.final_chunks)
        ):
            raise ValueError("preamble_chunks must fit final_chunks")
        if type(self.neighbor_chunks) is not int or self.neighbor_chunks < 0:
            raise ValueError("neighbor_chunks must be a nonnegative integer")
        if (
            self.final_chunks is not None
            and self.candidate_chunks is not None
            and self.final_chunks > self.candidate_chunks
        ):
            raise ValueError("final_chunks must fit candidate_chunks")


@dataclass(frozen=True)
class DecompositionConfig:
    enabled: bool = False
    max_properties_per_request: int = 12
    nested_objects: bool = False
    split_on_length: bool = False

    def __post_init__(self):
        validate_boolean_fields(self)
        positive(self.max_properties_per_request, "max_properties_per_request")
        if (self.nested_objects or self.split_on_length) and not self.enabled:
            raise ValueError("nested or adaptive decomposition requires decomposition.enabled")


@dataclass(frozen=True)
class LangExtractConfig:
    max_char_buffer: Optional[int] = None
    extraction_passes: int = 1
    context_window_chars: Optional[int] = None

    def __post_init__(self):
        positive(self.max_char_buffer, "max_char_buffer", optional=True)
        positive(self.extraction_passes, "extraction_passes")
        positive(self.context_window_chars, "context_window_chars", optional=True)


@dataclass(frozen=True)
class AgentConfig:
    langextract_tools: bool = True
    python_execution: bool = False
    request_limit: Optional[int] = None
    output_retries: Optional[int] = None
    max_search_results: Optional[int] = None
    max_pages_per_read: Optional[int] = None
    required_searches: tuple[str, ...] = ()

    def __post_init__(self):
        validate_boolean_fields(self)
        positive(self.request_limit, "agent request_limit", optional=True)
        positive(self.max_search_results, "agent max_search_results", optional=True)
        positive(self.max_pages_per_read, "agent max_pages_per_read", optional=True)
        if self.output_retries is not None and (
            type(self.output_retries) is not int or self.output_retries < 0
        ):
            raise ValueError("agent output_retries must be nonnegative")
        if not isinstance(self.required_searches, (list, tuple)) or any(
            not isinstance(term, str) or not term.strip() for term in self.required_searches
        ):
            raise ValueError("agent required_searches must be non-empty strings")


@dataclass(frozen=True)
class ToolkitConfig:
    execution: str = "standard"
    agent: AgentConfig = field(default_factory=AgentConfig)
    extraction_mode: str = "joint"
    decomposition: DecompositionConfig = field(default_factory=DecompositionConfig)
    langextract: LangExtractConfig = field(default_factory=LangExtractConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    chunking: ChunkConfig = field(default_factory=ChunkConfig)
    parsing: ParsingConfig = field(default_factory=ParsingConfig)
    extraction: ModelConfig = field(default_factory=ModelConfig)
    reviewer: ModelConfig = field(
        default_factory=lambda: ModelConfig(
            api_key_env="REVIEWER_API_KEY",
            base_url_env="REVIEWER_BASE_URL",
            model_env="REVIEWER_MODEL",
        )
    )
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    sweep: SweepConfig = field(default_factory=SweepConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    financial: FinancialConfig = field(default_factory=FinancialConfig)

    def __post_init__(self):
        if self.execution not in {"standard", "agent"}:
            raise ValueError("execution must be standard or agent")
        if self.retrieval.schema_query_mode == "planned":
            if self.execution != "standard" or self.retrieval.strategy == "all_pages":
                raise ValueError("planned retrieval requires ranked standard extraction")
            if self.extraction.max_output_tokens is None:
                raise ValueError("planned retrieval requires bounded extraction.max_output_tokens")
        if self.execution == "agent" and self.retrieval.strategy == "all_pages":
            raise ValueError(
                "agent execution requires an explicit search strategy; all_pages is not one"
            )
        if self.parsing.backend in {"paddleocr", "nemotron"}:
            if self.retrieval.unit == "chunk" and self.chunking.method == "docling":
                raise ValueError("Docling structural chunks require Docling parsing")
        if self.extraction_mode not in {"joint", "value", "staged", "staged_cited"}:
            raise ValueError("unknown extraction mode")
        if self.evaluation.require_atomic_review:
            if self.execution != "standard" or self.extraction_mode != "joint":
                raise ValueError("atomic review requires standard joint extraction")
            if self.reviewer.max_output_tokens is None:
                raise ValueError("atomic review requires bounded reviewer.max_output_tokens")
        if self.decomposition.enabled and self.extraction_mode != "joint":
            raise ValueError("decomposition requires joint extraction mode")
        if self.decomposition.nested_objects or self.decomposition.split_on_length:
            if self.execution != "standard":
                raise ValueError("nested and adaptive decomposition require standard extraction")
        if self.decomposition.split_on_length and self.extraction.max_output_tokens is None:
            raise ValueError("adaptive decomposition requires bounded model output")
        if self.retrieval.unit == "chunk":
            if self.retrieval.strategy != "all_pages" and (
                self.retrieval.candidate_limit is not None
                or self.retrieval.minimum_lexical_score is not None
                or self.retrieval.neighbor_radius
                or self.retrieval.neighbor_seed_limit is not None
                or self.retrieval.preamble_pages
                or self.retrieval.strategy == "text_sweep"
            ):
                raise ValueError("page-only retrieval settings are not supported for chunks")
            if self.embedding.overlap_tokens:
                raise ValueError(
                    "embedding overlap applies to native page windows, not Haystack chunks"
                )

        extraction_tokenizer = self.extraction.tokenizer
        retrieval_tokenizer = self.retrieval.tokenizer
        if (
            extraction_tokenizer
            and retrieval_tokenizer
            and extraction_tokenizer != retrieval_tokenizer
        ):
            raise ValueError("extraction and retrieval tokenizers must agree")
        if extraction_tokenizer and not retrieval_tokenizer:
            object.__setattr__(
                self, "retrieval", replace(self.retrieval, tokenizer=extraction_tokenizer)
            )
        if retrieval_tokenizer and not extraction_tokenizer:
            object.__setattr__(
                self, "extraction", replace(self.extraction, tokenizer=retrieval_tokenizer)
            )
        window = self.extraction.context_window
        if window is not None:
            reservation = self.extraction.max_output_tokens
            available = window - (reservation or 0)
            limit = self.retrieval.max_input_tokens
            if limit is None and reservation is not None:
                object.__setattr__(
                    self, "retrieval", replace(self.retrieval, max_input_tokens=available)
                )
            elif limit is not None and limit > available:
                raise ValueError("input budget exceeds context window after output reservation")


def _apply(config, changes):
    if not isinstance(changes, dict):
        raise ValueError("configuration must be an object")
    allowed = {item.name for item in fields(config)}
    unknown = set(changes) - allowed
    if unknown:
        raise ValueError(f"unknown configuration fields: {sorted(unknown)}")
    updates = {}
    for name, value in changes.items():
        current = getattr(config, name)
        if hasattr(current, "__dataclass_fields__"):
            value = _apply(current, value)
        elif isinstance(current, tuple) and isinstance(value, list):
            value = tuple(value)
        updates[name] = value
    return replace(config, **updates)


def load_config(path=None, *, overrides=None):
    config = ToolkitConfig()
    if path is not None:
        config = _apply(config, json.loads(Path(path).read_text(encoding="utf-8")))
    if overrides is not None:
        config = _apply(config, overrides)
    return config


def config_dict(config):
    return asdict(config)


EFFECTIVE_CONFIGURATION_VERSION = 1


def _configuration_digest(settings):
    return hashlib.sha256(
        json.dumps(settings, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()


def _redacted_configuration(settings):
    settings = json.loads(json.dumps(settings))
    for name in ("extraction", "reviewer"):
        settings[name].pop("base_url", None)
    settings["decision"].pop("base_url", None)
    settings["parsing"]["cache_directory"] = None
    return settings


def effective_configuration(config):
    """Record the behavior-affecting configuration, without endpoints or private paths."""
    settings = _redacted_configuration(config_dict(config))
    return {
        "version": EFFECTIVE_CONFIGURATION_VERSION,
        "configuration": settings,
        "digest": _configuration_digest(settings),
    }


def configuration_digest(configuration):
    if isinstance(configuration, dict) and "configuration" in configuration:
        configuration = configuration["configuration"]
    if not isinstance(configuration, dict):
        raise ValueError("configuration digest requires an object")
    return _configuration_digest(configuration)


def load_effective_configuration(record):
    """Load the effective configuration recorded in a result or configuration artifact."""
    if isinstance(record, (str, Path)):
        record = json.loads(Path(record).read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise ValueError("effective configuration must be an object or JSON path")
    wrapper = record.get("effective_configuration")
    if isinstance(wrapper, dict):
        version = wrapper.get("version", EFFECTIVE_CONFIGURATION_VERSION)
        settings = wrapper.get("configuration")
        digest = wrapper.get("digest")
    elif isinstance(record.get("configuration"), dict):
        version = record.get("configuration_version", EFFECTIVE_CONFIGURATION_VERSION)
        settings = record["configuration"]
        digest = record.get("configuration_digest")
    else:
        version = EFFECTIVE_CONFIGURATION_VERSION
        settings = record
        digest = None
    if not isinstance(settings, dict):
        raise ValueError("effective configuration has no configuration object")
    if version != EFFECTIVE_CONFIGURATION_VERSION:
        raise ValueError("unsupported effective configuration version")
    if digest is not None and digest != _configuration_digest(settings):
        raise ValueError("effective configuration digest does not match")
    return load_config(overrides=settings)


def configuration_mismatches(config, result):
    """Compare declared retrieval policy with what the saved trace actually did."""
    if not isinstance(result, dict):
        return []
    if config.execution == "agent" or result.get("execution") == "agent":
        return []
    if "dropped_chunks" in result and "dropped_pages" not in result:
        return []
    mismatches = []
    total = result.get("total_pages")
    selected = result.get("pages_searched")
    dropped = result.get("dropped_pages") or {}
    ranked = result.get("ranked_pages")
    max_pages = config.retrieval.max_pages
    if isinstance(selected, (list, tuple)) and total is not None:
        if (
            max_pages is None
            and len(selected) < total
            and config.retrieval.max_characters is None
            and config.retrieval.max_input_tokens is None
        ):
            mismatches.append(
                f"retrieval.max_pages is null but {len(selected)} of {total} pages were selected"
            )
        if max_pages is not None and len(selected) > max_pages:
            mismatches.append(
                f"retrieval.max_pages={max_pages} but {len(selected)} pages were selected"
            )
    page_budget = [page for page, reason in dropped.items() if reason == "page_budget"]
    if page_budget and max_pages is None:
        mismatches.append(
            f"{len(page_budget)} pages were dropped for page_budget while retrieval.max_pages is null"
        )
    if config.retrieval.strategy == "all_pages" and ranked:
        if isinstance(ranked, (list, tuple)) and total is not None and len(ranked) != total:
            mismatches.append(
                f"retrieval.strategy=all_pages but only {len(ranked)} of {total} pages were ranked"
            )
    if config.retrieval.strategy == "all_pages" and dropped:
        unexpected = sorted({str(reason) for reason in dropped.values() if reason != "not_ranked"})
        if unexpected:
            mismatches.append(
                "retrieval.strategy=all_pages but pages were dropped for " + ", ".join(unexpected)
            )
    return mismatches


def attach_effective_configuration(config, result):
    """Attach the effective configuration and any trace/config contradictions."""
    if not isinstance(result, dict):
        return result
    result.setdefault("effective_configuration", effective_configuration(config))
    result.setdefault("configuration_mismatches", configuration_mismatches(config, result))
    return result
