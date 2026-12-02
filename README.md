# DocExtract

A configurable Python application for extracting information from documents with natural-language instructions or caller-defined JSON schemas. It returns structured results with source-page citations and explicit validation status.

## Quick start

Python 3.13 is used for development. Install uv, then run:

```sh
uv sync --locked --extra native-pdf --extra lexical
uv run python extract.py document.pdf --prompt "List the main requirements and deadlines."
uv run python extract.py document.pdf --schema schema.json
uv run python extract.py documents/ --parse-only --output data/parsed.json
uv run python playground.py
```

Configure an authorized OpenAI-compatible inference service using `LLM_BASE_URL`, `LLM_MODEL`, and `LLM_API_KEY` if required. The application does not start a model server. No API key or proprietary endpoint is bundled. The playground is at http://127.0.0.1:8765/ and is intended only for local, single-user use.

A prompt alone requests a string result. A supplied schema controls the output shape; the application does not automatically generate a schema. You can combine instructions and a schema, or pass multiple definitions with `--metrics metrics.json`. For example:

```json
{"type":"object","properties":{"title":{"type":"string"},"deadlines":{"type":"array","items":{"type":"string"}}},"required":["title","deadlines"]}
```

## Configuration

| Profile | Purpose |
| --- | --- |
| `configs/generic.json` | Portable lexical baseline, native PDF parsing with optional OCR |
| `configs/accuracy-first.json` | Dense page retrieval with query normalization; bounded generation |
| `configs/agent.json` | Optional bounded agent search and read tools |
| `configs/complex-schema.json` | Experimental planned retrieval and nested decomposition |
| `configs/example.json` | Starting point for custom dense settings |

Install `--extra models` for embeddings or cross-encoder inference, `--extra layout` for Docling, `--extra structured-retrieval` for structured chunking, and `--extra agent` for Pydantic AI execution. Optional LangExtract and agent Python support have separate extras. OCR needs a supported installed backend. Model weights and runtime services are supplied by the user. GPU selection, context and output limits, endpoints and retrieval options are configurable. Choose limits appropriate to your model and task. Copy a profile to an ignored private configuration and pass it with `--config`.

The accuracy-first profile uses NVIDIA Nemotron 3.5 Embed 8B and a low reasoning-effort request with a 65,536-token output limit, based on prior local experiments. These settings are not universal recommendations: adapt them for other inference services. The agent and complex-schema profiles are opt-in examples, not proven accuracy improvements. Agent Python execution is disabled by default; enabling it can permit host-level code execution.

Remote model endpoints require explicit permission and may receive source document content. Never commit documents, credentials, private config or output traces. The browser server is loopback-only.

## Architecture

PDF parsing and OCR → page or chunk indexing → retrieval and optional reranking → context packing → schema-driven extraction → source and value validation. Optional decomposition, model-planned retrieval, source coverage, independent atomic review and agent execution reuse these components.

See [retrieval and decomposition](docs/retrieval-and-decomposition.md), [agent read budgets](docs/agent-read-budgets.md), [component API](docs/components.md), and [evaluation findings](docs/evaluation.md).

`extracted` means the candidate passed configured validation, not that the answer is guaranteed correct. `not_found` requires complete readable-page coverage and is not proof of absence. `review`, `ambiguous`, `unreadable`, and `error` distinguish uncertainty and failure. Inspect important outputs against the original sources. `--trace` saves private model exchanges and should only be used deliberately.

## Development

```sh
uv sync --locked --extra native-pdf --extra lexical --extra dev --extra static-analysis --extra agent --extra test-fixtures --extra langextract --extra agent-python
uv run --no-sync python -m unittest discover -v
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy
```

CI runs offline application tests, structured retrieval and browser verification. The source includes no evaluation datasets or benchmark runners. See [third-party attribution](THIRD_PARTY.md).
