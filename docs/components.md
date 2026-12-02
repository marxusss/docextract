# Reusable components

The core package is `metric_toolkit`. Its stages are independently configurable.

| Component | Module |
| --- | --- |
| Configuration | `config` |
| Native PDF, layout parsing and OCR | `documents`, `visual_parsers` |
| Page and chunk retrieval | `ranking`, `chunking`, `chunk_retrieval` |
| Lexical/dense retrieval and fusion | `lexical`, `dense`, `haystack_retrieval` |
| Decision model and section planning | `decision`, `typed_decision`, `retrieval_plan`, `section_index` |
| Context packing | `context`, `chunk_context` |
| Extraction and schema contracts | `extraction`, `response_schema`, `decomposition` |
| Source validation and atomic review | `grounding`, `evidence`, `coverage`, `atomic_review` |
| Agent tools and orchestration | `agent_tools`, `agent_runtime`, `agent_resources` |
| End-to-end composition | `pipeline` |

The original physical page IDs are one-based. Chunk-local labels must not be used as physical page IDs. Supply the verified physical page count when preparing external page mappings; absence cannot be inferred from partial context.

Caller-supplied JSON schemas can annotate non-fact citation metadata with `"x-citation-metadata": true`. The annotation exempts citation coordinates from separate fact grounding while preserving schema validation. Actual fact leaves still require source evidence. Coverage units can specify exact source spans and optional labels and answer bindings; strict coverage blocks acceptance when required pages or units are missing. Independent atomic review is limited to the selected context and cannot establish full-document completeness.

Example integration:

```python
from metric_toolkit.config import ToolkitConfig, RetrievalConfig
from metric_toolkit.pipeline import prepare_text_metrics, extract_prepared_metric

pages = {"1": "The service starts in June.", "2": "The service ends in October."}
metric = {
    "id": "start",
    "description": "When does the service start?",
    "schema": {"type": "string"},
}
config = ToolkitConfig(retrieval=RetrievalConfig(strategy="all_pages"))
prepared = prepare_text_metrics(pages, [metric], config, total_pages=2)
# Supply your own model callable or configure the supported endpoint.
result = extract_prepared_metric(metric, prepared["start"], config, call=my_model)
```
