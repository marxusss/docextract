# Coverage-balanced schema retrieval

This first increment reuses the existing schema-query preparation and configured retrieval strategies. Enable it with:

```json
{"retrieval": {"schema_query_mode": "balanced_fields"}}
```

For schemas with multiple top-level properties, it issues the combined task query and one query per property. It interleaves independent rankings in schema order, taking one previously unseen result from each per round. Rank scores remain local to their originating query. Existing page, character, token, chunk and candidate budgets still govern packing. The existing `combined` and `fields` modes are unchanged; the latter continues using RRF across field rankings. The all-pages strategy skips redundant field rankings.

This policy deliberately trades consensus ranking for diversity. It is not semantic role classification, recursive reference resolution, proof of sufficient evidence, or a guarantee that a field has a relevant result. The combined query retains overall task context. If the budget cannot accommodate all queries, not all fields receive a result. Preamble and neighbor expansion can also consume capacity. The algorithm does not receive reference answers or predefined page locations.

## Model-planned retrieval

Use `retrieval.schema_query_mode: planned` with an explicit positive `planner_max_queries` and a bounded `extraction.max_output_tokens`. The existing extraction model is reused sequentially, not concurrently. The first planner call receives only the task/schema; it proposes open-ended evidence roles and search terms even for a single generic field. The baseline query is retained. Independent rankings are interleaved, not fused by consensus. The optional `planner_refinement_rounds` (default 0) lets the planner inspect the budget-packed retrieved text and request further searches for missing evidence or references. New queries are prioritized after the baseline, rankings are cached, and processing stops on no new queries, unchanged preview or the configured round bound. The existing budgets are preserved; refinement reallocates context rather than silently expanding its limits. With selective PDF parsing the preview is native text, before the final selected-page parse.

The result's `retrieval_plan` records generated roles, queries, order, stop reason and separate planner usage. Malformed plans are retrieval errors, not silent fallback. No coverage units, known page locations, or reference answers are sent to the planner. The model can still produce poor search terms, and evidence coverage is not guaranteed. Agent and all-pages execution do not support this planning mode. Verify on held-out documents before changing defaults.

## Strict source coverage

For tasks that already declare source units, opt in with the metric-level `require_all_coverage_units: true`. Missing required source pages now return review, including the list of missing units. Same-context repair cannot recover absent pages and is not attempted for this failure. Optional missing units do not block acceptance. This is a contract for explicitly declared source units, not an automatic proof that a planner found every relevant source unit. Coverage declarations are optional.

For conditional page-budget expansion, specify `planner_initial_max_pages` below the existing `max_pages` ceiling and enable refinement. The initial retrieval uses the smaller limit; a refinement that generates distinct additional queries permits the full ceiling. If it produces no additional queries, the initial budget remains in force. This is not proof that additional pages are useful; compare it with fixed-budget controls. Character and input-token limits remain hard limits. For strict source coverage, use physical page context; chunk-local identifiers must not be mistaken for physical pages.

## Independent atomic completeness review

Enable `evaluation.require_atomic_review` for standard joint extraction with a bounded configured reviewer model. The reviewer inventories material source facts before extraction (optional `atomic_discovery_batch_pages`), then checks the candidate against the inventory and selected text, including omissions, unsupported claims, and answer-leaf citations. Discovered units must have exact source spans. Missing or contradicted units prevent acceptance; malformed review responses fail closed. The inventory is independent of the candidate and reference answers. It is still model-generated and only covers the selected context; neither a successful review nor an empty inventory proves full-document completeness. Discovery and review usage are reported separately.

## Nested decomposition and bounded length recovery

Opt in with `decomposition.enabled`, `nested_objects` and/or `split_on_length`. Required, nonnullable nested object properties with independently projectable required children can be divided into root-preserving sub-schemas. Arrays remain intact; nested array properties inside a safely splittable object get individual groups. Optional/conditional object branches, explicit coverage/evidence binding contracts, unsupported references and other coupled schemas retain the conservative top-level plan. Merge objects recursively, reject conflicting leaves and revalidate the original schema and citations. If a group hits a reported output length limit, `split_on_length` retries only when a strictly smaller schema partition is available. It does not increase the output cap or repeat an unsplittable array. This is bounded recovery, not a universal solution for large array rows or model loops.

## Structural section routing

With `retrieval.section_reference_routing: true` in planned page mode, build a heading hierarchy once from physical pages. Recognize Markdown headings and explicit numbered headings, track ancestor titles and conservative page ranges, and route explicit section references in search queries to uniquely identified heading anchors. Keep original page text and citations, and preserve other ranking candidates. Duplicate references do not route automatically. The native-text heading parser is heuristic; Markdown headings from layout parsing provide stronger structure. This is not a general document ontology, and ambiguous references still need semantic search. Section routes are recorded in the retrieval plan.
