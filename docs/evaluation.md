# Evaluation findings

These are historical measurements from development experiments, not scores from this release. The evaluation sets, reference answers, execution harnesses, and raw outputs are not distributed. Sample sizes and metric definitions matter; do not compare unlike cohorts.

| Measurement | Result | Scope |
| --- | ---: | --- |
| FinanceBench dense retrieval: any reference page | 150/150 (100%) | 24-page budget |
| FinanceBench dense retrieval: all reference pages | 148/150 (98.7%) | 24-page budget |
| Dense standard extraction, strict pass | 3/3 | Small pilot, query normalization |
| Dense standard extraction, strict pass | 2/3 | Separate unseen pilot; tied lexical |
| FinanceBench held-out accepted and correct | 7/16 (43.75%) | After free-form acceptance gate; 0 accepted-wrong |
| ExtractBench decomposed candidate score | 0.8211 | 12 cases; before and after completeness gate |
| ExtractBench completeness-penalized accepted score | 0.3856 | 12 cases, 6 accepted; incomplete results score zero |
| DocuBench verbatim reference coverage after ingestion repair | 37.4% to 83.6% | Not answer accuracy |
| Long-document diagnostic: fixed retrieval vs manually allocated evidence | 10/30 vs 24/30 reference spans | Manual allocation, not automated planner performance |
| Independent decision-model pilot | 8/8 reference hits | Small retrieval probe set; not end-to-end accuracy |

The dense standard pilot was the strongest measured standard configuration in its cohort. It used dense page retrieval, query normalization and a 24-page context. The portable accuracy-first profile preserves those retrieval choices, but model service and hardware are configured by the user. It also applies bounded generation, based on separate termination tests; the exact combined profile is not a new measured score.

Large schemas benefited from decomposition but frequently produced incomplete outputs. A completeness gate reduced apparent acceptance by rejecting incomplete groups. Candidate quality and accepted quality must remain distinct. Fixed context can miss important dependencies, and manual allocation results motivate planned retrieval but do not validate it. The latest automatic planning, nested decomposition, and independent completeness-review features have no established held-out accuracy gain.

For dense retrieval, Nemotron 3.5 Embed 8B was used. A Clef 27B decision-model pilot was useful on independent retrieval probes, but the model was not a consistently stronger reranker across cohorts. Do not treat a small pilot as a universal ranking.

The software supports multiple model servers and parsers. Results will vary with document quality, model, configuration and task. These historical aggregate measurements have not been independently reproduced for the public snapshot.
