import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from metric_toolkit.config import load_config
from metric_toolkit.documents import ParsedDocument
from metric_toolkit.pipeline import prepare_structured_metrics, prepare_text_metrics
from metric_toolkit.retrieval_plan import execute_retrieval_plan


def config(rounds=0, initial_pages=None, max_pages=2):
    return load_config(
        overrides={
            "retrieval": {
                "schema_query_mode": "planned",
                "planner_max_queries": 3,
                "planner_refinement_rounds": rounds,
                "max_pages": max_pages,
                "planner_initial_max_pages": initial_pages,
            },
            "extraction": {"max_output_tokens": 1024},
        }
    )


class RetrievalPlanTests(unittest.TestCase):
    def setUp(self):
        self.metric = {
            "id": "task",
            "description": "Extract the applicable requirements",
            "schema": {"type": "object", "properties": {"rules": {"type": "array"}}},
        }

    def test_planner_uses_request_not_reference_labels_and_refines_once(self):
        metric = {
            **self.metric,
            "coverage_units": [{"id": "secret", "page": "99", "text": "GOLD"}],
        }
        calls, searches = [], []
        responses = iter(
            [
                {"queries": [{"role": "condition", "query": "threshold"}]},
                {"queries": [{"role": "definition", "query": "dependent term"}]},
            ]
        )

        def call(messages):
            calls.append(json.loads(messages[1]["content"]))
            return next(responses)

        def rank(query):
            searches.append(query)
            return {"threshold": ["2"], "dependent term": ["3"]}.get(query, ["1", "4"])

        hits, plan = execute_retrieval_plan(
            metric,
            config(1),
            rank,
            lambda hit: hit,
            lambda hits, limit: {page: "See dependent term" for page in hits[:limit]},
            call=call,
        )
        self.assertEqual(hits, ["1", "3", "2", "4"])
        self.assertNotIn("coverage_units", calls[0]["task"])
        self.assertNotIn("retrieved_text", calls[0])
        self.assertEqual(set(calls[1]["retrieved_text"]), {"1", "2"})
        self.assertEqual(len(searches), 3)
        self.assertEqual(plan["usage"]["model_requests"], 2)

    def test_page_pipeline_obeys_budget_and_records_plan(self):
        class Index:
            def __init__(self, pages, config):
                pass

            def rank(self, query):
                page = "2" if query == "threshold" else "1"
                return [{"page": page, "score": 1}]

        with patch(
            "metric_toolkit.retrieval_plan.request_model_json",
            return_value={"queries": [{"role": "condition", "query": "threshold"}]},
        ):
            prepared = prepare_text_metrics(
                {"1": "Primary", "2": "Threshold", "3": "Other"},
                [self.metric],
                config(),
                index_factory=Index,
            )["task"]
        self.assertIsNone(prepared.error)
        self.assertEqual(set(prepared.context.pages), {"1", "2"})
        self.assertEqual(prepared.retrieval_plan["rounds"][0]["queries"][0]["role"], "condition")

    def test_final_packing_respects_conditional_expansion(self):
        class Index:
            def __init__(self, pages, config):
                pass

            def rank(self, query):
                return [{"page": str(i), "score": 4 - i} for i in range(1, 4)]

        initial = {"queries": [{"role": "condition", "query": "threshold"}]}
        for followup, count in (
            ({"queries": []}, 1),
            ({"queries": [{"role": "definition", "query": "dependent term"}]}, 3),
        ):
            with patch(
                "metric_toolkit.retrieval_plan.request_model_json",
                side_effect=[initial, followup],
            ):
                prepared = prepare_text_metrics(
                    {"1": "Primary", "2": "Threshold", "3": "Other"},
                    [self.metric],
                    config(1, initial_pages=1, max_pages=3),
                    index_factory=Index,
                )["task"]
            self.assertIsNone(prepared.error)
            self.assertEqual(len(prepared.context.pages), count)
            self.assertEqual(prepared.retrieval_plan["effective_max_pages"], count)

    def test_chunk_pipeline_uses_planned_ranking_and_physical_page_budget(self):
        from dataclasses import replace

        class Index:
            def __init__(self, document, settings):
                pass

            def retrieve_candidates(self, query):
                page = "2" if query == "threshold" else "1"
                return [
                    SimpleNamespace(
                        id=page,
                        content="Threshold" if page == "2" else "Primary",
                        meta={"pages": [page], "item_refs": []},
                    )
                ]

            def select_ranked(self, hits, strategy):
                return hits

        settings = config()
        settings = replace(settings, retrieval=replace(settings.retrieval, unit="chunk"))
        with patch(
            "metric_toolkit.retrieval_plan.request_model_json",
            return_value={"queries": [{"role": "condition", "query": "threshold"}]},
        ):
            prepared = prepare_structured_metrics(
                ParsedDocument({"1": "Primary", "2": "Threshold", "3": "Other"}, {}),
                [self.metric],
                settings,
                index_factory=Index,
            )["task"]
        self.assertIsNone(prepared.error)
        self.assertEqual(
            [source["pages"] for source in prepared.chunk_sources.values()], [["1"], ["2"]]
        )
        self.assertEqual(prepared.retrieval_plan["usage"]["model_requests"], 1)

    def test_repeated_queries_stop_refinement(self):
        response = {"queries": [{"role": "condition", "query": "threshold"}]}
        _, plan = execute_retrieval_plan(
            self.metric,
            config(3),
            lambda query: ["1"],
            lambda hit: hit,
            lambda hits, limit: {"1": "Evidence"},
            call=lambda messages: response,
        )
        self.assertEqual(plan["stop_reason"], "no_new_queries")
        self.assertEqual(plan["usage"]["model_requests"], 2)

    def test_expands_page_budget_only_for_new_queries(self):
        initial = {"queries": [{"role": "condition", "query": "threshold"}]}
        additional = {"queries": [{"role": "definition", "query": "dependent term"}]}
        for second, expected in ((initial, 1), (additional, 3)):
            responses = iter([initial, second])
            _, plan = execute_retrieval_plan(
                self.metric,
                config(1, initial_pages=1, max_pages=3),
                lambda query: ["1", "2", "3"],
                lambda hit: hit,
                lambda hits, limit: {page: "Evidence" for page in hits[:limit]},
                call=lambda messages: next(responses),
            )
            self.assertEqual(plan["rounds"][0]["preview_context_ids"], ["1"])
            self.assertEqual(plan["effective_max_pages"], expected)

    def test_rejects_invalid_plan_and_unbounded_configuration(self):
        with self.assertRaises(ValueError):
            execute_retrieval_plan(
                self.metric,
                config(),
                lambda query: [],
                lambda hit: hit,
                lambda hits, limit: {},
                call=lambda messages: {"queries": [{"role": "x", "query": ""}]},
            )
        with self.assertRaises(ValueError):
            load_config(
                overrides={"retrieval": {"schema_query_mode": "planned", "planner_max_queries": 3}}
            )
