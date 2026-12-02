"""Harness integration checks using Pydantic AI's own offline FunctionModel."""

import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from metric_toolkit.agent_tools import DocumentTools
from metric_toolkit.agent_runtime import run_agent, validate_candidate

METRIC = {"id": "metric", "description": "Requested metric", "schema": {"type": "number"}}


class AgentTests(unittest.TestCase):
    def documents(self):
        with patch("metric_toolkit.agent_tools.parse_pdf", return_value={"1": "Metric 42"}):
            return DocumentTools("unused", index_factory=Mock())

    def test_absence_requires_coverage(self):
        result = validate_candidate(
            {"status": "not_found", "value": None}, METRIC, self.documents()
        )
        self.assertEqual(result["status"], "ambiguous")

    def test_restricted_scope_does_not_expose_other_pages_or_prove_absence(self):
        with patch(
            "metric_toolkit.agent_tools.parse_pdf",
            return_value={"1": "Metric 42", "2": "Hidden information"},
        ):
            documents = DocumentTools("unused", index_factory=Mock(), allowed_pages=["1"])
        self.assertEqual(set(documents.pages), {"1"})
        with self.assertRaisesRegex(ValueError, "unknown page"):
            documents.read("2")
        documents.read("1")
        result = validate_candidate({"status": "not_found", "value": None}, METRIC, documents)
        self.assertEqual(result["status"], "ambiguous")

    def test_unobserved_quote_rejected(self):
        candidate = {
            "status": "extracted",
            "value": 42,
            "evidence": [{"page": "1", "quote": "Metric 42", "path": ""}],
        }
        self.assertEqual(
            validate_candidate(candidate, METRIC, self.documents())["status"], "review"
        )

    def test_failed_bulk_read_does_not_register_evidence(self):
        documents = self.documents()
        documents.pages["2"] = "Second page"
        original = documents.read

        def interrupted(page, **kwargs):
            if page == "2":
                raise RuntimeError("read failed")
            return original(page, **kwargs)

        with patch.object(documents, "read", side_effect=interrupted):
            with self.assertRaises(RuntimeError):
                documents.read_pages(["1", "2"])
        self.assertEqual(documents.seen, {})

    def test_configured_view_honors_ocr_fallback_and_explicit_views_do_not(self):
        from metric_toolkit.config import ParsingConfig, ToolkitConfig

        config = ToolkitConfig(parsing=ParsingConfig(ocr_fallback=True))
        with patch("metric_toolkit.agent_tools.parse_pdf", return_value={"1": "native"}) as parse:
            documents = DocumentTools("unused", config, index_factory=Mock())
            self.assertTrue(parse.call_args.args[1].ocr_fallback)
            with patch(
                "metric_toolkit.agent_tools.parse_pdf_subset",
                side_effect=lambda path, pages, parser: parser(path),
            ):
                for view in ("layout", "ocr"):
                    documents.read("1", view=view)
                    settings = parse.call_args.kwargs["config"]
                    self.assertFalse(settings.ocr_fallback)
                    self.assertEqual(settings.ocr, view == "ocr")

    def test_native_chunk_configuration_uses_native_parser(self):
        from metric_toolkit.config import RetrievalConfig, ToolkitConfig

        config = ToolkitConfig(retrieval=RetrievalConfig(unit="chunk"))
        with (
            patch("metric_toolkit.agent_tools.parse_pdf", return_value={"1": "native"}) as parse,
            patch("metric_toolkit.agent_tools.parse_structured_pdf") as structured,
        ):
            documents = DocumentTools("unused", config, index_factory=Mock())
            self.assertEqual(documents.primary_view, "native")
            self.assertEqual(parse.call_args.args[1].backend, "native")
            structured.assert_not_called()

    def test_read_has_no_arbitrary_character_limit(self):
        documents = self.documents()
        text = "x" * 17000
        documents.views[("1", "native")] = text
        self.assertEqual(documents.read("1")["text"], text)

    def test_framework_tools_and_grounded_output(self):
        try:
            from pydantic_ai.messages import ModelResponse, ToolCallPart
            from pydantic_ai.models.function import FunctionModel
        except ImportError:
            self.skipTest("optional agent dependency not installed")

        documents = self.documents()
        candidate = {
            "status": "extracted",
            "value": 42,
            "evidence": [{"page": "1", "quote": "Metric 42", "path": ""}],
        }
        calls = []

        def model(messages, info):
            calls.append(messages)
            self.assertIn("value", info.output_tools[0].parameters_json_schema["properties"])
            if len(calls) == 1:
                return ModelResponse(parts=[ToolCallPart("read", {"page": "1"})])
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, candidate)])

        result = run_agent(METRIC, documents, FunctionModel(model))
        self.assertEqual(result["status"], "extracted")
        self.assertEqual(result["value"], 42)
        self.assertEqual(result["usage"]["model_requests"], 2)
        self.assertTrue(result["trace"])
        self.assertEqual(result["usage"]["tool_calls"], 1)
        self.assertEqual(result["usage"]["output_attempts"], 1)
        self.assertEqual(result["first_submission"]["candidate"]["value"], 42)
        self.assertEqual(result["submission_attempts"], 1)

    def test_agent_search_uses_configured_strategy_and_hides_unavailable_reranker(self):
        from pydantic_ai.messages import ModelResponse, ToolCallPart
        from pydantic_ai.models.function import FunctionModel

        documents = self.documents()
        calls = []

        def model(messages, info):
            tools = {item.name: item for item in info.function_tools}
            self.assertNotIn("rerank", tools)
            self.assertNotIn("read_chunk", tools)
            self.assertNotIn("strategy", tools["search"].parameters_json_schema["properties"])
            self.assertNotIn("index", tools["search"].parameters_json_schema["properties"])
            calls.append(messages)
            if len(calls) == 1:
                return ModelResponse(parts=[ToolCallPart("search", {"query": "metric"})])
            return ModelResponse(
                parts=[ToolCallPart("finish", {"status": "ambiguous", "value": None})]
            )

        documents.index.rank.return_value = [{"page": "1", "score": 1.0}]
        result = run_agent(METRIC, documents, FunctionModel(model), require_evidence=False)
        self.assertEqual(result["status"], "ambiguous")
        documents.index.rank.assert_called_once_with("metric", "lexical")

    def test_agent_hides_table_tools_without_structured_tables(self):
        from pydantic_ai.messages import ModelResponse, ToolCallPart
        from pydantic_ai.models.function import FunctionModel

        documents = self.documents()
        seen = []

        def model(messages, info):
            seen.extend(item.name for item in info.function_tools)
            return ModelResponse(
                parts=[ToolCallPart("finish", {"status": "ambiguous", "value": None})]
            )

        result = run_agent(METRIC, documents, FunctionModel(model), require_evidence=False)
        self.assertEqual(result["status"], "ambiguous")
        self.assertNotIn("list_tables", seen)
        self.assertNotIn("read_table", seen)

    def test_agent_exposes_table_tools_with_structured_tables(self):
        from pydantic_ai.messages import ModelResponse, ToolCallPart
        from pydantic_ai.models.function import FunctionModel
        from metric_toolkit.documents import ParsedDocument

        structure = {
            "tables": [
                {
                    "self_ref": "#/tables/0",
                    "prov": [{"page_no": 1}],
                    "data": {"num_rows": 1, "num_cols": 1, "table_cells": []},
                }
            ]
        }
        documents = DocumentTools(
            "unused",
            pages={"1": "Metric 42"},
            structured=ParsedDocument({"1": "Metric 42"}, structure),
            index_factory=Mock(),
        )
        seen = []

        def model(messages, info):
            seen.extend(item.name for item in info.function_tools)
            return ModelResponse(
                parts=[ToolCallPart("finish", {"status": "ambiguous", "value": None})]
            )

        result = run_agent(METRIC, documents, FunctionModel(model), require_evidence=False)
        self.assertEqual(result["status"], "ambiguous")
        self.assertIn("list_tables", seen)
        self.assertIn("read_table", seen)

    def test_native_per_request_context_limit(self):
        from pydantic_ai.messages import ModelResponse, ToolCallPart
        from pydantic_ai.models.function import FunctionModel
        from pydantic_ai.usage import RequestUsage, UsageLimits

        documents = self.documents()
        documents.config = replace(
            documents.config,
            extraction=replace(
                documents.config.extraction, context_window=100, max_output_tokens=10
            ),
        )

        def model(messages, info):
            return ModelResponse(
                parts=[ToolCallPart("read", {"page": "1"})],
                usage=RequestUsage(input_tokens=91, output_tokens=1),
            )

        result = run_agent(METRIC, documents, FunctionModel(model))
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["reason"], "UsageLimitExceeded")
        self.assertEqual(result["usage"]["tool_calls"], 0)
        result = run_agent(
            METRIC,
            documents,
            FunctionModel(model),
            usage_limits=UsageLimits(per_request_input_tokens_limit=50),
        )
        self.assertEqual(result["status"], "error")
        self.assertIn("50", result["error_detail"])

    def test_context_window_enforced_without_explicit_output_limit(self):
        from pydantic_ai.messages import ModelResponse, ToolCallPart
        from pydantic_ai.models.function import FunctionModel
        from pydantic_ai.usage import RequestUsage

        documents = self.documents()
        documents.config = replace(
            documents.config,
            extraction=replace(documents.config.extraction, context_window=100),
        )

        def model(messages, info):
            return ModelResponse(
                parts=[ToolCallPart("read", {"page": "1"})],
                usage=RequestUsage(input_tokens=100, output_tokens=1),
            )

        result = run_agent(METRIC, documents, FunctionModel(model))
        self.assertEqual(result["reason"], "UsageLimitExceeded")
        self.assertEqual(result["input_budget"]["per_request_tokens"], 99)
        self.assertEqual(result["usage"]["tool_calls"], 0)

    def test_rejected_output_retains_observed_citations(self):
        from pydantic_ai.messages import ModelResponse, ToolCallPart
        from pydantic_ai.models.function import FunctionModel
        from pydantic_ai.usage import UsageLimits

        documents = self.documents()
        documents.read("1")
        candidate = {
            "status": "extracted",
            "value": 43,
            "evidence": [{"page": "1", "quote": "Metric 42", "path": ""}],
        }

        def model(messages, info):
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, candidate)])

        result = run_agent(
            METRIC, documents, FunctionModel(model), usage_limits=UsageLimits(request_limit=1)
        )
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["unverified_candidate_value"], 43)
        self.assertEqual(result["candidate_source_citations"], candidate["evidence"])

    def test_agent_rejects_lossy_raw_json_before_native_validation(self):
        from pydantic_ai.messages import ModelResponse, ToolCallPart
        from pydantic_ai.models.function import FunctionModel
        from pydantic_ai.usage import UsageLimits

        documents = self.documents()
        documents.read("1")
        responses = iter(
            [
                '{"status":"extracted","value":42.00000000000000001,'
                '"evidence":[{"page":"1","quote":"Metric 42","path":""}]}',
                '{"status":"extracted","value":42,'
                '"evidence":[{"page":"1","quote":"Metric 42","path":""}]}',
            ]
        )

        def model(messages, info):
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, next(responses))])

        result = run_agent(
            METRIC, documents, FunctionModel(model), usage_limits=UsageLimits(request_limit=2)
        )
        self.assertEqual(result["status"], "extracted")
        self.assertEqual(result["value"], 42)
        self.assertEqual(result["submission_attempts"], 2)
        self.assertIsNone(result["first_submission"]["candidate"])

    def test_owned_model_client_closes_after_run(self):
        from unittest.mock import AsyncMock
        from pydantic_ai.messages import ModelResponse, ToolCallPart
        from pydantic_ai.models.function import FunctionModel
        from pydantic_ai.usage import UsageLimits

        class OwnedModel(FunctionModel):
            client = Mock(close=AsyncMock())

        for value, expected in ((42, "extracted"), (43, "error")):
            with self.subTest(value=value):
                documents = self.documents()
                documents.read("1")
                candidate = {
                    "status": "extracted",
                    "value": value,
                    "evidence": [{"page": "1", "quote": "Metric 42", "path": ""}],
                }
                model = OwnedModel(
                    lambda messages, info: ModelResponse(
                        parts=[ToolCallPart(info.output_tools[0].name, candidate)]
                    )
                )
                model.client.close.reset_mock()
                with patch("metric_toolkit.agent_runtime.local_model", return_value=model):
                    result = run_agent(METRIC, documents, usage_limits=UsageLimits(request_limit=1))
                self.assertEqual(result["status"], expected)
                model.client.close.assert_awaited_once()

    def test_invalid_final_output_retries_then_terminates(self):
        try:
            from pydantic_ai.messages import ModelResponse, ToolCallPart
            from pydantic_ai.models.function import FunctionModel
        except ImportError:
            self.skipTest("optional agent dependency not installed")

        for invalid_value in (43, "not a number"):
            with self.subTest(invalid_value=invalid_value):
                documents = self.documents()
                calls = []

                def model(messages, info):
                    calls.append(messages)
                    self.assertNotIn("validate", {tool.name for tool in info.function_tools})
                    if len(calls) == 1:
                        return ModelResponse(parts=[ToolCallPart("read", {"page": "1"})])
                    candidate = {
                        "status": "extracted",
                        "value": invalid_value if len(calls) == 2 else 42,
                        "evidence": [{"page": "1", "quote": "Metric 42", "path": ""}],
                    }
                    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, candidate)])

                result = run_agent(METRIC, documents, FunctionModel(model))
                self.assertEqual(result["status"], "extracted")
                self.assertEqual(result["value"], 42)
                self.assertEqual(result["usage"]["model_requests"], 3)
                self.assertEqual(result["submission_attempts"], 2)
                self.assertEqual(result["first_submission"]["candidate"]["value"], invalid_value)


if __name__ == "__main__":
    unittest.main()
