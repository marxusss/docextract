import io
import json
import unittest
from urllib.error import HTTPError

from metric_toolkit.config import ModelConfig
from metric_toolkit.endpoints import resolve_local_endpoint
from metric_toolkit.errors import ModelError, error_info
from metric_toolkit.model import request_model_json, parse_model_json


CONFIG = ModelConfig(
    base_url="http://127.0.0.1:9999/v1", model="test-model", retry_delay=0, max_output_tokens=100
)


class TransportTests(unittest.TestCase):
    def test_transient_retry_and_explicit_request_settings(self):
        attempts = []

        def opener(request, timeout):
            attempts.append((json.loads(request.data), timeout))
            if len(attempts) == 1:
                raise HTTPError(request.full_url, 503, "busy", {}, None)
            return io.BytesIO(
                json.dumps({"choices": [{"message": {"content": '{"value":7}'}}]}).encode()
            )

        result = request_model_json([], CONFIG, opener=opener)
        self.assertEqual(result, {"value": 7})
        self.assertEqual(len(attempts), 2)
        self.assertEqual(attempts[-1][0]["model"], "test-model")
        self.assertEqual(attempts[-1][0]["max_tokens"], 100)

    def test_response_format_and_usage_metadata_are_available(self):
        payloads = []

        def opener(request, timeout):
            payloads.append(json.loads(request.data))
            return io.BytesIO(
                json.dumps(
                    {
                        "choices": [
                            {"message": {"content": '{"value":7}'}, "finish_reason": "stop"}
                        ],
                        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
                    }
                ).encode()
            )

        data, metadata = request_model_json(
            [],
            CONFIG,
            opener=opener,
            response_format={"type": "json_object"},
            return_metadata=True,
        )
        self.assertEqual(data, {"value": 7})
        self.assertEqual(metadata["usage"]["total_tokens"], 18)
        self.assertEqual(metadata["finish_reason"], "stop")
        self.assertEqual(payloads[-1]["response_format"], {"type": "json_object"})

    def test_nonterminal_response_is_not_a_valid_extraction(self):
        for reason in ("tool_calls", "content_filter", "function_call"):
            with self.subTest(reason=reason):

                def opener(request, timeout):
                    return io.BytesIO(
                        json.dumps(
                            {"choices": [{"finish_reason": reason, "message": {"content": "{}"}}]}
                        ).encode()
                    )

                with self.assertRaisesRegex(ModelError, "completed answer"):
                    request_model_json([], CONFIG, opener=opener)

    def test_assertion_message_is_preserved_and_redacted(self):
        info = error_info("answer", AssertionError("missing evidence at https://host/x"))
        self.assertEqual(info["stage"], "answer")
        self.assertEqual(info["type"], "AssertionError")
        self.assertEqual(info["message"], "missing evidence at [endpoint]")
        self.assertFalse(info["retryable"])

    def test_truncation_retains_safe_token_usage(self):
        def opener(request, timeout):
            return io.BytesIO(
                json.dumps(
                    {
                        "choices": [{"finish_reason": "length", "message": {"content": "private"}}],
                        "usage": {
                            "prompt_tokens": 20,
                            "completion_tokens": 100,
                            "completion_tokens_details": {"reasoning_tokens": 99},
                            "unknown": "private",
                        },
                    }
                ).encode()
            )

        with self.assertRaises(ModelError) as raised:
            request_model_json([], CONFIG, opener=opener)
        metadata = error_info("extraction", raised.exception)["response_metadata"]
        self.assertEqual(metadata["finish_reason"], "length")
        self.assertEqual(metadata["usage"]["completion_tokens_details"]["reasoning_tokens"], 99)
        self.assertNotIn("private", json.dumps(metadata))

    def test_private_trace_preserves_truncated_content_without_credentials(self):
        trace = {}

        def opener(request, timeout):
            return io.BytesIO(
                b'{"choices":[{"finish_reason":"length","message":{"content":"{partial"}}]}'
            )

        with self.assertRaises(ModelError):
            request_model_json(
                [{"role": "user", "content": "document"}],
                CONFIG,
                api_key="SECRET",
                opener=opener,
                trace=trace,
            )
        self.assertEqual(trace["raw_response"], "{partial")
        self.assertEqual(trace["response_metadata"]["finish_reason"], "length")
        self.assertNotIn("SECRET", json.dumps(trace))

    def test_permanent_http_failure_is_not_retried(self):
        attempts = []

        def opener(request, timeout):
            attempts.append(request)
            raise HTTPError(request.full_url, 401, "private", {}, None)

        with self.assertRaises(ModelError) as raised:
            request_model_json([], CONFIG, opener=opener)
        self.assertEqual(raised.exception.code, 401)
        self.assertEqual(len(attempts), 1)

    def test_remote_endpoint_requires_explicit_permission(self):
        remote = ModelConfig(base_url="https://example.org/v1", model="test")
        with self.assertRaisesRegex(ModelError, "allow_remote"):
            request_model_json([], remote, opener=lambda *_: self.fail("network called"))

    def test_local_endpoint_policy_is_separate_from_extraction(self):
        for address in ("127.0.0.1", "192.168.1.20", "100.64.0.10"):
            config = ModelConfig(
                base_url=f"http://{address}:8000/v1", model="test", allow_remote=True
            )
            self.assertEqual(resolve_local_endpoint(config), (config.base_url, "test"))
        for address in ("8.8.8.8", "example.org"):
            config = ModelConfig(
                base_url=f"http://{address}:8000/v1", model="test", allow_remote=True
            )
            with self.assertRaises(ModelError):
                resolve_local_endpoint(config)

    def test_model_context_window_is_enforced_before_transport(self):
        config = ModelConfig(
            base_url="http://127.0.0.1/v1", model="test", context_window=20, max_output_tokens=5
        )
        with self.assertRaisesRegex(ModelError, "context window"):
            request_model_json(
                [],
                config,
                count_messages=lambda _: 16,
                opener=lambda *_a, **_k: self.fail("oversized request sent"),
            )

    def test_json_numbers_cannot_silently_change_decimal_value(self):
        for text in ("9007199254740993.0", "0.1234567890123456789", "1e-400"):
            with self.subTest(text=text), self.assertRaisesRegex(ModelError, "precision"):
                parse_model_json(text)
        self.assertEqual(parse_model_json("9007199254740993"), 9007199254740993)
        self.assertEqual(parse_model_json("123.4500"), 123.45)
        self.assertEqual(parse_model_json("1.25e2"), 125.0)

    def test_truncated_or_invalid_json_is_rejected(self):
        for text in (
            '{"value":NaN}',
            '{"value":1e999}',
            '{"value":1,"value":2}',
            '{"value":',
            None,
        ):
            with self.subTest(text=text), self.assertRaises(ModelError):
                parse_model_json(text)
        self.assertEqual(
            parse_model_json('\x60\x60\x60json\n{"value":7}\n\x60\x60\x60'), {"value": 7}
        )

        def truncated(request, timeout):
            return io.BytesIO(
                b'{"choices":[{"finish_reason":"length","message":{"content":"{}"}}]}'
            )

        with self.assertRaisesRegex(ModelError, "token limit"):
            request_model_json([], CONFIG, opener=truncated)
