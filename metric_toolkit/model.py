"""OpenAI-compatible transport and strict JSON decoding."""

from decimal import Decimal, InvalidOperation
from functools import partial
import json
import math
import os
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, ProxyHandler, build_opener

from .config import ModelConfig
from .context import model_token_counter
from .endpoints import _NoRedirect, resolve_endpoint
from .errors import ModelError, error_info

TRANSIENT_HTTP = frozenset({408, 429, 500, 502, 503, 504})


def _reject_constant(value):
    raise ValueError(f"nonfinite JSON constant: {value}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("nonfinite JSON number")
    try:
        exact = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError("invalid decimal number") from exc
    if Decimal(str(value)) != exact:
        raise ModelError("model number loses decimal precision when decoded")
    return value


def parse_model_json(raw):
    if not isinstance(raw, str) or not raw.strip():
        raise ModelError("model response contains no text")
    text = raw.strip()
    fence = re.fullmatch(r"\x60\x60\x60(?:json)?\s*\n(.*?)\n?\x60\x60\x60", text, re.I | re.S)
    if fence:
        text = fence.group(1)
    try:
        return json.loads(
            text,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
            object_pairs_hook=_unique_object,
        )
    except ValueError as exc:
        raise ModelError("model returned invalid JSON") from exc


def _response_metadata(output, choice):
    """Retain only numeric usage and recognized termination status, never content."""
    usage = output.get("usage")
    counts = {}
    if isinstance(usage, dict):
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if type(usage.get(key)) is int and usage[key] >= 0:
                counts[key] = usage[key]
        details = usage.get("completion_tokens_details")
        if isinstance(details, dict):
            reasoning = details.get("reasoning_tokens")
            if type(reasoning) is int and reasoning >= 0:
                counts["completion_tokens_details"] = {"reasoning_tokens": reasoning}
    reason = choice.get("finish_reason")
    return {
        "usage": counts or None,
        "finish_reason": reason
        if reason in ("stop", "length", "tool_calls", "content_filter")
        else None,
    }


def request_model_json(
    messages,
    config=None,
    *,
    api_key=None,
    opener=None,
    count_messages=None,
    schema=None,
    response_format=None,
    return_metadata=False,
    trace=None,
):
    config = config or ModelConfig()
    opener = opener or build_opener(ProxyHandler({}), _NoRedirect()).open
    endpoint, model = resolve_endpoint(config)
    if config.context_window is not None:
        if count_messages is None:
            if not config.tokenizer:
                raise ModelError(
                    "configured context window requires a model-specific token counter"
                )
            count_messages = model_token_counter(config.tokenizer)
        input_tokens = count_messages(messages)
        if input_tokens >= config.context_window or (
            config.max_output_tokens is not None
            and input_tokens + config.max_output_tokens > config.context_window
        ):
            raise ModelError("model input exceeds context window after output reservation")
    headers = {"Content-Type": "application/json"}
    key = api_key if api_key is not None else os.getenv(config.api_key_env)
    if key:
        headers["Authorization"] = "Bearer " + key
    payload = {
        "model": model,
        "messages": messages,
        "temperature": config.temperature,
    }
    if config.max_output_tokens is not None:
        payload["max_tokens"] = config.max_output_tokens
    if config.reasoning_budget_tokens is not None:
        payload["reasoning_budget_tokens"] = config.reasoning_budget_tokens
    if config.reasoning_effort is not None:
        payload["reasoning_effort"] = config.reasoning_effort
    if response_format is not None:
        payload["response_format"] = response_format
    elif config.structured_outputs:
        payload["response_format"] = (
            {
                "type": "json_schema",
                "json_schema": {"name": "extraction", "schema": schema, "strict": True},
            }
            if schema is not None
            else {"type": "json_object"}
        )
    if trace is not None:
        trace.update(
            messages=messages,
            request={k: v for k, v in payload.items() if k != "messages"},
            transport_attempts=[],
        )
    request = Request(
        endpoint + "/chat/completions",
        data=json.dumps(payload, allow_nan=False).encode(),
        headers=headers,
    )
    for attempt in range(config.retries + 1):
        receipt = {}
        if trace is not None:
            trace["transport_attempts"].append(receipt)
        try:
            with opener(request, timeout=config.timeout) as response:
                final_url = getattr(response, "url", endpoint)
                if (
                    isinstance(final_url, str)
                    and urlsplit(final_url).hostname != urlsplit(endpoint).hostname
                ):
                    raise ModelError("model endpoint redirected to a different host")
                output = json.load(response)
            receipt["status"] = "response"
            break
        except HTTPError as exc:
            retryable = exc.code in TRANSIENT_HTTP
            code = exc.code
            exc.close()
            receipt.update(status="http_error", code=code)
            if not retryable or attempt == config.retries:
                raise ModelError(f"model HTTP {code}", code=code, retryable=retryable) from exc
        except (URLError, TimeoutError) as exc:
            receipt.update(status="connection_error", type=type(exc).__name__)
            if attempt == config.retries:
                raise ModelError("model endpoint unavailable or timed out", retryable=True) from exc
        except (ValueError, KeyError, TypeError) as exc:
            receipt.update(status="invalid_response", type=type(exc).__name__)
            raise ModelError("invalid HTTP response from model") from exc
        time.sleep(config.retry_delay * 2**attempt)
    try:
        choice = output["choices"][0]
        metadata = _response_metadata(output, choice)
        raw = choice["message"]["content"]
        if trace is not None:
            trace.update(raw_response=raw, response_metadata=metadata)
        if choice.get("finish_reason") == "length":
            raise ModelError("model output reached its token limit", metadata=metadata)
        if choice.get("finish_reason") not in (None, "stop"):
            raise ModelError("model did not return a completed answer", metadata=metadata)
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ModelError("unexpected model response structure") from exc
    try:
        data = parse_model_json(raw)
    except ModelError as exc:
        exc.metadata = metadata
        raise
    if return_metadata:
        return data, metadata
    return data


def traced_call(call, messages, trace, purpose):
    """Capture private model exchanges only when a caller requests a trace."""
    if trace is None:
        return call(messages)
    entry = {"purpose": purpose, "messages": messages}
    trace.append(entry)
    started = time.perf_counter()
    try:
        if call is request_model_json or (
            isinstance(call, partial) and call.func is request_model_json
        ):
            result = call(messages, trace=entry)
        else:
            result = call(messages)
        entry["parsed_response"] = result
        return result
    except Exception as exc:
        entry["error"] = error_info(purpose, exc)
        raise
    finally:
        entry["seconds"] = time.perf_counter() - started


def trace_usage(trace):
    """Keep logical calls and known provider usage separate from unknown usage."""
    usage = [entry.get("response_metadata", {}).get("usage") or {} for entry in trace]
    return {
        "model_requests": len(trace),
        "transport_attempts": (
            sum(len(entry["transport_attempts"]) for entry in trace)
            if all("transport_attempts" in entry for entry in trace)
            else None
        ),
        **{
            name: (
                sum(item[key] for item in usage)
                if usage and all(key in item for item in usage)
                else None
            )
            for name, key in (
                ("input_tokens", "prompt_tokens"),
                ("output_tokens", "completion_tokens"),
            )
        },
        "unmeasured_requests": sum(
            "prompt_tokens" not in item or "completion_tokens" not in item for item in usage
        ),
    }
