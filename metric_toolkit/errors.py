"""Structured diagnostics that do not include response bodies or credentials."""

import re
from urllib.error import HTTPError, URLError


class ContextBudgetExceeded(ValueError):
    pass


class ModelError(RuntimeError):
    def __init__(self, message, *, code=None, retryable=False, metadata=None):
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.metadata = metadata


def error_info(stage, exc):
    result = {"stage": stage, "type": type(exc).__name__, "retryable": False}
    if isinstance(exc, ModelError):
        result.update(message=str(exc), code=exc.code, retryable=exc.retryable)
        if exc.metadata is not None:
            result["response_metadata"] = exc.metadata
    elif isinstance(exc, HTTPError):
        result.update(
            message=f"HTTP {exc.code}",
            code=exc.code,
            retryable=exc.code in {408, 429, 500, 502, 503, 504},
        )
    elif isinstance(exc, (URLError, TimeoutError)):
        result.update(message="model or network endpoint unavailable", retryable=True)
    elif isinstance(
        exc,
        (AssertionError, AttributeError, ValueError, RuntimeError, OSError, KeyError, TypeError),
    ):
        message = str(exc)
        message = re.sub(r"https?://\S+", "[endpoint]", message)
        message = re.sub(
            r"(?i)(bearer|api[_ -]?key|authorization|password)\s*[:= ]+\S+",
            r"\1 [redacted]",
            message,
        )
        result["message"] = message[:500] or type(exc).__name__
    else:
        result["message"] = type(exc).__name__
    return result
