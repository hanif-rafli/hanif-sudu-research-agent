"""Unit tests for typed exception classification, backoff retries, and circuit breakers."""

import sqlite3

import ddgs.exceptions as ddgs_exc
import httpx
import langchain_google_genai.chat_models as lc_genai
import pytest
from langchain_core.exceptions import OutputParserException
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel, ValidationError

from src.errors import (
    CircuitBreaker,
    CircuitOpenError,
    ErrorCategory,
    classify_error,
    is_transient_llm_error,
    retry_with_backoff,
)


def _http_status_error(status_code: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://api.tavily.com/search")
    response = httpx.Response(status_code, request=request)
    return httpx.HTTPStatusError(f"HTTP {status_code}", request=request, response=response)


def test_classify_error_distinguishes_transient_auth_validation_and_permanent() -> None:
    """Custom classifier separates retryable 429/5xx/timeouts from permanent 401/404/validation errors."""
    rate_limit = lc_genai.GoogleRateLimitError("429 quota exceeded")
    assert classify_error(rate_limit).category == ErrorCategory.TRANSIENT
    assert is_transient_llm_error(rate_limit) is True

    auth_err = lc_genai.GoogleAuthenticationError("401 invalid api key")
    assert classify_error(auth_err).category == ErrorCategory.CONFIGURATION_AUTH
    assert is_transient_llm_error(auth_err) is False

    not_found = lc_genai.GoogleModelNotFoundError("404 model retired")
    assert classify_error(not_found).category == ErrorCategory.CONFIGURATION_AUTH
    assert is_transient_llm_error(not_found) is False

    assert classify_error(_http_status_error(429)).category == ErrorCategory.TRANSIENT
    assert classify_error(_http_status_error(503)).category == ErrorCategory.TRANSIENT
    assert classify_error(_http_status_error(401)).category == ErrorCategory.UPSTREAM_PERMANENT
    assert classify_error(_http_status_error(422)).category == ErrorCategory.UPSTREAM_PERMANENT

    assert classify_error(ddgs_exc.RatelimitException("429")).category == ErrorCategory.TRANSIENT
    assert classify_error(ddgs_exc.TimeoutException("timed out")).category == ErrorCategory.TRANSIENT
    assert classify_error(OutputParserException("malformed json")).category == ErrorCategory.VALIDATION
    assert classify_error(CircuitOpenError("tavily", 30.0)).category == ErrorCategory.CIRCUIT_OPEN
    assert classify_error(GraphRecursionError("limit")).category == ErrorCategory.RECURSION_LIMIT
    assert classify_error(sqlite3.OperationalError("locked")).category == ErrorCategory.STORAGE

    class _Schema(BaseModel):
        count: int

    with pytest.raises(ValidationError) as exc_info:
        _Schema(count="bad")  # type: ignore[arg-type]
    assert classify_error(exc_info.value).category == ErrorCategory.VALIDATION


def test_retry_with_backoff_retries_transient_and_fails_fast_on_permanent() -> None:
    """Transient errors retry up to max_attempts; permanent errors fail on attempt 1."""
    transient_attempts = 0
    sleeps: list[float] = []

    def flaky_op() -> str:
        nonlocal transient_attempts
        transient_attempts += 1
        if transient_attempts < 3:
            raise ddgs_exc.TimeoutException("temporary timeout")
        return "ok"

    result = retry_with_backoff(
        flaky_op,
        max_attempts=3,
        initial_delay=0.1,
        jitter=False,
        sleep_fn=sleeps.append,
    )
    assert result == "ok"
    assert transient_attempts == 3
    assert len(sleeps) == 2

    permanent_attempts = 0

    def permanent_fail() -> str:
        nonlocal permanent_attempts
        permanent_attempts += 1
        raise _http_status_error(401)

    with pytest.raises(httpx.HTTPStatusError):
        retry_with_backoff(permanent_fail, max_attempts=3, sleep_fn=lambda _s: None)
    assert permanent_attempts == 1


def test_circuit_breaker_lifecycle_closed_open_half_open_closed() -> None:
    """CircuitBreaker opens after threshold failures and recovers once cooldown elapses."""
    now = [0.0]
    breaker = CircuitBreaker("ddgs", failure_threshold=2, cooldown_seconds=30.0, clock=lambda: now[0])

    for _ in range(2):
        with pytest.raises(ConnectionError):
            breaker.call(lambda: (_ for _ in ()).throw(ConnectionError("down")))

    assert breaker.is_open is True
    with pytest.raises(CircuitOpenError):
        breaker.call(lambda: "should not execute")

    now[0] = 31.0
    assert breaker.is_open is False
    assert breaker.call(lambda: "recovered") == "recovered"
    assert breaker.is_open is False
