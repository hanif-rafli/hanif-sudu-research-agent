"""Typed error classification, retry policies, and circuit-breaker resilience utilities.

Provides narrow-before-broad exception classification tailored to LangGraph,
LangChain Core, Google GenAI, ``httpx``, ``ddgs``, Pydantic, and SQLite so
transient faults retry with jittered exponential backoff while permanent
authentication, configuration, and validation errors fail fast or return
structured diagnostic messages.
"""

import random
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import TypeVar

import ddgs.exceptions as ddgs_exc
import google.genai.errors as genai_errors
import httpx
import langchain_google_genai.chat_models as lc_genai
from langchain_core.exceptions import OutputParserException
from langchain_core.tools import ToolException
from langgraph.errors import GraphRecursionError
from pydantic import ValidationError

from src.config import ConfigurationError

T = TypeVar("T")

RETRYABLE_HTTP_STATUS_CODES: frozenset[int] = frozenset(
    {408, 409, 429, 434, 500, 502, 503, 504, 529}
)


class ErrorCategory(StrEnum):
    """Canonical failure categories governing retry, failover, and degradation behavior."""

    TRANSIENT = "TRANSIENT"
    VALIDATION = "VALIDATION"
    CONFIGURATION_AUTH = "CONFIGURATION_AUTH"
    UPSTREAM_PERMANENT = "UPSTREAM_PERMANENT"
    CIRCUIT_OPEN = "CIRCUIT_OPEN"
    RECURSION_LIMIT = "RECURSION_LIMIT"
    STORAGE = "STORAGE"
    UNKNOWN = "UNKNOWN"


class CircuitOpenError(RuntimeError):
    """Raised when a circuit breaker blocks calls to a degraded external backend."""

    def __init__(self, service_name: str, retry_after_seconds: float) -> None:
        self.service_name = service_name
        self.retry_after_seconds = max(0.0, retry_after_seconds)
        super().__init__(
            f"{service_name} circuit breaker is open; retry after {self.retry_after_seconds:.1f}s."
        )


@dataclass(frozen=True)
class ClassifiedError:
    """Structured error metadata used for retry predicates, ``error_log``, and ``ToolMessage``."""

    category: ErrorCategory
    retryable: bool
    summary: str
    llm_guidance: str


def _http_status_code(exc: BaseException) -> int | None:
    """Extract an HTTP status code from ``httpx.HTTPStatusError`` or ``google.genai`` errors."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code
    return None


def classify_error(exc: BaseException) -> ClassifiedError:
    """Classify an exception narrow-before-broad into a ``ClassifiedError``.

    Args:
        exc: Raised exception instance from an LLM call, tool execution, or storage layer.

    Returns:
        ``ClassifiedError`` indicating failure category, retryability, concise summary,
        and actionable guidance suitable for returning to the model in a ``ToolMessage``.
    """
    exc_name = type(exc).__name__
    detail = str(exc).strip() or exc_name

    # 1. Fatal authentication, permission, model, or configuration errors (never retry).
    if isinstance(
        exc,
        (
            ConfigurationError,
            lc_genai.GoogleAuthenticationError,
            lc_genai.GooglePermissionDeniedError,
            lc_genai.GoogleModelNotFoundError,
            lc_genai.GoogleInvalidRequestError,
        ),
    ):
        return ClassifiedError(
            category=ErrorCategory.CONFIGURATION_AUTH,
            retryable=False,
            summary=f"{exc_name}: {detail}",
            llm_guidance="Configuration or authentication failed; halt and report to the user.",
        )

    # 2. Circuit breaker fast-fail.
    if isinstance(exc, CircuitOpenError):
        return ClassifiedError(
            category=ErrorCategory.CIRCUIT_OPEN,
            retryable=False,
            summary=f"{exc_name}: {detail}",
            llm_guidance=(
                "This external tool backend is temporarily quarantined after repeated failures. "
                "Do not repeat the same call; rely on other available tools or partial findings."
            ),
        )

    # 3. Graph recursion budget exhaustion.
    if isinstance(exc, GraphRecursionError):
        return ClassifiedError(
            category=ErrorCategory.RECURSION_LIMIT,
            retryable=False,
            summary=f"{exc_name}: {detail}",
            llm_guidance="Execution step budget reached; synthesize from gathered evidence.",
        )

    # 4. Persistence / SQLite storage errors.
    if isinstance(exc, sqlite3.Error):
        return ClassifiedError(
            category=ErrorCategory.STORAGE,
            retryable=False,
            summary=f"{exc_name}: {detail}",
            llm_guidance="Local checkpoint storage failed.",
        )

    # 5. Model-recoverable input validation, schema, and unknown-tool errors.
    if isinstance(exc, (ValidationError, ToolException, OutputParserException, KeyError, ValueError, TypeError)):
        return ClassifiedError(
            category=ErrorCategory.VALIDATION,
            retryable=False,
            summary=f"{exc_name}: {detail}",
            llm_guidance=(
                "The tool call arguments or tool name were invalid. Correct the arguments "
                "or tool name before retrying, or proceed without this tool."
            ),
        )

    # 6. Transient LLM, search, and transport failures (retryable with backoff).
    if isinstance(
        exc,
        (
            lc_genai.GoogleRateLimitError,
            lc_genai.GoogleTimeoutError,
            lc_genai.GoogleConnectionError,
            genai_errors.ServerError,
            ddgs_exc.RatelimitException,
            ddgs_exc.TimeoutException,
            httpx.TimeoutException,
            httpx.TransportError,
            ConnectionError,
            TimeoutError,
        ),
    ):
        return ClassifiedError(
            category=ErrorCategory.TRANSIENT,
            retryable=True,
            summary=f"{exc_name}: {detail}",
            llm_guidance=(
                "The external service experienced a temporary rate limit, timeout, or network error. "
                "Do not repeat the exact same failing call; proceed with remaining tools or partial evidence."
            ),
        )

    # 7. HTTP status errors (split transient 408/409/429/434/5xx from permanent 4xx).
    if isinstance(exc, (httpx.HTTPStatusError, genai_errors.ClientError)):
        status = _http_status_code(exc)
        if status in RETRYABLE_HTTP_STATUS_CODES:
            return ClassifiedError(
                category=ErrorCategory.TRANSIENT,
                retryable=True,
                summary=f"{exc_name} (HTTP {status}): {detail}",
                llm_guidance=(
                    f"Upstream API returned transient HTTP {status}. "
                    "Proceed with remaining tools or partial verified evidence."
                ),
            )
        if isinstance(exc, genai_errors.ClientError) and status in {401, 403, 404}:
            return ClassifiedError(
                category=ErrorCategory.CONFIGURATION_AUTH,
                retryable=False,
                summary=f"{exc_name} (HTTP {status}): {detail}",
                llm_guidance="Model API authentication or model identifier is invalid.",
            )
        return ClassifiedError(
            category=ErrorCategory.UPSTREAM_PERMANENT,
            retryable=False,
            summary=f"{exc_name} (HTTP {status}): {detail}",
            llm_guidance=(
                f"Upstream tool API rejected the request with HTTP {status}. "
                "Do not retry identically; use other available tools or partial findings."
            ),
        )

    # 8. Non-transient DuckDuckGo errors.
    if isinstance(exc, ddgs_exc.DDGSException):
        return ClassifiedError(
            category=ErrorCategory.UPSTREAM_PERMANENT,
            retryable=False,
            summary=f"{exc_name}: {detail}",
            llm_guidance=(
                "DuckDuckGo search returned an error. Proceed with search_knowledge_base "
                "or existing verified sources."
            ),
        )

    return ClassifiedError(
        category=ErrorCategory.UNKNOWN,
        retryable=False,
        summary=f"{exc_name}: {detail}",
        llm_guidance=(
            "An unexpected tool error occurred. Proceed using other available tools or partial findings."
        ),
    )


def is_transient_llm_error(exc: Exception) -> bool:
    """Retry predicate for LangGraph ``RetryPolicy`` on LLM nodes.

    Returns ``True`` strictly for transient rate-limit, timeout, connection, and 5xx
    errors, and ``False`` for authentication, model-not-found, and validation errors.
    """
    return classify_error(exc).retryable


def retry_with_backoff(
    operation: Callable[[], T],
    *,
    max_attempts: int = 2,
    initial_delay: float = 0.4,
    backoff_factor: float = 2.0,
    max_delay: float = 8.0,
    jitter: bool = True,
    is_retryable: Callable[[Exception], bool] = is_transient_llm_error,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    """Execute ``operation`` with exponential backoff on retryable exceptions.

    Args:
        operation: Zero-argument callable performing an external I/O request.
        max_attempts: Maximum total attempts including the initial call.
        initial_delay: Base sleep interval in seconds after the first failure.
        backoff_factor: Multiplicative backoff factor per subsequent failure.
        max_delay: Ceiling on sleep interval in seconds.
        jitter: When ``True``, multiplies the delay by a uniform factor in ``[0.5, 1.5]``.
        is_retryable: Predicate deciding whether an exception warrants retrying.
        sleep_fn: Sleep callable (injectable as a no-op in unit tests).

    Returns:
        The return value of ``operation`` upon success.

    Raises:
        Exception: Re-raises the final exception when attempts are exhausted or
            ``is_retryable(exc)`` returns ``False``.
    """
    attempts = max(1, max_attempts)
    delay = max(0.0, initial_delay)

    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except Exception as exc:
            if attempt >= attempts or not is_retryable(exc):
                raise
            wait_seconds = min(delay, max_delay)
            if jitter and wait_seconds > 0.0:
                wait_seconds *= random.uniform(0.5, 1.5)
            if wait_seconds > 0.0:
                sleep_fn(wait_seconds)
            delay *= backoff_factor

    raise RuntimeError("retry_with_backoff exited loop unexpectedly.")


class CircuitBreaker:
    """Thread-safe circuit breaker guarding an external tool backend.

    States:
        - Closed: Calls pass through; a success resets consecutive failure count to 0.
        - Open: After ``failure_threshold`` consecutive failures, subsequent calls raise
          ``CircuitOpenError`` immediately for ``cooldown_seconds``.
        - Half-Open: Once ``cooldown_seconds`` elapses, the next call probes recovery;
          a success closes the circuit, while a failure re-opens it.
    """

    def __init__(
        self,
        service_name: str,
        *,
        failure_threshold: int = 3,
        cooldown_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.service_name = service_name
        self.failure_threshold = max(1, failure_threshold)
        self.cooldown_seconds = max(0.0, cooldown_seconds)
        self._clock = clock
        self._lock = threading.Lock()
        self._consecutive_failures = 0
        self._opened_at: float | None = None

    @property
    def is_open(self) -> bool:
        """Return ``True`` if the breaker is currently blocking calls."""
        with self._lock:
            if self._opened_at is None:
                return False
            return (self._clock() - self._opened_at) < self.cooldown_seconds

    def call(self, operation: Callable[[], T]) -> T:
        """Execute ``operation`` when closed or half-open; raise ``CircuitOpenError`` when open."""
        with self._lock:
            if self._opened_at is not None:
                elapsed = self._clock() - self._opened_at
                if elapsed < self.cooldown_seconds:
                    raise CircuitOpenError(self.service_name, self.cooldown_seconds - elapsed)

        try:
            result = operation()
        except Exception:
            with self._lock:
                self._consecutive_failures += 1
                if self._consecutive_failures >= self.failure_threshold:
                    self._opened_at = self._clock()
            raise

        with self._lock:
            self._consecutive_failures = 0
            self._opened_at = None
        return result
