"""Extensible tool registry, validated schemas, TTL cache, and resilient core research tools.

Starts with two core tools (``search_knowledge_base`` and ``web_search``) registered
behind ``ToolRegistry``. External web backends enforce Pydantic input validation,
jittered exponential backoff retries on transient failures, per-backend circuit
breakers, and automatic Tavily-to-DuckDuckGo failover.
"""

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import ddgs.exceptions as ddgs_exc
import httpx
from ddgs import DDGS
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field, field_validator

from src.citations import canonicalize_url, is_valid_http_url
from src.errors import CircuitBreaker, classify_error, retry_with_backoff
from src.retrieval import BaseRetriever
from src.security import fence_untrusted, truncate_text
from src.state import SourceRecord

TAVILY_SEARCH_URL = "https://api.tavily.com/search"
DEFAULT_MAX_SNIPPET_CHARS = 450


class KnowledgeBaseSearchArgs(BaseModel):
    """Validated input schema for ``search_knowledge_base``."""

    query: str = Field(
        min_length=1,
        max_length=500,
        description="Search terms for internal ERP, WMS, MES, and AI governance documents.",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=6,
        description="Maximum number of Markdown sections to retrieve (1 to 6).",
    )

    @field_validator("query")
    @classmethod
    def _require_non_blank_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must contain non-whitespace characters.")
        return cleaned


class WebSearchArgs(BaseModel):
    """Validated input schema for ``web_search``."""

    query: str = Field(
        min_length=1,
        max_length=400,
        description="Concise web search query (1 to 400 characters).",
    )
    max_results: int = Field(
        default=4,
        ge=1,
        le=6,
        description="Maximum number of web search results to return (1 to 6).",
    )

    @field_validator("query")
    @classmethod
    def _require_non_blank_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must contain non-whitespace characters.")
        return cleaned


@dataclass(frozen=True)
class ToolExecutionResult:
    """Structured output returned by an internal tool runner.

    Separates the fenced text delivered to the model inside a ``ToolMessage`` from
    the typed ``SourceRecord`` entries stored in ``ResearchState["sources"]``.
    When ``error`` is non-None alongside valid ``sources``, it records a non-fatal
    degradation note (such as backend failover).
    """

    content: str
    sources: list[SourceRecord]
    error: str | None = None


ToolRunner = Callable[[dict[str, Any]], ToolExecutionResult]


@dataclass(frozen=True)
class ToolSpec:
    """Pairs a LangChain tool schema, optional Pydantic validator, and structured Python runner."""

    schema: BaseTool
    runner: ToolRunner
    args_model: type[BaseModel] | None = None


class TTLCache:
    """Thread-safe bounded in-memory cache with per-entry time-to-live expiration."""

    def __init__(
        self,
        ttl_seconds: float = 300.0,
        max_entries: int = 256,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl = max(0.0, ttl_seconds)
        self._max_entries = max(1, max_entries)
        self._clock = clock
        self._lock = threading.Lock()
        self._store: OrderedDict[str, tuple[float, ToolExecutionResult]] = OrderedDict()

    @staticmethod
    def _normalize_key(key: str) -> str:
        return " ".join(key.strip().lower().split())

    def get(self, key: str) -> ToolExecutionResult | None:
        """Return a non-expired cached result for ``key``, or ``None`` on a miss."""
        if self._ttl <= 0.0:
            return None
        norm_key = self._normalize_key(key)
        with self._lock:
            entry = self._store.get(norm_key)
            if entry is None:
                return None
            expires_at, value = entry
            if self._clock() >= expires_at:
                del self._store[norm_key]
                return None
            self._store.move_to_end(norm_key)
            return value

    def set(self, key: str, value: ToolExecutionResult) -> None:
        """Insert or update ``key`` with a fresh TTL window, evicting oldest entries past capacity."""
        if self._ttl <= 0.0:
            return
        norm_key = self._normalize_key(key)
        with self._lock:
            self._store[norm_key] = (self._clock() + self._ttl, value)
            self._store.move_to_end(norm_key)
            while len(self._store) > self._max_entries:
                self._store.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)


class ToolRegistry:
    """Registry decoupling tool definitions and validation from LangGraph node orchestration."""

    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        """Register a ``ToolSpec`` under its LangChain tool name.

        Raises:
            ValueError: If a tool with the same name is already registered.
        """
        name = spec.schema.name
        if name in self._specs:
            raise ValueError(f"Tool {name!r} is already registered.")
        self._specs[name] = spec

    def names(self) -> list[str]:
        """Return registered tool names in registration order."""
        return list(self._specs.keys())

    def langchain_tools(self) -> list[BaseTool]:
        """Return LangChain ``BaseTool`` schemas for ``llm.bind_tools(...)``."""
        return [spec.schema for spec in self._specs.values()]

    def execute(self, name: str, args: dict[str, Any]) -> ToolExecutionResult:
        """Validate ``args`` against the tool's Pydantic schema (if set) and run the tool.

        Args:
            name: Registered tool name emitted in ``AIMessage.tool_calls``.
            args: Raw argument dictionary produced by the model.

        Returns:
            ``ToolExecutionResult`` containing fenced model text and extracted ``SourceRecord``s.

        Raises:
            KeyError: If ``name`` is not registered.
            pydantic.ValidationError: If ``args`` fail the registered ``args_model`` constraints.
        """
        if name not in self._specs:
            raise KeyError(f"Unknown tool: {name!r}. Registered tools: {self.names()}")
        spec = self._specs[name]
        validated_args = (
            spec.args_model.model_validate(args).model_dump()
            if spec.args_model is not None
            else args
        )
        return spec.runner(validated_args)


def _normalize_ddgs_rows(
    raw_results: list[dict[str, Any]],
    max_results: int,
) -> list[dict[str, str]]:
    """Keep only ``ddgs`` rows carrying valid absolute HTTP/HTTPS URLs."""
    normalized: list[dict[str, str]] = []
    for item in raw_results:
        url = str(item.get("href") or item.get("url") or "").strip()
        if not is_valid_http_url(url):
            continue
        title = str(item.get("title") or url or "Web Result").strip()
        snippet = str(item.get("body") or item.get("snippet") or "").strip()
        normalized.append({"title": title, "url": url, "snippet": snippet})
        if len(normalized) >= max_results:
            break
    return normalized


def _default_ddgs_search(query: str, max_results: int, timeout_seconds: float) -> list[dict[str, str]]:
    """Query DuckDuckGo via ``ddgs`` and return normalized results with valid HTTP/HTTPS URLs.

    Filters out relative redirect paths (such as ``/go/v1/...``) emitted by some rotating
    ``ddgs`` backends and retries once with direct-URL engines when needed.
    """
    fetch_count = max_results + 2
    with DDGS(timeout=int(timeout_seconds)) as client:
        raw_results = list(client.text(query, max_results=fetch_count))
        normalized = _normalize_ddgs_rows(raw_results, max_results)
        if not normalized and raw_results:
            fallback_raw = list(
                client.text(
                    query,
                    max_results=fetch_count,
                    backend="bing,google,yahoo,duckduckgo",
                )
            )
            normalized = _normalize_ddgs_rows(fallback_raw, max_results)
    return normalized


def _default_tavily_search(
    query: str,
    max_results: int,
    api_key: str,
    timeout_seconds: float,
) -> list[dict[str, str]]:
    """Query the Tavily REST search endpoint via ``httpx`` and normalize results."""
    payload = {
        "api_key": api_key,
        "query": query,
        "max_results": max_results,
        "search_depth": "basic",
        "include_answer": False,
    }
    response = httpx.post(TAVILY_SEARCH_URL, json=payload, timeout=timeout_seconds)
    response.raise_for_status()
    data = response.json()
    normalized: list[dict[str, str]] = []
    for item in data.get("results", []):
        url = str(item.get("url") or "").strip()
        title = str(item.get("title") or url or "Web Result").strip()
        snippet = str(item.get("content") or "").strip()
        if url or snippet:
            normalized.append({"title": title, "url": url or "unknown-url", "snippet": snippet})
    return normalized


def build_default_tool_registry(
    retriever: BaseRetriever,
    *,
    tavily_api_key: str | None = None,
    cache_ttl_seconds: float = 300.0,
    timeout_seconds: float = 10.0,
    max_tool_retries: int = 2,
    cache: TTLCache | None = None,
    tavily_breaker: CircuitBreaker | None = None,
    ddgs_breaker: CircuitBreaker | None = None,
    ddgs_search_fn: Callable[[str, int, float], list[dict[str, str]]] | None = None,
    tavily_search_fn: Callable[[str, int, str, float], list[dict[str, str]]] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> ToolRegistry:
    """Build a ``ToolRegistry`` populated with the two core research tools.

    Tools registered:
        1. ``search_knowledge_base``: Validated lexical BM25 retrieval over local Markdown docs.
        2. ``web_search``: Validated live web search with jittered transient retries,
           per-backend circuit breakers, TTL caching, and automatic Tavily -> DuckDuckGo failover.

    Args:
        retriever: Local knowledge-base retriever implementing ``BaseRetriever``.
        tavily_api_key: Optional Tavily API key enabling Tavily as primary web backend.
        cache_ttl_seconds: TTL window in seconds for ``web_search`` caching.
        timeout_seconds: HTTP timeout in seconds for external search requests.
        max_tool_retries: Total attempts per backend on retryable transient exceptions.
        cache: Optional pre-constructed ``TTLCache`` (injectable for tests).
        tavily_breaker: Optional ``CircuitBreaker`` guarding Tavily calls.
        ddgs_breaker: Optional ``CircuitBreaker`` guarding DuckDuckGo calls.
        ddgs_search_fn: Optional injectable DuckDuckGo function for deterministic unit tests.
        tavily_search_fn: Optional injectable Tavily function for deterministic unit tests.
        sleep_fn: Sleep callable passed to ``retry_with_backoff`` (injectable for tests).

    Returns:
        Configured ``ToolRegistry`` instance.
    """
    web_cache = cache if cache is not None else TTLCache(ttl_seconds=cache_ttl_seconds)
    tavily_cb = tavily_breaker or CircuitBreaker("tavily_search")
    ddgs_cb = ddgs_breaker or CircuitBreaker("duckduckgo_search")
    run_ddgs = ddgs_search_fn or _default_ddgs_search
    run_tavily = tavily_search_fn or _default_tavily_search

    @tool(args_schema=KnowledgeBaseSearchArgs)
    def search_knowledge_base(query: str, top_k: int = 3) -> str:
        """Search internal ERP, WMS, MES, and enterprise AI reference documents.

        Use this tool for manufacturing concepts, OEE benchmarks, ERP/WMS/MES workflows,
        integration bottlenecks, and phased autonomous agent governance guidelines.
        """
        return query  # Schema placeholder; execution is routed through ToolSpec.runner.

    @tool(args_schema=WebSearchArgs)
    def web_search(query: str, max_results: int = 4) -> str:
        """Search the public web for recent 2025-2026 trends, benchmarks, external facts, and news.

        Keep queries concise and specific. Use this tool when information is not covered
        by internal documents or requires up-to-date external sources.
        """
        return query  # Schema placeholder; execution is routed through ToolSpec.runner.

    def run_kb_search(args: dict[str, Any]) -> ToolExecutionResult:
        query = str(args["query"])
        top_k = int(args["top_k"])
        hits = retriever.search(query, top_k=top_k)
        if not hits:
            return ToolExecutionResult(
                content=(
                    f"No local knowledge-base sections matched query {query!r}. "
                    "Consider reformulating the query or using web_search."
                ),
                sources=[],
            )

        blocks: list[str] = []
        sources: list[SourceRecord] = []
        for hit in hits:
            chunk = hit.chunk
            title = f"{chunk.doc_title} — {chunk.section}"
            snippet = truncate_text(chunk.content, max_chars=DEFAULT_MAX_SNIPPET_CHARS)
            sources.append(
                SourceRecord(
                    id="",
                    title=title,
                    location=chunk.location,
                    tool="search_knowledge_base",
                    snippet=snippet,
                )
            )
            block_text = f"Title: {title}\nLocation: {chunk.location}\nContent:\n{chunk.content}"
            blocks.append(fence_untrusted("kb_excerpt", block_text))

        return ToolExecutionResult(content="\n\n".join(blocks), sources=sources)

    def _call_ddgs(query: str, max_results: int) -> list[dict[str, str]]:
        def _invoke() -> list[dict[str, str]]:
            try:
                return run_ddgs(query, max_results, timeout_seconds)
            except ddgs_exc.DDGSException as exc:
                # ddgs v9 raises DDGSException("No results found.") on empty matches rather
                # than returning []. Normalize that exact case to [] so zero-hit queries do
                # not log false upstream errors or trip the circuit breaker.
                if not isinstance(exc, (ddgs_exc.RatelimitException, ddgs_exc.TimeoutException)):
                    if str(exc).strip().lower().rstrip(".") == "no results found":
                        return []
                raise

        return ddgs_cb.call(
            lambda: retry_with_backoff(
                _invoke,
                max_attempts=max_tool_retries,
                sleep_fn=sleep_fn,
            )
        )

    def _call_tavily(query: str, max_results: int) -> list[dict[str, str]]:
        assert tavily_api_key is not None
        return tavily_cb.call(
            lambda: retry_with_backoff(
                lambda: run_tavily(query, max_results, tavily_api_key, timeout_seconds),
                max_attempts=max_tool_retries,
                sleep_fn=sleep_fn,
            )
        )

    def run_web_search(args: dict[str, Any]) -> ToolExecutionResult:
        query = str(args["query"])
        max_results = int(args["max_results"])

        cache_key = f"{query}::{max_results}"
        cached = web_cache.get(cache_key)
        if cached is not None:
            return cached

        failover_note: str | None = None
        if tavily_api_key:
            try:
                results = _call_tavily(query, max_results)
            except Exception as tavily_exc:
                classified = classify_error(tavily_exc)
                failover_note = (
                    f"[UPSTREAM_FAILOVER] Tavily failed ({classified.summary}); "
                    "succeeded via DuckDuckGo fallback."
                )
                results = _call_ddgs(query, max_results)
        else:
            results = _call_ddgs(query, max_results)

        if not results:
            return ToolExecutionResult(
                content=(
                    f"No web search results matched query {query!r}. "
                    "Try a shorter or broader search query."
                ),
                sources=[],
                error=failover_note,
            )

        blocks: list[str] = []
        sources: list[SourceRecord] = []
        for item in results:
            url = canonicalize_url(item["url"])
            if not is_valid_http_url(url):
                continue
            title = item["title"]
            snippet = truncate_text(item["snippet"], max_chars=DEFAULT_MAX_SNIPPET_CHARS)
            sources.append(
                SourceRecord(
                    id="",
                    title=title,
                    location=url,
                    tool="web_search",
                    snippet=snippet,
                )
            )
            block_text = f"Title: {title}\nURL: {url}\nSnippet:\n{item['snippet']}"
            blocks.append(fence_untrusted("web_result", block_text))

        if not sources:
            return ToolExecutionResult(
                content=(
                    f"No web search results with valid URLs matched query {query!r}. "
                    "Try a shorter or broader search query."
                ),
                sources=[],
                error=failover_note,
            )

        result = ToolExecutionResult(
            content="\n\n".join(blocks),
            sources=sources,
            error=failover_note,
        )
        web_cache.set(cache_key, result)
        return result

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            schema=search_knowledge_base,
            runner=run_kb_search,
            args_model=KnowledgeBaseSearchArgs,
        )
    )
    registry.register(
        ToolSpec(
            schema=web_search,
            runner=run_web_search,
            args_model=WebSearchArgs,
        )
    )
    return registry
