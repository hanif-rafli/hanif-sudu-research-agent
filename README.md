# Stateful Research Assistant Agent (LangGraph)

A stateful, multi-turn AI Research Assistant Agent built with Python, LangGraph, Gemini (`langchain-google-genai`), SQLite checkpoint persistence (`SqliteSaver`), a monochrome Streamlit web UI, and a Rich CLI.

## Overview

The agent accepts research topics, routes each turn based on conversation state, decomposes research prompts into structured sub-questions, retrieves evidence concurrently from local documents and live web search, persists conversation checkpoints and verified citations across restarts via SQLite, and recovers from upstream tool, validation, and model failures without crashing the workflow.

For a two-page summary of the graph architecture, design decisions and trade-offs, future improvements, and error-handling challenges, see [Project Write Up.pdf](./Project%20Write%20Up.pdf).

## Architecture

```mermaid
flowchart TD
    START([START]) --> planner["planner<br/>Structured ResearchPlan + Turn-1 Guard"]
    planner -.->|"route == 'research'"| researcher["researcher<br/>Bounded context window + bound tools"]
    planner -.->|"route in {'answer_from_history', 'conversational_or_clarify'}"| responder["responder<br/>Route-aware synthesis + citation post-processing"]
    researcher -.->|"tool_calls AND step_count < max_steps"| tools["tools<br/>Concurrent ThreadPoolExecutor"]
    tools --> researcher
    researcher -.->|"No tool_calls OR step_count >= max_steps"| responder
    responder --> END([END])
```

Solid edges denote fixed transitions; dashed edges denote conditional routers (`route_after_planner`, `route_after_researcher`). Each LLM node (`planner`, `researcher`, `responder`) also attaches a LangGraph `RetryPolicy` and a post-retry `NodeError` `Command` fallback handler (inspectable via `python cli.py --mermaid`).

### Graph Nodes

| Node | Responsibility |
| :--- | :--- |
| **`planner`** | Evaluates bounded conversation history via `with_structured_output(ResearchPlan)` into one of three routes (`research`, `answer_from_history`, `conversational_or_clarify`), decomposes factual queries into 1–4 `sub_questions`, records `turn_error_start_idx` to scope error disclosure to the current turn, resets `step_count = 0`, and overrides `answer_from_history` to `research` on Turn 1 when no prior grounded AI response exists. |
| **`researcher`** | Builds a bounded message window via `build_researcher_messages()` (retaining up to 4 prior user/final-assistant turns without stale tool payloads while keeping the active turn verbatim), invokes Gemini with bound tool schemas (`llm.bind_tools(...)`), and increments `step_count`. |
| **`tools`** | Validates tool arguments against Pydantic schemas, executes parallel `tool_calls` concurrently via `ThreadPoolExecutor` (up to 4 workers), canonicalizes and deduplicates sources, assigns sequential citation IDs (`S1`, `S2`, ...), fences untrusted payloads, and converts tool exceptions into structured `ToolMessage(status="error")` records. |
| **`responder`** | Synthesizes a single-pass route-aware response disclosing strictly current-turn errors (`error_log[turn_error_start_idx:]`). Post-processes output deterministically via `finalize_response_citations()` (`src/citations.py`): strips hallucinated `[S#]` IDs (recording `[CITATION_SANITIZED]`), converts inline web citations to clickable `[[S#]](url)` links, renders a canonical `### Sources` list for cited records only, and omits `### Sources` on zero-citation turns. |

### Shared State (`src/state.py`)

- **Append-only thread channels**: `messages` (`add_messages`), `sources` (`operator.add`), and `error_log` (`operator.add`, preserved as a thread-lifetime audit trail in SQLite).
- **Per-turn overwrite fields**: `route`, `research_plan`, `planner_reasoning`, `turn_error_start_idx`, `step_count`, and `max_steps`.

## Tools & Extensibility

Two core tools are registered behind `ToolRegistry` (`src/tools.py`) so additional tools can be plugged in via `ToolRegistry.register(...)` without modifying graph nodes or edges:

1. **`search_knowledge_base`**: Multi-format document parser supporting `.md` (heading-aware sections), `.txt` (sentence-aligned overlapping word windows), and `.pdf` (per-page text extraction via `pypdf`) ranked with `BM25Okapi` behind the `BaseRetriever` protocol (`src/retrieval.py`). Uses a two-tier storage layout:
   - **Bundled tier (`knowledge_base/`)**: Four git-tracked, deletion-protected manufacturing reference documents (`erp_fundamentals.md`, `wms_operations.md`, `mes_shopfloor.md`, `autonomous_enterprise_agents.md`).
   - **User tier (`data/user_kb/`, gitignored)**: Runtime-managed uploads via `KnowledgeBaseManager` with immediate thread-safe `BM25Retriever.reload()`, enforcing extension allowlisting (`.md`, `.txt`, `.pdf`), a 10 MB file size cap, a 500,000-character extraction cap, path-traversal checks, bundled-filename collision guards, duplicate rejection, and in-memory parse validation before writing to disk.
2. **`web_search`**: Keyless DuckDuckGo (`ddgs` v9) by default, automatically upgrading to Tavily's REST endpoint via `httpx` when `TAVILY_API_KEY` is configured. Fronted by a thread-safe 5-minute `TTLCache`, URL canonicalization (`canonicalize_url()` stripping tracking parameters, fragments, default ports, and trailing slashes), and strict absolute HTTP/HTTPS URL filtering (`is_valid_http_url()`) that discards relative redirect paths (such as `/go/v1/...`) and retries once against direct-URL backends (`bing,google,yahoo,duckduckgo`) when needed. Normalizes `ddgs` v9 `"No results found."` exceptions to empty results rather than false upstream failures.

## Fault Tolerance & Security

- **Typed Error Taxonomy (`src/errors.py`)**: Narrow-before-broad `classify_error()` classifies exceptions across `langchain-google-genai`, `google-genai`, `httpx`, `ddgs.exceptions`, Pydantic `ValidationError`, `OutputParserException`, `GraphRecursionError`, and `sqlite3.Error`, separating transient retries (`429`, `5xx`, timeouts, `ddgs` rate limits/timeouts) from fast-fail authentication/model errors (`401`, `403`, `404`).
- **LangGraph `RetryPolicy` + `NodeError` Handlers (`src/graph.py`, `src/nodes.py`)**: All three LLM nodes attach `RetryPolicy(retry_on=is_transient_llm_error)` and post-retry `error_handler` callbacks returning explicit `Command(update=..., goto=...)` transitions (deterministic fallback planning on parser failure, degraded excerpt report preserving verified sources if final synthesis fails) while immediately re-raising authentication errors.
- **Tool-Layer Resilience (`src/tools.py`)**: Strict Pydantic `args_schema` validation, jittered exponential backoff (`retry_with_backoff`), per-backend thread-safe `CircuitBreaker`, and automatic Tavily-to-DuckDuckGo failover (`[UPSTREAM_FAILOVER]`).
- **Execution Bounds & Untrusted-Output Fencing (`src/graph.py`, `src/security.py`)**: Per-turn `max_steps` cap, `GraphRecursionError` guard (`recursion_limit=25`), `PersistenceError` SQLite boundary, and OWASP LLM01 closing-tag neutralization (`fence_untrusted()` wrapping `<web_result>`, `<kb_excerpt>`, and `<tool_error>`).

## Quickstart

### Prerequisites
- Python 3.11+ (tested on Python 3.12, 3.13, and 3.14)
- A Google AI Studio API key (`GOOGLE_API_KEY`)

### Setup
```bash
git clone https://github.com/hanif-rafli/hanif-sudu-research-agent.git
cd hanif-sudu-research-agent

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

Create a local `.env` file from `.env.example`:
```env
GOOGLE_API_KEY=your-google-api-key-here
GEMINI_MODEL=gemini-3.5-flash-lite
# Optional: enables Tavily as primary web_search backend with DuckDuckGo failover
TAVILY_API_KEY=
CHECKPOINT_DB_PATH=data/checkpoints.db
USER_KB_DIR=data/user_kb
```

### Environment Variables (`src/config.py`)

| Variable | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) | Yes (live runs) | *(none)* | Google AI Studio API key used by `ChatGoogleGenerativeAI`. |
| `GEMINI_MODEL` | No | `gemini-3.5-flash-lite` | Gemini model identifier. |
| `TAVILY_API_KEY` | No | *(unset)* | Enables Tavily as primary `web_search` provider with DuckDuckGo failover. |
| `CHECKPOINT_DB_PATH` | No | `data/checkpoints.db` | SQLite database path shared by `SqliteSaver` and `ThreadMetadataStore`. |
| `KNOWLEDGE_BASE_DIR` | No | `knowledge_base` | Directory containing protected bundled reference documents. |
| `USER_KB_DIR` | No | `data/user_kb` | Gitignored directory for user-uploaded `.pdf`, `.txt`, and `.md` files. |
| `MAX_STEPS` | No | `4` | Maximum `researcher` iterations per user turn. |
| `TOOL_CACHE_TTL_SECONDS` | No | `300.0` | Time-to-live in seconds for in-memory `web_search` caching. |
| `TOOL_TIMEOUT_SECONDS` | No | `10.0` | Network timeout in seconds for external web search requests. |

## Usage

### Streamlit Web UI
```bash
streamlit run app.py
```
- Minimal monochrome dark-grey and white interface configured in `.streamlit/config.toml`.
- Persists conversations, thread metadata, and verified sources in `data/checkpoints.db` (shared with `cli.py`), with `+ New Thread` and `Delete Thread` controls.
- Syncs the active thread via `?thread=<id>` so browser refreshes restore the exact conversation, collapsed per-turn execution traces, turn-scoped runtime warnings, and sidebar sources.
- Partitions sidebar sources into **Cited Sources** (showing domain, clickable URL, and collapsed excerpt) and a collapsed **Other Retrieved** expander.
- Includes a collapsed **Knowledge Base** sidebar panel to upload or remove `.pdf`, `.txt`, and `.md` documents in `data/user_kb/` with immediate BM25 re-indexing.

### Rich CLI
```bash
# Interactive multi-turn session
python cli.py --thread demo1

# Single-shot query (Turn 1: tool-backed research)
python cli.py --thread demo1 "How do MES and ERP integrate, and what are 2026 manufacturing AI agent trends?"

# Follow-up in a new process (Turn 2: restored from SQLite, routes planner -> responder)
python cli.py --thread demo1 "Summarize that into 3 bullets for an operations director."

# Override per-turn researcher step budget
python cli.py --thread demo1 --max-steps 2 "Compare WMS and MES KPIs."

# Manage local knowledge base documents (no API key required)
python cli.py --kb-list
python cli.py --kb-add path/to/notes.pdf
python cli.py --kb-delete notes.pdf

# Manage persisted threads or export the compiled Mermaid diagram (no API key required)
python cli.py --list-threads
python cli.py --delete-thread demo1
python cli.py --mermaid
```

## Repository Structure

```text
hanif-sudu-research-agent/
├── .env.example                 # Environment variable template
├── .github/workflows/ci.yml     # GitHub Actions CI: ruff check + pytest (Python 3.12 & 3.13)
├── .streamlit/config.toml       # Monochrome dark-grey and white Streamlit theme
├── Project Write Up.pdf         # Two-page architecture, trade-offs, and challenges write-up
├── README.md                    # Setup, configuration, architecture, usage, and CI guide
├── app.py                       # Streamlit web interface
├── cli.py                       # Interactive and single-shot Rich CLI
├── pyproject.toml               # Ruff linter and pytest configuration
├── requirements.txt             # Runtime Python dependencies
├── requirements-dev.txt         # Runtime + lint/test dependencies (pytest, ruff)
├── knowledge_base/              # Protected bundled ERP, WMS, MES, and agent Markdown docs
├── src/
│   ├── citations.py             # URL validation/canonicalization, inline linking, deterministic Sources
│   ├── config.py                # Environment settings loader and Gemini model factory
│   ├── errors.py                # Typed error taxonomy, retry backoff, and CircuitBreaker
│   ├── graph.py                 # StateGraph wiring, RetryPolicy, routers, and turn streamer
│   ├── nodes.py                 # Planner, researcher, concurrent tool executor, responder, error handlers
│   ├── persistence.py           # Pluggable checkpointer factory (SqliteSaver/InMemorySaver) & thread store
│   ├── retrieval.py             # Multi-format parser (.md/.txt/.pdf), BM25Retriever, KnowledgeBaseManager
│   ├── security.py              # OWASP LLM01 untrusted-output fencing and payload truncation
│   ├── state.py                 # SourceRecord, ResearchPlan, PlannerRoute, and ResearchState definitions
│   ├── tools.py                 # Validated ToolRegistry, TTLCache, and core research tools
│   └── ui_helpers.py            # Pure turn-grouping, citation partitioning, and thread resolution helpers
└── tests/                       # 42 deterministic unit and graph tests (zero live API keys required)
    ├── test_citations.py        # URL validation/canonicalization and citation post-processing tests
    ├── test_errors.py           # Exception classification, retry backoff, and circuit-breaker tests
    ├── test_graph.py            # End-to-end graph routing, fault-tolerance, scoping, and SQLite tests
    ├── test_retrieval.py        # .md/.txt/.pdf parsing, BM25 ranking, and KB manager guard tests
    ├── test_smoke.py            # Package import smoke check
    ├── test_tools.py            # Fencing, TTLCache, Pydantic validation, failover, and URL filter tests
    └── test_ui_helpers.py       # Turn grouping, per-turn error scoping, and citation partition tests
```

## Testing & CI

Install development dependencies (`pytest`, `ruff`) and run verification locally with no API keys required:
```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

The test suite contains **42 deterministic tests** covering graph routing, cross-restart SQLite persistence, real library exception classification, LangGraph `RetryPolicy` and `NodeError` recovery, tool validation and failover, multi-format `.md`/`.txt`/`.pdf` retrieval and KB safety guards, deterministic citation validation, and UI state helpers. GitHub Actions (`.github/workflows/ci.yml`) runs `ruff check .` and `pytest` automatically on pushes and pull requests against Python 3.12 and 3.13.
