# Stateful Research Assistant Agent (LangGraph)

A stateful, multi-turn AI Research Assistant Agent built with Python, LangGraph, Gemini (`langchain-google-genai`), SQLite checkpoint persistence (`SqliteSaver`), a minimal monochrome Streamlit web UI, and a Rich CLI.

## Overview

The agent accepts research topics, decomposes queries into structured sub-questions, retrieves evidence from local documents and live web search in parallel, persists conversation state and verified citations across process restarts via SQLite, and handles upstream tool, validation, and model failures gracefully.

For a concise two-page summary of the graph architecture, design trade-offs, future improvements, and error-handling challenges, see [Project Write Up.pdf](./Project%20Write%20Up.pdf).

## Architecture

```mermaid
flowchart TD
    START([START]) --> planner["planner<br/>Structured ResearchPlan + Turn-1 Guard"]
    planner -->|"route == 'research'"| researcher["researcher<br/>Bounded context window + bound tools"]
    planner -->|"route in {'answer_from_history', 'conversational_or_clarify'}"| responder["responder<br/>Route-aware grounded synthesis"]
    researcher -->|"tool_calls AND step_count < max_steps"| tools["tools<br/>Concurrent ThreadPoolExecutor"]
    tools --> researcher
    researcher -->|"No tool_calls OR step_count >= max_steps"| responder
    responder --> END([END])
```

| Node | Responsibility |
| :--- | :--- |
| **`planner`** | Evaluates conversation history via `with_structured_output(ResearchPlan)` into one of three routes (`research`, `answer_from_history`, `conversational_or_clarify`), records `turn_error_start_idx` to isolate per-turn error disclosure, resets `step_count = 0`, and overrides `answer_from_history` to `research` on Turn 1 when no prior grounded AI response exists. |
| **`researcher`** | Slices prior history via `build_researcher_messages()` (keeping recent prior user/assistant turns without stale tool payloads while preserving the active turn verbatim), invokes Gemini with bound tool schemas (`llm.bind_tools(...)`), and increments `step_count`. |
| **`tools`** | Validates tool arguments with Pydantic, executes parallel `tool_calls` concurrently via `ThreadPoolExecutor`, assigns sequential citation IDs (`S1`, `S2`, ...), fences untrusted payloads, and converts tool failures into `ToolMessage(status="error")`. |
| **`responder`** | Synthesizes a single-pass route-aware response, validates and hyperlinks inline `[S#]` citations via `src/citations.py`, strips hallucinated IDs, renders a deterministic `### Sources` block strictly for cited records (or omits it on zero-citation turns), and discloses strictly current-turn errors (`error_log[turn_error_start_idx:]`). |

## Tools & Extensibility

Two core tools are registered behind `ToolRegistry` (`src/tools.py`) so additional tools can be added via `ToolRegistry.register(...)` without modifying graph topology:

1. **`search_knowledge_base`**: Multi-format document parser supporting `.md` (heading-aware sections), `.txt` (sentence-aligned overlapping windows), and `.pdf` (per-page text extraction via `pypdf`) ranked with `BM25Okapi` behind the `BaseRetriever` protocol (`src/retrieval.py`). Uses a two-tier storage layout: protected bundled reference documents in `knowledge_base/` and user-managed uploads in gitignored `data/user_kb/` with atomic in-memory index reloading.
2. **`web_search`**: Keyless DuckDuckGo (`ddgs`) by default, automatically upgrading to Tavily's REST endpoint via `httpx` when `TAVILY_API_KEY` is configured, fronted by a thread-safe 5-minute `TTLCache` and URL canonicalization (`src/citations.py`).

## Fault Tolerance & Security

- **Typed Error Taxonomy (`src/errors.py`)**: Narrow-before-broad `classify_error()` separates transient faults (`429`, `5xx`, timeouts, `ddgs` rate limits/timeouts) from permanent authentication/model errors (`401`, `403`, `404`), Pydantic validation errors, and storage errors.
- **LangGraph `RetryPolicy` + `NodeError` Handlers (`src/graph.py`, `src/nodes.py`)**: LLM nodes retry strictly transient errors via `RetryPolicy(retry_on=is_transient_llm_error)` and attach post-retry `error_handler` functions returning `Command(update=..., goto=...)` to degrade gracefully (fallback planning, preserving collected sources on synthesis failure) while failing fast on authentication errors.
- **Tool-Layer Resilience (`src/tools.py`)**: Pydantic `args_schema` validation, jittered exponential backoff (`retry_with_backoff`), per-backend thread-safe `CircuitBreaker`, and automatic Tavily-to-DuckDuckGo failover.
- **Execution Bounds & Security (`src/graph.py`, `src/security.py`)**: Per-turn `max_steps` cap, `GraphRecursionError` guard, `PersistenceError` SQLite boundary, and OWASP LLM01 untrusted-output fencing (`<web_result>`, `<kb_excerpt>`, `<tool_error>`).

## Quickstart

### Prerequisites
- Python 3.11+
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

Create a local `.env` file from `.env.example` and set your API key:
```env
GOOGLE_API_KEY=your-google-api-key-here
GEMINI_MODEL=gemini-3.5-flash-lite
# Optional: enables Tavily as primary web_search backend with DuckDuckGo failover
TAVILY_API_KEY=
CHECKPOINT_DB_PATH=data/checkpoints.db
USER_KB_DIR=data/user_kb
```

## Usage

### Streamlit Web UI
```bash
streamlit run app.py
```
- Persists threads and verified sources in `data/checkpoints.db` (shared with the CLI).
- Syncs the active thread in the URL (`?thread=<id>`) so browser refreshes restore the exact conversation, collapsed per-turn execution traces, and sidebar sources.
- Partitions sidebar sources into **Cited Sources** (with clickable URLs and domain labels) and a collapsed **Other Retrieved** expander.
- Includes a collapsed **Knowledge Base** sidebar panel to upload or remove `.pdf`, `.txt`, and `.md` documents in `data/user_kb/` with immediate BM25 re-indexing.

### Rich CLI
```bash
# Interactive multi-turn session
python cli.py --thread demo1

# Single-shot query (Turn 1: tool-backed research)
python cli.py --thread demo1 "How do MES and ERP integrate, and what are 2026 manufacturing AI agent trends?"

# Follow-up in a new process (Turn 2: restored from SQLite, routes planner -> responder)
python cli.py --thread demo1 "Summarize that into 3 bullets for an operations director."

# Manage local knowledge base documents (no API key required)
python cli.py --kb-list
python cli.py --kb-add path/to/notes.pdf
python cli.py --kb-delete notes.pdf

# List saved threads or export the compiled Mermaid diagram
python cli.py --list-threads
python cli.py --mermaid
```

## Repository Structure

```text
hanif-sudu-research-agent/
├── .github/workflows/ci.yml   # GitHub Actions: ruff check + pytest (Python 3.12 & 3.13)
├── .streamlit/config.toml     # Monochrome dark-grey and white theme configuration
├── app.py                     # Streamlit web interface
├── cli.py                     # Interactive and single-shot Rich CLI
├── Project Write Up.pdf       # Two-page architecture, trade-offs, and challenges write-up
├── knowledge_base/            # Protected bundled ERP, WMS, MES, and agent Markdown docs
├── src/
│   ├── citations.py           # URL canonicalization, inline citation validation, deterministic Sources
│   ├── config.py              # Environment settings loader and Gemini model factory
│   ├── errors.py              # Error classification, retry backoff, and CircuitBreaker
│   ├── graph.py               # StateGraph wiring, RetryPolicy, routers, and turn streamer
│   ├── nodes.py               # Planner, researcher, concurrent tool executor, responder, error handlers
│   ├── persistence.py         # Pluggable checkpointer factory (SqliteSaver/InMemorySaver) & thread store
│   ├── retrieval.py           # Multi-format parser (.md/.txt/.pdf), BM25Retriever, KnowledgeBaseManager
│   ├── security.py            # OWASP LLM01 untrusted-output fencing and payload truncation
│   ├── state.py               # SourceRecord, ResearchPlan, and ResearchState definitions
│   ├── tools.py               # Validated ToolRegistry, TTLCache, and core research tools
│   └── ui_helpers.py          # Pure turn-grouping, citation partitioning, and thread resolution helpers
└── tests/                     # Deterministic unit and graph tests (zero live API keys required)
```

## Testing & CI

Install development tools (`pytest`, `ruff`) and run verification locally with no API keys required:
```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

GitHub Actions (`.github/workflows/ci.yml`) runs `ruff check .` and `pytest` automatically on pushes and pull requests against Python 3.12 and 3.13.
