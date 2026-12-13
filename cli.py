"""Interactive and single-shot Rich CLI for the LangGraph Research Assistant Agent.

Supports persistent SQLite threads (``--thread``), thread listing (``--list-threads``),
thread deletion (``--delete-thread``), local knowledge-base management
(``--kb-list``, ``--kb-add``, ``--kb-delete``), step bounds (``--max-steps``), and
Mermaid topology export (``--mermaid``), with categorized exception boundaries for
configuration, authentication, storage, and transient runtime failures.
"""

import argparse
import sys
import uuid
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from src.config import ConfigurationError, build_llm, load_settings
from src.errors import ErrorCategory, classify_error
from src.graph import build_research_graph, export_mermaid, run_research_turn
from src.nodes import extract_message_text
from src.persistence import PersistenceError, ThreadMetadataStore, create_checkpointer
from src.retrieval import BM25Retriever, KnowledgeBaseError, KnowledgeBaseManager
from src.tools import build_default_tool_registry

console = Console()


def _print_threads(meta_store: ThreadMetadataStore) -> None:
    """Render all persisted SQLite threads as a Rich table."""
    threads = meta_store.list_threads()
    if not threads:
        console.print("[dim]No saved threads found in SQLite.[/dim]")
        return

    table = Table(title="Saved Research Threads (SQLite)")
    table.add_column("Thread ID", style="cyan", no_wrap=True)
    table.add_column("Title", style="white")
    table.add_column("Last Updated", style="green", no_wrap=True)
    for item in threads:
        table.add_row(item.thread_id, item.title, item.updated_at)
    console.print(table)


def _print_kb_documents(retriever: BM25Retriever) -> None:
    """Render all indexed bundled and user knowledge-base documents as a Rich table."""
    docs = retriever.list_documents()
    if not docs:
        console.print("[dim]No documents indexed in the local knowledge base.[/dim]")
        return

    table = Table(title=f"Indexed Knowledge Base Documents ({len(docs)})")
    table.add_column("Filename", style="cyan", no_wrap=True)
    table.add_column("Tier", style="magenta", no_wrap=True)
    table.add_column("Format", style="white", no_wrap=True)
    table.add_column("Sections", justify="right", style="green")
    for doc in docs:
        table.add_row(doc.filename, doc.source_tier, doc.extension, str(doc.chunk_count))
    console.print(table)


def _execute_turn(
    graph,
    meta_store: ThreadMetadataStore,
    thread_id: str,
    question: str,
    *,
    max_steps: int,
) -> bool:
    """Stream one user turn, printing per-node latency, final Markdown, and citations.

    Returns:
        ``True`` when the turn completed without a fatal error, ``False`` otherwise.
    """
    visited: list[str] = []
    final_answer = ""
    recursion_warning: list[str] = []

    console.print(f"\n[bold cyan]Thread:[/bold cyan] {thread_id}")
    try:
        with console.status("[bold green]Executing LangGraph workflow...[/bold green]") as status:
            for event in run_research_turn(
                graph,
                thread_id,
                question,
                max_steps=max_steps,
            ):
                visited.append(f"{event.node} ({event.elapsed_ms:.0f}ms)")
                status.update(f"[bold green]Completed node: {event.node}[/bold green]")

                detail = ""
                if event.node == "planner":
                    route = event.update.get("route")
                    plan_len = len(event.update.get("research_plan") or [])
                    detail = f"route={route}, sub_questions={plan_len}"
                elif event.node == "researcher":
                    msgs = event.update.get("messages") or []
                    calls = getattr(msgs[-1], "tool_calls", None) if msgs else None
                    detail = f"tool_calls={[c['name'] for c in calls]}" if calls else "research complete"
                elif event.node == "tools":
                    src_count = len(event.update.get("sources") or [])
                    err_count = len(event.update.get("error_log") or [])
                    detail = f"new_sources={src_count}, errors={err_count}"
                elif event.node in {"responder", "__error_handler__responder"}:
                    msgs = event.update.get("messages") or []
                    if msgs:
                        final_answer = extract_message_text(msgs[-1].content)
                    detail = (
                        "degraded synthesis ready"
                        if event.node.startswith("__error_handler__")
                        else "final synthesis ready"
                    )
                elif event.node.startswith("__error_handler__"):
                    detail = "fallback recovery handler executed"
                elif event.node == "recursion_guard":
                    recursion_warning = list(event.update.get("error_log") or [])
                    detail = "recursion limit reached"

                console.print(
                    f"  [dim]•[/dim] [bold]{event.node}[/bold] "
                    f"[dim]({event.elapsed_ms:.0f} ms)[/dim] — {detail}"
                )
    except Exception as exc:
        classified = classify_error(exc)
        border = "red" if classified.category == ErrorCategory.CONFIGURATION_AUTH else "yellow"
        console.print(
            Panel(
                f"Category: [bold]{classified.category}[/bold]\n"
                f"Detail: {classified.summary}\n"
                f"Action: {classified.llm_guidance}",
                title="Execution Error",
                border_style=border,
            )
        )
        return False

    meta_store.upsert_thread(thread_id, question)
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    values = snapshot.values or {}
    all_sources = values.get("sources") or []
    error_log = values.get("error_log") or []
    turn_err_start = max(0, min(values.get("turn_error_start_idx", 0), len(error_log)))
    all_errors = [*error_log[turn_err_start:], *recursion_warning]
    total_messages = len(values.get("messages") or [])

    console.print(
        Panel(
            Markdown(final_answer or "_No answer text was generated._"),
            title="Research Response",
            border_style="green",
        )
    )

    if all_sources:
        src_table = Table(title=f"Verified Sources ({len(all_sources)})")
        src_table.add_column("ID", style="cyan", no_wrap=True)
        src_table.add_column("Tool", style="magenta", no_wrap=True)
        src_table.add_column("Title", style="white")
        src_table.add_column("Location", style="blue")
        for src in all_sources:
            src_table.add_row(src["id"], src["tool"], src["title"], src["location"])
        console.print(src_table)

    if all_errors:
        console.print(
            Panel(
                "\n".join(f"- {err}" for err in all_errors),
                title="Recorded Runtime Warnings & Errors (Gracefully Handled)",
                border_style="yellow",
            )
        )

    console.print(
        f"[dim]Execution path: {' -> '.join(visited)} | "
        f"SQLite checkpoint: {total_messages} messages, {len(all_sources)} sources[/dim]"
    )
    return True


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Stateful LangGraph Research Assistant Agent CLI."
    )
    parser.add_argument(
        "--thread",
        default=None,
        help="SQLite thread_id to resume or create (defaults to a generated thread ID).",
    )
    parser.add_argument(
        "--list-threads",
        action="store_true",
        help="List all persisted threads stored in SQLite and exit.",
    )
    parser.add_argument(
        "--delete-thread",
        default=None,
        help="Delete a persisted thread_id and its checkpoints from SQLite, then exit.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Override maximum researcher iterations per turn.",
    )
    parser.add_argument(
        "--mermaid",
        action="store_true",
        help="Print the compiled LangGraph Mermaid diagram and exit (no API call required).",
    )
    parser.add_argument(
        "--kb-list",
        action="store_true",
        help="List all indexed bundled and user knowledge-base documents and exit.",
    )
    parser.add_argument(
        "--kb-add",
        default=None,
        metavar="PATH",
        help="Validate and add a local .pdf, .txt, or .md file to the user knowledge base, then exit.",
    )
    parser.add_argument(
        "--kb-delete",
        default=None,
        metavar="FILENAME",
        help="Delete a user-uploaded document from the user knowledge base, then exit.",
    )
    parser.add_argument(
        "question",
        nargs="*",
        help="Optional single-shot research question; omit to start an interactive session.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning an integer process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    needs_llm = not (
        args.list_threads
        or args.delete_thread
        or args.mermaid
        or args.kb_list
        or args.kb_add
        or args.kb_delete
    )
    try:
        settings = load_settings(require_api_key=needs_llm)
    except ConfigurationError as exc:
        console.print(Panel(str(exc), title="Configuration Error", border_style="red"))
        return 1

    try:
        meta_store = ThreadMetadataStore(settings.checkpoint_db_path)
    except PersistenceError as exc:
        console.print(Panel(str(exc), title="Persistence Error", border_style="red"))
        return 1

    if args.list_threads:
        try:
            _print_threads(meta_store)
        except PersistenceError as exc:
            console.print(Panel(str(exc), title="Persistence Error", border_style="red"))
            return 1
        return 0

    if args.delete_thread:
        try:
            meta_store.delete_thread(args.delete_thread)
        except PersistenceError as exc:
            console.print(Panel(str(exc), title="Persistence Error", border_style="red"))
            return 1
        console.print(f"Deleted thread [cyan]{args.delete_thread}[/cyan] from SQLite.")
        return 0

    retriever = BM25Retriever(settings.knowledge_base_dir, settings.user_kb_dir)
    kb_manager = KnowledgeBaseManager(
        settings.knowledge_base_dir,
        settings.user_kb_dir,
        retriever,
    )

    if args.kb_list:
        _print_kb_documents(retriever)
        return 0

    if args.kb_add:
        source_path = Path(args.kb_add)
        try:
            if not source_path.is_file():
                raise KnowledgeBaseError(f"File not found: {source_path}")
            summary = kb_manager.add_document(source_path.name, source_path.read_bytes())
        except (KnowledgeBaseError, OSError) as exc:
            console.print(Panel(str(exc), title="Knowledge Base Error", border_style="red"))
            return 1
        console.print(
            f"Added [cyan]{summary.filename}[/cyan] ({summary.chunk_count} sections indexed)."
        )
        return 0

    if args.kb_delete:
        try:
            kb_manager.delete_document(args.kb_delete)
        except KnowledgeBaseError as exc:
            console.print(Panel(str(exc), title="Knowledge Base Error", border_style="red"))
            return 1
        console.print(f"Deleted user document [cyan]{args.kb_delete}[/cyan] from knowledge base.")
        return 0

    registry = build_default_tool_registry(
        retriever,
        tavily_api_key=settings.tavily_api_key,
        cache_ttl_seconds=settings.tool_cache_ttl_seconds,
        timeout_seconds=settings.tool_timeout_seconds,
    )

    if args.mermaid:
        class _SchemaStubLLM:
            def with_structured_output(self, _schema):
                return self

            def bind_tools(self, _tools):
                return self

        graph = build_research_graph(_SchemaStubLLM(), registry, checkpointer=None)
        print(export_mermaid(graph))
        return 0

    try:
        llm = build_llm(settings)
    except ConfigurationError as exc:
        console.print(Panel(str(exc), title="Configuration Error", border_style="red"))
        return 1

    thread_id = args.thread or f"cli-{uuid.uuid4().hex[:8]}"
    max_steps = args.max_steps if args.max_steps is not None else settings.max_steps

    try:
        with create_checkpointer("sqlite", settings.checkpoint_db_path) as checkpointer:
            graph = build_research_graph(llm, registry, checkpointer=checkpointer)

            if args.question:
                ok = _execute_turn(
                    graph,
                    meta_store,
                    thread_id,
                    " ".join(args.question),
                    max_steps=max_steps,
                )
                return 0 if ok else 1

            console.print(
                Panel(
                    f"Model: [bold]{settings.gemini_model}[/bold]\n"
                    f"Thread ID: [cyan]{thread_id}[/cyan]\n"
                    f"Indexed KB sections: [green]{retriever.chunk_count}[/green]\n"
                    f"Tools: {', '.join(registry.names())}\n"
                    "Type [bold]exit[/bold] or [bold]quit[/bold] to leave.",
                    title="SuDu AI Research Assistant (Interactive CLI)",
                    border_style="blue",
                )
            )

            while True:
                try:
                    user_input = console.input("\n[bold cyan]You>[/bold cyan] ").strip()
                except (EOFError, KeyboardInterrupt):
                    console.print("\n[dim]Session ended.[/dim]")
                    return 0

                if not user_input:
                    continue
                if user_input.lower() in {"exit", "quit"}:
                    console.print("[dim]Session ended. State persisted to SQLite.[/dim]")
                    return 0

                _execute_turn(
                    graph,
                    meta_store,
                    thread_id,
                    user_input,
                    max_steps=max_steps,
                )
    except PersistenceError as exc:
        console.print(Panel(str(exc), title="Persistence Error", border_style="red"))
        return 1


if __name__ == "__main__":
    sys.exit(main())
