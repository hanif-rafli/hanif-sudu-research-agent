"""Checkpointer factory and SQLite thread metadata persistence.

Provides a pluggable ``create_checkpointer`` factory (supporting ``sqlite`` and
``memory`` backends, and structured to accept ``postgres`` in multi-worker deployments)
alongside ``ThreadMetadataStore`` with explicit ``sqlite3.Error`` boundary handling.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

CheckpointerBackend = Literal["sqlite", "memory"]
DEFAULT_SQLITE_TIMEOUT_SECONDS = 5.0


class PersistenceError(RuntimeError):
    """Raised when SQLite checkpoint or thread-metadata storage cannot be accessed."""


@dataclass(frozen=True)
class ThreadMetadata:
    """Summary metadata for one persisted conversation thread."""

    thread_id: str
    title: str
    updated_at: str


@contextmanager
def create_checkpointer(
    backend: CheckpointerBackend = "sqlite",
    db_path: Path | str = Path("data/checkpoints.db"),
) -> Iterator[BaseCheckpointSaver]:
    """Yield a configured LangGraph checkpointer and close resources on exit.

    Args:
        backend: Storage backend identifier (``"sqlite"`` for durable on-disk storage,
            ``"memory"`` for ephemeral in-process storage).
        db_path: Filesystem path for the SQLite database when ``backend == "sqlite"``.
            Parent directories are created automatically if absent.

    Yields:
        An initialized ``BaseCheckpointSaver`` instance ready for ``builder.compile()``.

    Raises:
        ValueError: If ``backend`` is not a supported identifier.
        PersistenceError: If the SQLite database cannot be opened or initialized.
    """
    if backend == "memory":
        yield InMemorySaver()
        return

    if backend == "sqlite":
        resolved_path = Path(db_path)
        try:
            if str(db_path) != ":memory:":
                resolved_path.parent.mkdir(parents=True, exist_ok=True)
                conn_str = str(resolved_path)
            else:
                conn_str = ":memory:"
            with SqliteSaver.from_conn_string(conn_str) as checkpointer:
                yield checkpointer
        except (sqlite3.Error, OSError) as exc:
            raise PersistenceError(
                f"Failed to initialize SQLite checkpointer at {db_path!r}: {exc}"
            ) from exc
        return

    raise ValueError(f"Unsupported checkpointer backend: {backend!r}. Expected 'sqlite' or 'memory'.")


class ThreadMetadataStore:
    """SQLite-backed store mapping LangGraph ``thread_id`` values to titles and timestamps.

    Shares the same SQLite database file as ``SqliteSaver`` so CLI and Streamlit UI
    display consistent conversation histories without requiring a second database.
    """

    def __init__(
        self,
        db_path: Path | str,
        *,
        timeout_seconds: float = DEFAULT_SQLITE_TIMEOUT_SECONDS,
    ) -> None:
        self.db_path = Path(db_path)
        self._timeout = max(0.5, timeout_seconds)
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_schema()
        except (sqlite3.Error, OSError) as exc:
            raise PersistenceError(
                f"Failed to initialize thread metadata database at {self.db_path!r}: {exc}"
            ) from exc

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=self._timeout)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS thread_metadata (
                    thread_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def upsert_thread(self, thread_id: str, first_prompt: str) -> ThreadMetadata:
        """Create or update a thread's metadata row, preserving an existing title."""
        now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
        cleaned = " ".join(first_prompt.strip().split())
        derived_title = cleaned[:52] + ("..." if len(cleaned) > 52 else "")
        derived_title = derived_title or thread_id

        try:
            with self._connect() as conn:
                existing = conn.execute(
                    "SELECT title FROM thread_metadata WHERE thread_id = ?",
                    (thread_id,),
                ).fetchone()
                title = str(existing[0]) if existing else derived_title
                conn.execute(
                    """
                    INSERT INTO thread_metadata (thread_id, title, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(thread_id) DO UPDATE SET updated_at = excluded.updated_at
                    """,
                    (thread_id, title, now),
                )
                conn.commit()
        except sqlite3.Error as exc:
            raise PersistenceError(
                f"Failed to upsert metadata for thread {thread_id!r} in {self.db_path!r}: {exc}"
            ) from exc
        return ThreadMetadata(thread_id=thread_id, title=title, updated_at=now)

    def list_threads(self) -> list[ThreadMetadata]:
        """Return all saved threads ordered from most recently updated to oldest."""
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT thread_id, title, updated_at FROM thread_metadata ORDER BY updated_at DESC"
                ).fetchall()
        except sqlite3.Error as exc:
            raise PersistenceError(
                f"Failed to list threads from {self.db_path!r}: {exc}"
            ) from exc
        return [
            ThreadMetadata(thread_id=str(row[0]), title=str(row[1]), updated_at=str(row[2]))
            for row in rows
        ]

    def delete_thread(self, thread_id: str) -> None:
        """Delete a thread's metadata row and any associated LangGraph checkpoint rows."""
        try:
            with self._connect() as conn:
                conn.execute("DELETE FROM thread_metadata WHERE thread_id = ?", (thread_id,))
                existing_tables = {
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    ).fetchall()
                }
                for table in ("checkpoints", "writes"):
                    if table in existing_tables:
                        conn.execute(f"DELETE FROM {table} WHERE thread_id = ?", (thread_id,))
                conn.commit()
        except sqlite3.Error as exc:
            raise PersistenceError(
                f"Failed to delete thread {thread_id!r} from {self.db_path!r}: {exc}"
            ) from exc
