"""Heading-aware Markdown chunking and BM25 local knowledge-base retrieval.

Exposes a ``BaseRetriever`` protocol so lexical BM25 retrieval can be replaced with
or combined with dense embedding retrieval without modifying tool or graph code.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from rank_bm25 import BM25Okapi

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
_HEADING_PATTERN = re.compile(r"^(#{1,3})\s+(.+?)\s*$")


@dataclass(frozen=True)
class DocumentChunk:
    """Single topical section parsed from a local Markdown knowledge-base document.

    Attributes:
        doc_name: File name of the source Markdown file (e.g. ``mes_shopfloor.md``).
        doc_title: Top-level H1 heading of the document, or the stem if no H1 exists.
        section: H2/H3 section heading for this chunk.
        content: Cleaned body text belonging to the section.
        location: Human-readable citation locator (``<doc_name> § <section>``).
    """

    doc_name: str
    doc_title: str
    section: str
    content: str
    location: str


@dataclass(frozen=True)
class RetrievedChunk:
    """Ranked retrieval result pairing a ``DocumentChunk`` with its relevance score."""

    chunk: DocumentChunk
    score: float


class BaseRetriever(Protocol):
    """Protocol implemented by local knowledge-base retrievers."""

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Return up to ``top_k`` ranked chunks matching ``query``."""
        ...


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric terms for lexical scoring."""
    return _TOKEN_PATTERN.findall(text.lower())


def parse_markdown_sections(path: Path) -> list[DocumentChunk]:
    """Split a Markdown document into heading-delimited ``DocumentChunk`` entries.

    Top-level ``#`` headings set ``doc_title``. ``##`` and ``###`` headings start
    new chunks so each retrieved passage corresponds to a coherent topical section.

    Args:
        path: Filesystem path to a UTF-8 Markdown file.

    Returns:
        List of non-empty ``DocumentChunk`` objects in document order.
    """
    raw_text = path.read_text(encoding="utf-8")
    doc_name = path.name
    doc_title = path.stem.replace("_", " ").title()
    current_section = "Overview"
    buffer: list[str] = []
    chunks: list[DocumentChunk] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if not body:
            return
        chunks.append(
            DocumentChunk(
                doc_name=doc_name,
                doc_title=doc_title,
                section=current_section,
                content=body,
                location=f"{doc_name} § {current_section}",
            )
        )

    for line in raw_text.splitlines():
        match = _HEADING_PATTERN.match(line.strip())
        if match:
            level = len(match.group(1))
            heading_text = match.group(2).strip()
            if level == 1:
                flush()
                buffer.clear()
                doc_title = heading_text
                current_section = "Overview"
            else:
                flush()
                buffer.clear()
                current_section = heading_text
        else:
            buffer.append(line)

    flush()
    return chunks


class BM25Retriever:
    """In-memory BM25Okapi retriever over heading-chunked Markdown documents.

    Loads all ``*.md`` files from ``kb_dir`` on initialization and indexes the
    combined document title, section heading, and body tokens for each chunk.
    """

    def __init__(self, kb_dir: Path) -> None:
        """Initialize the index from all Markdown files in ``kb_dir``.

        Args:
            kb_dir: Directory containing ``.md`` knowledge-base files. If the directory
                does not exist or contains no Markdown files, the retriever initializes
                with an empty index and returns empty search results.
        """
        self.kb_dir = kb_dir
        self._chunks: list[DocumentChunk] = []
        self._corpus_tokens: list[list[str]] = []
        self._bm25: BM25Okapi | None = None
        self._load_index()

    @property
    def chunk_count(self) -> int:
        """Return the number of indexed Markdown sections."""
        return len(self._chunks)

    def _load_index(self) -> None:
        if not self.kb_dir.exists() or not self.kb_dir.is_dir():
            return
        for md_file in sorted(self.kb_dir.glob("*.md")):
            self._chunks.extend(parse_markdown_sections(md_file))

        if not self._chunks:
            return

        self._corpus_tokens = [
            tokenize(f"{chunk.doc_title} {chunk.section} {chunk.content}")
            for chunk in self._chunks
        ]
        self._bm25 = BM25Okapi(self._corpus_tokens)

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Rank indexed chunks against ``query`` using BM25Okapi.

        Args:
            query: Natural-language or keyword search query.
            top_k: Maximum number of results to return.

        Returns:
            Up to ``top_k`` ``RetrievedChunk`` entries ordered by descending score.
            Only chunks with positive scores (or direct term overlap when IDF collapses
            on small corpora) are returned.
        """
        if not self._bm25 or top_k < 1:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        query_term_set = set(query_tokens)

        ranked: list[RetrievedChunk] = []
        for idx, chunk in enumerate(self._chunks):
            score = float(scores[idx])
            overlap = len(query_term_set.intersection(self._corpus_tokens[idx]))
            if score > 0.0:
                ranked.append(RetrievedChunk(chunk=chunk, score=score))
            elif overlap > 0:
                # On very small corpora, a term appearing in >=50% of chunks can yield
                # BM25 IDF <= 0. Fall back to normalized term overlap so valid hits survive.
                fallback_score = overlap / max(1, len(query_term_set)) * 0.01
                ranked.append(RetrievedChunk(chunk=chunk, score=fallback_score))

        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[:top_k]
