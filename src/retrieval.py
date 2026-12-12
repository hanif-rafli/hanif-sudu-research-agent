"""Multi-format knowledge-base parsing (.md, .txt, .pdf), BM25 retrieval, and two-tier KB management.

Exposes a ``BaseRetriever`` protocol so lexical BM25 retrieval can be replaced with
or combined with dense embedding retrieval without modifying tool or graph code.
Bundled reference documents remain protected in ``knowledge_base/``, while user-managed
documents reside in gitignored ``data/user_kb/`` with strict input validation and atomic
hot-reloading.
"""

import io
import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PdfReadError
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

SUPPORTED_KB_EXTENSIONS: frozenset[str] = frozenset({".md", ".txt", ".pdf"})
MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024  # 10 MB
MAX_EXTRACTED_CHARS: int = 500_000
DEFAULT_TARGET_WORDS: int = 300
DEFAULT_OVERLAP_WORDS: int = 50

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
_HEADING_PATTERN = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_SAFE_STEM_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")


class KnowledgeBaseError(ValueError):
    """Raised when a knowledge-base document fails validation, parsing, or safety checks."""


@dataclass(frozen=True)
class DocumentChunk:
    """Single topical section or page segment parsed from a knowledge-base document.

    Attributes:
        doc_name: File name of the source document (e.g. ``mes_shopfloor.md`` or ``spec.pdf``).
        doc_title: Top-level title of the document.
        section: Section heading, part index, or page label for this chunk.
        content: Cleaned body text belonging to the chunk.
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


@dataclass(frozen=True)
class DocumentSummary:
    """Inventory record describing one indexed knowledge-base document."""

    filename: str
    source_tier: Literal["bundled", "user"]
    extension: str
    chunk_count: int
    deletable: bool


class BaseRetriever(Protocol):
    """Protocol implemented by local knowledge-base retrievers."""

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Return up to ``top_k`` ranked chunks matching ``query``."""
        ...


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric terms for lexical scoring."""
    return _TOKEN_PATTERN.findall(text.lower())


def _split_word_windows(
    text: str,
    *,
    target_words: int = DEFAULT_TARGET_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[str]:
    """Split prose into sentence-aligned overlapping word windows."""
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []

    sentences = [s.strip() for s in _SENTENCE_SPLIT_PATTERN.split(normalized) if s.strip()]
    if not sentences:
        sentences = [normalized]

    # Split any single overly long sentence/block by words so chunk sizes stay bounded.
    units: list[str] = []
    for sentence in sentences:
        words = sentence.split()
        if len(words) <= target_words:
            units.append(sentence)
        else:
            step = max(1, target_words - overlap_words)
            for idx in range(0, len(words), step):
                units.append(" ".join(words[idx : idx + target_words]))

    windows: list[str] = []
    current: list[str] = []
    current_words = 0

    for unit in units:
        unit_words = len(unit.split())
        if current and current_words + unit_words > target_words:
            windows.append(" ".join(current))
            # Retain trailing sentences up to overlap_words for continuity.
            tail: list[str] = []
            tail_words = 0
            for prev in reversed(current):
                w = len(prev.split())
                if tail and tail_words + w > overlap_words:
                    break
                tail.insert(0, prev)
                tail_words += w
            current = tail
            current_words = tail_words
        current.append(unit)
        current_words += unit_words

    if current:
        windows.append(" ".join(current))
    return windows


def _decode_utf8(data: bytes, filename: str) -> str:
    """Decode UTF-8 bytes (handling optional BOM) or raise ``KnowledgeBaseError``."""
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise KnowledgeBaseError(
            f"File {filename!r} is not valid UTF-8 text and cannot be indexed."
        ) from exc


def parse_markdown_bytes(data: bytes, filename: str) -> list[DocumentChunk]:
    """Split UTF-8 Markdown bytes into heading-delimited ``DocumentChunk`` entries."""
    raw_text = _decode_utf8(data, filename)
    if len(raw_text) > MAX_EXTRACTED_CHARS:
        raw_text = raw_text[:MAX_EXTRACTED_CHARS]

    doc_title = Path(filename).stem.replace("_", " ").replace("-", " ").title()
    current_section = "Overview"
    buffer: list[str] = []
    chunks: list[DocumentChunk] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if not body or not tokenize(body):
            return
        chunks.append(
            DocumentChunk(
                doc_name=filename,
                doc_title=doc_title,
                section=current_section,
                content=body,
                location=f"{filename} § {current_section}",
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


def parse_markdown_sections(path: Path) -> list[DocumentChunk]:
    """Split a Markdown file on disk into heading-delimited ``DocumentChunk`` entries."""
    return parse_markdown_bytes(path.read_bytes(), path.name)


def parse_text_bytes(
    data: bytes,
    filename: str,
    *,
    target_words: int = DEFAULT_TARGET_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[DocumentChunk]:
    """Parse UTF-8 plain-text bytes into overlapping paragraph/sentence ``DocumentChunk``s."""
    raw_text = _decode_utf8(data, filename)
    if len(raw_text) > MAX_EXTRACTED_CHARS:
        raw_text = raw_text[:MAX_EXTRACTED_CHARS]

    doc_title = Path(filename).stem.replace("_", " ").replace("-", " ").title()
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw_text) if p.strip()]
    joined = "\n\n".join(paragraphs)
    windows = _split_word_windows(joined, target_words=target_words, overlap_words=overlap_words)

    chunks: list[DocumentChunk] = []
    for idx, window in enumerate(windows, start=1):
        if not tokenize(window):
            continue
        section = f"Part {idx}"
        chunks.append(
            DocumentChunk(
                doc_name=filename,
                doc_title=doc_title,
                section=section,
                content=window,
                location=f"{filename} § {section}",
            )
        )
    return chunks


def parse_text_file(path: Path) -> list[DocumentChunk]:
    """Parse a plain-text file on disk into ``DocumentChunk`` entries."""
    return parse_text_bytes(path.read_bytes(), path.name)


def parse_pdf_bytes(
    data: bytes,
    filename: str,
    *,
    target_words: int = DEFAULT_TARGET_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[DocumentChunk]:
    """Extract text page-by-page from PDF bytes into citable ``DocumentChunk`` entries.

    Raises:
        KnowledgeBaseError: If the PDF is corrupted, password-encrypted, or contains
            no extractable text (such as an image-only scanned PDF).
    """
    try:
        reader = PdfReader(io.BytesIO(data))
    except (PdfReadError, FileNotDecryptedError, ValueError, OSError) as exc:
        raise KnowledgeBaseError(f"PDF {filename!r} could not be parsed: {exc}") from exc

    if reader.is_encrypted:
        raise KnowledgeBaseError(
            f"PDF {filename!r} is password-encrypted and cannot be indexed."
        )

    doc_title = Path(filename).stem.replace("_", " ").replace("-", " ").title()
    chunks: list[DocumentChunk] = []
    extracted_chars = 0

    for page_num, page in enumerate(reader.pages, start=1):
        if extracted_chars >= MAX_EXTRACTED_CHARS:
            break
        try:
            page_text = (page.extract_text() or "").strip()
        except Exception as exc:
            raise KnowledgeBaseError(
                f"Failed extracting text from {filename!r} page {page_num}: {exc}"
            ) from exc

        if not page_text:
            continue

        remaining = MAX_EXTRACTED_CHARS - extracted_chars
        if len(page_text) > remaining:
            page_text = page_text[:remaining]
        extracted_chars += len(page_text)

        windows = _split_word_windows(
            page_text,
            target_words=target_words,
            overlap_words=overlap_words,
        )
        for part_idx, window in enumerate(windows, start=1):
            if not tokenize(window):
                continue
            section = f"Page {page_num}" if len(windows) == 1 else f"Page {page_num} (Part {part_idx})"
            chunks.append(
                DocumentChunk(
                    doc_name=filename,
                    doc_title=doc_title,
                    section=section,
                    content=window,
                    location=f"{filename} § {section}",
                )
            )

    if not chunks:
        raise KnowledgeBaseError(
            f"PDF {filename!r} contains no extractable text (for example, an image-only scan)."
        )
    return chunks


def parse_pdf_file(path: Path) -> list[DocumentChunk]:
    """Parse a PDF file on disk into page-labeled ``DocumentChunk`` entries."""
    return parse_pdf_bytes(path.read_bytes(), path.name)


def parse_document_bytes(filename: str, data: bytes) -> list[DocumentChunk]:
    """Dispatch raw bytes to the format parser matching ``filename``'s extension.

    Raises:
        KnowledgeBaseError: If extension is unsupported, parsing fails, or zero
            indexable chunks are produced.
    """
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_KB_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_KB_EXTENSIONS))
        raise KnowledgeBaseError(f"Unsupported file type {ext!r}. Allowed types: {allowed}.")

    if ext == ".md":
        chunks = parse_markdown_bytes(data, filename)
    elif ext == ".txt":
        chunks = parse_text_bytes(data, filename)
    else:
        chunks = parse_pdf_bytes(data, filename)

    if not chunks:
        raise KnowledgeBaseError(
            f"Document {filename!r} contains no indexable text after parsing."
        )
    return chunks


class BM25Retriever:
    """Thread-safe in-memory BM25Okapi retriever over bundled and user knowledge-base directories.

    Indexes ``.md``, ``.txt``, and ``.pdf`` files across ``kb_dir`` (bundled, protected)
    and optional ``user_kb_dir`` (user-managed, deletable), supporting atomic ``reload()``
    without restarting the application.
    """

    def __init__(self, kb_dir: Path, user_kb_dir: Path | None = None) -> None:
        self.kb_dir = kb_dir
        self.user_kb_dir = user_kb_dir
        self._lock = threading.Lock()
        self._chunks: list[DocumentChunk] = []
        self._corpus_tokens: list[list[str]] = []
        self._bm25: BM25Okapi | None = None
        self._documents: list[DocumentSummary] = []
        self.reload()

    @property
    def chunk_count(self) -> int:
        """Return the number of indexed chunks across all knowledge-base documents."""
        with self._lock:
            return len(self._chunks)

    def list_documents(self) -> list[DocumentSummary]:
        """Return summaries of all currently indexed bundled and user documents."""
        with self._lock:
            return list(self._documents)

    def _scan_directory(
        self,
        directory: Path | None,
        tier: Literal["bundled", "user"],
    ) -> tuple[list[DocumentChunk], list[DocumentSummary]]:
        if directory is None or not directory.exists() or not directory.is_dir():
            return [], []

        chunks: list[DocumentChunk] = []
        summaries: list[DocumentSummary] = []
        for file_path in sorted(directory.iterdir()):
            if not file_path.is_file():
                continue
            ext = file_path.suffix.lower()
            if ext not in SUPPORTED_KB_EXTENSIONS:
                continue
            try:
                parsed = parse_document_bytes(file_path.name, file_path.read_bytes())
            except (KnowledgeBaseError, OSError) as exc:
                logger.warning("Skipping unreadable knowledge-base file %s: %s", file_path, exc)
                continue
            chunks.extend(parsed)
            summaries.append(
                DocumentSummary(
                    filename=file_path.name,
                    source_tier=tier,
                    extension=ext,
                    chunk_count=len(parsed),
                    deletable=(tier == "user"),
                )
            )
        return chunks, summaries

    def reload(self) -> int:
        """Atomically rebuild the BM25 index from disk and return total indexed chunk count."""
        bundled_chunks, bundled_docs = self._scan_directory(self.kb_dir, "bundled")
        user_chunks, user_docs = self._scan_directory(self.user_kb_dir, "user")

        all_chunks = bundled_chunks + user_chunks
        all_docs = bundled_docs + user_docs
        corpus_tokens = [
            tokenize(f"{chunk.doc_title} {chunk.section} {chunk.content}")
            for chunk in all_chunks
        ]
        bm25 = BM25Okapi(corpus_tokens) if all_chunks else None

        with self._lock:
            self._chunks = all_chunks
            self._corpus_tokens = corpus_tokens
            self._bm25 = bm25
            self._documents = all_docs
            return len(self._chunks)

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Rank indexed chunks against ``query`` using BM25Okapi."""
        if top_k < 1:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        with self._lock:
            if not self._bm25 or not self._chunks:
                return []
            scores = self._bm25.get_scores(query_tokens)
            chunks_snapshot = list(self._chunks)
            tokens_snapshot = list(self._corpus_tokens)

        query_term_set = set(query_tokens)
        ranked: list[RetrievedChunk] = []
        for idx, chunk in enumerate(chunks_snapshot):
            score = float(scores[idx])
            overlap = len(query_term_set.intersection(tokens_snapshot[idx]))
            if score > 0.0:
                ranked.append(RetrievedChunk(chunk=chunk, score=score))
            elif overlap > 0:
                fallback_score = overlap / max(1, len(query_term_set)) * 0.01
                ranked.append(RetrievedChunk(chunk=chunk, score=fallback_score))

        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[:top_k]


class KnowledgeBaseManager:
    """Safe file manager for adding and removing user ``.pdf``, ``.txt``, and ``.md`` documents.

    Protects bundled documents in ``bundled_dir``, enforces strict path-traversal and
    duplicate checks, validates document extraction in memory before writing to
    ``user_dir``, and triggers ``retriever.reload()`` after every mutation.
    """

    def __init__(
        self,
        bundled_dir: Path,
        user_dir: Path,
        retriever: BM25Retriever,
        *,
        max_file_bytes: int = MAX_UPLOAD_BYTES,
    ) -> None:
        self.bundled_dir = bundled_dir
        self.user_dir = user_dir
        self.retriever = retriever
        self.max_file_bytes = max(1, max_file_bytes)

    @staticmethod
    def sanitize_filename(filename: str) -> str:
        """Validate and sanitize a user-supplied filename, rejecting path traversal."""
        raw = (filename or "").strip()
        if not raw:
            raise KnowledgeBaseError("Filename must not be empty.")
        if "/" in raw or "\\" in raw or ".." in raw:
            raise KnowledgeBaseError(
                f"Invalid filename {raw!r}: path separators and traversal sequences are not allowed."
            )

        path = Path(raw)
        ext = path.suffix.lower()
        if ext not in SUPPORTED_KB_EXTENSIONS:
            allowed = ", ".join(sorted(SUPPORTED_KB_EXTENSIONS))
            raise KnowledgeBaseError(f"Unsupported extension {ext!r}. Allowed: {allowed}.")

        safe_stem = _SAFE_STEM_PATTERN.sub("_", path.stem).strip("._-")
        if not safe_stem:
            raise KnowledgeBaseError(f"Filename {raw!r} contains no valid alphanumeric characters.")
        return f"{safe_stem}{ext}"

    def _existing_names(self, directory: Path) -> set[str]:
        if not directory.exists() or not directory.is_dir():
            return set()
        return {p.name.lower() for p in directory.iterdir() if p.is_file()}

    def add_document(self, filename: str, data: bytes) -> DocumentSummary:
        """Validate, persist, and immediately index a user document in ``user_dir``.

        Raises:
            KnowledgeBaseError: On invalid extension, path traversal, size > cap,
                duplicate filename (including bundled collisions), or unreadable content.
        """
        if not data:
            raise KnowledgeBaseError(f"File {filename!r} is empty.")
        if len(data) > self.max_file_bytes:
            limit_mb = self.max_file_bytes / (1024 * 1024)
            raise KnowledgeBaseError(
                f"File {filename!r} exceeds the maximum allowed size of {limit_mb:.1f} MB."
            )

        safe_name = self.sanitize_filename(filename)

        if safe_name.lower() in self._existing_names(self.bundled_dir):
            raise KnowledgeBaseError(
                f"Filename {safe_name!r} collides with a protected bundled document. "
                "Rename the file before uploading."
            )
        if safe_name.lower() in self._existing_names(self.user_dir):
            raise KnowledgeBaseError(
                f"Document {safe_name!r} already exists in the knowledge base. "
                "Delete it first before re-uploading."
            )

        # Parse and validate entirely in memory before creating any file on disk.
        parsed_chunks = parse_document_bytes(safe_name, data)

        self.user_dir.mkdir(parents=True, exist_ok=True)
        resolved_root = self.user_dir.resolve()
        target = (resolved_root / safe_name).resolve()
        if not target.is_relative_to(resolved_root):
            raise KnowledgeBaseError(f"Resolved target path for {safe_name!r} escapes user KB directory.")

        target.write_bytes(data)
        self.retriever.reload()

        return DocumentSummary(
            filename=safe_name,
            source_tier="user",
            extension=target.suffix.lower(),
            chunk_count=len(parsed_chunks),
            deletable=True,
        )

    def delete_document(self, filename: str) -> None:
        """Remove a user-uploaded document from ``user_dir`` and immediately reload the index.

        Raises:
            KnowledgeBaseError: If attempting to delete a bundled file, invalid filename,
                or a document that does not exist in ``user_dir``.
        """
        safe_name = self.sanitize_filename(filename)

        if safe_name.lower() in self._existing_names(self.bundled_dir):
            raise KnowledgeBaseError(
                f"Document {safe_name!r} is a protected bundled reference file and cannot be deleted."
            )

        if not self.user_dir.exists():
            raise KnowledgeBaseError(f"User document {safe_name!r} was not found.")

        resolved_root = self.user_dir.resolve()
        target = (resolved_root / safe_name).resolve()
        if not target.is_relative_to(resolved_root):
            raise KnowledgeBaseError(f"Resolved target path for {safe_name!r} escapes user KB directory.")
        if not target.exists() or not target.is_file():
            raise KnowledgeBaseError(f"User document {safe_name!r} was not found.")

        target.unlink()
        self.retriever.reload()
