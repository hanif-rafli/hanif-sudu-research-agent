"""Unit tests for multi-format parsing (.md/.txt/.pdf), BM25 retrieval, and KB management."""

import io
from pathlib import Path

import pytest
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)

from src.retrieval import (
    BM25Retriever,
    KnowledgeBaseError,
    KnowledgeBaseManager,
    parse_markdown_sections,
    parse_pdf_bytes,
    parse_text_bytes,
)


def _build_test_pdf_bytes(page_texts: list[str]) -> bytes:
    """Build a valid minimal multi-page PDF containing extractable Type1 Helvetica text."""
    writer = PdfWriter()
    for text in page_texts:
        page = writer.add_blank_page(width=612, height=792)
        if text:
            escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            font = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }
            )
            page[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
            )
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1"))
            page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_parse_markdown_sections_preserves_headings(tmp_path: Path) -> None:
    """Heading-aware chunking splits on H2/H3 headings and records document title and section."""
    md_file = tmp_path / "sample_mes.md"
    md_file.write_text(
        "# MES Guide\n\n"
        "## OEE Formula\n"
        "OEE equals Availability multiplied by Performance multiplied by Quality.\n\n"
        "## Work Orders\n"
        "MES dispatches work orders to factory lines.\n",
        encoding="utf-8",
    )

    chunks = parse_markdown_sections(md_file)
    assert len(chunks) == 2
    assert chunks[0].doc_title == "MES Guide"
    assert chunks[0].section == "OEE Formula"
    assert chunks[0].location == "sample_mes.md § OEE Formula"
    assert chunks[1].location == "sample_mes.md § Work Orders"


def test_bm25_retriever_ranks_relevant_section_first() -> None:
    """BM25 retrieval over the project knowledge base ranks OEE content first for OEE queries."""
    kb_dir = Path(__file__).resolve().parent.parent / "knowledge_base"
    retriever = BM25Retriever(kb_dir)

    assert retriever.chunk_count >= 8
    hits = retriever.search("OEE world-class benchmark availability performance quality", top_k=3)
    assert hits
    assert hits[0].chunk.doc_name == "mes_shopfloor.md"
    assert "OEE" in hits[0].chunk.section


def test_bm25_retriever_handles_empty_or_missing_directory(tmp_path: Path) -> None:
    """Missing directories and empty queries return empty lists without raising."""
    missing_retriever = BM25Retriever(tmp_path / "does_not_exist")
    assert missing_retriever.chunk_count == 0
    assert missing_retriever.search("ERP") == []

    kb_dir = Path(__file__).resolve().parent.parent / "knowledge_base"
    retriever = BM25Retriever(kb_dir)
    assert retriever.search("   ") == []
    assert retriever.search("zzzznonexistentterm12345") == []


def test_parse_text_bytes_splits_overlapping_windows() -> None:
    """Plain-text parser splits long text into overlapping Part N chunks with locators."""
    sentences = [
        f"Sentence {idx} describes conveyor belt predictive maintenance sensors."
        for idx in range(1, 55)
    ]
    raw = " ".join(sentences).encode("utf-8")

    chunks = parse_text_bytes(raw, "maintenance_notes.txt", target_words=100, overlap_words=20)
    assert len(chunks) >= 3
    assert chunks[0].section == "Part 1"
    assert chunks[0].location == "maintenance_notes.txt § Part 1"
    assert chunks[1].section == "Part 2"


def test_parse_pdf_bytes_extracts_multipage_text_and_rejects_corrupt_or_empty() -> None:
    """PDF parser produces page-labeled chunks and rejects corrupt or image-only PDFs."""
    pdf_bytes = _build_test_pdf_bytes(
        [
            "Page one covers warehouse automated guided vehicles and barcode slotting.",
            "Page two covers safety interlock telemetry and lithium battery charging.",
        ]
    )
    chunks = parse_pdf_bytes(pdf_bytes, "agv_spec.pdf")
    assert len(chunks) == 2
    assert chunks[0].section == "Page 1"
    assert chunks[0].location == "agv_spec.pdf § Page 1"
    assert "automated guided vehicles" in chunks[0].content
    assert chunks[1].section == "Page 2"
    assert "lithium battery charging" in chunks[1].content

    with pytest.raises(KnowledgeBaseError, match="could not be parsed"):
        parse_pdf_bytes(b"not a valid pdf header", "broken.pdf")

    empty_pdf = _build_test_pdf_bytes(["", ""])
    with pytest.raises(KnowledgeBaseError, match="no extractable text"):
        parse_pdf_bytes(empty_pdf, "scan_only.pdf")


def test_kb_manager_add_delete_hot_reload_and_safety_guards(tmp_path: Path) -> None:
    """KnowledgeBaseManager supports .pdf/.txt/.md add/delete, hot reloads BM25, and blocks unsafe inputs."""
    bundled_dir = tmp_path / "bundled"
    user_dir = tmp_path / "user_kb"
    bundled_dir.mkdir()
    (bundled_dir / "erp_core.md").write_text(
        "# ERP Core\n\n## Ledger\nERP manages general ledger accounting.\n",
        encoding="utf-8",
    )

    retriever = BM25Retriever(bundled_dir, user_dir)
    manager = KnowledgeBaseManager(bundled_dir, user_dir, retriever, max_file_bytes=200_000)
    assert len(retriever.list_documents()) == 1
    assert retriever.list_documents()[0].deletable is False

    # Add a .txt document and confirm immediate search hit without restarting.
    txt_summary = manager.add_document(
        "cold_chain.txt",
        b"Refrigerated pharmaceutical pallets require continuous thermal sensor calibration.",
    )
    assert txt_summary.source_tier == "user"
    assert txt_summary.deletable is True
    assert retriever.search("thermal sensor calibration", top_k=1)[0].chunk.doc_name == "cold_chain.txt"

    # Add a multi-page .pdf document and confirm page-scoped hit.
    pdf_bytes = _build_test_pdf_bytes(
        ["Cryogenic valve inspection checklist for liquid nitrogen lines."]
    )
    pdf_summary = manager.add_document("cryo_spec.pdf", pdf_bytes)
    assert pdf_summary.chunk_count == 1
    pdf_hit = retriever.search("cryogenic valve inspection", top_k=1)[0].chunk
    assert pdf_hit.location == "cryo_spec.pdf § Page 1"

    # Duplicate user upload and bundled filename collision must both fail.
    with pytest.raises(KnowledgeBaseError, match="already exists"):
        manager.add_document("cold_chain.txt", b"Duplicate upload content.")
    with pytest.raises(KnowledgeBaseError, match="protected bundled"):
        manager.add_document("erp_core.md", b"# Collision\n\n## Section\nBlocked.")

    # Unsupported extension, path traversal, and oversized upload must fail without writing files.
    with pytest.raises(KnowledgeBaseError, match="Unsupported extension"):
        manager.add_document("script.exe", b"binary")
    with pytest.raises(KnowledgeBaseError, match="traversal"):
        manager.add_document("../escape.txt", b"escape attempt")
    with pytest.raises(KnowledgeBaseError, match="exceeds the maximum allowed size"):
        manager.add_document("huge.txt", b"a" * 200_001)

    # Bundled documents cannot be deleted.
    with pytest.raises(KnowledgeBaseError, match="protected bundled"):
        manager.delete_document("erp_core.md")

    # Deleting user document removes file and immediately removes it from BM25 results.
    manager.delete_document("cold_chain.txt")
    assert not (user_dir / "cold_chain.txt").exists()
    assert retriever.search("thermal sensor calibration", top_k=3) == []
    assert [d.filename for d in retriever.list_documents()] == ["erp_core.md", "cryo_spec.pdf"]
