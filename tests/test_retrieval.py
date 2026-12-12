"""Unit tests for Markdown section chunking and BM25 local retrieval."""

from pathlib import Path

from src.retrieval import BM25Retriever, parse_markdown_sections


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
