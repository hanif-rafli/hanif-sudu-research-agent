"""Unit tests for URL canonicalization, inline citation validation, and Sources rendering."""

from src.citations import (
    canonicalize_url,
    extract_cited_ids,
    extract_domain,
    finalize_response_citations,
    is_valid_http_url,
)
from src.state import SourceRecord


def _sample_sources() -> list[SourceRecord]:
    return [
        {
            "id": "S1",
            "tool": "search_knowledge_base",
            "title": "MES Operations — OEE Benchmark",
            "location": "mes_shopfloor.md § OEE Benchmark",
            "snippet": "World-class OEE is 85 percent.",
        },
        {
            "id": "S2",
            "tool": "web_search",
            "title": "2026 Enterprise Manufacturing AI",
            "location": "https://www.example.com/manufacturing-ai",
            "snippet": "Stateful agents automate ERP reconciliation.",
        },
        {
            "id": "S3",
            "tool": "web_search",
            "title": "Unused Background Article",
            "location": "https://docs.other.org/unused",
            "snippet": "Retrieved but not cited in final synthesis.",
        },
    ]


def test_is_valid_http_url_rejects_relative_redirect_tokens() -> None:
    """Only absolute HTTP/HTTPS URLs with hostnames pass validation."""
    assert is_valid_http_url("https://www.dataiku.com/blog/manufacturing-ai-trends-2026") is True
    assert is_valid_http_url("http://example.com/path") is True
    assert is_valid_http_url("/go/v1/Aez4dQ92z2yfax50IAF-F2KhDz6WIK9sdiX1") is False
    assert is_valid_http_url("javascript:alert(1)") is False
    assert is_valid_http_url("") is False


def test_canonicalize_url_strips_tracking_params_fragment_and_trailing_slash() -> None:
    """Tracking params, fragments, default ports, and trailing slashes normalize identically."""
    url_a = "HTTPS://Example.COM:443/reports/2026/?utm_source=google&id=42&fbclid=abc#section2"
    url_b = "https://example.com/reports/2026?id=42"
    assert canonicalize_url(url_a) == url_b
    assert canonicalize_url("https://example.com/guide/?b=2&a=1&utm_medium=email") == (
        "https://example.com/guide?a=1&b=2"
    )
    assert canonicalize_url("mes_shopfloor.md § OEE") == "mes_shopfloor.md § OEE"


def test_extract_domain_strips_www_and_ignores_local_locators() -> None:
    """Domain extraction strips leading www. and returns empty string for non-HTTP locators."""
    assert extract_domain("https://www.gartner.com/en/articles/erp") == "gartner.com"
    assert extract_domain("http://docs.python.org/3/") == "docs.python.org"
    assert extract_domain("mes_shopfloor.md § OEE") == ""


def test_finalize_response_citations_hyperlinks_web_and_renders_deterministic_sources() -> None:
    """Inline web IDs become clickable links and Sources includes only cited verified records."""
    raw = (
        "MES tracks OEE [S1], while autonomous agents reconcile ERP exceptions [S2].\n\n"
        "### Sources\n"
        "- [S1] Incomplete model footer without URL"
    )
    result = finalize_response_citations(raw, _sample_sources())

    assert result.cited_ids == ("S1", "S2")
    assert result.invalid_ids == ()
    assert "[S1]" in result.text
    assert "[[S2]](https://www.example.com/manufacturing-ai)" in result.text
    assert "### Sources" in result.text
    assert "- **[S1]** MES Operations — OEE Benchmark (`mes_shopfloor.md § OEE Benchmark`)" in result.text
    assert (
        "- **[S2]** [2026 Enterprise Manufacturing AI](https://www.example.com/manufacturing-ai) — example.com"
        in result.text
    )
    # S3 was not cited in body and must not appear in the rendered Sources block.
    assert "Unused Background Article" not in result.text
    assert "Incomplete model footer" not in result.text


def test_finalize_response_citations_strips_hallucinated_ids() -> None:
    """Out-of-range citation tokens such as [S99] are stripped and reported in invalid_ids."""
    raw = "OEE measures factory efficiency [S1] with unverified claim [S99]."
    result = finalize_response_citations(raw, _sample_sources())

    assert result.cited_ids == ("S1",)
    assert result.invalid_ids == ("S99",)
    assert "[S99]" not in result.text
    assert "unverified claim." in result.text
    assert extract_cited_ids(result.text) == ("S1",)


def test_finalize_response_citations_omits_sources_on_zero_citation_turn() -> None:
    """Conversational replies with no valid citations omit the Sources footer completely."""
    raw = (
        "Yes, I can help research automotive specifications.\n\n"
        "### Sources\n"
        "(No external sources required for this conversational confirmation.)"
    )
    result = finalize_response_citations(raw, _sample_sources())

    assert result.cited_ids == ()
    assert result.invalid_ids == ()
    assert "### Sources" not in result.text
    assert result.text == "Yes, I can help research automotive specifications."
