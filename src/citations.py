"""Deterministic URL canonicalization, inline citation validation, and source formatting.

Enforces programmatic grounding invariants on ``responder_node`` output without extra
LLM calls:
- Canonicalizes web URLs (stripping fragments, trailing slashes, and tracking params)
  prior to source deduplication.
- Validates every ``[S#]`` citation emitted in response text against verified
  ``ResearchState["sources"]``, stripping hallucinated identifiers.
- Converts verified inline web citations into clickable Markdown links ``[[S#]](url)``.
- Replaces any model-authored ``Sources`` footer with a deterministic ``### Sources``
  block containing strictly the cited sources (or omits it when zero sources were cited).
"""

import re
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from src.state import SourceRecord

_TRACKING_PARAM_PREFIXES = ("utm_",)
_TRACKING_PARAM_NAMES = frozenset(
    {"fbclid", "gclid", "dclid", "msclkid", "mc_cid", "mc_eid", "ref", "ref_src"}
)
_CITATION_TOKEN_PATTERN = re.compile(r"(?<!\[)\[(S\d+)\](?!\s*\()")
_ANY_CITATION_ID_PATTERN = re.compile(r"\[(S\d+)\]")
# Matches a trailing Markdown or plain-text "Sources" section at the end of a reply.
_TRAILING_SOURCES_PATTERN = re.compile(
    r"\n{1,3}(?:#{1,6}\s*Sources\b.*|\*{0,2}Sources\s*:?\*{0,2}\s*(?:\n|$))[\s\S]*\Z",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CitationPostProcessResult:
    """Result returned by ``finalize_response_citations``."""

    text: str
    cited_ids: tuple[str, ...]
    invalid_ids: tuple[str, ...]


def is_valid_http_url(url: str) -> bool:
    """Return ``True`` when ``url`` is an absolute HTTP/HTTPS URL with a non-empty host."""
    parsed = urlsplit((url or "").strip())
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.hostname)


def canonicalize_url(url: str) -> str:
    """Normalize HTTP/HTTPS URLs by removing fragments, tracking params, and trailing slashes.

    Non-HTTP strings (such as local knowledge-base locators) are returned stripped unchanged.
    """
    cleaned = (url or "").strip()
    if not cleaned:
        return cleaned
    parsed = urlsplit(cleaned)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return cleaned

    scheme = parsed.scheme.lower()
    hostname = (parsed.hostname or "").lower()
    port = parsed.port
    if (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
        port = None
    netloc = f"{hostname}:{port}" if port else hostname

    path = parsed.path or ""
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")

    filtered_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if not k.lower().startswith(_TRACKING_PARAM_PREFIXES)
        and k.lower() not in _TRACKING_PARAM_NAMES
    ]
    filtered_params.sort(key=lambda pair: (pair[0].lower(), pair[1]))
    query = urlencode(filtered_params, doseq=True)

    return urlunsplit((scheme, netloc, path, query, ""))


def extract_domain(location: str) -> str:
    """Extract a clean hostname (without leading ``www.``) for HTTP/HTTPS URLs."""
    parsed = urlsplit((location or "").strip())
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        return ""
    host = parsed.hostname.lower()
    return host[4:] if host.startswith("www.") else host


def extract_cited_ids(text: str) -> tuple[str, ...]:
    """Return unique ``S#`` citation identifiers appearing in ``text`` in first-seen order."""
    seen: list[str] = []
    for match in _ANY_CITATION_ID_PATTERN.finditer(text or ""):
        cid = match.group(1)
        if cid not in seen:
            seen.append(cid)
    return tuple(seen)


def strip_trailing_sources_section(text: str) -> str:
    """Remove a trailing model-generated ``Sources`` section from ``text`` if present."""
    stripped = (text or "").rstrip()
    if not stripped:
        return ""
    return _TRAILING_SOURCES_PATTERN.sub("", stripped).rstrip()


def format_source_entry(src: SourceRecord) -> str:
    """Format one verified ``SourceRecord`` as a Markdown list item with guaranteed link/locator."""
    loc = src["location"].strip()
    title = src["title"].strip() or loc
    if loc.startswith(("http://", "https://")):
        domain = extract_domain(loc)
        domain_suffix = f" — {domain}" if domain else ""
        return f"- **[{src['id']}]** [{title}]({loc}){domain_suffix}"
    return f"- **[{src['id']}]** {title} (`{loc}`)"


def finalize_response_citations(
    raw_text: str,
    sources: list[SourceRecord],
) -> CitationPostProcessResult:
    """Validate inline citations, hyperlink web citations, and render a canonical Sources block.

    Behavior:
        1. Strips any model-authored trailing ``Sources`` footer.
        2. Extracts every ``[S#]`` citation present in the remaining body text.
        3. Removes invalid/hallucinated ``[S#]`` tokens not present in ``sources`` and
           records them in ``invalid_ids``.
        4. Converts valid inline web citations ``[S4]`` to clickable Markdown ``[[S4]](url)``.
        5. Appends a deterministic ``### Sources`` section strictly for the verified IDs
           actually cited in the body; omits ``### Sources`` entirely when no IDs were cited.

    Args:
        raw_text: Raw Markdown text produced by the synthesis model.
        sources: Verified ``SourceRecord`` entries stored in ``ResearchState["sources"]``.

    Returns:
        ``CitationPostProcessResult`` containing the finalized Markdown text, valid cited IDs,
        and any removed invalid IDs.
    """
    source_by_id: dict[str, SourceRecord] = {}
    for src in sources:
        if src["id"] and src["id"] not in source_by_id:
            source_by_id[src["id"]] = src

    body = strip_trailing_sources_section(raw_text)
    found_ids = extract_cited_ids(body)

    valid_ids: list[str] = []
    invalid_ids: list[str] = []
    for cid in found_ids:
        if cid in source_by_id:
            valid_ids.append(cid)
        else:
            invalid_ids.append(cid)

    if invalid_ids:
        invalid_set = set(invalid_ids)
        body = re.sub(
            r"\s*\[(" + "|".join(re.escape(cid) for cid in sorted(invalid_set)) + r")\]",
            "",
            body,
        )
        # Clean stray whitespace before sentence punctuation after token removal.
        body = re.sub(r" +([.,;:])", r"\1", body).strip()

    def _link_inline_citation(match: re.Match[str]) -> str:
        cid = match.group(1)
        record = source_by_id.get(cid)
        if record and record["location"].startswith(("http://", "https://")):
            return f"[[{cid}]]({record['location']})"
        return f"[{cid}]"

    linked_body = _CITATION_TOKEN_PATTERN.sub(_link_inline_citation, body)

    if not valid_ids:
        return CitationPostProcessResult(
            text=linked_body,
            cited_ids=(),
            invalid_ids=tuple(invalid_ids),
        )

    sources_lines = [format_source_entry(source_by_id[cid]) for cid in valid_ids]
    final_text = f"{linked_body}\n\n### Sources\n" + "\n".join(sources_lines)
    return CitationPostProcessResult(
        text=final_text,
        cited_ids=tuple(valid_ids),
        invalid_ids=tuple(invalid_ids),
    )
