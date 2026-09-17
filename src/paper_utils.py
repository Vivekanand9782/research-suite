"""Canonical paper identity helpers shared across Paper Agent workflows."""

from __future__ import annotations

import re
import unicodedata
from typing import Any
from urllib.parse import unquote

_DOI_RE = re.compile(r"^10\.\d{4,9}/[-._;()/:A-Z0-9]+$", re.IGNORECASE)
_MARKDOWN_LINK_RE = re.compile(r"^\s*\[[^\]]*\]\(([^)]+)\)\s*$")
_PLACEHOLDERS = {
    "",
    "n/a",
    "na",
    "none",
    "null",
    "unknown",
    "unknowndoi",
    "no doi",
    "no_doi",
}


def normalize_doi(value: Any) -> str | None:
    """Return a validated lowercase DOI, or ``None`` for placeholders/garbage."""
    if value is None:
        return None
    text = str(value).strip()
    markdown_match = _MARKDOWN_LINK_RE.match(text)
    if markdown_match:
        text = markdown_match.group(1).strip()
    text = unquote(text).strip().strip("<>\"'")
    lowered = text.lower()
    if lowered in _PLACEHOLDERS or lowered.startswith("no_doi_"):
        return None

    text = re.sub(r"^doi\s*:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(
        r"^https?://(?:dx\.)?doi\.org/",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = text.strip().rstrip(".,")
    if not _DOI_RE.fullmatch(text):
        return None
    return text.lower()


def normalize_title(value: Any) -> str:
    """Return a Unicode-normalized alphanumeric title key."""
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in _PLACEHOLDERS:
        return ""
    decomposed = unicodedata.normalize("NFKD", text).casefold()
    return "".join(char for char in decomposed if char.isalnum())


def stable_paper_key(paper: dict[str, Any]) -> str | None:
    """Prefer a canonical DOI key and fall back to a normalized title key."""
    doi = normalize_doi(paper.get("doi") or paper.get("DOI"))
    if doi:
        return f"doi:{doi}"
    title = normalize_title(paper.get("title") or paper.get("_heading"))
    return f"title:{title}" if title else None
