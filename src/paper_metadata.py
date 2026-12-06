"""paper_metadata.py — extract DOIs and resolve paper metadata without GenAI.

Resolution chain:
  1. Zotero local API (http://127.0.0.1:23119) — user's own library
  2. OpenAlex API (free, no auth) — fallback
  3. Returns None if both fail
"""

from __future__ import annotations
import json
import re
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# DOI extraction
# ---------------------------------------------------------------------------

DOI_RE = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Z0-9]+)", re.IGNORECASE)


def extract_doi_from_text(text: str) -> str | None:
    """Pull the first DOI from a block of text."""
    m = DOI_RE.search(text)
    if m:
        return m.group(1).rstrip(".,;()[]")
    return None


def extract_doi_from_pdf(pdf_path: str | Path) -> str | None:
    """Extract DOI from a PDF — checks metadata dict first, then scans page text."""
    try:
        import pymupdf  # lazy import so the module can be imported without the dep

        with pymupdf.open(pdf_path) as doc:
            # 1. PDF info dict sometimes carries a DOI
            meta = doc.metadata or {}
            raw = meta.get("doi", "") or meta.get("subject", "")
            if raw:
                m = DOI_RE.search(raw)
                if m:
                    return m.group(1)

            # 2. Scan first 3 pages for a DOI string
            text = ""
            for i in range(min(3, len(doc))):
                text += doc[i].get_text()

            m = DOI_RE.search(text)
            if m:
                return m.group(1).rstrip(".,;()[]")
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Metadata resolution
# ---------------------------------------------------------------------------

def _fetch_zotero(doi: str) -> dict | None:
    """Query Zotero's local API (requires Zotero desktop to be running)."""
    url = f"http://127.0.0.1:23119/items?q={doi}&format=json"
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            items: list[dict] = json.loads(resp.read().decode())
    except Exception:
        return None

    if not items:
        return None

    item = items[0].get("data") or items[0]
    creators = item.get("creators") or []

    authors: list[str] = []
    for c in creators:
        if c.get("creatorType") in (None, "author"):
            last = c.get("lastName", "")
            first = c.get("firstName", "")
            if last:
                authors.append(f"{last}, {first[0]}." if first else last)

    year: str | None = None
    date = item.get("date", "")
    if date:
        m = re.search(r"\b(19|20)\d{2}\b", date)
        if m:
            year = m.group(0)

    return {
        "authors": authors,
        "year": int(year) if year else None,
        "title": item.get("title"),
        "journal": item.get("publicationTitle") or "",
        "doi": doi,
        "source": "zotero",
    }


try:
    import requests
except ImportError:
    requests = None


def _fetch_openalex(doi: str) -> dict | None:
    """Query OpenAlex API for paper metadata."""
    doi_clean = doi.replace("https://doi.org/", "").replace("http://dx.doi.org/", "")
    url = f"https://api.openalex.org/works/https://doi.org/{doi_clean}"

    if requests is not None:
        try:
            resp = requests.get(url, headers={"User-Agent": "mailto:research-wiki@example.com"}, timeout=15)
            if resp.status_code != 200:
                return None
            data: dict[str, Any] = resp.json()
        except Exception:
            return None
    else:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "mailto:research-wiki@example.com"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                data: dict[str, Any] = json.loads(resp.read().decode())
        except Exception:
            return None

    authors: list[str] = []
    for a in data.get("authorships") or []:
        name = (a.get("author") or {}).get("display_name", "")
        if name:
            parts = name.split()
            if len(parts) > 1:
                authors.append(f"{parts[-1]}, {parts[0][0]}.")
            else:
                authors.append(name)

    loc = data.get("primary_location") or {}
    source = loc.get("source") or {}

    doi_out = (data.get("doi") or "").replace("https://doi.org/", "")

    return {
        "authors": authors,
        "year": data.get("publication_year"),
        "title": data.get("title"),
        "journal": source.get("display_name", ""),
        "doi": doi_out,
        "source": "openalex",
    }


def resolve_metadata(doi: str) -> dict | None:
    """Resolve paper metadata — tries Zotero local API first, then OpenAlex."""
    result = _fetch_zotero(doi)
    if result:
        return result
    # Brief pause so we don't hammer APIs
    time.sleep(0.3)
    result = _fetch_openalex(doi)
    return result
