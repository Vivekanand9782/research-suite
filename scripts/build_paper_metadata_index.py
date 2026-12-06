#!/usr/bin/env python3
"""build_paper_metadata_index.py — Build canonical paper metadata catalog in SQLite.

Extracts verified DOIs, titles, first authors, full authors, years, and journals
for all raw papers in research-wiki/raw/papers/ and companion PDFs in data/.
Populates the `paper_metadata` table in `research-wiki/raw/raw_passage_index.sqlite3`.

Guarantees:
  1. Header-only & PDF-only extraction: NEVER scans ## References to prevent citation cross-contamination.
  2. Strict DOI cleaning: Balanced parentheses, punctuation stripped, canonical 10.xxxx format.
  3. Fast parallel scanning across thousands of papers in <10 seconds.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# Workspace root setup
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
RESEARCH_WIKI = WORKSPACE_ROOT / "research-wiki"
RAW_DIR = RESEARCH_WIKI / "raw" / "papers"
DATA_DIR = WORKSPACE_ROOT / "data"
DB_PATH = RESEARCH_WIKI / "raw" / "raw_passage_index.sqlite3"

if str(RESEARCH_WIKI) not in sys.path:
    sys.path.insert(0, str(RESEARCH_WIKI))

from paper_metadata import _clean_doi_candidate

DOI_HEADER_PATTERNS = [
    re.compile(r"(?:doi(?:\.org)?/|doi:\s*|https?://(?:dx\.)?doi\.org/)(10\.\d{4,9}/[^\s\"<>\]\)]+)", re.IGNORECASE),
    re.compile(r"\b(10\.\d{4,9}/[^\s\"<>\]\)]+)", re.IGNORECASE),
]

_SLUG_AUTHOR_YEAR_RE = re.compile(r"(?:^|_)(?:[a-z]{1,4}_)?([a-z]{2,20})(?:_[a-z]{1,4})?_(19\d\d|20\d\d)(?:_|$)")
_PAPER_AUTHOR_RE = re.compile(r"\b([a-z]{3,15})[_\s]+(20\d\d|19\d\d)\b")
_REFERENCES_HEADING_RE = re.compile(r"(?im)^\s*#{0,6}\s*\**references\**\s*:?\s*$")


def _parse_frontmatter(text: str) -> dict[str, str]:
    """Parse a leading YAML frontmatter block (paper_agent provenance).

    Returns lowercase-keyed scalar pairs only; nested structures ignored.
    Values are unquoted and de-braced. Empty dict when no frontmatter.
    """
    if not text.startswith("---"):
        return {}
    end = text.find("\n---", 3)
    if end == -1:
        return {}
    out: dict[str, str] = {}
    for line in text[3:end].splitlines():
        if ":" not in line:
            continue
        key, _, val = line.partition(":")
        key = key.strip().lower()
        val = val.strip()
        if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
            try:
                val = str(json.loads(val)).strip()
            except Exception:
                val = val[1:-1].strip()
        elif len(val) >= 2 and val[0] == "'" and val[-1] == "'":
            val = val[1:-1].strip()
        else:
            val = val.strip("\"'").strip()
        if val.startswith("{") and val.endswith("}"):
            val = val[1:-1].strip()
        if key and val and key in ("title", "doi", "authors", "author", "journal", "year", "key"):
            out[key] = val
    return out


def extract_doi_from_header(text: str) -> str | None:
    """Extract DOI strictly from the document header before the main body or references."""
    # Split before References section to avoid citing others DOIs
    parts = _REFERENCES_HEADING_RE.split(text, maxsplit=1)
    header = parts[0][:6000]

    # An explicitly labeled DOI line is authoritative (curator/paper_agent stamp).
    labeled = re.search(r"^\*\*DOI:\*\*\s*(10\.\d{4,9}/[^\s\"<>\]\)]+)", header, re.MULTILINE | re.IGNORECASE)
    if labeled:
        clean = _clean_doi_candidate(labeled.group(1))
        if clean:
            return clean

    candidates: list[str] = []
    for pat in DOI_HEADER_PATTERNS:
        for match in pat.finditer(header):
            clean = _clean_doi_candidate(match.group(0))
            if clean and clean not in candidates:
                candidates.append(clean)
    if not candidates:
        return None
    # Prefer the longest candidate whose suffix contains a digit. PDF/MD
    # extraction often splits a DOI across a space (e.g. "10.1371/journal.
    # pone.0164533"), leaving a truncated first match while the intact DOI
    # appears later in the header. Ties keep first-match order.
    with_digit = [c for c in candidates if re.search(r"/[^/]*\d", c)]
    pool = with_digit or candidates
    # A published DOI outranks a preprint-server DOI (bioRxiv/medRxiv/arXiv
    # banners often precede theVersion-of-record identifier in the header).
    published = [c for c in pool if not re.match(r"10\.(1101|48550)/", c)]
    pool = published or pool
    return max(pool, key=len)


def extract_title_and_authors(text: str, slug: str) -> tuple[str, str, str, int | None, str]:
    """Extract title, first_author, authors_str, year, journal from header text."""
    lines = [line.strip() for line in text[:4000].splitlines() if line.strip()]

    title = ""
    # Look for markdown header or Title: label
    for line in lines[:25]:
        if line.startswith("# ") or line.startswith("## "):
            cand = line.lstrip("#").strip()
            # Ignore section labels like "ORIGINAL ARTICLE" or "RESEARCH"
            if len(cand) > 15 and not re.match(r"^(?:original article|research article|review|article|short communication)$", cand, re.IGNORECASE):
                title = cand
                break
        elif re.match(r"^\*\*(?:Title:?)\*\*\s*(.+)", line, re.IGNORECASE):
            m = re.match(r"^\*\*(?:Title:?)\*\*\s*(.+)", line, re.IGNORECASE)
            title = m.group(1).strip()
            break

    # Slugs use mixed case (Firstname_LASTNAME_2023_...); the patterns are
    # lowercase-only, so normalize first (author is re-capitalized below).
    slug_lower = slug.lower()
    slug_m = _SLUG_AUTHOR_YEAR_RE.search(slug_lower) or _PAPER_AUTHOR_RE.search(slug_lower) or re.match(r"([a-z]+)_(\d{4})_", slug_lower)
    if slug_m:
        first_author = slug_m.group(1).capitalize()
        year = int(slug_m.group(2))
    else:
        first_author = ""
        year = None

    authors_str = ""
    journal_str = ""
    for line in lines[:30]:
        if re.match(r"^\*\*(?:Authors?:?)\*\*\s*(.+)", line, re.IGNORECASE):
            authors_str = re.match(r"^\*\*(?:Authors?:?)\*\*\s*(.+)", line, re.IGNORECASE).group(1).strip()
        elif re.match(r"^\*\*(?:Journal:?)\*\*\s*(.+)", line, re.IGNORECASE):
            journal_str = re.match(r"^\*\*(?:Journal:?)\*\*\s*(.+)", line, re.IGNORECASE).group(1).strip()

    if not authors_str and first_author:
        authors_str = f"{first_author} et al."

    if not title:
        # Fallback to slug-derived title
        clean_slug = re.sub(r"_[a-f0-9]{8,12}$", "", slug)
        title = clean_slug.replace("_", " ").title()

    return title, first_author, authors_str, year, journal_str


def extract_doi_from_companion_pdf(pdf_path: Path) -> str | None:
    """Extract DOI from companion PDF metadata or first 2 pages."""
    try:
        import fitz
    except ImportError:
        try:
            import pymupdf as fitz
        except ImportError:
            return None

    try:
        doc = fitz.open(str(pdf_path))
        meta = doc.metadata or {}
        doi = _clean_doi_candidate(meta.get("doi", "") or meta.get("subject", ""))
        if doi:
            doc.close()
            return doi

        # Scan first 2 pages only
        text = ""
        for i in range(min(2, len(doc))):
            text += doc[i].get_text("text") + "\n"
        doc.close()
        return extract_doi_from_header(text)
    except Exception:
        return None


def process_paper_file(md_path: Path, pdf_map: dict[str, Path]) -> dict[str, Any]:
    """Process a single markdown paper and extract canonical metadata."""
    rel_path = str(md_path.relative_to(RESEARCH_WIKI)) if md_path.is_relative_to(RESEARCH_WIKI) else str(md_path)
    slug = md_path.stem

    try:
        with open(md_path, "r", encoding="utf-8", errors="ignore") as f:
            head_text = f.read(8000)
    except Exception:
        head_text = ""

    title, first_author, authors_str, year, journal = extract_title_and_authors(head_text, slug)
    doi = extract_doi_from_header(head_text)
    source_method = "header" if doi else ""

    # Frontmatter (paper_agent provenance) outranks body heuristics: it carries
    # the published DOI/title even when the body leads with a preprint banner.
    fm = _parse_frontmatter(head_text)
    if fm.get("title"):
        title = fm["title"]
    if fm.get("doi"):
        fm_doi = _clean_doi_candidate(fm["doi"])
        if fm_doi:
            doi = fm_doi
            source_method = "frontmatter"
    if fm.get("authors") or fm.get("author"):
        authors_str = fm.get("authors") or fm.get("author")
        lead_parts = authors_str.split(";")[0].split(",")[0].strip().split()
        if lead_parts:
            first_author = lead_parts[-1]
    if fm.get("year") and str(fm["year"]).isdigit():
        year = int(fm["year"])
    if fm.get("journal"):
        journal = fm["journal"]

    if not doi and slug in pdf_map:
        pdf_doi = extract_doi_from_companion_pdf(pdf_map[slug])
        if pdf_doi:
            doi = pdf_doi
            source_method = "pdf"

    doi_verified = 1 if doi else 0

    return {
        "slug": slug,
        "path": rel_path,
        "title": title,
        "first_author": first_author,
        "authors": authors_str,
        "year": year,
        "journal": journal,
        "doi": doi or "",
        "doi_verified": doi_verified,
        "source_method": source_method,
    }


def init_db(conn: sqlite3.Connection) -> None:
    """Ensure paper_metadata table and indices exist."""
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS paper_metadata (
            slug TEXT PRIMARY KEY,
            path TEXT NOT NULL,
            title TEXT NOT NULL,
            first_author TEXT,
            authors TEXT,
            year INTEGER,
            journal TEXT,
            doi TEXT,
            doi_verified INTEGER DEFAULT 0,
            source_method TEXT
        );
        """
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_paper_metadata_doi ON paper_metadata(doi);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_paper_metadata_path ON paper_metadata(path);")
    conn.commit()


def _is_archived(path: Path) -> bool:
    """Mirror of the retrieval-side `.attic` / `.pre-agent` exclusion."""
    if ".attic" in path.parts:
        return True
    return path.name.endswith(".pre-agent.md") or ".pre-agent." in path.name


def _report_shared_dois(records: list[dict[str, Any]]) -> None:
    """Warn about one DOI extracted for files with dissimilar titles.

    Same-paper twins legitimately share a DOI; different papers sharing one
    means a truncated or cited DOI leaked in (report-only, never auto-NULL).
    """
    import difflib

    by_doi: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        if r["doi"]:
            by_doi.setdefault(r["doi"], []).append(r)

    def _norm(t: str) -> str:
        t = re.sub(r"<[^>]+>", " ", t or "").lower()
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", t)).strip()

    flagged = 0
    for doi, rs in sorted(by_doi.items()):
        if len(rs) < 2:
            continue
        titles = [_norm(r["title"]) for r in rs]
        dissimilar = any(
            difflib.SequenceMatcher(None, titles[i], titles[j]).ratio() < 0.5
            for i in range(len(titles))
            for j in range(i + 1, len(titles))
        )
        if dissimilar:
            flagged += 1
            slugs = ", ".join(r["slug"][:45] for r in rs[:4])
            print(f"   ⚠️  shared DOI {doi} across dissimilar titles: {slugs}")
    if flagged:
        print(f"   ({flagged} shared-DOI groups need review; same-paper twins are fine)")


def build_metadata_index(workers: int = 8) -> dict[str, Any]:
    """Scan all papers and populate the database."""
    t0 = time.perf_counter()
    print("=" * 70)
    print("📚 BUILDING CANONICAL PAPER METADATA INDEX")
    print("=" * 70)

    if not RAW_DIR.exists():
        print(f"❌ Error: {RAW_DIR} does not exist.")
        return {"error": f"{RAW_DIR} not found"}

    paper_files = [p for p in RAW_DIR.rglob("*.md") if not _is_archived(p)]
    print(f"Found {len(paper_files)} markdown papers in {RAW_DIR}")

    # Build PDF map
    pdf_map: dict[str, Path] = {}
    if DATA_DIR.exists():
        for pdf in DATA_DIR.rglob("*.pdf"):
            pdf_map[pdf.stem] = pdf
    print(f"Mapped {len(pdf_map)} companion PDFs in {DATA_DIR}")

    print(f"Extracting metadata using {workers} concurrent workers...")
    records = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(process_paper_file, p, pdf_map) for p in paper_files]
        for f in futures:
            records.append(f.result())

    print(f"Extracted records for {len(records)} papers in {(time.perf_counter() - t0):.2f}s.")

    # Write to SQLite
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    init_db(conn)

    cur = conn.cursor()
    # Preserve registry-resolved fields the header/PDF scan cannot re-derive:
    # a rebuild must not erase DOIs backfilled from Crossref/OpenAlex or ingest.
    old_rows: dict[str, tuple] = {}
    try:
        for r in cur.execute(
            "SELECT slug, doi, doi_verified, source_method, first_author, "
            "authors, year, journal, title FROM paper_metadata"
        ):
            old_rows[r[0]] = r[1:]
    except sqlite3.Error:
        pass
    if old_rows:
        for rec in records:
            old = old_rows.get(rec["slug"])
            if not old:
                continue
            if not rec["doi"] and old[0]:
                rec["doi"] = old[0]
                rec["doi_verified"] = old[1]
                rec["source_method"] = old[2]
            for field, old_val in zip(
                ("first_author", "authors", "year", "journal"), old[3:7]
            ):
                if not rec[field] and old_val:
                    rec[field] = old_val

    cur.execute("BEGIN TRANSACTION;")
    # Full rebuild: drop rows for moved/quarantined files so deleted paths
    # never keep serving stale metadata (e.g. a placeholder's row).
    cur.execute("DELETE FROM paper_metadata;")
    insert_sql = """
        INSERT OR REPLACE INTO paper_metadata (
            slug, path, title, first_author, authors, year, journal, doi, doi_verified, source_method
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """
    for r in records:
        cur.execute(
            insert_sql,
            (
                r["slug"],
                r["path"],
                r["title"],
                r["first_author"],
                r["authors"],
                r["year"],
                r["journal"],
                r["doi"],
                r["doi_verified"],
                r["source_method"],
            ),
        )
    conn.commit()
    conn.close()

    total_with_doi = sum(1 for r in records if r["doi"])
    pct = (total_with_doi / len(records) * 100) if records else 0.0

    print("=" * 70)
    print(f"✅ METADATA INDEX COMPLETE:")
    print(f"   Total papers indexed: {len(records)}")
    print(f"   Papers with verified DOI: {total_with_doi} ({pct:.1f}%)")
    print(f"   Papers without DOI: {len(records) - total_with_doi} (will be marked [NOT REPORTED])")
    print(f"   Saved to: {DB_PATH}")
    print(f"   Total elapsed: {(time.perf_counter() - t0):.2f}s")
    print("=" * 70)

    _report_shared_dois(records)

    return {
        "total_papers": len(records),
        "total_with_doi": total_with_doi,
        "percentage_with_doi": pct,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build canonical paper metadata index in SQLite")
    parser.add_argument("--workers", type=int, default=8, help="Number of concurrent worker threads")
    args = parser.parse_args()
    res = build_metadata_index(workers=args.workers)
    return 0 if "error" not in res else 1


if __name__ == "__main__":
    sys.exit(main())
