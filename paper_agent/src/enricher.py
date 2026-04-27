#!/usr/bin/env python3
"""
paper_search_script.py
Given a Markdown file with partial paper details, enriches each entry using
the Crossref REST API and writes a new Markdown file with complete metadata.

Supported input fields (case-insensitive):
  - doi
  - title
  - author / authors
  - url
  - journal / journal_abbrev
  - year / published
  - volume, issue, pages
  - publisher
  - abstract
  - issn
  - type

Usage:
  python paper_search_script.py input.md [output.md]
  python paper_search_script.py input.md --email you@uni.ac.in
"""

import re
import sys
import time
import json
import argparse
import urllib.request
import urllib.parse
import urllib.error
from pathlib import Path
import ssl
import bibtexparser

# Workaround for SSL certificate verification issues in some environments
ssl._create_default_https_context = ssl._create_unverified_context

# ── helpers ──────────────────────────────────────────────────────────────────

CROSSREF_BASE = "https://api.crossref.org"
OPENLIBRARY_BASE = "https://openlibrary.org"

def crossref_get(endpoint: str, params: dict, email: str = "") -> dict | None:
    """Fetch one Crossref endpoint; return parsed JSON or None."""
    if email:
        params["mailto"] = email
    qs = urllib.parse.urlencode(params)
    url = f"{CROSSREF_BASE}{endpoint}?{qs}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "PaperSearchScript/1.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode())
    except Exception as e:
        print(f"  [warn] Crossref request failed: {e}", file=sys.stderr)
        return None

def openlibrary_get(endpoint: str, params: dict) -> dict | None:
    """Fetch one Open Library endpoint; return parsed JSON or None."""
    qs = urllib.parse.urlencode(params)
    url = f"{OPENLIBRARY_BASE}{endpoint}?{qs}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "PaperSearchScript/1.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode())
    except Exception as e:
        print(f"  [warn] Open Library request failed: {e}", file=sys.stderr)
        return None

def fetch_by_doi(doi: str, email: str = "") -> dict | None:
    doi_clean = doi.strip().lstrip("https://doi.org/").lstrip("http://doi.org/")
    data = crossref_get(f"/works/{urllib.parse.quote(doi_clean)}", {}, email)
    if data and data.get("status") == "ok":
        return data["message"]
    return None

def search_by_title(title: str, email: str = "") -> dict | None:
    data = crossref_get("/works", {"query.title": title, "rows": "5"}, email)
    if data and data.get("status") == "ok":
        items = data["message"].get("items", [])
        # Strict validation: check if the queried title is actually in the returned title
        import difflib
        title_lower = title.lower().strip()
        for item in items:
            item_titles = item.get("title", [])
            if not item_titles: continue
            item_title_lower = item_titles[0].lower().strip()
            # If substring match or >85% similar, accept it
            if title_lower in item_title_lower or item_title_lower in title_lower or difflib.SequenceMatcher(None, title_lower, item_title_lower).ratio() > 0.85:
                return item
    return None

def search_by_author_title(author: str, title: str, email: str = "") -> dict | None:
    query = f"{title} {author}".strip()
    data = crossref_get("/works", {"query": query, "rows": "5"}, email)
    if data and data.get("status") == "ok":
        items = data["message"].get("items", [])
        import difflib
        title_lower = title.lower().strip()
        for item in items:
            item_titles = item.get("title", [])
            if not item_titles: continue
            item_title_lower = item_titles[0].lower().strip()
            if title_lower in item_title_lower or item_title_lower in title_lower or difflib.SequenceMatcher(None, title_lower, item_title_lower).ratio() > 0.85:
                return item
    return None

def search_openlibrary(title: str = "", author: str = "", isbn: str = "") -> dict | None:
    params = {"limit": "1"}
    if isbn:
        params["isbn"] = isbn
    elif title and author:
        params["title"] = title
        params["author"] = author
    elif title:
        params["title"] = title
    elif author:
        params["author"] = author
    
    data = openlibrary_get("/search.json", params)
    if data and data.get("docs"):
        return data["docs"][0]
    return None

# ── parse Crossref work ───────────────────────────────────────────────────────

def parse_work(w: dict) -> dict:
    """Extract tidy fields from a Crossref work object."""
    out = {}

    # DOI
    if w.get("DOI"):
        out["doi"] = w["DOI"]
        out["url"] = f"https://doi.org/{w['DOI']}"

    # Title
    titles = w.get("title", [])
    if titles:
        out["title"] = titles[0]

    # Authors
    authors = []
    for a in w.get("author", []):
        given = a.get("given", "")
        family = a.get("family", "")
        name = f"{given} {family}".strip() if given or family else a.get("name", "")
        if name:
            authors.append(name)
    if authors:
        out["authors"] = "; ".join(authors)

    # Journal / container title
    ct = w.get("container-title", [])
    if ct:
        out["journal"] = ct[0]
    short_ct = w.get("short-container-title", [])
    if short_ct:
        out["journal_abbrev"] = short_ct[0]

    # Published year
    for date_key in ("published", "published-print", "published-online"):
        dp = w.get(date_key, {}).get("date-parts", [[]])
        if dp and dp[0]:
            out["year"] = str(dp[0][0])
            break

    # Volume / issue / pages
    for field in ("volume", "issue", "page"):
        if w.get(field):
            out[field if field != "page" else "pages"] = w[field]

    # Publisher
    if w.get("publisher"):
        out["publisher"] = w["publisher"]

    # ISSN
    issn_list = w.get("ISSN", [])
    if issn_list:
        out["issn"] = "; ".join(issn_list)

    # Type
    if w.get("type"):
        out["type"] = w["type"]

    return out

def parse_ol_work(w: dict) -> dict:
    """Extract tidy fields from an Open Library work object."""
    out = {}
    if w.get("title"):
        out["title"] = w["title"]
    
    if w.get("author_name"):
        out["authors"] = "; ".join(w["author_name"])
    
    if w.get("first_publish_year"):
        out["year"] = str(w["first_publish_year"])
    
    if w.get("publisher"):
        out["publisher"] = w["publisher"][0] if isinstance(w["publisher"], list) else w["publisher"]
    
    if w.get("isbn"):
        out["isbn"] = w["isbn"][0] # Take first ISBN
        
    if w.get("key"):
        out["url"] = f"https://openlibrary.org{w['key']}"
        
    out["type"] = "book"
    return out

# ── Markdown parsing ─────────────────────────────────────────────────────────

FIELD_ALIASES = {
    "doi": "doi",
    "title": "title",
    "author": "authors",
    "authors": "authors",
    "url": "url",
    "link": "url",
    "journal": "journal",
    "journal_abbrev": "journal_abbrev",
    "year": "year",
    "published": "year",
    "volume": "volume",
    "issue": "issue",
    "pages": "pages",
    "page": "pages",
    "publisher": "publisher",
    "issn": "issn",
    "isbn": "isbn",
    "type": "type",
}

FIELD_ORDER = ["title", "authors", "doi", "isbn", "url", "journal", "journal_abbrev",
               "year", "volume", "issue", "pages", "publisher", "issn", "type"]

def parse_md_entries(text: str) -> list[dict]:
    """
    Split Markdown into paper entries separated by --- or ## headings.
    Each entry is a dict of key→value.
    """
    # Normalise line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Split on `---` separators or `## ` headings
    raw_blocks = re.split(r"(?:^---+\s*$|(?=^##\s))", text, flags=re.MULTILINE)

    entries = []
    for block in raw_blocks:
        block = block.strip()
        if not block:
            continue
        entry = {}
        lines = block.splitlines()

        # Optional heading becomes title hint
        if lines and lines[0].startswith("#"):
            heading = lines[0].lstrip("#").strip()
            if heading:
                entry["_heading"] = heading
            lines = lines[1:]

        # Parse key: value lines (also handles **Key**: value)
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # Support bold keys: **Title**: value
            line = re.sub(r"\*\*([^*]+)\*\*:", r"\1:", line)
            if ":" in line:
                key_raw, _, val = line.partition(":")
                key = key_raw.strip().lower().replace(" ", "_").replace("-", "_")
                canonical = FIELD_ALIASES.get(key)
                if canonical:
                    entry[canonical] = val.strip()
        if entry:
            entries.append(entry)

    return entries

# ── enrichment ───────────────────────────────────────────────────────────────

def enrich_entry(entry: dict, email: str = "") -> dict:
    """Fetch missing fields from Crossref and merge into entry."""
    print(f"  Processing: {entry.get('title', entry.get('doi', entry.get('isbn', '(unknown)')))[:70]}")

    work = None
    ol_work = None

    # Strategy 1: ISBN present → Open Library first
    if entry.get("isbn"):
        print(f"    ... checking Open Library via ISBN")
        ol_work = search_openlibrary(isbn=entry["isbn"])
        if ol_work:
            print(f"    ✓ Found via Open Library (ISBN)")

    # Strategy 2: DOI present → Crossref lookup
    if not ol_work and entry.get("doi"):
        work = fetch_by_doi(entry["doi"], email)
        if work:
            print(f"    ✓ Found via DOI")

    # Strategy 3: Title present → Crossref search
    if not ol_work and not work and entry.get("title"):
        work = search_by_title(entry["title"], email)
        if work:
            print(f"    ✓ Found via title search")

    # Strategy 4: Author + heading → Crossref combined search
    if not ol_work and not work and entry.get("authors") and entry.get("_heading"):
        work = search_by_author_title(entry["authors"], entry["_heading"], email)
        if work:
            print(f"    ✓ Found via author+heading search")

    # Strategy 5: Heading as title → Crossref
    if not ol_work and not work and entry.get("_heading"):
        work = search_by_title(entry["_heading"], email)
        if work:
            print(f"    ✓ Found via heading-as-title search")

    if ol_work:
        parsed = parse_ol_work(ol_work)
    elif work:
        parsed = parse_work(work)
    else:
        # Final fallback: Open Library title search
        print(f"    ... checking Open Library via Title")
        ol_work = search_openlibrary(
            title=entry.get("title") or entry.get("_heading") or "",
            author=entry.get("authors") or ""
        )
        if ol_work:
            print(f"    ✓ Found via Open Library (Title)")
            parsed = parse_ol_work(ol_work)
        else:
            print(f"    ✗ Not found in Crossref or Open Library – keeping original fields only")
            return entry

    # Merge: existing entry values take priority; fill in missing fields
    merged = dict(parsed)
    for k, v in entry.items():
        if k.startswith("_"):
            continue
        if v:  # user-supplied value always wins
            merged[k] = v

    return merged

# ── Markdown output ───────────────────────────────────────────────────────────

FIELD_LABELS = {
    "title": "Title",
    "authors": "Authors",
    "doi": "DOI",
    "url": "URL",
    "journal": "Journal",
    "journal_abbrev": "Journal (abbrev.)",
    "year": "Year",
    "volume": "Volume",
    "issue": "Issue",
    "pages": "Pages",
    "publisher": "Publisher",
    "issn": "ISSN",
    "isbn": "ISBN",
    "type": "Type",
    "abstract": "Abstract",
}

def format_entry_md(entry: dict, idx: int) -> str:
    heading = entry.get("_heading") or entry.get("title") or f"Paper {idx}"
    lines = [f"## {heading}", ""]
    for field in FIELD_ORDER:
        if field == "abstract": continue
        val = entry.get(field, "")
        if not val:
            continue
        label = FIELD_LABELS.get(field, field.capitalize())
        if field == "doi":
            clean_doi = val.replace("https://doi.org/", "").replace("http://doi.org/", "").replace("https://dx.doi.org/", "").replace("http://dx.doi.org/", "")
            lines.append(f"**{label}**: https://doi.org/{clean_doi}")
        elif field == "url":
            lines.append(f"**{label}**: {val}")
        else:
            lines.append(f"**{label}**: {val}")
    lines.append("")
    lines.append("---")
    lines.append("")
    return "\n".join(lines)

# ── main ──────────────────────────────────────────────────────────────────────

def run_enrichment(input_path: str, output_path: str = "", email: str = "") -> str:
    """Programmatic entry point for enrichment."""
    input_path_obj = Path(input_path)
    if not input_path_obj.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    out_path = Path(output_path) if output_path else Path(f"{input_path_obj.stem}_enriched.md")

    if out_path.exists():
        print(f"Enriched file {out_path} already exists. Skipping enrichment.")
        return str(out_path)

    ext = input_path_obj.suffix.lower()
    if ext == ".bib":
        print(f"[*] Parsing BibTeX file: {input_path_obj.name}")
        try:
            with open(input_path_obj, 'r', encoding='utf-8') as bibfile:
                bib_database = bibtexparser.load(bibfile)
            entries = []
            for entry in bib_database.entries:
                tidy = {
                    "title": entry.get("title", "").strip("{}"),
                    "authors": entry.get("author", "").replace(" and ", "; "),
                    "doi": entry.get("doi", ""),
                    "isbn": entry.get("isbn", ""),
                    "year": entry.get("year", ""),
                    "journal": entry.get("journal", "").strip("{}"),
                    "publisher": entry.get("publisher", "").strip("{}"),
                    "type": entry.get("ENTRYTYPE", "")
                }
                entries.append(tidy)
        except Exception as e:
            raise ValueError(f"Error parsing BibTeX: {e}")
    else:
        text = input_path_obj.read_text(encoding="utf-8")
        entries = parse_md_entries(text)

    if not entries:
        raise ValueError("No paper entries found in the input file.")

    print(f"Found {len(entries)} paper(s) in {input_path_obj.name}")
    print(f"Output will be written to: {out_path}\n")

    enriched_blocks = [
        "# Enriched Paper Metadata\n",
        f"> Generated from `{input_path_obj.name}`\n",
        "",
    ]

    for i, entry in enumerate(entries, 1):
        print(f"[{i}/{len(entries)}]")
        enriched = enrich_entry(entry, email)
        enriched["_heading"] = entry.get("_heading") or enriched.get("title") or f"Paper {i}"
        enriched_blocks.append(format_entry_md(enriched, i))
        if i < len(entries):
            time.sleep(0.5)

    out_path.write_text("\n".join(enriched_blocks), encoding="utf-8")
    print(f"\n✓ Done. Enriched file saved to: {out_path}")
    return str(out_path)

def main():
    parser = argparse.ArgumentParser(
        description="Enrich a Markdown/BibTeX file of papers using the Crossref REST API."
    )
    parser.add_argument("input", help="Input file path")
    parser.add_argument("output", nargs="?", default="",
                        help="Output Markdown file path (default: <input>_enriched.md)")
    parser.add_argument("--email", default="",
                        help="Your email for Crossref polite pool (recommended)")
    args = parser.parse_args()

    try:
        run_enrichment(args.input, args.output, args.email)
    except Exception as e:
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    main()
