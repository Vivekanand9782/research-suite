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
import os
import tempfile
import argparse
import threading
import urllib.parse
import urllib.request
from pathlib import Path
try:
    import requests
    from requests.adapters import HTTPAdapter
except ImportError:
    requests = None
    HTTPAdapter = None
try:
    import bibtexparser
except ImportError:
    bibtexparser = None
import concurrent.futures
from threading import Lock
import config


# ── helpers ──────────────────────────────────────────────────────────────────

from s2_api import (
    fetch_details_by_doi,
    search_paper_by_title,
    semantic_scholar_enabled,
)

CROSSREF_BASE = "https://api.crossref.org"
OPENLIBRARY_BASE = "https://openlibrary.org"


def load_bib_entries(path):
    """Parse a .bib file into plain entry dicts (bibtexparser v1+v2 compatible).

    v1 exposes ``bibtexparser.load(file)`` with dict-style entries; v2
    exposes ``bibtexparser.parse_file(path)`` with Entry objects. Returns a
    list of dicts with keys: title, author, doi, isbn, year, journal,
    publisher, ENTRYTYPE, abstract, key.
    """
    if bibtexparser is None:
        raise RuntimeError("bibtexparser is required to parse .bib files")
    if hasattr(bibtexparser, "load"):
        with open(path, "r", encoding="utf-8") as bibfile:
            bib_database = bibtexparser.load(bibfile)
        return [dict(entry) for entry in bib_database.entries]
    library = bibtexparser.parse_file(str(path))
    entries = []
    for entry in library.entries:
        fields = {}
        for name, field in entry.fields_dict.items():
            try:
                fields[str(name).lower()] = field.value
            except Exception:
                continue
        try:
            entry_type = entry.entry_type.value
        except Exception:
            entry_type = str(getattr(entry, "entry_type", ""))
        fields["ENTRYTYPE"] = entry_type
        fields["key"] = getattr(entry, "key", "")
        entries.append(fields)
    return entries

_session_local = threading.local()


def _get_enricher_session(max_pool_size: int = 30):
    """Return a thread-local requests.Session with connection pooling."""
    if requests is None:
        return None
    session = getattr(_session_local, "session", None)
    if session is None:
        session = requests.Session()
        if HTTPAdapter is not None:
            adapter = HTTPAdapter(
                pool_connections=max(15, max_pool_size),
                pool_maxsize=max(15, max_pool_size),
                max_retries=2,
            )
            session.mount("https://", adapter)
            session.mount("http://", adapter)
        _session_local.session = session
    return session


def crossref_get(endpoint: str, params: dict, email: str = "") -> dict | None:
    """Fetch one Crossref endpoint; return parsed JSON or None."""
    req_params = dict(params)
    if email:
        req_params["mailto"] = email
    url = f"{CROSSREF_BASE}{endpoint}"
    headers = {"User-Agent": f"PaperSearchScript/1.0 (mailto:{email})" if email else "PaperSearchScript/1.0"}
    session = _get_enricher_session()
    if session is not None:
        try:
            resp = session.get(url, params=req_params, headers=headers, timeout=15)
            if resp.status_code == 200:
                return resp.json()
            return None
        except Exception as e:
            print(f"  [warn] Crossref request failed: {e}", file=sys.stderr)
            return None
    else:
        import urllib.request
        qs = urllib.parse.urlencode(req_params)
        full_url = f"{url}?{qs}" if qs else url
        try:
            req = urllib.request.Request(full_url, headers=headers)
            with urllib.request.urlopen(req, timeout=15) as r:
                return json.loads(r.read().decode())
        except Exception as e:
            print(f"  [warn] Crossref request failed: {e}", file=sys.stderr)
            return None


def openlibrary_get(endpoint: str, params: dict, *, email: str | None = None) -> dict | None:
    """Fetch one Open Library endpoint; return parsed JSON or None."""
    url = f"{OPENLIBRARY_BASE}{endpoint}"
    headers = {"User-Agent": "PaperSearchScript/1.0"}
    if email:
        headers["User-Agent"] += f" (mailto:{email})"
    session = _get_enricher_session()
    if session is not None:
        try:
            resp = session.get(url, params=params, headers=headers, timeout=15)
            if resp.status_code == 200:
                return resp.json()
            return None
        except Exception as e:
            print(f"  [warn] Open Library request failed: {e}", file=sys.stderr)
            return None
    else:
        import urllib.request
        qs = urllib.parse.urlencode(params)
        full_url = f"{url}?{qs}" if qs else url
        try:
            req = urllib.request.Request(full_url, headers=headers)
            with urllib.request.urlopen(req, timeout=15) as r:
                return json.loads(r.read().decode())
        except Exception as e:
            print(f"  [warn] Open Library request failed: {e}", file=sys.stderr)
            return None


def _strip_doi_prefix(doi: str) -> str:
    """Strip resolver URL/label prefixes without corrupting the DOI itself.

    ``str.lstrip`` must not be used here: it removes a *character set*, which
    mangles DOIs such as ``http://dx.doi.org/…`` into ``x.doi.org/…``.
    """
    cleaned = str(doi or "").strip()
    lowered = cleaned.lower()
    for prefix in (
        "https://dx.doi.org/",
        "http://dx.doi.org/",
        "https://doi.org/",
        "http://doi.org/",
        "dx.doi.org/",
        "doi.org/",
    ):
        if lowered.startswith(prefix):
            return cleaned[len(prefix):].strip()
    label_match = re.match(r"^doi\s*:\s*", cleaned, flags=re.IGNORECASE)
    if label_match:
        return cleaned[label_match.end():].strip()
    return cleaned


def fetch_by_doi(doi: str, email: str = "") -> dict | None:
    doi_clean = _strip_doi_prefix(doi)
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


def fetch_abstract_openalex(doi: str, email: str = "") -> str | None:
    """Fetch just the abstract from OpenAlex using its inverted index."""
    if not doi: return None
    doi_clean = _strip_doi_prefix(doi)
    url = f"https://api.openalex.org/works/https://doi.org/{doi_clean}"
    if email:
        url += "?" + urllib.parse.urlencode({"mailto": email})
    # Rotate &api_key= across configured OpenAlex keys (~1000 req/day each).
    # This shares the same round-robin pool used by parser.py so bulk
    # enrichment sweeps don't exhaust a single key while another sits idle.
    try:
        from parser import _openalex_url_with_key  # lazy: avoid circular import on cold start
        url = _openalex_url_with_key(url)
    except Exception:
        pass
    headers = {"User-Agent": f"PaperSearchScript/1.0 (mailto:{email})" if email else "PaperSearchScript/1.0"}
    session = _get_enricher_session()
    if session is not None:
        try:
            resp = session.get(url, headers=headers, timeout=15)
            if resp.status_code != 200:
                return None
            data = resp.json()
            index = data.get("abstract_inverted_index")
            if not index: return None
            words = []
            for word, positions in index.items():
                for pos in positions:
                    words.append((pos, word))
            words.sort()
            return " ".join(w for p, w in words)
        except Exception:
            return None
    else:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=15) as r:
                data = json.loads(r.read().decode())
                index = data.get("abstract_inverted_index")
                if not index: return None
                words = []
                for word, positions in index.items():
                    for pos in positions:
                        words.append((pos, word))
                words.sort()
                return " ".join(w for p, w in words)
        except Exception:
            return None


def _openalex_abstract_from_index(index) -> str:
    """Reconstruct plain-text abstract from OpenAlex's inverted index."""
    if not isinstance(index, dict) or not index:
        return ""
    words = []
    for word, positions in index.items():
        for pos in positions:
            words.append((pos, word))
    words.sort()
    return " ".join(w for _pos, w in words)


def _parse_openalex_work(work: dict) -> dict:
    """Extract tidy metadata fields from a single OpenAlex work object."""
    out: dict = {}
    if not isinstance(work, dict):
        return out
    doi_clean = (
        str(work.get("doi") or "")
        .replace("https://doi.org/", "")
        .replace("http://doi.org/", "")
        .strip()
    )
    if doi_clean:
        out["doi"] = doi_clean
        out["url"] = f"https://doi.org/{doi_clean}"
    title = work.get("title") or work.get("display_name")
    if title:
        out["title"] = title
    if work.get("publication_year"):
        out["year"] = str(work["publication_year"])
    authors = [
        ((authorship or {}).get("author") or {}).get("display_name")
        for authorship in (work.get("authorships") or [])
    ]
    authors = [a for a in authors if a]
    if authors:
        out["authors"] = "; ".join(authors)
    journal = (
        ((work.get("primary_location") or {}).get("source") or {}).get("display_name")
        or (work.get("host_venue") or {}).get("display_name")
    )
    if journal:
        out["journal"] = journal
    abstract = _openalex_abstract_from_index(work.get("abstract_inverted_index"))
    if abstract:
        out["abstract"] = abstract
    return out


def fetch_openalex_batch(dois, email: str = "", chunk_size: int = 50) -> dict:
    """Resolve metadata + abstracts for many DOIs in a few OpenAlex requests.

    OpenAlex accepts an OR filter of up to 50 DOIs per request
    (``filter=doi:a|b|...``), so an N-paper shortlist needs only ~ceil(N/50)
    calls instead of one lookup per paper. Returns ``{normalized_doi: fields}``.
    Best-effort: any network/parse failure yields a partial (possibly empty)
    map, and callers fall back to the per-paper cascade.
    """
    from paper_utils import normalize_doi

    ordered: list[str] = []
    seen: set[str] = set()
    for raw in dois or []:
        nd = normalize_doi(raw)
        if nd and nd not in seen:
            seen.add(nd)
            ordered.append(nd)
    if not ordered:
        return {}

    session = _get_enricher_session()
    headers = {
        "User-Agent": (
            f"PaperSearchScript/1.0 (mailto:{email})" if email else "PaperSearchScript/1.0"
        )
    }
    select = (
        "doi,title,display_name,publication_year,authorships,"
        "primary_location,host_venue,abstract_inverted_index"
    )
    result: dict = {}
    step = max(1, int(chunk_size))
    for start in range(0, len(ordered), step):
        chunk = ordered[start:start + step]
        params = {
            "filter": "doi:" + "|".join(chunk),
            "per-page": len(chunk),
            "select": select,
        }
        if email:
            params["mailto"] = email
        url = "https://api.openalex.org/works?" + urllib.parse.urlencode(
            params, safe="|:/,"
        )
        try:
            from parser import _openalex_url_with_key  # rotate configured keys
            url = _openalex_url_with_key(url)
        except Exception:
            pass
        try:
            if session is not None:
                resp = session.get(url, headers=headers, timeout=30)
                if resp.status_code != 200:
                    continue
                data = resp.json()
            else:
                from urllib import request as _urlreq
                req = _urlreq.Request(url, headers=headers)
                with _urlreq.urlopen(req, timeout=30) as handle:
                    data = json.loads(handle.read().decode())
        except Exception:
            continue
        for work in (data or {}).get("results") or []:
            parsed = _parse_openalex_work(work)
            nd = normalize_doi(parsed.get("doi"))
            if nd:
                result[nd] = parsed
    return result


def search_openlibrary(
    title: str = "", author: str = "", isbn: str = "", *, email: str | None = None
) -> dict | None:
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
    
    contact_options = {"email": email} if email else {}
    data = openlibrary_get("/search.json", params, **contact_options)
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

    # Abstract
    if w.get("abstract"):
        import re
        # Remove JATS XML tags often returned by Crossref
        abstract_clean = re.sub(r'<[^>]+>', '', w["abstract"]).strip()
        out["abstract"] = abstract_clean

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

def parse_s2_work(w: dict) -> dict:
    """Extract tidy fields from a Semantic Scholar work object."""
    out = {}
    if w.get('externalIds', {}).get('DOI'):
        out['doi'] = w['externalIds']['DOI']
        out['url'] = f"https://doi.org/{out['doi']}"
    if w.get('title'):
        out['title'] = w['title']
    if w.get('authors'):
        authors = [a.get('name', '') for a in w['authors'] if a.get('name')]
        if authors:
            out['authors'] = "; ".join(authors)
    if w.get('year'):
        out['year'] = str(w['year'])
    if w.get('venue'):
        out['journal'] = w['venue']
    if w.get('abstract'):
        out['abstract'] = w['abstract']
    return out

# ── Markdown parsing ─────────────────────────────────────────────────────────

FIELD_ALIASES = {
    "doi": "doi",
    "title": "title",
    "author": "authors",
    "authors": "authors",
    "url": "url",
    "link": "url",
    "pdf_link": "pdf_link",
    "pdf_url": "pdf_url",
    "local_pdf": "local_pdf",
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
    "abstract": "abstract",
    "source": "source",
    "src": "source",
    "channel": "source",
    "provenance": "source",
    "source_seed_doi": "source_seed_doi",
    "title_relevance_score": "title_relevance_score",
    "title_ranking_reason": "title_ranking_reason",
    "ranking_model_version": "ranking_model_version",
    "ranking_status": "ranking_status",
    "abstract_relevance_score": "abstract_relevance_score",
    "abstract_ranking_note": "abstract_ranking_note",
    "abstract_ranking_status": "abstract_ranking_status",
    "final_score": "final_score",
}

FIELD_ORDER = [
    "title", "authors", "doi", "isbn", "url", "pdf_link", "pdf_url",
    "local_pdf", "journal", "journal_abbrev", "year", "volume", "issue",
    "pages", "publisher", "issn", "type", "source", "source_seed_doi",
    "abstract", "title_relevance_score", "title_ranking_reason",
    "ranking_model_version", "ranking_status", "abstract_relevance_score",
    "abstract_ranking_note", "abstract_ranking_status", "final_score",
]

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

        # A level-2 heading identifies a paper. A level-1 heading is document
        # metadata and must not become a synthetic paper entry.
        if lines and re.match(r"^##\s+", lines[0]):
            heading = re.sub(r"^##\s+", "", lines[0]).strip()
            if heading:
                entry["_heading"] = heading
            lines = lines[1:]
        elif lines and lines[0].startswith("#"):
            lines = lines[1:]

        # Parse key: value lines (also handles **Key**: value, and bullet-point variants)
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # Support bullet-point list style: "- DOI: 10.…", "* Title: …",
            # "+ Authors: …" — strip the leading marker before parsing.
            line = re.sub(r"^[-*+]\s+", "", line)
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

def parse_mcp_work(w: dict) -> dict:
    """Extract tidy fields from an MCP Paper object or dict."""
    out = {}
    # Handle both dict and object
    get = w.get if isinstance(w, dict) else lambda k, d=None: getattr(w, k, d)
    if get('doi'):
        out['doi'] = get('doi')
        out['url'] = f"https://doi.org/{get('doi')}"
    if get('title'):
        out['title'] = get('title')
    authors = get('authors')
    if authors:
        out['authors'] = "; ".join([str(a) for a in authors]) if isinstance(authors, list) else str(authors)
    if get('year'):
        out['year'] = str(get('year'))
    elif get('published_date'):
        out['year'] = str(get('published_date'))[:4]
    venue = get('venue') or get('journal')
    if venue:
        out['journal'] = venue
    if get('abstract'):
        out['abstract'] = get('abstract')
    return out


def try_mcp_enrichment(entry: dict) -> dict | None:
    """Bypass redundant MCP keyword search; enrichment uses direct Crossref/OpenAlex/S2-DOI cascades."""
    return None


def _merge_parsed(entry: dict, parsed: dict) -> dict:
    """Merge parsed metadata into entry, filling missing fields only."""
    for field in ["doi", "title", "authors", "year", "journal", "abstract", "url"]:
        if parsed.get(field) and (not entry.get(field) or entry.get(field) == "N/A"):
            entry[field] = parsed[field]
    return entry


def enrich_entry(
    entry: dict,
    email: str = "",
    skip_abstract: bool = False,
    *,
    contact_email: str | None = None,
) -> dict:
    """Fetch missing fields from MCP (fallback to Semantic Scholar/Crossref) and merge into entry."""
    # If the entry already contains all essential metadata, skip API queries.
    if entry.get("doi") and entry.get("doi") != "N/A" \
       and entry.get("title") and entry.get("title") != "N/A" \
       and entry.get("authors") and entry.get("authors") != "N/A" \
       and entry.get("year") and entry.get("year") != "N/A" \
       and entry.get("journal") and entry.get("journal") != "N/A":
        if skip_abstract or (entry.get("abstract") and entry.get("abstract") != "N/A"):
            print(f"  [skip] Already fully enriched: {entry.get('title', '')[:70]}")
            return entry

    print(f"  Processing: {entry.get('title', entry.get('doi', entry.get('isbn', '(unknown)')))[:70]}")

    # Strategy 0: MCP Library (try Semantic Scholar → Crossref → CORE for enriched metadata)
    mcp_work = try_mcp_enrichment(entry)
    if mcp_work:
        parsed = parse_mcp_work(mcp_work)
        entry = _merge_parsed(entry, parsed)
        if entry.get("doi") and entry.get("doi") != "N/A" \
           and entry.get("title") and entry.get("title") != "N/A" \
           and entry.get("authors") and entry.get("authors") != "N/A" \
           and entry.get("abstract") and entry.get("abstract") != "N/A":
            print(f"    ✓ Fully enriched via MCP")
            return entry
        else:
            print(f"    ✓ Partial enrichment via MCP, filling gaps...")

    work = None
    ol_work = None
    s2_work = None
    contact_options = {"email": contact_email} if contact_email else {}

    # Strategy 1: ISBN present → Open Library first
    if entry.get("isbn"):
        print(f"    ... checking Open Library via ISBN")
        ol_work = search_openlibrary(isbn=entry["isbn"], **contact_options)
        if ol_work:
            print(f"    ✓ Found via Open Library (ISBN)")

    # Keyless-first: Crossref (and Open Library / the OpenAlex abstract backfill
    # below) are unauthenticated and far higher-throughput than Semantic
    # Scholar's ~1 RPS/key, so try them for primary metadata first and fall back
    # to S2 only when they miss. This keeps enrichment fast and sidesteps the S2
    # rate-limit storm; abstracts are still backfilled from OpenAlex regardless.

    # Strategy 2: DOI present → Crossref first, then Semantic Scholar
    if not ol_work and entry.get("doi"):
        work = fetch_by_doi(entry["doi"], email)
        if work:
            print(f"    ✓ Found via Crossref (DOI)")
        else:
            s2_work = fetch_details_by_doi(entry["doi"])
            if s2_work:
                print(f"    ✓ Found via Semantic Scholar (DOI)")

    # Strategy 3: Title present → Crossref search first, then Semantic Scholar
    if not ol_work and not s2_work and not work and entry.get("title"):
        work = search_by_title(entry["title"], email)
        if work:
            print(f"    ✓ Found via Crossref (Title)")
        else:
            s2_work = search_paper_by_title(entry["title"], entry.get("authors"))
            if s2_work:
                print(f"    ✓ Found via Semantic Scholar (Title)")

    # Strategy 4: Author + heading → Crossref combined search first, then S2
    if not ol_work and not s2_work and not work and entry.get("authors") and entry.get("_heading"):
        work = search_by_author_title(entry["authors"], entry["_heading"], email)
        if work:
            print(f"    ✓ Found via Crossref (Author+Heading)")
        else:
            s2_work = search_paper_by_title(entry["_heading"], entry["authors"])
            if s2_work:
                print(f"    ✓ Found via Semantic Scholar (Author+Heading)")

    # Strategy 5: Heading as title → Crossref first, then Semantic Scholar
    if not ol_work and not s2_work and not work and entry.get("_heading"):
        work = search_by_title(entry["_heading"], email)
        if work:
            print(f"    ✓ Found via Crossref (Heading as Title)")
        else:
            s2_work = search_paper_by_title(entry["_heading"])
            if s2_work:
                print(f"    ✓ Found via Semantic Scholar (Heading as Title)")

    parsed = {}
    if ol_work:
        parsed = parse_ol_work(ol_work)
    elif s2_work:
        parsed = parse_s2_work(s2_work)
    elif work:
        parsed = parse_work(work)
    else:
        # Final fallback: Open Library title search
        print(f"    ... checking Open Library via Title")
        ol_work = search_openlibrary(
            title=entry.get("title") or entry.get("_heading") or "",
            author=entry.get("authors") or "",
            **contact_options,
        )
        if ol_work:
            print(f"    ✓ Found via Open Library (Title)")
            parsed = parse_ol_work(ol_work)
        else:
            print(f"    ✗ Not found in Semantic Scholar, Crossref or Open Library – keeping original fields only")
            return entry

    # Fill missing abstract if we have a DOI or URL
    current_doi = parsed.get("doi") or entry.get("doi")
    paper_url = parsed.get("url") or entry.get("url") or (f"https://doi.org/{current_doi}" if current_doi else None)

    if not skip_abstract and not parsed.get("abstract") and not entry.get("abstract"):
        # 1. Try OpenAlex first (fast, structured inverted index, <100ms)
        if current_doi:
            oa_abs = fetch_abstract_openalex(current_doi, email)
            if oa_abs:
                parsed["abstract"] = oa_abs
                print(f"    ✓ Backfilled missing abstract via OpenAlex")

        # 2. Try Crossref if still missing
        if not parsed.get("abstract") and current_doi:
            if s2_work or ol_work: # Only if we didn't already use Crossref as primary
                cr_work = fetch_by_doi(current_doi, email)
                if cr_work and cr_work.get("abstract"):
                    cr_parsed = parse_work(cr_work)
                    if cr_parsed.get("abstract"):
                        parsed["abstract"] = cr_parsed["abstract"]
                        print(f"    ✓ Backfilled missing abstract via Crossref")

        # 3. Fallback: Try TinyFish Free Fetch API (full webpage scrape) if URL is available
        if not parsed.get("abstract") and paper_url:
            try:
                from tinyfish_adapter import fetch_page_markdown
                tf_content = fetch_page_markdown(paper_url)
                if tf_content and len(tf_content) > 50:
                    parsed["abstract"] = tf_content[:2000] # Use extracted text/abstract
                    print(f"    ✓ Backfilled missing abstract via TinyFish Free Fetch API")
            except Exception:
                pass

    # Merge: existing entry values take priority; fill in missing fields
    # BUT explicitly allow API to overwrite empty/missing abstracts even if the original entry had a blank one
    merged = dict(parsed)
    for k, v in entry.items():
        if k.startswith("_"):
            continue
        if v and (k != 'abstract' or v.strip() != ''):  # user-supplied value wins unless it's a blank abstract
            merged[k] = v
        elif k == 'abstract' and not v.strip() and parsed.get('abstract'):
            merged[k] = parsed['abstract']

    return merged

# ── Markdown output ───────────────────────────────────────────────────────────

FIELD_LABELS = {
    "title": "Title",
    "authors": "Authors",
    "doi": "DOI",
    "url": "URL",
    "pdf_link": "PDF Link",
    "pdf_url": "PDF URL",
    "local_pdf": "Local PDF",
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
    "source": "Source",
    "source_seed_doi": "Source Seed DOI",
    "abstract": "Abstract",
    "title_relevance_score": "Title Relevance Score",
    "title_ranking_reason": "Title Ranking Reason",
    "ranking_model_version": "Ranking Model Version",
    "ranking_status": "Ranking Status",
    "abstract_relevance_score": "Abstract Relevance Score",
    "abstract_ranking_note": "Abstract Ranking Note",
    "abstract_ranking_status": "Abstract Ranking Status",
    "final_score": "Final Score",
}

def format_entry_md(entry: dict, idx: int) -> str:
    heading = entry.get("_heading") or entry.get("title") or f"Paper {idx}"
    lines = [f"## {heading}", ""]
    for field in FIELD_ORDER:
        val = entry.get(field, "")
        if not val:
            continue
        
        # Replace newlines in values so they don't break the line-by-line parser later
        val = str(val).replace("\n", " ").replace("\r", " ")
        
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

_PRINT_LOCK = Lock()
def _safe_print(*args, **kwargs):
    with _PRINT_LOCK:
        print(*args, **kwargs)


def _atomic_write_text(path: Path, content: str) -> None:
    """Write UTF-8 text to a sibling temporary file, then atomically replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def run_enrichment(
    input_path: str,
    output_path: str = "",
    email: str = None,
    max_workers: int = None,
    skip_abstract: bool = False,
    overwrite: bool = False,
    *,
    contact_email: str | None = None,
) -> str:
    """Enrich a bibliography/Markdown file with ordered, atomic output.

    Existing distinct outputs are preserved unless ``overwrite=True``. When
    input and output identify the same path, the input is read completely and
    the result atomically replaces it, preventing the historical self-skip.
    """
    if contact_email:
        email = contact_email
    elif email is None:
        email = config.DEFAULT_EMAIL
    if max_workers is None:
        max_workers = config.DEFAULT_WORKERS
    input_path_obj = Path(input_path)
    if not input_path_obj.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    out_path = Path(output_path) if output_path else Path(
        f"{input_path_obj.stem}_enriched.md"
    )
    same_path = input_path_obj.resolve() == out_path.resolve()
    if out_path.exists() and not same_path and not overwrite:
        print(f"Enriched file {out_path} already exists. Skipping enrichment.")
        return str(out_path)

    ext = input_path_obj.suffix.lower()
    if ext == ".bib":
        print(f"[*] Parsing BibTeX file: {input_path_obj.name}")
        if bibtexparser is None:
            raise RuntimeError(
                "bibtexparser is required to enrich .bib files"
            )
        try:
            entries = []
            for entry in load_bib_entries(input_path_obj):
                entries.append({
                    "title": entry.get("title", "").strip("{}"),
                    "authors": entry.get("author", "").replace(" and ", "; "),
                    "doi": entry.get("doi", ""),
                    "isbn": entry.get("isbn", ""),
                    "year": entry.get("year", ""),
                    "journal": entry.get("journal", "").strip("{}"),
                    "publisher": entry.get("publisher", "").strip("{}"),
                    "type": entry.get("ENTRYTYPE", ""),
                    "abstract": entry.get("abstract", "").strip("{}"),
                })
        except Exception as exc:
            raise ValueError(f"Error parsing BibTeX: {exc}") from exc
    else:
        # Read all source data before any in-place replacement is attempted.
        source_text = input_path_obj.read_text(encoding="utf-8")
        entries = parse_md_entries(source_text)

    if not entries:
        raise ValueError("No paper entries found in the input file.")

    print(f"Found {len(entries)} paper(s) in {input_path_obj.name}")
    print(f"Output will be written to: {out_path}\n")

    # Batch OpenAlex pre-fetch: resolve metadata + abstracts for every DOI'd
    # entry in a few multi-DOI OpenAlex requests (<=50 DOIs each) so most papers
    # arrive fully enriched and short-circuit the per-paper Crossref/S2 cascade
    # in enrich_entry. Best-effort and opt-out via PAPER_AGENT_OPENALEX_BATCH_ENRICH.
    if os.environ.get(
        "PAPER_AGENT_OPENALEX_BATCH_ENRICH", "true"
    ).strip().lower() in {"1", "true", "yes", "on"}:
        from paper_utils import normalize_doi as _normalize_doi

        doi_by_entry = [(entry, _normalize_doi(entry.get("doi"))) for entry in entries]
        batch_dois = [doi for _entry, doi in doi_by_entry if doi]
        if batch_dois:
            oa_map = fetch_openalex_batch(batch_dois, email)
            if oa_map:
                fill_fields = ["title", "authors", "year", "journal"]
                if not skip_abstract:
                    fill_fields.append("abstract")
                filled = 0
                for entry, doi in doi_by_entry:
                    record = oa_map.get(doi) if doi else None
                    if not record:
                        continue
                    changed = False
                    for field in fill_fields:
                        value = record.get(field)
                        if value and not str(entry.get(field) or "").strip():
                            entry[field] = value
                            changed = True
                    if changed:
                        filled += 1
                import math as _math
                requests_made = _math.ceil(len(set(batch_dois)) / 50)
                print(
                    f"[*] OpenAlex batch pre-fetch: enriched {filled}/"
                    f"{len(batch_dois)} DOI'd paper(s) in {requests_made} "
                    "request(s); remaining papers use the per-paper cascade."
                )

    def _enrich_one(index, entry):
        display_index = index + 1
        _safe_print(f"[{display_index}/{len(entries)}]")
        try:
            contact_options = {"contact_email": contact_email} if contact_email else {}
            enriched = enrich_entry(entry, email, skip_abstract=skip_abstract, **contact_options)
        except Exception as exc:
            _safe_print(f"  [!] Failed to enrich paper {display_index}: {exc}")
            enriched = dict(entry)
        enriched["_heading"] = (
            entry.get("_heading")
            or enriched.get("title")
            or f"Paper {display_index}"
        )
        return enriched

    results = [None] * len(entries)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_indexes = {
            executor.submit(_enrich_one, index, entry): index
            for index, entry in enumerate(entries)
        }
        for future in concurrent.futures.as_completed(future_indexes):
            index = future_indexes[future]
            results[index] = future.result()

    enriched_blocks = [
        "# Enriched Paper Metadata\n",
        f"> Generated from `{input_path_obj.name}`\n",
        "",
    ]
    for index, enriched in enumerate(results, 1):
        enriched_blocks.append(format_entry_md(enriched, index))

    _atomic_write_text(out_path, "\n".join(enriched_blocks))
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
    parser.add_argument("--workers", type=int, default=5,
                        help="Number of parallel enrichment workers")
    args = parser.parse_args()

    try:
        run_enrichment(args.input, args.output, args.email, max_workers=args.workers)
    except Exception as e:
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    main()
