#!/usr/bin/env python3
"""
build_manifest.py — workspace Pass-1 helper for citation-grounded-writing.

This is the workspace-level wrapper referenced by GEMINI.md Rule #2. It
resolves citation seeds against a fallback chain of academic metadata
APIs and emits a `<doc>.citations.json` manifest that conforms to the
schema enforced by

    ~/.gemini/skills/citation-grounded-writing/scripts/validate_manifest.py

Fallback chain (per GEMINI.md v2.3, Rule #2):

    PubMed (E-utilities) → OpenAlex → Europe PMC → CrossRef → arXiv

The first identifier that resolves wins. For each seed the script will:

  1. If a `pmid` is provided, try PubMed first.
  2. Otherwise, if a `doi` is provided, walk the fallback chain
     starting at OpenAlex (since it indexes both PubMed and CrossRef
     records and surfaces author lists more reliably than CrossRef),
     then Europe PMC, then CrossRef.
  3. If `arxiv_id` is provided, try arXiv.
  4. If nothing resolves, the seed is recorded under `failures` and
     `researcher_pass_complete` is set to false. Pass 2 (writer) MUST
     NOT begin in that state.

Seeds JSON shape (workspace convention):

    {
      "document": "wheat-phs-review.md",
      "model": "auto",                    // "auto" → resolve via current_model.py
      "default_email": "you@example.com", // optional, used for polite-pool API requests
      "seeds": [
        {"key": "smith_2023_phs_qtl",
         "doi": "10.1007/s00122-023-04321-w",
         "pmid": "37123456",
         "claims_supported": ["the QTL on 4A controls..."],
         "verifier_notes": "single-source claim"},
        ...
      ]
    }

Usage:

    python3 scripts/build_manifest.py generated_content/<doc>.seeds.json
    python3 scripts/build_manifest.py <seeds> --output <path>.citations.json
    python3 scripts/build_manifest.py <seeds> --email me@example.com
    python3 scripts/build_manifest.py <seeds> --model gemini-3.5-flash

Stdlib-only (no pip install). Exit codes:

    0  manifest written, all seeds resolved
    1  manifest written, but one or more seeds failed (researcher_pass_complete=false)
    2  prerequisite missing (e.g. seeds file unreadable)
    3  invocation error
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_VERSION = "1.0"

USER_AGENT = (
    "antigravity-citation-builder/2.3 "
    "(+https://github.com/vivekanandsirohi/antigravity)"
)

PUBMED_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
CROSSREF_WORKS = "https://api.crossref.org/works/{doi}"
OPENALEX_WORKS = "https://api.openalex.org/works/https://doi.org/{doi}"
OPENALEX_WORK_BY_PMID = "https://api.openalex.org/works/pmid:{pmid}"
EUROPEPMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
ELSEVIER_ABSTRACT = "https://api.elsevier.com/content/abstract/doi/{doi}"
ARXIV_QUERY = "https://export.arxiv.org/api/query"

POLITE_DELAY_SECONDS = 0.4


def load_workspace_env() -> None:
    """Load keys from workspace .env into os.environ if not already present."""
    env_file = WORKSPACE_ROOT / ".env"
    if env_file.is_file():
        try:
            with open(env_file, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        os.environ.setdefault(k.strip(), v.strip())
        except Exception:
            pass


load_workspace_env()

# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------


def http_get(url: str, *, timeout: float = 20.0, email: str | None = None,
             accept: str = "application/json") -> bytes:
    headers = {"User-Agent": USER_AGENT, "Accept": accept}
    if email:
        headers["From"] = email
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()



def now_utc_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def normalize_doi(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = value.strip().rstrip(".").rstrip("/")
    cleaned = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^doi:\s*", "", cleaned, flags=re.IGNORECASE)
    return cleaned.lower()


# ---------------------------------------------------------------------------
# Source-specific fetchers
# ---------------------------------------------------------------------------


def fetch_pubmed(pmid: str, *, email: str | None) -> dict | None:
    params = {"db": "pubmed", "id": pmid, "retmode": "xml"}
    if email:
        params["email"] = email
    ncbi_key = os.environ.get("NCBI_API_KEY")
    if ncbi_key:
        params["api_key"] = ncbi_key
    url = PUBMED_EFETCH + "?" + urllib.parse.urlencode(params)
    try:
        body = http_get(url, email=email, accept="application/xml")
    except urllib.error.URLError as exc:
        print(f"  pubmed fetch failed for PMID {pmid}: {exc}", file=sys.stderr)
        return None
    try:
        root = ET.fromstring(body)
    except ET.ParseError as exc:
        print(f"  pubmed XML parse failed for PMID {pmid}: {exc}", file=sys.stderr)
        return None

    article = root.find(".//PubmedArticle")
    if article is None:
        return None

    title_el = article.find(".//ArticleTitle")
    title = "".join(title_el.itertext()).strip() if title_el is not None else None

    journal_el = article.find(".//Journal/Title")
    journal = journal_el.text if journal_el is not None else None
    volume_el = article.find(".//JournalIssue/Volume")
    volume = volume_el.text if volume_el is not None else None
    issue_el = article.find(".//JournalIssue/Issue")
    issue = issue_el.text if issue_el is not None else None
    pages_el = article.find(".//Pagination/MedlinePgn")
    pages = pages_el.text if pages_el is not None else None

    year_el = article.find(".//JournalIssue/PubDate/Year")
    year: int | None = None
    if year_el is not None and year_el.text and year_el.text.isdigit():
        year = int(year_el.text)
    else:
        ml_year = article.find(".//JournalIssue/PubDate/MedlineDate")
        if ml_year is not None and ml_year.text:
            m = re.search(r"\d{4}", ml_year.text)
            year = int(m.group(0)) if m else None

    authors: list[str] = []
    for author in article.findall(".//AuthorList/Author"):
        last = author.findtext("LastName")
        first = author.findtext("ForeName") or author.findtext("Initials")
        collective = author.findtext("CollectiveName")
        if last and first:
            authors.append(f"{last}, {first}")
        elif last:
            authors.append(last)
        elif collective:
            authors.append(collective)

    doi = None
    for el_id in article.findall(".//ArticleIdList/ArticleId"):
        if el_id.get("IdType") == "doi" and el_id.text:
            doi = normalize_doi(el_id.text)
            break

    return {
        "authors": authors,
        "year": year,
        "title": title,
        "journal": journal,
        "volume": volume,
        "issue": issue,
        "pages": pages,
        "doi": doi,
        "pmid": pmid,
        "source_api": "pubmed",
        "source_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
    }


def fetch_openalex(*, doi: str | None = None, pmid: str | None = None,
                   email: str | None) -> dict | None:
    if doi:
        url = OPENALEX_WORKS.format(doi=urllib.parse.quote(doi, safe=""))
    elif pmid:
        url = OPENALEX_WORK_BY_PMID.format(pmid=pmid)
    else:
        return None
    openalex_key = os.environ.get("OPENALEX_API_KEY") or (
        os.environ.get("OPENALEX_API_KEYS", "").split(",")[0].strip()
        if os.environ.get("OPENALEX_API_KEYS") else None
    )
    if openalex_key:
        url += ("&" if "?" in url else "?") + "api_key=" + urllib.parse.quote(openalex_key)
    if email:
        url += ("&" if "?" in url else "?") + "mailto=" + urllib.parse.quote(email)
    try:
        body = http_get(url, email=email)
    except urllib.error.URLError as exc:
        print(f"  openalex fetch failed: {exc}", file=sys.stderr)
        return None

    try:
        record = json.loads(body.decode("utf-8"))
    except json.JSONDecodeError as exc:
        print(f"  openalex JSON parse failed: {exc}", file=sys.stderr)
        return None

    authors = []
    for au in record.get("authorships", []):
        author_block = au.get("author") or {}
        name = author_block.get("display_name")
        if name:
            authors.append(name)

    biblio = record.get("biblio", {}) or {}
    primary_loc = (record.get("primary_location") or {}).get("source", {}) or {}

    return {
        "authors": authors,
        "year": record.get("publication_year"),
        "title": record.get("title"),
        "journal": primary_loc.get("display_name"),
        "volume": biblio.get("volume"),
        "issue": biblio.get("issue"),
        "pages": (
            f"{biblio.get('first_page')}-{biblio.get('last_page')}"
            if biblio.get("first_page") and biblio.get("last_page")
            else biblio.get("first_page")
        ),
        "doi": normalize_doi(record.get("doi")),
        "pmid": (record.get("ids", {}) or {}).get("pmid", "").rsplit("/", 1)[-1] or None,
        "openalex_id": record.get("id"),
        "source_api": "openalex",
        "source_url": record.get("id"),
    }


def fetch_europepmc(*, doi: str | None = None, pmid: str | None = None,
                    email: str | None) -> dict | None:
    if pmid:
        query = f"EXT_ID:{pmid} AND SRC:MED"
    elif doi:
        query = f'DOI:"{doi}"'
    else:
        return None
    params = {"query": query, "format": "json", "resultType": "core", "pageSize": 1}
    url = EUROPEPMC_SEARCH + "?" + urllib.parse.urlencode(params)
    try:
        body = http_get(url, email=email)
    except urllib.error.URLError as exc:
        print(f"  europepmc fetch failed: {exc}", file=sys.stderr)
        return None
    try:
        payload = json.loads(body.decode("utf-8"))
    except json.JSONDecodeError as exc:
        print(f"  europepmc JSON parse failed: {exc}", file=sys.stderr)
        return None

    hits = ((payload.get("resultList") or {}).get("result") or [])
    if not hits:
        return None
    record = hits[0]

    authors_raw = record.get("authorList", {}).get("author") or []
    authors: list[str] = []
    for a in authors_raw:
        last = a.get("lastName")
        first = a.get("firstName") or a.get("initials")
        if last and first:
            authors.append(f"{last}, {first}")
        elif last:
            authors.append(last)
        elif a.get("collectiveName"):
            authors.append(a["collectiveName"])
        elif a.get("fullName"):
            authors.append(a["fullName"])

    return {
        "authors": authors,
        "year": int(record["pubYear"]) if record.get("pubYear", "").isdigit() else None,
        "title": record.get("title", "").rstrip("."),
        "journal": (record.get("journalInfo") or {}).get("journal", {}).get("title"),
        "volume": (record.get("journalInfo") or {}).get("volume"),
        "issue": (record.get("journalInfo") or {}).get("issue"),
        "pages": record.get("pageInfo"),
        "doi": normalize_doi(record.get("doi")),
        "pmid": record.get("pmid"),
        "source_api": "europepmc",
        "source_url": (
            f"https://europepmc.org/article/{record.get('source')}/{record.get('id')}"
            if record.get("source") and record.get("id") else None
        ),
    }


def fetch_crossref(doi: str, *, email: str | None) -> dict | None:
    url = CROSSREF_WORKS.format(doi=urllib.parse.quote(doi, safe="/"))
    if email:
        url += "?mailto=" + urllib.parse.quote(email)
    try:
        body = http_get(url, email=email)
    except urllib.error.URLError as exc:
        print(f"  crossref fetch failed for {doi}: {exc}", file=sys.stderr)
        return None
    try:
        payload = json.loads(body.decode("utf-8"))
    except json.JSONDecodeError as exc:
        print(f"  crossref JSON parse failed: {exc}", file=sys.stderr)
        return None
    if payload.get("status") != "ok":
        return None
    msg = payload["message"]

    authors = []
    for a in msg.get("author", []):
        given = (a.get("given") or "").strip()
        family = (a.get("family") or "").strip()
        if family and given:
            authors.append(f"{family}, {given}")
        elif family:
            authors.append(family)
        elif a.get("name"):
            authors.append(a["name"])

    issued_year = None
    for date_key in ("issued", "published-print", "published-online", "created"):
        parts = msg.get(date_key, {}).get("date-parts")
        if parts and parts[0]:
            issued_year = parts[0][0]
            break

    return {
        "authors": authors,
        "year": issued_year,
        "title": (msg.get("title") or [None])[0],
        "journal": (msg.get("container-title") or [None])[0],
        "volume": msg.get("volume"),
        "issue": msg.get("issue"),
        "pages": msg.get("page"),
        "doi": doi.lower(),
        "pmid": None,
        "source_api": "crossref",
        "source_url": f"https://doi.org/{doi}",
    }


def fetch_elsevier(doi: str, *, email: str | None = None) -> dict | None:
    api_key = os.environ.get("ELSEVIER_API_KEY")
    if not api_key:
        return None
    url = ELSEVIER_ABSTRACT.format(doi=urllib.parse.quote(doi, safe=""))
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/json",
        "X-ELS-APIKey": api_key,
    }
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            body = resp.read()
    except urllib.error.URLError as exc:
        print(f"  elsevier fetch failed for {doi}: {exc}", file=sys.stderr)
        return None

    try:
        payload = json.loads(body.decode("utf-8"))
    except json.JSONDecodeError as exc:
        print(f"  elsevier JSON parse failed for {doi}: {exc}", file=sys.stderr)
        return None

    coredata = payload.get("abstracts-retrieval-response", {}).get("coredata", {})
    if not coredata:
        return None

    title = coredata.get("dc:title")
    journal = coredata.get("prism:publicationName")
    volume = coredata.get("prism:volume")
    issue = coredata.get("prism:issueIdentifier")
    pages = coredata.get("prism:pageRange")
    cover_date = coredata.get("prism:coverDate", "")
    year = int(cover_date.split("-")[0]) if cover_date and cover_date.split("-")[0].isdigit() else None

    authors: list[str] = []
    creator = coredata.get("dc:creator", {})
    if isinstance(creator, dict):
        raw_authors = creator.get("author", [])
        if isinstance(raw_authors, dict):
            raw_authors = [raw_authors]
        for au in raw_authors:
            sur = au.get("ce:surname") or au.get("preferred-name", {}).get("ce:surname")
            given = au.get("ce:given-name") or au.get("preferred-name", {}).get("ce:given-name")
            if sur and given:
                authors.append(f"{sur}, {given}")
            elif sur:
                authors.append(sur)
    elif isinstance(creator, str):
        authors.append(creator)

    if not authors:
        raw_authors = payload.get("abstracts-retrieval-response", {}).get("authors", {}).get("author", [])
        if isinstance(raw_authors, dict):
            raw_authors = [raw_authors]
        for au in raw_authors:
            sur = au.get("ce:surname") or au.get("preferred-name", {}).get("ce:surname")
            given = au.get("ce:given-name") or au.get("preferred-name", {}).get("ce:given-name")
            if sur and given:
                authors.append(f"{sur}, {given}")
            elif sur:
                authors.append(sur)

    return {
        "authors": authors,
        "year": year,
        "title": title,
        "journal": journal,
        "volume": volume,
        "issue": issue,
        "pages": pages,
        "doi": normalize_doi(doi),
        "pmid": coredata.get("pubmed-id"),
        "source_api": "elsevier",
        "source_url": f"https://doi.org/{doi}",
    }


def fetch_arxiv(arxiv_id: str, *, email: str | None) -> dict | None:
    params = {"id_list": arxiv_id, "max_results": 1}
    url = ARXIV_QUERY + "?" + urllib.parse.urlencode(params)
    try:
        body = http_get(url, email=email, accept="application/atom+xml")
    except urllib.error.URLError as exc:
        print(f"  arxiv fetch failed for {arxiv_id}: {exc}", file=sys.stderr)
        return None
    try:
        root = ET.fromstring(body)
    except ET.ParseError as exc:
        print(f"  arxiv XML parse failed for {arxiv_id}: {exc}", file=sys.stderr)
        return None

    ns = {"a": "http://www.w3.org/2005/Atom"}
    entry = root.find("a:entry", ns)
    if entry is None:
        return None
    title = (entry.findtext("a:title", default="", namespaces=ns) or "").strip()
    summary_year = None
    published = entry.findtext("a:published", default="", namespaces=ns)
    if published[:4].isdigit():
        summary_year = int(published[:4])
    authors = []
    for a in entry.findall("a:author", ns):
        name = a.findtext("a:name", default="", namespaces=ns)
        if name:
            authors.append(name.strip())

    return {
        "authors": authors,
        "year": summary_year,
        "title": title,
        "journal": "arXiv",
        "volume": None,
        "issue": None,
        "pages": None,
        "doi": None,
        "pmid": None,
        "arxiv_id": arxiv_id,
        "source_api": "arxiv",
        "source_url": f"https://arxiv.org/abs/{arxiv_id}",
    }


# ---------------------------------------------------------------------------
# Resolution loop
# ---------------------------------------------------------------------------


def resolve_seed(seed: dict, *, email: str | None) -> tuple[dict | None, list[str]]:
    """Walk the fallback chain. Return (record_or_none, attempted_sources)."""
    attempts: list[str] = []
    pmid = seed.get("pmid")
    doi = normalize_doi(seed.get("doi"))
    arxiv_id = seed.get("arxiv_id")

    # 1. PubMed (preferred when PMID present)
    if pmid:
        attempts.append("pubmed")
        rec = fetch_pubmed(pmid, email=email)
        time.sleep(POLITE_DELAY_SECONDS)
        if rec and rec.get("authors") and rec.get("year"):
            return rec, attempts

    # 2. OpenAlex (works for both DOI and PMID, broad coverage)
    if doi or pmid:
        attempts.append("openalex")
        rec = fetch_openalex(doi=doi, pmid=pmid, email=email)
        time.sleep(POLITE_DELAY_SECONDS)
        if rec and rec.get("authors") and rec.get("year"):
            return rec, attempts

    # 3. Elsevier / ScienceDirect (for 10.1016 DOIs or when configured)
    if doi and (doi.startswith("10.1016/") or os.environ.get("ELSEVIER_API_KEY")):
        attempts.append("elsevier")
        rec = fetch_elsevier(doi, email=email)
        time.sleep(POLITE_DELAY_SECONDS)
        if rec and rec.get("authors") and rec.get("year"):
            return rec, attempts

    # 4. Europe PMC (good fallback for life sciences)
    if doi or pmid:
        attempts.append("europepmc")
        rec = fetch_europepmc(doi=doi, pmid=pmid, email=email)
        time.sleep(POLITE_DELAY_SECONDS)
        if rec and rec.get("authors") and rec.get("year"):
            return rec, attempts

    # 5. CrossRef (DOI-only)
    if doi:
        attempts.append("crossref")
        rec = fetch_crossref(doi, email=email)
        time.sleep(POLITE_DELAY_SECONDS)
        if rec and rec.get("authors") and rec.get("year"):
            return rec, attempts

    # 6. arXiv (preprints)
    if arxiv_id:
        attempts.append("arxiv")
        rec = fetch_arxiv(arxiv_id, email=email)
        time.sleep(POLITE_DELAY_SECONDS)
        if rec and rec.get("authors") and rec.get("year"):
            return rec, attempts

    return None, attempts


def _identifiers(record: dict) -> dict[str, str]:
    ids = {}
    for field in ("doi", "pmid", "arxiv_id"):
        value = str(record.get(field) or "").strip()
        if value:
            ids[field] = normalize_doi(value) if field == "doi" else value.casefold()
    return ids


def to_manifest_entry(record: dict, seed: dict) -> dict:
    """Project the resolved record into the manifest's per-citation schema."""
    return {
        "key": seed["key"],
        "authors": record.get("authors", []),
        "year": record.get("year"),
        "title": record.get("title"),
        "journal": record.get("journal"),
        "volume": record.get("volume"),
        "issue": record.get("issue"),
        "pages": record.get("pages"),
        "doi": record.get("doi"),
        "pmid": record.get("pmid"),
        "arxiv_id": record.get("arxiv_id"),
        "openalex_id": record.get("openalex_id"),
        "source_api": record.get("source_api"),
        "source_url": record.get("source_url"),
        "verified_at": now_utc_iso(),
        "verifier_notes": seed.get("verifier_notes", ""),
        "claims_supported": seed.get("claims_supported", []),
    }


# ---------------------------------------------------------------------------
# Model resolution
# ---------------------------------------------------------------------------


def resolve_model(label: str) -> str:
    """If label is 'auto', try to read the actual API model id from CLI logs."""
    if label != "auto":
        return label
    helper = WORKSPACE_ROOT / "scripts" / "current_model.py"
    if helper.exists():
        try:
            out = subprocess.run(
                [sys.executable, str(helper)], capture_output=True, text=True, timeout=5,
            )
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip()
        except Exception as exc:  # noqa: BLE001
            print(f"  current_model.py failed: {exc}", file=sys.stderr)
    # Fallback: whatever environment variable callers set
    return os.environ.get("ANTIGRAVITY_MODEL", "unknown")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def build(seeds_path: Path, *, output: Path | None, email: str | None,
          model_override: str | None) -> int:
    if not seeds_path.exists():
        print(f"error: seeds file not found: {seeds_path}", file=sys.stderr)
        return 2

    try:
        seeds_doc = json.loads(seeds_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"error: seeds JSON malformed: {exc}", file=sys.stderr)
        return 2

    document = seeds_doc.get("document")
    if not document:
        print("error: seeds JSON must include 'document'", file=sys.stderr)
        return 3

    seeds = seeds_doc.get("seeds") or []
    if not seeds:
        print("error: seeds JSON must include non-empty 'seeds' list", file=sys.stderr)
        return 3

    email_pool = email or seeds_doc.get("default_email") or os.environ.get("CITATION_EMAIL")
    model_label = model_override or seeds_doc.get("model") or "auto"
    resolved_model = resolve_model(model_label)

    # Cache existing citations if output file exists
    cache = {}
    gen_dir = WORKSPACE_ROOT / "generated_content"
    default_output = output or (gen_dir / (Path(document).stem + ".citations.json"))
    if default_output.exists():
        try:
            old_manifest = json.loads(default_output.read_text(encoding="utf-8"))
            for cit in old_manifest.get("citations", []):
                if cit.get("key"):
                    cache[cit["key"]] = cit
            print(f"  Loaded {len(cache)} cached citations from {default_output}")
        except Exception as exc:
            print(f"  Warning: could not read existing manifest for caching: {exc}", file=sys.stderr)

    citations: list[dict] = []
    failures: list[dict] = []

    for i, seed in enumerate(seeds):
        key = seed.get("key")
        if not key:
            print(f"  seed[{i}] skipped: missing 'key'", file=sys.stderr)
            failures.append({"key": None, "index": i, "reason": "missing key"})
            continue

        is_manual = seed.get("source_api") == "manual" or (seed.get("doi") and str(seed.get("doi")).startswith("manual/"))
        ids = _identifiers(seed)
        cached = cache.get(key, {})
        cached_ids = _identifiers(cached)
        reusable = (bool(ids) and all(cached_ids.get(k) == v for k, v in ids.items())
                    and (cached.get("source_api") == "manual") == bool(is_manual))

        if not is_manual and not (seed.get("doi") or seed.get("pmid") or seed.get("arxiv_id")):
            print(f"  seed[{i}] '{key}' skipped: no doi/pmid/arxiv_id", file=sys.stderr)
            failures.append({"key": key, "index": i, "reason": "no identifier"})
            continue

        if is_manual:
            if seed.get("authors") and seed.get("year") is not None and seed.get("title") and seed.get("doi"):
                record = {
                    "authors": seed.get("authors", []),
                    "year": seed.get("year"),
                    "title": seed.get("title"),
                    "journal": seed.get("journal"),
                    "volume": seed.get("volume"),
                    "issue": seed.get("issue"),
                    "pages": seed.get("pages"),
                    "doi": seed.get("doi"),
                    "pmid": seed.get("pmid"),
                    "arxiv_id": seed.get("arxiv_id"),
                    "source_api": "manual",
                    "source_url": seed.get("source_url") or f"https://doi.org/{seed.get('doi')}",
                }
                citations.append(to_manifest_entry(record, seed))
                print(f"  resolving seed[{i}] '{key}' ... [MANUAL SEED]")
                continue
            elif not reusable:
                print(f"  seed[{i}] '{key}' skipped: manual entry missing required metadata (authors, year, title, doi)", file=sys.stderr)
                failures.append({
                    "key": key,
                    "index": i,
                    "reason": "manual entry missing required metadata",
                    "attempted": ["manual"],
                })
                continue

        if reusable:
            print(f"  resolving seed[{i}] '{key}' ... [CACHED]")
            citations.append({**cached, "claims_supported": seed.get("claims_supported", []),
                              "verifier_notes": seed.get("verifier_notes", "")})
            continue

        print(f"  resolving seed[{i}] '{key}' ...")
        record, attempts = resolve_seed(seed, email=email_pool)
        resolved_ids = _identifiers(record or {})
        conflict = any(k in resolved_ids and resolved_ids[k] != v for k, v in ids.items())
        if record is None or conflict:
            failures.append({
                "key": key,
                "index": i,
                "reason": "conflicting source identifiers" if conflict else "no source resolved",
                "attempted": attempts,
            })
            continue
        citations.append(to_manifest_entry(record, seed))

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "document": document,
        "generated_at": now_utc_iso(),
        "model": resolved_model,
        "researcher_pass_complete": not failures,
        "citations": citations,
    }
    if failures:
        manifest["failures"] = failures

    if output is None:
        # default: <doc>.citations.json next to the markdown in generated_content/
        gen_dir = WORKSPACE_ROOT / "generated_content"
        output = gen_dir / (Path(document).stem + ".citations.json")
        output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8")

    print(f"\nWrote manifest with {len(citations)} entries → {output}")
    if failures:
        print(f"\n⚠ {len(failures)} seed(s) unresolved:", file=sys.stderr)
        for f in failures:
            attempted = ",".join(f.get("attempted", [])) or "n/a"
            print(f"   - key={f.get('key')!r:<40} reason={f['reason']} "
                  f"attempted=[{attempted}]", file=sys.stderr)
        print("\nresearcher_pass_complete=false; do NOT begin Pass 2 (writer) "
              "until every failure is either resolved or explicitly accepted "
              "as [CITATION NEEDED] by the user.", file=sys.stderr)
        return 1

    print("researcher_pass_complete=true; safe to proceed to Pass 2 (writer).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Workspace Pass-1 manifest builder. Resolves citation seeds against "
            "PubMed → OpenAlex → Europe PMC → CrossRef → arXiv and writes a "
            "<doc>.citations.json manifest. Stdlib-only."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("seeds", type=Path,
                        help="Path to seeds JSON (see __doc__ for shape)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Where to write the manifest (default: "
                             "generated_content/<doc>.citations.json)")
    parser.add_argument("--email", type=str, default=None,
                        help="Contact email used for polite-pool API requests")
    parser.add_argument("--model", type=str, default=None,
                        help="Override the model label (default: read seeds.model "
                             "or 'auto'; 'auto' calls scripts/current_model.py)")
    args = parser.parse_args()
    return build(args.seeds, output=args.output, email=args.email,
                 model_override=args.model)


if __name__ == "__main__":
    sys.exit(main())
