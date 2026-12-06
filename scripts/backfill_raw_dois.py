#!/usr/bin/env python3
"""backfill_raw_dois.py — Resolve missing raw-paper DOIs via authoritative registries.

For every `paper_metadata` row without a DOI, tries in order:
  1. Full-text pre-References scan (catches DOIs beyond the 6000-char header
     window, e.g. intact PLOS DOIs after a space-split first occurrence).
  2. Crossref `query.bibliographic` title lookup.
  3. OpenAlex title search fallback.

A candidate is accepted ONLY when the registry title closely matches the
local title (default ratio >= 0.85) and, when locally known, the year agrees
within 1 and the first-author surname appears. Accepted DOIs are written to
the DB (source_method records the provenance) and, when the file header
lacks any DOI, appended as a `**DOI:**` line so future metadata rebuilds
stay idempotent.

Usage:
    python3 scripts/backfill_raw_dois.py --dry-run --limit 20
    python3 scripts/backfill_raw_dois.py --limit 150 --offset 0
    python3 scripts/backfill_raw_dois.py --all --apply-header-lines
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sqlite3
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
RESEARCH_WIKI = WORKSPACE_ROOT / "research-wiki"
DB_PATH = RESEARCH_WIKI / "raw" / "raw_passage_index.sqlite3"

if str(RESEARCH_WIKI) not in sys.path:
    sys.path.insert(0, str(RESEARCH_WIKI))

from paper_metadata import _clean_doi_candidate  # noqa: E402

sys.path.insert(0, str(WORKSPACE_ROOT / "scripts"))
from build_paper_metadata_index import (  # noqa: E402
    DOI_HEADER_PATTERNS,
    _PAPER_AUTHOR_RE,
    _REFERENCES_HEADING_RE,
    _SLUG_AUTHOR_YEAR_RE,
)


def _builder_parsed(slug: str) -> bool:
    """Whether the metadata builder extracts author/year from this slug."""
    sl = slug.lower()
    return bool(
        _SLUG_AUTHOR_YEAR_RE.search(sl)
        or _PAPER_AUTHOR_RE.search(sl)
        or re.match(r"([a-z]+)_(\d{4})_", sl)
    )


def _cand_usable(cand: "Candidate", qtext: str) -> bool:
    if is_front_matter(cand.title):
        return False
    if "frontmatter" in cand.doi.lower():
        return False
    if norm_title(cand.title).startswith("book review") and "review" not in norm_title(qtext):
        return False
    return True

MAILTO = "test@example.com"
UA = f"antigravity-doi-backfill/1.0 (mailto:{MAILTO})"

TITLE_RATIO_MIN = 0.85

BOILERPLATE_TITLES = {
    "open access",
    "brief communication",
    "research consortium archive",
    "bio technology",
    "introduction",
    "short communication",
    "original article",
    "research article",
    "review article",
}

# Generic book front-matter: matching on these yields quarters where any
# book's CIP page matches any other book's CIP record (verified incident:
# six unrelated textbooks sharing one De Gruyter CIP DOI).
FRONT_MATTER_PHRASES = [
    "library of congress",
    "cataloging in publication",
    "cataloguing in publication",
    "front matter",
    "related titles",
    "table of contents",
    "list of contributors",
    "about the author",
    "about the authors",
]


def is_front_matter(text: str) -> bool:
    n = norm_title(text)
    return any(p in n for p in FRONT_MATTER_PHRASES)


def slug_author_tokens(slug: str) -> set[str]:
    """Lowercase author-ish tokens from a slug (words before the year)."""
    s = re.sub(r"_[a-f0-9]{8,12}$", "", slug)
    m = re.search(r"(19|20)\d\d", s)
    head = s[: m.start()] if m else s
    toks = set()
    for w in re.split(r"[^a-zA-Z]+", head):
        w = w.lower()
        if len(w) >= 4 and w not in {"paper", "unknown", "from", "with"}:
            toks.add(w)
    return toks


def author_agrees(slug: str, cand_authors: list[str]) -> bool:
    """True when a slug author token matches a registry author surname."""
    if not cand_authors:
        return False
    surnames = " ".join(cand_authors).lower()
    return any(tok in surnames for tok in slug_author_tokens(slug))

_HTML_RE = re.compile(r"<[^>]+>")
_MD_RE = re.compile(r"[*_`#>" + chr(123) + chr(125) + "]")


def clean_title(raw: str) -> str:
    t = _HTML_RE.sub(" ", raw or "")
    t = _MD_RE.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def norm_title(raw: str) -> str:
    t = clean_title(raw).lower()
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def is_boilerplate(title: str, slug: str) -> bool:
    n = norm_title(title)
    if not n or len(n) < 15:
        return True
    if n in BOILERPLATE_TITLES:
        return True
    # Filename-fallback titles carry no signal ("Unknown 2023 Unknown").
    slug_fallback = re.sub(r"_[a-f0-9]{8,12}$", "", slug).replace("_", " ").lower()
    return n == slug_fallback.strip()


def slug_title_words(slug: str) -> str:
    s = re.sub(r"_[a-f0-9]{8,12}$", "", slug)
    s = re.sub(r"^(?:[a-z]+_)+?(19|20)\d\d_", "", s, flags=re.I)
    return s.replace("_", " ").strip()


def content_titles(path: Path, slug: str) -> list[str]:
    """Real title candidates from content headers, skipping boilerplate.

    The metadata title is the FIRST header line, which is often boilerplate
    ("Open Access", journal name). Later headers usually hold the true title.
    """
    try:
        text = path.read_text(encoding="utf-8", errors="replace")[:6000]
    except OSError:
        return []
    found: list[tuple[int, str]] = []
    for line in text.splitlines():
        line = line.strip()
        cand, level = "", 9
        if line.startswith("# "):
            cand, level = line[2:].strip(), 1
        elif line.startswith("## "):
            cand, level = line[3:].strip(), 2
        elif line.startswith("### "):
            cand, level = line[4:].strip(), 3
        else:
            m = re.match(r"^\*\*(?:Title:?)\*\*\s*(.+)", line, re.IGNORECASE)
            if m:
                cand, level = m.group(1).strip(), 0
        if not cand or len(norm_title(cand)) < 20:
            continue
        if norm_title(cand) in BOILERPLATE_TITLES or is_front_matter(cand):
            continue
        if all(cand != c for _, c in found):
            found.append((level, cand))
    found.sort(key=lambda t: t[0])
    return [c for _, c in found[:3]]


def title_ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, norm_title(a), norm_title(b)).ratio()


@dataclass
class Candidate:
    doi: str
    title: str
    year: int | None
    authors: list[str]
    journal: str
    source: str
    pubtype: str = ""


_PREPRINT_TYPES = {"posted-content", "preprint", "submitted-version"}


def _type_rank(pubtype: str) -> int:
    """Published versions outrank preprints with identical titles."""
    return 1 if (pubtype or "").lower() in _PREPRINT_TYPES else 0


def http_json(url: str, timeout: int = 15) -> dict | None:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def crossref_lookup(title: str, author: str = "", year: int | None = None) -> list[Candidate]:
    q = title if not author else f"{title} {author}"
    params = {"query.bibliographic": q, "rows": "5", "mailto": MAILTO}
    if year:
        params["filter"] = f"from-pub-date:{year - 1},until-pub-date:{year + 1}"
    data = http_json(f"https://api.crossref.org/works?{urllib.parse.urlencode(params)}")
    out: list[Candidate] = []
    for item in (data or {}).get("message", {}).get("items", []):
        doi = (item.get("DOI") or "").strip()
        if not doi:
            continue
        titles = item.get("title") or []
        parts = ((item.get("published") or {}).get("date-parts") or [[None]])[0]
        auths = [
            f"{a.get('family', '')} {a.get('given', '')}".strip()
            for a in item.get("author", [])[:6]
        ]
        out.append(
            Candidate(
                doi=doi,
                title=titles[0] if titles else "",
                year=parts[0],
                authors=[a for a in auths if a],
                journal=(item.get("container-title") or [""])[0],
                source="Crossref-backfill",
                pubtype=item.get("type") or "",
            )
        )
    return out


def openalex_lookup(title: str) -> list[Candidate]:
    params = {"search": title, "per-page": "5", "mailto": MAILTO}
    data = http_json(f"https://api.openalex.org/works?{urllib.parse.urlencode(params)}")
    out: list[Candidate] = []
    for item in (data or {}).get("results", []):
        doi = (item.get("doi") or "").replace("https://doi.org/", "").strip()
        if not doi:
            continue
        auths = [
            ((a.get("author") or {}).get("display_name") or "")
            for a in item.get("authorships", [])[:6]
        ]
        src = item.get("primary_location", {}) or {}
        journal = ((src.get("source") or {}).get("display_name") or "")
        out.append(
            Candidate(
                doi=doi,
                title=item.get("title") or "",
                year=item.get("publication_year"),
                authors=[a for a in auths if a],
                journal=journal,
                source="OpenAlex-backfill",
                pubtype=item.get("type") or "",
            )
        )
    return out


def fulltext_scan(path: Path) -> str | None:
    """Pre-References full-text scan for a DOI beyond the header window."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    body = _REFERENCES_HEADING_RE.split(text, maxsplit=1)[0]
    cands: list[str] = []
    for pat in DOI_HEADER_PATTERNS:
        for m in pat.finditer(body[:120000]):
            c = _clean_doi_candidate(m.group(0))
            if c and c not in cands:
                cands.append(c)
    with_digit = [c for c in cands if re.search(r"/[^/]*\d", c)]
    pool = with_digit or cands
    return max(pool, key=len) if pool else None


def verify(
    cand: Candidate,
    local_title: str,
    local_author: str,
    local_year: int | None,
) -> tuple[bool, float]:
    ratio = title_ratio(local_title, cand.title)
    if ratio < TITLE_RATIO_MIN or not cand.title:
        return False, ratio
    if local_year and cand.year and abs(local_year - cand.year) > 1:
        return False, ratio
    if local_author and local_author.lower() not in ("", "unknown", "paper"):
        surnames = " ".join(cand.authors).lower()
        if local_author.lower() not in surnames:
            return False, ratio
    return True, ratio


def resolve_row(row: dict) -> tuple[str, Candidate | None, float]:
    """Pure lookup phase: thread-safe, performs no DB writes.

    Returns (status, candidate, ratio); status is "resolved",
    "scan_unverified", or "unresolved".
    """
    slug = row["slug"]
    title = row["title"]
    author = (row["first_author"] or "").strip()
    year = row["year"]
    fpath = RESEARCH_WIKI / row["path"]

    queries = []
    if not is_boilerplate(title, slug):
        queries.append((title, "meta-title"))
    for ct in content_titles(fpath, slug):
        if all(title_ratio(ct, q[0]) < 0.9 for q in queries):
            queries.append((ct, "content-title"))
    sw = slug_title_words(slug)
    if len(norm_title(sw)) >= 15 and all(title_ratio(sw, q[0]) < 0.9 for q in queries):
        queries.append((sw, "slug-words"))

    # Pass 0: full-text scan, verified against registries below.
    scanned = fulltext_scan(fpath) if fpath.exists() else None

    qauthor = "" if author.lower() in ("", "unknown", "paper") else author
    # Unconstrained rows (no author/year gates) need stronger evidence:
    # registry-author agreement with the slug, or a long near-exact match.
    unconstrained = not _builder_parsed(slug)

    def _usable(cands: list[Candidate], qtext: str) -> list:
        out = []
        for cand in cands:
            if not _cand_usable(cand, qtext):
                continue
            ok, ratio = verify(cand, qtext, author, year)
            if not ok:
                continue
            if unconstrained and not (
                author_agrees(slug, cand.authors)
                or (ratio >= 0.95 and len(norm_title(qtext)) >= 30)
            ):
                continue
            out.append((_type_rank(cand.pubtype), -ratio, ratio, cand))
        return out

    for qtext, qkind in queries:
        verified = _usable(crossref_lookup(qtext, qauthor, year), qtext)
        time.sleep(0.1)
        if not verified:
            verified = _usable(openalex_lookup(qtext), qtext)
            time.sleep(0.1)
        if verified:
            # Best = published over preprint, then highest title ratio.
            verified.sort(key=lambda t: (t[0], t[1]))
            _, _, ratio, cand = verified[0]
            return "resolved", cand, ratio

    # Scanned-DOI fallback: resolve + title-compare before trusting.
    if scanned:
        data = http_json(
            f"https://api.crossref.org/works/{urllib.parse.quote(scanned)}?mailto={MAILTO}"
        )
        msg = (data or {}).get("message", {})
        reg_titles = msg.get("title") or []
        if reg_titles and not is_front_matter(reg_titles[0]):
            scored = sorted(
                ((title_ratio(t, reg_titles[0]), len(norm_title(t))) for t, _ in queries),
                reverse=True,
            )
            best, qlen = scored[0] if scored else (0.0, 0)
            reg_authors = [
                f"{a.get('family', '')} {a.get('given', '')}".strip()
                for a in msg.get("author", [])[:6]
            ]
            strong = author_agrees(slug, reg_authors) or (best >= 0.95 and qlen >= 30)
            if best >= TITLE_RATIO_MIN and (not unconstrained or strong):
                cand = Candidate(
                    doi=scanned,
                    title=reg_titles[0],
                    year=((msg.get("published") or {}).get("date-parts") or [[None]])[0][0],
                    authors=[a for a in reg_authors if a],
                    journal=(msg.get("container-title") or [""])[0],
                    source="body-scan-verified",
                )
                return "resolved", cand, best
        return "scan_unverified", None, 0.0
    return "unresolved", None, 0.0


def backfill_row(
    cur: sqlite3.Cursor,
    row: sqlite3.Row,
    apply_header_lines: bool,
    stats: dict,
) -> str:
    """Sequential path: resolve via lookups, then write (single-threaded)."""
    try:
        status, cand, ratio = resolve_row(dict(row))
    except Exception as exc:  # noqa: BLE001 - keep the batch moving
        stats["unresolved"] += 1
        return f"error:{exc}"
    if status == "resolved" and cand is not None:
        return accept(cur, row, cand, ratio, apply_header_lines, stats)
    stats[status] += 1
    return status


def accept(
    cur: sqlite3.Cursor,
    row: sqlite3.Row,
    cand: Candidate,
    ratio: float,
    apply_header_lines: bool,
    stats: dict,
) -> str:
    slug = row["slug"]
    doi = _clean_doi_candidate(cand.doi) or cand.doi
    first_author = row["first_author"] or (cand.authors[0].split()[0] if cand.authors else "")
    if (row["first_author"] or "").strip().lower() in ("unknown", "paper") and cand.authors:
        first_author = cand.authors[0].split()[0]
    title = row["title"]
    if is_boilerplate(title, slug) and cand.title:
        title = cand.title
    cur.execute(
        """UPDATE paper_metadata
           SET doi=?, doi_verified=1, source_method=?, first_author=?,
               year=COALESCE(year, ?), journal=CASE WHEN journal='' OR journal IS NULL THEN ? ELSE journal END,
               title=?
           WHERE slug=?""",
        (doi, f"{cand.source}:{ratio:.2f}", first_author, cand.year, cand.journal, title, slug),
    )
    stats["resolved"] += 1
    stats["by_source"][cand.source] = stats["by_source"].get(cand.source, 0) + 1

    if apply_header_lines:
        fpath = RESEARCH_WIKI / row["path"]
        try:
            text = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return "resolved"
        # Skip only if the exact DOI sits inside the builder's extraction
        # window (pre-References first 6000 chars) — otherwise a rebuild
        # would lose it again.
        window = _REFERENCES_HEADING_RE.split(text, maxsplit=1)[0][:6000]
        if doi not in window:
            try:
                fpath.write_text(
                    f"**DOI:** {doi} <!-- backfilled {cand.source} title-match {ratio:.2f} -->\n\n{text}",
                    encoding="utf-8",
                )
                stats["header_lines"] += 1
            except OSError:
                pass
    return "resolved"


def main() -> int:
    ap = argparse.ArgumentParser(description="Backfill missing raw-paper DOIs via registries")
    ap.add_argument("--limit", type=int, default=0, help="Max rows to attempt (0=all)")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--all", action="store_true", help="Process all DOI-less rows")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--apply-header-lines", action="store_true")
    ap.add_argument("--slug", default="", help="Backfill one slug only")
    ap.add_argument("--workers", type=int, default=1, help="Parallel lookup threads (writes stay single-threaded)")
    args = ap.parse_args()

    con = sqlite3.connect(str(DB_PATH))
    con.row_factory = sqlite3.Row
    cur = con.cursor()
    if args.slug:
        rows = cur.execute(
            "SELECT * FROM paper_metadata WHERE slug=?", (args.slug,)
        ).fetchall()
    else:
        rows = cur.execute(
            """SELECT * FROM paper_metadata
               WHERE doi IS NULL OR TRIM(doi)='' ORDER BY slug"""
        ).fetchall()
    if args.offset:
        rows = rows[args.offset:]
    if args.limit and not args.all:
        rows = rows[: args.limit]
    print(f"DOI-less rows in scope: {len(rows)} (dry_run={args.dry_run})")

    stats = {"resolved": 0, "unresolved": 0, "scan_unverified": 0, "header_lines": 0, "by_source": {}}
    if args.dry_run:
        for i, row in enumerate(rows, 1):
            boiler = is_boilerplate(row["title"], row["slug"])
            print(f"[{i}/{len(rows)}] {row['slug'][:60]} boilerplate={boiler}")
        print(f"STATS: {json.dumps(stats)}")
        return 0

    if args.workers > 1 and not args.slug:
        from concurrent.futures import ThreadPoolExecutor

        print(f"Resolving with {args.workers} lookup threads...")
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            # map() preserves order; each item is (status, cand, ratio) or error string.
            def _safe(d: dict):
                try:
                    return resolve_row(d)
                except Exception as exc:  # noqa: BLE001
                    return (f"error:{exc}", None, 0.0)

            results = list(ex.map(_safe, [dict(r) for r in rows]))
        for i, (row, (status, cand, ratio)) in enumerate(zip(rows, results), 1):
            if status == "resolved" and cand is not None:
                try:
                    status = accept(cur, row, cand, ratio, args.apply_header_lines, stats)
                except Exception as exc:  # noqa: BLE001
                    status = f"error:{exc}"
                    stats["unresolved"] += 1
            elif status.startswith("error:"):
                stats["unresolved"] += 1
            else:
                stats[status] += 1
            if i % 10 == 0 or status != "unresolved":
                print(f"[{i}/{len(rows)}] {status} :: {row['slug'][:55]}", flush=True)
            con.commit()
        con.commit()
        con.close()
        print(f"STATS: {json.dumps(stats)}")
        return 0

    for i, row in enumerate(rows, 1):
        try:
            status = backfill_row(cur, row, args.apply_header_lines, stats)
        except Exception as exc:  # noqa: BLE001 - keep the batch moving
            status = f"error:{exc}"
            stats["unresolved"] += 1
        if i % 10 == 0 or status != "unresolved":
            print(f"[{i}/{len(rows)}] {status} :: {row['slug'][:55]}", flush=True)
        con.commit()
    con.commit()
    con.close()
    print(f"STATS: {json.dumps(stats)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
