#!/usr/bin/env python3
"""Audit raw/papers for filename/content label mismatches.

A corpus file's *name* is an identity claim: `Author_Year_Title` asserts which
paper the file holds. This tool tests that claim against independent ground
truth instead of trusting the filename.

Two detection modes, applied per file:

1. DOI ground truth (authoritative).
   The body of a real paper carries its DOI. Resolving that DOI through
   Crossref returns the publisher's canonical title. If that canonical title
   shares no significant word with the title encoded in the filename, the file
   is mislabelled: it holds a different paper than its name claims.

2. Embedded-header ground truth (for `jit_*` records).
   Just-in-time ingested records embed their own `# Title`, `**Authors:**`
   and `**Year:**` fields. The slug encodes the *requested* citation. When the
   embedded author or year contradicts the requested slug, the record was
   written under a label it does not own.

Resolution is cached in a JSON file so repeated runs are cheap and the tool is
safe to re-run incrementally. Crossref lookups are rate-limited and use a
polite User-Agent.

Usage:
    # Audit and print the report (exit 1 when mismatches are found)
    python3 scripts/audit_corpus_labels.py

    # Audit one subtree
    python3 scripts/audit_corpus_labels.py --path raw/papers/downloaded_pdfs

    # Rename mislabelled files to match their verified content
    python3 scripts/audit_corpus_labels.py --fix --dry-run
    python3 scripts/audit_corpus_labels.py --fix

    # Use a pre-existing DOI resolution cache
    python3 scripts/audit_corpus_labels.py --cache path/to/doi_cache.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

WIKI_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PAPERS = WIKI_ROOT / "raw" / "papers"
DEFAULT_CACHE = WIKI_ROOT / ".corpus_label_doi_cache.json"

MAILTO = os.environ.get("DEFAULT_EMAIL", "").strip() or "corpus-audit@antigravity.internal"
USER_AGENT = f"AntigravityCorpusLabelAudit/1.0 (mailto:{MAILTO})"
CROSSREF_WORKERS = 6
REQUEST_PAUSE = 0.12

DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"'<>\]\)]+", re.IGNORECASE)

# Words too generic to carry identity when comparing two titles.
STOPWORDS = frozenset("""
the a an of and in on for to with by from at as is are was were be been being this that these those it its
we our their using use based via new novel towards toward effects effect role roles review study studies
paper article edited by correspondence author authors affiliation affiliations abstract introduction methods
results discussion conclusion for has have had not all more can may will when than then into over under
between within without also such only other both each which who what how why and or but if while during
including however although
""".split())

# A filename token must be this distinctive to count as identity-bearing.
MIN_TOKEN_LEN = 4

# Tokens that mark a placeholder title rather than a real subject. The
# recovery pipeline names files ``..._DOI_candidate_017_<hash>``; that names a
# recovery slot, not a paper, so it cannot be checked against a DOI.
PLACEHOLDER_TITLE_TOKENS = frozenset({"candidate", "doi", "paper", "untitled", "unknown", "doc", "file"})

# Below this overlap of filename title tokens with the canonical title, the file
# is considered to hold a different paper.
TITLE_OVERLAP_THRESHOLD = 0.34

# Publication year differences tolerated between a citation and the record it
# resolved to. Journals publish online in one year and in print in the next,
# so an online-first/issue-year pair is the same paper, not a different one.
YEAR_TOLERANCE = 1

_rate_lock = threading.Lock()
_last_request = 0.0


def _throttle() -> None:
    global _last_request
    with _rate_lock:
        now = time.monotonic()
        wait = _last_request + REQUEST_PAUSE - now
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()


def normalize(text: str) -> str:
    """Lowercase, strip accents and punctuation, collapse whitespace."""
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_text = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", ascii_text.lower()).split())


def content_tokens(text: str) -> set[str]:
    """Identity-bearing tokens of a title."""
    return {t for t in normalize(text).split() if len(t) >= MIN_TOKEN_LEN and t not in STOPWORDS}


def compact(text: str) -> str:
    """Alphanumeric-only key, for author/organisation matching."""
    return re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode().lower())


def filename_title_tokens(stem: str) -> set[str]:
    """Title tokens encoded in a corpus filename.

    Handles the naming styles in the corpus:
      * curated  - ``Author_Year_Title_words_<hash>``
      * legacy   - ``Author_Year`` or ``Author_Year_N`` (slug carries no title)

    Year-like and purely numeric tokens are dropped: they identify a record's
    vintage, not its subject, and must not be mistaken for a title mismatch.
    Placeholder title styles (e.g. ``DOI_candidate_017``) are dropped too:
    they are recovery-pipeline markers, not a title claim.
    """
    stem = re.sub(r"_[0-9a-f]{8,10}$", "", stem)
    parts = stem.split("_")
    if len(parts) < 3:
        return set()
    # Drop the leading author and the year, keep the remainder as the title.
    rest = parts[2:]
    if not rest:
        return set()
    tokens = content_tokens(" ".join(rest))
    tokens = {t for t in tokens if not t.isdigit()}
    tokens = {t for t in tokens if not re.fullmatch(r"(?:19|20)\d{2}", t)}
    tokens = {t for t in tokens if t not in PLACEHOLDER_TITLE_TOKENS}
    return tokens


def has_encoded_title(stem: str) -> bool:
    """True when the slug encodes a real title (curated naming style).

    ``jit_*`` slugs are request keys derived from a bibliography entry
    (``jit_dbt_2022``), not titles, so their filename carries no title claim to
    test against a DOI.
    """
    if stem.startswith("jit_"):
        return False
    return bool(filename_title_tokens(stem))


def filename_request(stem: str) -> tuple[str, str]:
    """Return (requested_author_token, requested_year) encoded in a slug."""
    stem = re.sub(r"_[0-9a-f]{8,10}$", "", stem)
    # `jit_` is a provenance prefix, not part of the requested identity.
    stem = re.sub(r"^jit_", "", stem)
    m = re.match(r"^(.*?)_((?:19|20)\d{2})(?:_|$)", stem)
    if not m:
        return "", ""
    return m.group(1), m.group(2)


def clean_doi(raw: str) -> str:
    doi = raw.strip().rstrip(".,;:!?]}>\"'")
    while doi.endswith(")") and doi.count(")") > doi.count("("):
        doi = doi[:-1]
    return doi.lower()


def extract_dois(text: str, limit: int = 8) -> list[tuple[int, str]]:
    """DOI candidates with their character offset, earliest first.

    Offsets matter: a DOI found deep in a document is usually a *reference*
    DOI rather than the article's own DOI, and resolving it would identify the
    wrong paper.
    """
    seen: list[tuple[int, str]] = []
    for m in DOI_RE.finditer(text):
        doi = clean_doi(m.group(0))
        if len(doi) < 14 or doi.endswith("/"):
            continue
        # Skip DOI-bearing asset URLs, which never identify the article.
        if any(tok in doi for tok in ("/pdf", "/asset", "/suppl", "supplemental")):
            continue
        if any(d == doi for _, d in seen):
            continue
        seen.append((m.start(), doi))
        if len(seen) >= limit:
            break
    return seen


def identity_zone(text: str, span: int = 8000) -> str:
    """The document region that carries the article's own identity.

    Title page and abstract. DOIs found here belong to this article; DOIs found
    later belong to its reference list.
    """
    return text[:span]


def is_non_latin(text: str) -> bool:
    """True when the text has letters outside the Latin alphabet.

    Non-Latin titles (Russian, Chinese, Japanese) cannot be token-matched
    against an English filename, so they are adjudicated by year instead.
    """
    for ch in text:
        if ch.isalpha() and not ("a" <= ch.lower() <= "z"):
            return True
    return False


def document_title(text: str) -> str:
    """Best-effort title of the document itself.

    Handles the heading styles present in the corpus: Markdown headings, the
    ``TITLE:`` marker used by Springer/Nature preprints, and ``SHORT TITLE:``.
    """
    head = text[:12000]
    patterns = [
        r"^#{1,3}\s+(.+)$",
        r"^\s*TITLE:\s*(.+)$",
        r"^\s*SHORT TITLE:\s*(.+)$",
    ]
    for pattern in patterns:
        m = re.search(pattern, head, re.MULTILINE | re.IGNORECASE)
        if not m:
            continue
        title = m.group(1).strip()
        # Frontiers PDFs repeat the heading token; collapse duplicates.
        parts = [p.strip() for p in re.split(r"\s*##\s*", title) if p.strip()]
        if len(parts) > 3:
            seen: list[str] = []
            for part in parts:
                if part not in seen:
                    seen.append(part)
            title = " ".join(seen[:2])
        if len(content_tokens(title)) >= 2:
            return title
    return ""


def fetch_crossref_title(doi: str) -> dict:
    """Resolve a DOI to its canonical Crossref record."""
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(3):
        _throttle()
        try:
            with urllib.request.urlopen(request, timeout=25) as response:
                message = json.loads(response.read().decode("utf-8"))["message"]
            container = message.get("container-title") or []
            issued = message.get("issued", {}).get("date-parts") or [[None]]
            authors = []
            for author in message.get("author", []):
                family = author.get("family", "")
                given = author.get("given", "")
                authors.append(f"{family} {given}".strip())
            return {
                "title": (message.get("title") or [""])[0],
                "journal": container[0] if container else "",
                "year": issued[0][0] if issued and issued[0] else None,
                "authors": authors,
            }
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return {"title": "", "journal": "", "year": None, "authors": [], "notfound": True}
            time.sleep(1.0 * (attempt + 1))
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return {"title": "", "journal": "", "year": None, "authors": [], "error": True}


class DoiCache:
    """Persistent Crossref cache, safe for concurrent use."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.data: dict[str, dict] = {}
        if path.exists():
            try:
                self.data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                self.data = {}

    def get(self, doi: str) -> dict | None:
        with self.lock:
            return self.data.get(doi)

    def put(self, doi: str, record: dict) -> None:
        with self.lock:
            self.data[doi] = record

    def flush(self) -> None:
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, indent=1, sort_keys=True), encoding="utf-8")


def read_embedded_header(text: str) -> dict:
    """Read the `# Title` / `**Authors:**` / `**Year:**` of a jit_* record."""
    title = authors = year = ""
    m = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    if m:
        title = m.group(1).strip()
    m = re.search(r"\*\*Authors:\*\*\s*(.+?)\s*(?:\n|$)", text)
    if m:
        authors = m.group(1).strip()
    m = re.search(r"\*\*Year:\*\*\s*(.+?)\s*(?:\n|$)", text)
    if m:
        year = m.group(1).strip()
    return {"title": title, "authors": authors, "year": year}


def years_agree(requested: str, stored: str, stored_title: str = "") -> bool:
    """Whether a requested year and a stored year describe the same paper.

    Journals publish online in one year and in print in the next, so a
    one-year difference is normal and must not be read as a wrong paper. A
    year stated inside the title (e.g. "Climate Change 2021") is authoritative.
    """
    if not requested or not stored:
        return True  # nothing to contradict
    if requested in (stored_title or ""):
        return True
    m_req = re.search(r"\b((?:19|20)\d{2})\b", requested)
    m_stored = re.search(r"\b((?:19|20)\d{2})\b", stored)
    if not m_req or not m_stored:
        return True
    return abs(int(m_req.group(1)) - int(m_stored.group(1))) <= YEAR_TOLERANCE


def author_agrees(requested: str, stored: str) -> bool:
    """Whether the stored authors plausibly are the requested author.

    Handles organisational authors (``dbt``, ``ogtr``, ``faostat``), whose
    name appears in the stored author field only when the record was fetched
    correctly.
    """
    if not requested:
        return True
    return compact(requested) in compact(stored)


def audit_file(path: Path, cache: DoiCache) -> dict | None:
    """Return a finding dict when the file is mislabelled, else None."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None
    if not text.strip():
        return None

    stem = path.stem
    req_author, req_year = filename_request(stem)

    # Mode 2: embedded-header ground truth (jit_* records).
    if stem.startswith("jit_"):
        header = read_embedded_header(text)
        if header["title"]:
            author_ok = author_agrees(req_author, header["authors"])
            year_ok = years_agree(req_year, header["year"], header["title"])
            if not (author_ok and year_ok):
                return {
                    "path": str(path),
                    "mode": "embedded-header",
                    "severity": "high",
                    "requested_author": req_author,
                    "requested_year": req_year,
                    "stored_title": header["title"],
                    "stored_authors": header["authors"],
                    "stored_year": header["year"],
                    "detail": "record content contradicts the citation it is filed under",
                }

    if not has_encoded_title(stem):
        return None
    ftokens = filename_title_tokens(stem)
    if not ftokens:
        return None

    # A file is only mislabelled if NO plausible identification of its content
    # agrees with the filename. Three independent signals are accepted:
    #   1. a DOI in the identity zone whose canonical title matches;
    #   2. a DOI in the identity zone whose canonical title disagrees
    #      (a definitive contradiction);
    #   3. the document's own title, which must agree with the filename.
    zone = identity_zone(text)
    doi_records: list[tuple[str, dict]] = []
    for _, doi in extract_dois(zone):
        record = cache.get(doi)
        if record is None:
            record = fetch_crossref_title(doi)
            cache.put(doi, record)
        if not (record or {}).get("title"):
            continue
        doi_records.append((doi, record))

    for doi, record in doi_records:
        canonical = record["title"]
        if is_non_latin(canonical):
            # Non-Latin titles cannot be token-matched against an English
            # filename; accept them when the publication year agrees.
            year = record.get("year")
            if req_year and year and abs(int(year) - int(req_year)) <= YEAR_TOLERANCE:
                return None
            continue
        overlap = len(ftokens & content_tokens(canonical)) / len(ftokens)
        if overlap >= TITLE_OVERLAP_THRESHOLD:
            return None  # the file holds the paper its name claims

    # No DOI confirmed the name. Fall back to the document's own title.
    doc_title = document_title(text)
    if doc_title:
        dtokens = content_tokens(doc_title)
        if dtokens:
            if is_non_latin(doc_title):
                if req_year:
                    m = re.search(r"\b((?:19|20)\d{2})\b", doc_title)
                    if m and m.group(1) == req_year:
                        return None
            else:
                doc_overlap = len(ftokens & dtokens) / len(ftokens)
                if doc_overlap >= TITLE_OVERLAP_THRESHOLD:
                    return None  # the document title agrees with the filename

    # Definitive contradiction: an identity-zone DOI resolves to a different
    # paper than the filename claims.
    for doi, record in doi_records:
        canonical = record["title"]
        if is_non_latin(canonical):
            continue
        overlap = len(ftokens & content_tokens(canonical)) / len(ftokens)
        if overlap < TITLE_OVERLAP_THRESHOLD:
            return {
                "path": str(path),
                "mode": "doi",
                "severity": "high",
                "doi": doi,
                "canonical_title": canonical,
                "canonical_journal": record.get("journal", ""),
                "canonical_year": record.get("year"),
                "canonical_authors": (record.get("authors") or [])[:4],
                "filename_title_tokens": sorted(ftokens),
                "overlap": round(overlap, 3),
                "detail": "file content resolves to a different paper than the filename claims",
            }

    # No usable DOI and no usable document title: not adjudicable, not a defect.
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit raw/papers for filename/content label mismatches.")
    parser.add_argument("--path", default=str(DEFAULT_PAPERS), help="Corpus root to audit (default raw/papers)")
    parser.add_argument("--cache", default=str(DEFAULT_CACHE), help="DOI resolution cache path")
    parser.add_argument("--report", default=None, help="Write a JSON report to this path")
    parser.add_argument("--fix", action="store_true", help="Rename mislabelled files to match verified content")
    parser.add_argument("--dry-run", action="store_true", help="With --fix, show changes without applying them")
    parser.add_argument("--limit", type=int, default=0, help="Audit at most N files (sampling)")
    args = parser.parse_args(argv)

    root = Path(args.path).resolve()
    if not root.exists():
        print(f"ERROR: path not found: {root}", file=sys.stderr)
        return 2

    cache = DoiCache(Path(args.cache))
    files = sorted(root.rglob("*.md"))
    if args.limit:
        files = files[: args.limit]

    print(f"Auditing {len(files)} markdown files under {root}")
    findings: list[dict] = []
    for index, path in enumerate(files, start=1):
        finding = audit_file(path, cache)
        if finding:
            findings.append(finding)
            print(f"  [MISMATCH] {path.relative_to(root)}")
            print(f"             {finding['detail']}")
            if finding["mode"] == "doi":
                print(f"             DOI {finding['doi']} -> {finding['canonical_title'][:90]}")
            else:
                print(f"             stored: {finding['stored_title'][:90]}")
        if index % 250 == 0:
            cache.flush()
            print(f"  ... {index}/{len(files)} ({len(findings)} mismatches)", flush=True)
    cache.flush()

    print(f"\n=== {len(findings)} mislabelled files out of {len(files)} audited ===")
    if findings:
        for finding in findings:
            print(f"\n{finding['path']}")
            if finding["mode"] == "doi":
                print(f"  filename claims : {' '.join(finding['filename_title_tokens'])}")
                print(f"  content is      : {finding['canonical_title']}")
                print(f"  DOI             : {finding['doi']}")
            else:
                print(f"  filed under     : {finding['requested_author']} {finding['requested_year']}")
                print(f"  content is      : {finding['stored_title']}")
                print(f"  content authors : {finding['stored_authors']} ({finding['stored_year']})")

    if args.report:
        Path(args.report).write_text(json.dumps(findings, indent=2), encoding="utf-8")
        print(f"\nJSON report -> {args.report}")

    if args.fix and findings:
        print("\n=== Applying renames ===")
        for finding in findings:
            old = Path(finding["path"])
            if finding["mode"] == "doi":
                title = finding["canonical_title"]
                author = (finding.get("canonical_authors") or [""])[0].split()[-1] if finding.get("canonical_authors") else "Unknown"
                year = finding.get("canonical_year") or "unknown"
            else:
                title = finding["stored_title"]
                author = "Unknown"
                year = finding["stored_year"]
            slug = re.sub(r"[^a-zA-Z0-9]+", "_", title).strip("_").lower()
            slug = "_".join(slug.split("_")[:8])
            new_name = f"{author}_{year}_{slug}.md" if author else f"{year}_{slug}.md"
            new_path = old.with_name(new_name)
            if new_path == old:
                continue
            suffix = 1
            while new_path.exists():
                new_path = old.with_name(f"{new_path.stem}_{suffix}.md")
                suffix += 1
            if args.dry_run:
                print(f"  [dry-run] {old.name}  ->  {new_path.name}")
            else:
                old.rename(new_path)
                print(f"  [renamed] {old.name}  ->  {new_path.name}")

    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
