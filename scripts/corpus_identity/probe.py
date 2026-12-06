#!/usr/bin/env python3
"""Stage 0/1 - offline probe of every corpus file.

Reads the title-page region of each extracted markdown paper and records what
identity claims the file itself makes: the DOI printed in its masthead (or
stamped onto it by an earlier repair) and the title it carries at the top.

No network. No PDF. Pure local I/O, which is why this stage runs in seconds and
supplies the inputs for the cheap cache confirmation in stage 2.
"""
from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .paths import PAPERS_DIR, PROBE_PATH, RESEARCH_WIKI
from audit_corpus_labels import extract_dois, identity_zone

from .titles import extract_title_candidates

# Enough bytes to cover the 6 000-character DOI header window and the
# 12 000-character title window even when the file is dense in multibyte
# characters. Reading more would only scan body text, which carries reference
# DOIs and reference titles that identify other papers.
MAX_HEAD_BYTES = 24_576

_STAMP_LINE = re.compile(
    r"^\s*\*\*\s*DOI\s*:?\s*\*\*\s*(10\.\d{4,9}/[^\s\"<>\]\)]+)(?:\s*<!--\s*(.*?)\s*-->)?",
    re.IGNORECASE | re.MULTILINE,
)

# The identity a slug asserts: ``Author_Year_Title`` or ``jit_key_year``.
_SLUG_YEAR = re.compile(r"(?:^|_)((?:19|20)\d{2})(?:_|$)")


@dataclass
class ProbeRecord:
    """What one corpus file says about its own identity."""

    file: str  # path relative to the corpus root
    slug: str
    size_bytes: int
    asserted_doi: str = ""
    asserted_doi_source: str = ""  # curator_stamp | frontmatter | masthead | none
    stamp_annotation: str = ""  # the HTML comment on a curator-stamped DOI
    doi_candidates: list[str] = field(default_factory=list)
    title_candidates: list[dict] = field(default_factory=list)
    file_title_text: str = ""  # best-ranked candidate, for manifest readability
    title_method: str = "none"  # frontmatter | labelled | heading | bold_line | plain_line | none
    title_confidence: str = "low"  # high | low
    slug_year: int | None = None
    unreadable: bool = False

    @property
    def has_title(self) -> bool:
        return bool(self.file_title_text)


def _frontmatter_doi(text: str) -> str:
    """DOI declared in a leading YAML frontmatter block, if any."""
    if not text.startswith("---"):
        return ""
    end = text.find("\n---", 3)
    if end == -1:
        return ""
    for line in text[3:end].splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip().lower() == "doi":
            m = re.search(r"10\.\d{4,9}/[^\s\"']+", value)
            if m:
                return m.group(0).rstrip(".,;:")
    return ""


def _pick_masthead_doi(candidates: list[str]) -> str:
    """Choose the article's own DOI from candidates found in the identity zone.

    Mirrors the precedence already used to build the metadata index: prefer a
    candidate that looks complete (suffix carries a digit), and prefer a
    published version-of-record over a preprint banner that often precedes it.
    """
    if not candidates:
        return ""
    with_digit = [c for c in candidates if re.search(r"/[^/]*\d", c)]
    pool = with_digit or candidates
    published = [c for c in pool if not re.match(r"10\.(1101|48550)/", c)]
    pool = published or pool
    return max(pool, key=len)


def probe_file(path: Path, root: Path) -> ProbeRecord:
    """Read one file's title page and record its identity claims."""
    rel = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
    try:
        size = path.stat().st_size
    except OSError:
        size = 0

    record = ProbeRecord(file=rel, slug=path.stem, size_bytes=size)

    m = _SLUG_YEAR.search(path.stem)
    if m:
        record.slug_year = int(m.group(1))

    try:
        with open(path, "rb") as handle:
            raw = handle.read(MAX_HEAD_BYTES)
        text = raw.decode("utf-8", errors="replace")
    except OSError:
        record.unreadable = True
        return record

    if not text.strip():
        return record

    candidates = extract_title_candidates(text)
    if candidates:
        record.title_candidates = [
            {"text": c.text, "method": c.method, "line_no": c.line_no, "plausibility": c.plausibility}
            for c in candidates
        ]
        record.file_title_text = candidates[0].text
        record.title_method = candidates[0].method
        record.title_confidence = candidates[0].plausibility

    # Every DOI visible on the title page, earliest first.
    zone = identity_zone(text)
    record.doi_candidates = [doi for _, doi in extract_dois(zone, limit=5)]

    # A curator stamp outranks text-derived candidates: it is an explicit
    # assertion by a repair pass, and its provenance comment records whether
    # that assertion came from a registry lookup or from a title match.
    stamp = _STAMP_LINE.search(text)
    if stamp:
        record.asserted_doi = stamp.group(1).rstrip(".,;:")
        record.asserted_doi_source = "curator_stamp"
        record.stamp_annotation = (stamp.group(2) or "").strip()
    else:
        fm_doi = _frontmatter_doi(text)
        if fm_doi:
            record.asserted_doi = fm_doi
            record.asserted_doi_source = "frontmatter"
        elif record.doi_candidates:
            picked = _pick_masthead_doi(record.doi_candidates)
            if picked:
                record.asserted_doi = picked
                record.asserted_doi_source = "masthead"

    return record


def enrich_from_metadata_index(records: list[ProbeRecord]) -> int:
    """Add DOI claims from the existing metadata index for files that lack one.

    ``paper_metadata`` in the passage index already resolved ~1 250 DOIs for
    corpus files whose extracted header carries none - mostly because the DOI was
    restored from an earlier audit that stamped it into a header which a later
    re-extraction dropped.

    These are treated as *asserted claims*, never as verified facts: the DOI is
    recorded with its provenance and then run through exactly the same title
    adjudication as a DOI printed on the page. A stale or wrong index DOI is
    therefore caught by the same check that catches a wrong masthead DOI, while a
    correct one saves both a network round-trip and the fuzzier title-search path.
    """
    db_path = RESEARCH_WIKI / "raw" / "raw_passage_index.sqlite3"
    if not db_path.exists():
        return 0
    try:
        import sqlite3

        connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        rows = connection.execute(
            "SELECT slug, doi, COALESCE(source_method,'') FROM paper_metadata WHERE doi<>''"
        ).fetchall()
        connection.close()
    except Exception:
        return 0

    index: dict[str, tuple[str, str]] = {}
    for slug, doi, method in rows:
        if slug and doi:
            index.setdefault(slug, (doi.strip(), method))

    enriched = 0
    for record in records:
        if record.asserted_doi:
            continue
        entry = index.get(record.slug)
        if not entry:
            continue
        doi, method = entry
        record.asserted_doi = doi
        record.asserted_doi_source = "metadata_index"
        record.stamp_annotation = method
        enriched += 1
    return enriched


def iter_corpus(root: Path = PAPERS_DIR) -> list[Path]:
    """All markdown papers under the corpus root, deterministic order."""
    if not root.exists():
        raise FileNotFoundError(f"corpus root not found: {root}")
    return sorted(root.rglob("*.md"))


def probe_corpus(
    root: Path = PAPERS_DIR,
    out_path: Path = PROBE_PATH,
    workers: int = 16,
) -> list[ProbeRecord]:
    """Stage 0/1 over the whole corpus; writes one JSONL record per file."""
    files = iter_corpus(root)
    started = time.monotonic()
    records: list[ProbeRecord] = []

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for record in pool.map(lambda p: probe_file(p, root), files):
            records.append(record)

    enriched = enrich_from_metadata_index(records)
    _write_jsonl(out_path, (asdict(r) for r in records))
    elapsed = time.monotonic() - started
    print(
        f"stage 0/1  probed {len(records)} files in {elapsed:.1f}s "
        f"({enriched} extra DOI claims from the metadata index) -> {_rel(out_path)}"
    )
    return records


def load_probe(path: Path = PROBE_PATH) -> list[ProbeRecord]:
    """Read a probe artefact written by :func:`probe_corpus`."""
    if not path.exists():
        raise FileNotFoundError(f"probe artefact missing: {path} (run: python3 scripts/corpus_identity.py probe)")
    records: list[ProbeRecord] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            records.append(ProbeRecord(**{k: v for k, v in payload.items() if k in ProbeRecord.__dataclass_fields__}))
    return records


def _write_jsonl(path: Path, rows) -> None:
    """Write an iterable of dicts as JSONL, atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(RESEARCH_WIKI))
    except ValueError:
        return str(path)
