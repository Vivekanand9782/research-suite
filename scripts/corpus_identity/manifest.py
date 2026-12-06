#!/usr/bin/env python3
"""Stage 4 - group files into works and publish a fail-closed manifest.

The corpus holds duplicate copies of papers, and a work may be present both as a
correct copy and as a mislabelled one. Identity therefore has two levels: which
work a file holds, and whether that file is the copy retrieval should serve.

Grouping is by resolved work identity (the DOI when one is confirmed, otherwise a
title fingerprint). Within a group the canonical copy is the one whose identity
was confirmed by the strongest evidence and whose text is most complete. Every
other member records ``canonical_copy_of``.

The manifest is fail-closed: ``servable`` is true only for ``verified``.
Retrieval consults it before serving a document, so an unverified or contradictory
file cannot be cited as if it were the paper it claims to be.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .paths import MANIFEST_PATH, PAPERS_DIR
from audit_corpus_labels import author_agrees, compact, filename_request

from .probe import ProbeRecord
from .resolve import (
    CONFIRM_THRESHOLD,
    QUERY_PREFIX,
    ResolutionCache,
    Verdict,
    judge,
    query_key,
)
from .titles import TitleCandidate, fingerprint, title_similarity

# Ranking used to choose the canonical copy of a work.
_IDENTITY_RANK = {"verified": 0, "ambiguous": 1, "conflict": 2, "unverified": 3}
# How many files may share one work before the group is treated as suspicious.
LARGE_GROUP_WARNING = 12


def candidates_of(record: ProbeRecord) -> list[TitleCandidate]:
    """Rebuild title candidates from the probe artefact."""
    return [
        TitleCandidate(c["text"], c["method"], c["line_no"], c["plausibility"])
        for c in record.title_candidates
    ]


def best_query_title(candidates: list[TitleCandidate]) -> str:
    """The title to search Crossref with, when the file asserts no DOI."""
    for cand in candidates:
        if cand.plausibility == "high" and len(cand.text.split()) >= 4:
            return cand.text
    for cand in candidates:
        if cand.plausibility == "high":
            return cand.text
    return ""


# Title-page text that names a lecture, chapter, form or editorial note rather
# than a research paper. Querying Crossref with these wastes polite-pool budget
# and can only return an unrelated record.
_NON_ARTICLE_TITLE = re.compile(
    r"(?i)^\s*(?:\d+[.)]\s|chapter\s+\d|lecture|unit\s+\d|module\s+\d|"
    r"question\s+paper|syllabus|examination|assignment|worksheet|"
    r"definition\s*:|note\s*:|revised\s+ms|ms\.?\s+received|received\s*:|"
    r"presented\s+to|submitted\s+to|prepared\s+by|a\s+(?:thesis|dissertation)|"
    r"seminar|workshop|conference\s+proceedings|"
    r"accepted\s*:|abstract\s*:|keywords?\s*:|contents\s*:)"
)


def is_queryable_title(title: str) -> bool:
    """Whether a title is specific enough for a bibliographic search to mean anything.

    Short or fragmentary strings return generic hits whose resemblance to the
    query says nothing about the file, so they are not searched at all.
    """
    if not title:
        return False
    cleaned = title.strip()
    if len(cleaned) < 20 or len(cleaned.split()) < 5:
        return False
    if _NON_ARTICLE_TITLE.match(cleaned):
        return False
    if cleaned.endswith(("-", "\u2013", "\u2014", "and", "of", "in", "the", "for", "with")):
        return False
    return True


def plan_queries(records: list[ProbeRecord]) -> dict[str, str]:
    """Deduplicated title-query plan: ``query_key -> title``.

    Duplicate papers are common in this corpus, so the number of distinct queries
    is far smaller than the number of files. Every file that shares a
    normalised title shares one request.
    """
    plan: dict[str, str] = {}
    for record in records:
        if record.asserted_doi:
            continue
        title = best_query_title(candidates_of(record))
        if not is_queryable_title(title):
            continue
        key = query_key(title)
        if key not in plan:
            plan[key] = title
    return plan


def plan_doi_lookups(records: list[ProbeRecord], cache: ResolutionCache) -> list[str]:
    """DOIs asserted by a file but absent from the local cache, deduplicated."""
    pending: set[str] = set()
    for record in records:
        if not record.asserted_doi:
            continue
        cached = cache.get(record.asserted_doi)
        if ResolutionCache.is_usable(cached):
            continue
        # A cached ``notfound`` is a settled negative; do not re-ask every run.
        if cached and cached.get("notfound"):
            continue
        pending.add(record.asserted_doi)
    return sorted(pending)


@dataclass
class Row:
    """One manifest entry."""

    file: str
    slug: str
    size_bytes: int
    asserted_doi: str = ""
    asserted_doi_source: str = ""
    verified_via: str = "none"
    registry_title: str = ""
    registry_doi: str = ""
    registry_journal: str = ""
    registry_year: int | None = None
    registry_authors: list[str] = field(default_factory=list)
    file_title_text: str = ""
    title_method: str = "none"
    title_similarity: float | None = None
    title_ratio: float | None = None
    title_containment: float | None = None
    confidence: str = "none"
    filename_similarity: float | None = None
    identity: str = "unverified"
    conflict_kind: str = ""
    detail: str = ""
    needs_review: bool = False
    servable: bool = True
    work_id: str = ""
    canonical_copy_of: str | None = None
    matched_candidate: str = ""
    vor_doi: str = ""

    def as_dict(self) -> dict:
        return {
            "file": self.file,
            "asserted_doi": self.asserted_doi,
            "verified_via": self.verified_via,
            "crossref_title": self.registry_title,
            "crossref_doi": self.registry_doi,
            "crossref_journal": self.registry_journal,
            "crossref_year": self.registry_year,
            "crossref_authors": self.registry_authors,
            "file_title_text": self.file_title_text,
            "title_similarity": self.title_similarity,
            "title_ratio": self.title_ratio,
            "title_containment": self.title_containment,
            "confidence": self.confidence,
            "filename_similarity": self.filename_similarity,
            "identity": self.identity,
            "conflict_kind": self.conflict_kind,
            "detail": self.detail,
            "needs_review": self.needs_review,
            "servable": self.servable,
            "work_id": self.work_id,
            "canonical_copy_of": self.canonical_copy_of,
            "asserted_doi_source": self.asserted_doi_source,
            "title_method": self.title_method,
            "matched_candidate": self.matched_candidate,
            "vor_doi": self.vor_doi,
            "size_bytes": self.size_bytes,
        }


def _slug_author_tokens(slug_author: str) -> list[str]:
    """Name tokens from a filename author claim, longest first.

    Slugs spell authors several ways (``Miyata``, ``Nancy_A_Fujishige``,
    ``Simon_B_Hansen``), and the stored author string spells them another way
    again (``Fujishige NA``). Comparing the whole slug fragment to the whole
    stored string therefore misses most multi-word slugs, so individual name
    tokens of useful length are compared instead. Tokens shorter than four
    letters are dropped: initials and two-letter particles match too much to be
    evidence of anything.
    """
    parts = [part for part in re.split(r"[_\s]+", slug_author or "") if part]
    tokens = [part for part in parts if len(part) >= 4]
    tokens.sort(key=len, reverse=True)
    return tokens


def _query_corroborated(record: ProbeRecord, registry: dict) -> tuple[bool, str]:
    """Whether an independent signal corroborates a title-search result.

    A bibliographic query is built from the file's own title, so a record that
    matches that title only confirms the query worked; it does not establish that
    the file is the paper the record describes. The filename is independent of the
    query string, so its author and year are used as the independent check.
    """
    author_token, year_token = filename_request(record.slug)
    registry_authors = ", ".join(registry.get("authors") or [])
    registry_year = registry.get("year")
    registry_title = registry.get("title") or ""

    author_ok = bool(author_token) and (
        author_agrees(author_token, registry_authors)
        or any(compact(token) in compact(registry_authors) for token in _slug_author_tokens(author_token))
    )
    year_ok = True
    if year_token and registry_year:
        try:
            year_ok = abs(int(year_token) - int(registry_year)) <= 2 or year_token in registry_title
        except (TypeError, ValueError):
            year_ok = True

    if author_ok and year_ok:
        return True, "filename author and year agree with the record"
    if author_ok:
        return True, "filename author agrees with the record"
    if not author_token and year_ok and record.slug_year:
        return True, "filename year agrees with the record"
    if not author_token and not record.slug_year:
        return False, "filename carries no author or year to corroborate the record"
    return False, "filename author does not appear in the record"


def adjudicate(
    record: ProbeRecord,
    cache: ResolutionCache,
) -> tuple[Verdict, str]:
    """Resolve one file's identity from whatever evidence the caches hold."""
    candidates = candidates_of(record)

    # Path A: the file asserts a DOI. Adjudicate against that record.
    if record.asserted_doi:
        cached = cache.get(record.asserted_doi)
        if ResolutionCache.is_usable(cached):
            verdict = judge(candidates, cached, record.slug, record.slug_year)
            vor = cached.get("vor_doi")
            vor_rec = cache.get(vor) if vor else None
            if verdict.identity == "verified":
                verdict.verified_via = (
                    "crossref_doi" if record.asserted_doi in cache.fresh_this_run else "cache"
                )
                # The preprint's version of record is the canonical grouping key:
                # a published-text copy elsewhere verifies under that DOI.
                if vor and ResolutionCache.is_usable(vor_rec):
                    verdict.registry["vor_doi"] = vor
                return verdict, "doi"

            # Fallback: the asserted DOI is one side of a preprint/published
            # merge and the file may carry the other version's text - either a
            # preprint DOI upgrading to its version of record, or a published
            # DOI whose file is actually the preprint. judge() still must
            # confirm the page, so a wrong link cannot verify.
            siblings = [(vor, vor_rec), (cached.get("preprint_doi"), None)]
            for sib_doi, sib_rec in siblings:
                if not sib_doi:
                    continue
                sib_rec = sib_rec or cache.get(sib_doi)
                if not ResolutionCache.is_usable(sib_rec):
                    continue
                sib_verdict = judge(candidates, sib_rec, record.slug, record.slug_year)
                if sib_verdict.identity == "verified":
                    sib_verdict.verified_via = "vor_upgrade"
                    published = vor or record.asserted_doi
                    sib_verdict.registry["vor_doi"] = published
                    sib_verdict.detail = (
                        f"asserted DOI resolves to merged version sibling {sib_doi}; "
                        + (sib_verdict.detail or "title confirmed against the sibling record")
                    )
                    return sib_verdict, "doi"
            return verdict, "doi"

        if cached and cached.get("notfound"):
            verdict = Verdict(
                identity="unverified",
                conflict_kind="doi_not_registered",
                detail="the DOI printed in the file is not registered with Crossref",
            )
            return verdict, "doi"

        verdict = Verdict(
            identity="unverified",
            conflict_kind="doi_unresolved",
            detail="the DOI printed in the file could not be resolved",
        )
        return verdict, "doi"

    # Path B: no DOI. Search by title, then require independent corroboration.
    title = best_query_title(candidates)
    if not title:
        return Verdict(identity="unverified", detail="no DOI and no usable title text"), "none"

    key = query_key(title)
    cached = cache.get(key)
    if not cached or not cached.get("title") or cached.get("notfound"):
        return (
            Verdict(
                identity="unverified",
                detail="no DOI asserted and no registry match for the title",
            ),
            "none",
        )

    verdict = judge(candidates, cached, record.slug, record.slug_year)
    verdict.verified_via = "crossref_query"
    if verdict.identity != "verified":
        return verdict, "query"

    corroborated, reason = _query_corroborated(record, cached)
    if not corroborated:
        verdict.identity = "ambiguous"
        verdict.conflict_kind = "query_uncorroborated"
        verdict.detail = f"title matched a record but {reason}"
        verdict.needs_review = True
        return verdict, "query"

    verdict.detail = f"title matched a record and {reason}"
    return verdict, "query"


def build_rows(records: list[ProbeRecord], cache: ResolutionCache) -> list[Row]:
    """Adjudicate every file and assemble manifest rows."""
    rows: list[Row] = []
    for record in records:
        verdict, path = adjudicate(record, cache)
        row = Row(
            file=record.file,
            slug=record.slug,
            size_bytes=record.size_bytes,
            asserted_doi=record.asserted_doi,
            asserted_doi_source=record.asserted_doi_source,
            verified_via=verdict.verified_via if verdict.identity == "verified" else "none",
            registry_title=verdict.registry.get("title", ""),
            registry_doi=verdict.registry.get("doi", ""),
            registry_journal=verdict.registry.get("journal", ""),
            registry_year=verdict.registry.get("year"),
            registry_authors=list(verdict.registry.get("authors") or [])[:8],
            file_title_text=record.file_title_text,
            title_method=record.title_method,
            title_similarity=verdict.title_similarity,
            title_ratio=verdict.title_ratio,
            title_containment=verdict.title_containment,
            confidence=verdict.confidence,
            filename_similarity=verdict.filename_similarity,
            identity=verdict.identity,
            conflict_kind=verdict.conflict_kind,
            detail=verdict.detail,
            needs_review=verdict.needs_review,
            servable=verdict.servable,
            matched_candidate=verdict.matched_candidate,
            vor_doi=verdict.registry.get("vor_doi", ""),
        )
        if path == "query" and verdict.identity == "verified":
            row.verified_via = "crossref_query"
        row.work_id = _work_id(row)
        rows.append(row)
    return rows


def _work_id(row: Row) -> str:
    """Stable grouping key for the work a file holds.

    A DOI identifies a work exactly, so it is preferred wherever one was
    established. Files whose title resolved to a record inherit that record's DOI
    even though their own masthead carried none. Files with neither fall back to a
    title fingerprint, and files with no usable title stand alone.
    """
    # A conflict's registry DOI is precisely the identifier that does *not* belong
    # to this file, so grouping it under that DOI would file a different paper's
    # content under the wrong work. Conflicts group by the title the file actually
    # carries instead.
    if row.identity == "conflict":
        fp = fingerprint(row.file_title_text or "")
        return f"title:{fp}" if fp else f"file:{row.slug}"

    # A preprint's version of record is the work's canonical identifier, so
    # preprint-text and published-text copies group as one work.
    doi = (row.vor_doi or row.registry_doi or row.asserted_doi or "").strip().lower()
    if doi and row.identity in ("verified", "ambiguous"):
        return f"doi:{doi}"
    title = row.file_title_text or row.registry_title
    fp = fingerprint(title) if title else ""
    if fp:
        return f"title:{fp}"
    return f"file:{row.slug}"


def assign_canonical(rows: list[Row]) -> None:
    """Mark the canonical copy of each work; set ``canonical_copy_of`` elsewhere."""
    groups: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        groups[row.work_id].append(row)

    for members in groups.values():
        if len(members) == 1:
            members[0].canonical_copy_of = None
            continue
        members.sort(
            key=lambda r: (
                _IDENTITY_RANK.get(r.identity, 9),
                -r.size_bytes,
                r.file,
            )
        )
        canonical = members[0]
        canonical.canonical_copy_of = None
        for member in members[1:]:
            member.canonical_copy_of = canonical.file


def summarise(rows: list[Row], records: list[ProbeRecord], cache: ResolutionCache) -> dict:
    """Coverage and provenance statistics for the manifest header."""
    identity = Counter(r.identity for r in rows)
    via = Counter(r.verified_via for r in rows if r.identity == "verified")
    source = Counter(r.asserted_doi_source for r in rows)
    kinds = Counter(r.conflict_kind for r in rows if r.conflict_kind)
    works = len({r.work_id for r in rows})
    duplicates = sum(1 for r in rows if r.canonical_copy_of)

    with_doi = sum(1 for r in rows if r.asserted_doi)
    cache_usable = sum(
        1 for r in rows if r.asserted_doi and ResolutionCache.is_usable(cache.get(r.asserted_doi))
    )
    cache_notfound = sum(1 for r in rows if r.asserted_doi and (cache.get(r.asserted_doi) or {}).get("notfound"))

    sims = sorted(r.title_similarity for r in rows if r.title_similarity is not None)
    buckets = Counter()
    for value in sims:
        if value < 0.3:
            buckets["<0.30"] += 1
        elif value < 0.5:
            buckets["0.30-0.50"] += 1
        elif value < 0.7:
            buckets["0.50-0.70"] += 1
        elif value < 0.85:
            buckets["0.70-0.85"] += 1
        elif value < 0.95:
            buckets["0.85-0.95"] += 1
        else:
            buckets[">=0.95"] += 1

    confidence = Counter(r.confidence for r in rows if r.identity == "verified")

    return {
        "files": len(rows),
        "verified_confidence": dict(confidence),
        "works_after_grouping": works,
        "non_canonical_copies": duplicates,
        "identity": dict(identity),
        "servable": sum(1 for r in rows if r.servable),
        "not_servable": sum(1 for r in rows if not r.servable),
        "verified_via": dict(via),
        "asserted_doi_by_source": dict(source),
        "review_reasons": dict(kinds),
        "files_with_asserted_doi": with_doi,
        "asserted_doi_usable_from_cache": cache_usable,
        "asserted_doi_cached_notfound": cache_notfound,
        "cache_hit_rate_of_doi_files": round(cache_usable / with_doi, 4) if with_doi else 0.0,
        "title_similarity_histogram": {k: buckets[k] for k in ["<0.30", "0.30-0.50", "0.50-0.70", "0.70-0.85", "0.85-0.95", ">=0.95"] if buckets[k]},
        "probe_files": len(records),
    }


def build_manifest(
    records: list[ProbeRecord],
    cache: ResolutionCache,
    out_path: Path = MANIFEST_PATH,
    corpus_root: Path = PAPERS_DIR,
) -> dict:
    """Stage 4: adjudicate, group, and write the fail-closed manifest."""
    rows = build_rows(records, cache)
    assign_canonical(rows)

    from . import PIPELINE_VERSION

    manifest = {
        "pipeline_version": PIPELINE_VERSION,
        "corpus_root": str(corpus_root),
        "policy": {
            "servable_identity": ["verified"],
            "refused_identity": ["conflict", "ambiguous", "unverified"],
            "note": (
                "Retrieval must not serve a document whose identity is not verified. "
                "A conflict is a positive finding that the file is not the work its DOI "
                "or name asserts; ambiguous and unverified mean the claim could not be "
                "settled from the text available."
            ),
        },
        "summary": summarise(rows, records, cache),
        "files": {row.file: row.as_dict() for row in rows},
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, out_path)
    return manifest


class IdentityGate:
    """Fail-closed lookup consulted by retrieval before serving a document.

    Loaded from the manifest, it answers one question: may this corpus file be
    served as an authoritative copy of the work it appears to be?
    """

    def __init__(self, manifest: dict, strict: bool = True):
        self.strict = strict
        self._files: dict[str, dict] = manifest.get("files", {})
        self._by_suffix: dict[str, str] = {Path(name).name: name for name in self._files}

    def _entry(self, path: str) -> dict | None:
        key = path
        if key not in self._files:
            name = Path(path).name
            key = self._by_suffix.get(name, "")
        return self._files.get(key) if key else None

    def is_servable(self, path: str) -> bool:
        """True only when the manifest confirms what the file is.

        A file absent from the manifest is treated as not servable in strict mode:
        an unknown document has not been checked, and failing open would let the
        next un-vetted ingestion reintroduce the problem this pipeline exists to
        stop.
        """
        entry = self._entry(path)
        if entry is None:
            return not self.strict
        return bool(entry.get("servable"))

    def reason(self, path: str) -> str:
        entry = self._entry(path)
        if entry is None:
            return "file is not covered by the identity manifest"
        if entry.get("servable"):
            return f"verified via {entry.get('verified_via', 'unknown')}"
        kind = entry.get("conflict_kind") or entry.get("identity")
        return f"{entry.get('identity')} ({kind}): {entry.get('detail', '')}"

    def filter_paths(self, paths: list[str]) -> list[str]:
        """Drop every path retrieval must not serve."""
        return [p for p in paths if self.is_servable(p)]


def load_gate(path: Path = MANIFEST_PATH, strict: bool = True) -> IdentityGate:
    """Load the published manifest as a retrieval gate."""
    if not path.exists():
        raise FileNotFoundError(
            f"identity manifest missing: {path} (run: python3 -m corpus_identity build)"
        )
    return IdentityGate(json.loads(path.read_text(encoding="utf-8")), strict=strict)
