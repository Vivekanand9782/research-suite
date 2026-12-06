#!/usr/bin/env python3
"""Stages 2 and 3 - adjudicate each file's identity claim.

Stage 2 is pure dictionary lookup: a DOI printed in a file's masthead that is
already in the local resolution cache costs nothing to confirm, and its
canonical title can be compared against the file's own title immediately.

Stage 3 spends the network only on claims stage 2 could not settle. Work is
deduplicated before any request is issued: duplicate papers are common in this
corpus, so thousands of files collapse to a much smaller set of DOIs and title
queries. Requests are concurrent (the work is I/O-bound) and carry a ``mailto``
in the User-Agent, which places them in Crossref's polite pool.

Verdicts are asymmetric. Confirmation accepts any title candidate that matches
the registry title. Condemnation requires a candidate that actually reads like
an article title, because a file whose title page could not be extracted at all
is *unadjudicated*, not wrong.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from .paths import CROSSREF_CACHE, LABEL_CACHE, RESOLUTION_PATH, user_agent
from .titles import (
    TitleCandidate,
    clean_registry_title,
    filename_title_from_slug,
    match_title,
    title_match_metrics,
    title_similarity,
)

# Registry title similarity at or above this confirms the file holds that work.
CONFIRM_THRESHOLD = 0.80
# Below this, a plausible body title contradicts the registry title.
CONFLICT_THRESHOLD = 0.45
# Publication-year disagreement tolerated between a file and its registry record
# (online-first versus issue year is the same paper).
YEAR_TOLERANCE = 2

CROSSREF_API = "https://api.crossref.org"
SELECT_FIELDS = "DOI,title,author,issued,container-title,relation,type"
QUERY_PREFIX = "q::"


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #
def _empty_record(doi: str = "") -> dict:
    return {"doi": doi, "title": "", "journal": "", "year": None, "authors": [], "notfound": False}


def normalise_record(payload: dict | None, doi: str = "") -> dict:
    """Coerce a cache payload into the internal record shape."""
    payload = payload or {}
    year = payload.get("year")
    try:
        year = int(year) if year is not None else None
    except (TypeError, ValueError):
        year = None
    return {
        "doi": payload.get("doi") or doi,
        "title": payload.get("title") or "",
        "journal": payload.get("journal") or "",
        "year": year,
        "authors": payload.get("authors") or [],
        "notfound": bool(payload.get("notfound")),
        "error": bool(payload.get("error")),
        "vor_doi": payload.get("vor_doi") or "",
        "preprint_doi": payload.get("preprint_doi") or "",
    }


class ResolutionCache:
    """Merged view of the curated label cache and this pipeline's own cache.

    Both files use the same ``DOI -> record`` schema, so the pipeline reads what
    an earlier run fetched and never re-pays for it. The curated cache is treated
    as read-only input; new resolutions are written to the pipeline's own file.
    """

    def __init__(self, inputs: tuple[Path, ...] = (LABEL_CACHE,), output: Path = CROSSREF_CACHE):
        self.output = output
        self.records: dict[str, dict] = {}
        for path in inputs:
            if not path.exists():
                continue
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict):
                for key, value in payload.items():
                    self.records[key] = normalise_record(value, key)
        self._new: dict[str, dict] = {}
        # Keys fetched or refreshed in this process. Lets the manifest distinguish
        # "confirmed from the local cache" from "confirmed by a live Crossref call".
        self.fresh_this_run: set[str] = set()

    def get(self, key: str) -> dict | None:
        return self.records.get(key)

    def put(self, key: str, record: dict) -> None:
        self.records[key] = record
        self._new[key] = record
        self.fresh_this_run.add(key)

    def flush(self) -> None:
        """Merge new records into the cache file under an advisory lock.

        The file is shared between a stage-3 resolver and side tools (``lookup``,
        ``vor_pass``). An unlocked read-modify-write loses writes made by another
        writer between this one's read and replace, so the merge is serialized on
        a sibling lock file rather than trusting callers to stay single-writer.
        """
        if not self._new:
            return
        self.output.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.output.with_suffix(self.output.suffix + ".lock")
        import fcntl

        with open(lock_path, "w") as lock_handle:
            fcntl.flock(lock_handle, fcntl.LOCK_EX)
            existing: dict[str, dict] = {}
            if self.output.exists():
                try:
                    existing = json.loads(self.output.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    existing = {}
            existing.update(self._new)
            tmp = self.output.with_suffix(self.output.suffix + ".tmp")
            tmp.write_text(json.dumps(existing, indent=1, sort_keys=True), encoding="utf-8")
            tmp.replace(self.output)
        self._new = {}

    @staticmethod
    def is_usable(record: dict | None) -> bool:
        """A cache entry settles a claim only when it carries a real title."""
        return bool(record and record.get("title") and not record.get("notfound") and not record.get("error"))


# --------------------------------------------------------------------------- #
# Verdict
# --------------------------------------------------------------------------- #
@dataclass
class Verdict:
    """Adjudication of one file's identity claim."""

    identity: str = "unverified"  # verified | conflict | ambiguous | unverified
    confidence: str = "none"  # high | provisional | none
    verified_via: str = "none"  # cache | crossref_doi | crossref_query | vor_upgrade | pdf_text_layer | none
    conflict_kind: str = ""  # doi_mismatch | file_title_differs_from_doi | registry_title_unusable | ""
    detail: str = ""
    needs_review: bool = False
    title_similarity: float | None = None
    title_ratio: float | None = None
    title_containment: float | None = None
    filename_similarity: float | None = None
    matched_candidate: str = ""
    matched_candidate_method: str = ""
    matched_candidate_plausibility: str = ""
    candidates_considered: int = 0
    registry: dict = field(default_factory=dict)

    @property
    def servable(self) -> bool:
        """Fail-closed: only a confirmed identity may be served to retrieval."""
        return self.identity == "verified"


def _registry_title_usable(title: str) -> bool:
    """Whether a registry title is informative enough to compare against.

    Some deposits carry a section label or a figure caption in the title field.
    A file cannot be condemned for disagreeing with a title that names nothing.
    """
    if not title:
        return False
    cleaned = title.strip()
    if len(cleaned) < 12:
        return False
    if re.fullmatch(
        r"(?i)\s*(?:abstract|summary|introduction|front\s*matter|preface|index|title\s*page|contents)\s*",
        cleaned,
    ):
        return False
    if re.match(r"(?i)^\s*(?:fig(?:ure)?\.?|table|scheme|plate)\s*\d", cleaned):
        return False
    if re.match(r"(?i)^\s*supplement(?:ary|al)?\b", cleaned):
        return False
    return True


def _year_agrees(file_year: int | None, registry_year: int | None) -> bool:
    if not file_year or not registry_year:
        return True  # nothing to contradict
    return abs(int(file_year) - int(registry_year)) <= YEAR_TOLERANCE


def _best_similarity(candidates: list[TitleCandidate], target: str) -> float | None:
    best: float | None = None
    for cand in candidates:
        score = title_similarity(cand.text, target)
        if score is not None and (best is None or score > best):
            best = score
    return best


def judge(
    candidates: list[TitleCandidate],
    registry: dict,
    slug: str = "",
    slug_year: int | None = None,
    title_zone_lines: int = 30,
    allow_body_only_conflict: bool = False,
) -> Verdict:
    """Decide what a file is, given its title candidates and a registry record.

    Three independent statements of identity are in play: the record behind the
    DOI (``registry``), the text on the file's title page (``candidates``), and
    the filename. The rules are ordered so that every condemnation needs two
    sources to agree against the third:

    * title page says X, filename says X, DOI says Y      -> the DOI is wrong
    * filename says Y, DOI says Y, title page says X      -> the body is wrong
    * title page agrees with neither                      -> extraction failure,
      not a contradiction, so the file is quarantined rather than condemned
    """
    verdict = Verdict()
    registry_title = clean_registry_title((registry or {}).get("title") or "")
    journal = (registry or {}).get("journal") or ""
    verdict.registry = {
        "title": registry_title,
        "raw_title": (registry or {}).get("title") or "",
        "journal": journal,
        "year": (registry or {}).get("year"),
        "authors": (registry or {}).get("authors") or [],
        "doi": (registry or {}).get("doi") or "",
    }

    if not registry_title:
        verdict.identity = "unverified"
        verdict.detail = "no registry record with a title"
        return verdict

    if not _registry_title_usable(registry_title):
        verdict.identity = "ambiguous"
        verdict.conflict_kind = "registry_title_unusable"
        verdict.detail = f"registry title is not an article title: {registry_title[:60]!r}"
        verdict.needs_review = True
        return verdict

    if not candidates:
        verdict.identity = "unverified"
        verdict.detail = "no title text found on the file's title page"
        return verdict

    match = match_title(candidates, registry_title, journal)
    verdict.candidates_considered = match.considered
    verdict.title_similarity = round(match.score, 4) if match.score is not None else None

    if match.score is None:
        verdict.identity = "ambiguous"
        verdict.detail = "title script mismatch; text comparison is not meaningful"
        verdict.needs_review = True
        return verdict

    if match.candidate is not None:
        verdict.matched_candidate = match.candidate.text
        verdict.matched_candidate_method = match.candidate.method
        verdict.matched_candidate_plausibility = match.candidate.plausibility

    # 1. The registry identity is corroborated by the file's own title page.
    if match.score >= CONFIRM_THRESHOLD:
        verdict.identity = "verified"
        ratio, containment = title_match_metrics(match.candidate.text, registry_title) if match.candidate else (None, None)
        verdict.title_ratio = round(ratio, 4) if ratio is not None else None
        verdict.title_containment = round(containment, 4) if containment is not None else None
        # A confirmation that rests on shared vocabulary alone is possible for two
        # papers by the same authors on the same topic. Threshold tuning cannot
        # separate those without losing genuine matches (measured: rejecting the
        # 0.80-0.92 band would have discarded 7 correct files to catch 1 wrong
        # one), so the match is kept and its strength is reported instead.
        strong = ratio is not None and ratio >= 0.92 and (containment is None or containment >= 0.90)
        verdict.confidence = "high" if strong else "provisional"
        if not _year_agrees(slug_year, verdict.registry["year"]):
            verdict.detail = (
                f"title confirmed; filename year {slug_year} disagrees with registry year "
                f"{verdict.registry['year']}"
            )
            verdict.needs_review = True
        return verdict

    slug_title = filename_title_from_slug(slug)
    body_vs_filename = _best_similarity(candidates, slug_title) if slug_title else None
    verdict.filename_similarity = round(body_vs_filename, 4) if body_vs_filename is not None else None
    name_vs_registry = title_similarity(slug_title, registry_title) if slug_title else None

    # 2. The file's own title page and its filename agree with each other and
    #    disagree with the record behind the DOI: the DOI does not belong here.
    if body_vs_filename is not None and body_vs_filename >= CONFIRM_THRESHOLD and match.score < CONFLICT_THRESHOLD:
        verdict.identity = "conflict"
        verdict.conflict_kind = "doi_mismatch"
        verdict.detail = (
            "the title page agrees with the filename but not with the record behind the DOI"
        )
        verdict.needs_review = True
        return verdict

    # 3. Filename and DOI agree with each other; the title page contains another
    #    paper. Only title-zone, title-like text may support this, and every such
    #    candidate must disagree with the registry title.
    # Measured on this corpus, the body-only rule is unreliable: a title page whose
    # real title was not extracted at all is textually indistinguishable from a
    # title page carrying the wrong paper, and repository/figure furniture reads
    # convincingly like a title. It is therefore reported as a suspicion for
    # review rather than as a condemnation, unless explicitly enabled.
    zone = [c for c in candidates if c.plausibility == "high" and c.line_no < title_zone_lines]
    if zone and name_vs_registry is not None and name_vs_registry >= CONFIRM_THRESHOLD:
        best_zone = _best_similarity(zone, registry_title)
        if best_zone is not None and best_zone < CONFLICT_THRESHOLD:
            if allow_body_only_conflict:
                verdict.identity = "conflict"
                verdict.conflict_kind = "body_title_differs_from_doi"
                verdict.detail = (
                    "the filename and the DOI agree, but the title page carries a different article"
                )
                verdict.title_similarity = round(best_zone, 4)
                verdict.needs_review = True
                return verdict
            verdict.identity = "ambiguous"
            verdict.conflict_kind = "suspected_body_mismatch"
            verdict.detail = (
                "filename and DOI agree but no title-like text on the title page matches; "
                "either extraction failed or the body belongs to another paper"
            )
            verdict.title_similarity = round(best_zone, 4)
            verdict.needs_review = True
            return verdict

    if not zone:
        verdict.identity = "ambiguous"
        verdict.detail = "no title-like text on the title page; identity not adjudicable"
        verdict.needs_review = True
        return verdict

    verdict.identity = "ambiguous"
    verdict.detail = f"partial title agreement ({match.score:.2f}); neither confirmed nor contradicted"
    verdict.needs_review = True
    return verdict


# --------------------------------------------------------------------------- #
# Stage 3 - Crossref
# --------------------------------------------------------------------------- #
# Relations marking a record that is *about* another work rather than being it:
# post-publication reviews, recommendation entries, supplementary components and
# translations. Bibliographic search ranks them above the primary record because
# they carry the work's title verbatim, so they must be demoted, not trusted.
_SECONDARY_RELATIONS = {
    "is-review-of",
    "is-component-of",
    "is-supplement-to",
    "is-translation-of",
    "is-manuscript-of",
}

# Venue/agent-prefixed wrapper titles ("ChemInform Abstract: <title>", "Faculty
# Opinions recommendation of <title>"). The leading proper noun is required: a
# real paper legitimately titled "Review of nitrogen fixation" carries no such
# prefix and must not be demoted.
_SECONDARY_TITLE = re.compile(
    r"(?i)^\s*[A-Z][\w.&'’()-]{1,40}(?:\s+[A-Z][\w.&'’()-]{1,40}){0,3}\s+"
    r"(?:abstract|recommendation|reviews?|comment(?:ary)?|news|correction|"
    r"reply|erratum|highlights?|perspective)\s*(?:of|on|to|:|-)\s+"
)


def _is_secondary(item: dict) -> bool:
    """Whether a Crossref search hit is a secondary record about another work."""
    relations = set((item.get("relation") or {}).keys())
    if relations & _SECONDARY_RELATIONS:
        return True
    titles = item.get("title") or []
    title = titles[0] if isinstance(titles, list) and titles else str(titles or "")
    return bool(_SECONDARY_TITLE.match(title))


def _parse_openalex(work: dict) -> dict:
    """Flatten an OpenAlex work into the shared record shape."""
    doi = (work.get("doi") or "")
    for prefix in ("https://doi.org/", "http://doi.org/", "doi.org/"):
        if doi.lower().startswith(prefix):
            doi = doi[len(prefix):]
    source = ((work.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
    authors = []
    for authorship in work.get("authorships") or []:
        name = (authorship.get("author") or {}).get("display_name") or ""
        if name:
            authors.append(name)
    return {
        "doi": doi.lower(),
        "title": work.get("title") or "",
        "journal": source,
        "year": work.get("publication_year"),
        "authors": authors,
        "notfound": False,
    }


def openalex_vor_doi(work: dict | None, queried_doi: str) -> str:
    """The version-of-record DOI an OpenAlex work merges to, or ``""``.

    A merge is proven by the queried DOI appearing in the work's ``locations``
    list; a work naming a different DOI without carrying the queried one is a
    different entity, not a merge. The title is deliberately not checked here:
    the file's own title page re-confirms the link through ``judge()`` before it
    may change a verdict, so a bad link can never wrongly verify a file.
    """
    if not work:
        return ""
    vor = _parse_openalex(work).get("doi") or ""
    queried = queried_doi.strip().lower()
    if not vor or vor == queried:
        return ""
    for loc in work.get("locations") or []:
        for field in ("doi", "landing_page_url", "pdf_url"):
            if queried and queried in (loc.get(field) or "").lower():
                return vor
    for value in (work.get("ids") or {}).values():
        if queried and queried in str(value).lower():
            return vor
    return ""


# --------------------------------------------------------------------------- #
# Synchronous fetch — the single-lookup and version-of-record paths
# --------------------------------------------------------------------------- #
OPENALEX_API = "https://api.openalex.org"

_REQUEST_GAP = 0.45  # seconds between HTTP calls; pacing, not concurrency
_last_call = 0.0


def _fetch_json(url: str, *, timeout: float = 30.0, max_retries: int = 4) -> dict | None:
    """GET one JSON payload, paced and retried; returns a sentinel on 404.

    A single lookup issues only a few requests, so this is a plain client with a
    global gap and bounded backoff rather than the stage-3 governor.
    """
    global _last_call
    headers = {"User-Agent": user_agent(), "Accept": "application/json"}
    with httpx.Client(headers=headers, timeout=timeout, follow_redirects=True) as client:
        for attempt in range(max_retries + 1):
            wait = _REQUEST_GAP - (time.monotonic() - _last_call)
            if wait > 0:
                time.sleep(wait)
            try:
                response = client.get(url)
            except httpx.HTTPError:
                _last_call = time.monotonic()
                time.sleep(min(10.0, 0.8 * (attempt + 1)))
                continue
            _last_call = time.monotonic()
            if response.status_code == 404:
                return {"__notfound__": True}
            if response.status_code == 429 or response.status_code >= 500:
                retry_after = response.headers.get("Retry-After")
                delay = 2.0 * (attempt + 1)
                if retry_after:
                    try:
                        delay = max(delay, float(retry_after))
                    except ValueError:
                        pass
                time.sleep(min(20.0, delay))
                continue
            if response.status_code >= 400:
                return None
            try:
                return response.json()
            except ValueError:
                return None
    return None


def openalex_work(doi: str) -> dict | None:
    """Fetch the OpenAlex work for a DOI, or None when OpenAlex does not know it."""
    url = f"{OPENALEX_API}/works/doi:{urllib.parse.quote(doi, safe='')}"
    payload = _fetch_json(url)
    if not payload or payload.get("__notfound__"):
        return None
    return payload


def resolve_doi_record(doi: str, cache: ResolutionCache) -> tuple[dict | None, str]:
    """Resolve a DOI to a registry record: cache -> Crossref -> OpenAlex."""
    key = doi.strip().lower()
    cached = cache.get(key)
    if ResolutionCache.is_usable(cached):
        return cached, "cache"
    if cached and cached.get("notfound"):
        # A settled Crossref negative still allows the OpenAlex path below when
        # the DOI is a preprint Crossref never registered.
        from .pdf_title import is_preprint_doi

        if not is_preprint_doi(key):
            return cached, "cache"
    else:
        url = f"{CROSSREF_API}/works/{urllib.parse.quote(key, safe='')}"
        payload = _fetch_json(url)
        if payload is not None and payload.get("__notfound__"):
            record = _empty_record(key)
            record["notfound"] = True
            cache.put(key, record)
            cache.flush()
        elif payload is not None and payload.get("message"):
            record = _parse_work(payload["message"])
            record["doi"] = record["doi"] or key
            cache.put(key, normalise_record(record, key))
            cache.flush()
            return cache.get(key), "crossref_doi"

    # Preprint DOIs are sometimes absent from Crossref; OpenAlex indexes them.
    from .pdf_title import is_preprint_doi

    if is_preprint_doi(key):
        work = openalex_work(key)
        if work:
            record = _parse_openalex(work)
            if record.get("title"):
                cache.put(key, normalise_record(record, key))
                cache.flush()
                return cache.get(key), "openalex"
    cached = cache.get(key)
    return (cached if ResolutionCache.is_usable(cached) else None), "none"


def vor_pass(records: list, cache: ResolutionCache) -> dict:
    """Link asserted preprint DOIs to their version of record.

    Runs after the Crossref stage. For every asserted DOI on a preprint prefix
    it asks OpenAlex for the merged work; when that work carries the queried DOI
    in its ``locations`` and names a different published DOI, the link is stored
    as ``vor_doi`` on the preprint's cache record and the published DOI itself is
    resolved into the cache. A preprint Crossref never registered gets its record
    from OpenAlex instead. ``judge()`` re-confirms the page before the link may
    change any verdict, so a wrong merge cannot verify a file.
    """
    from .pdf_title import is_preprint_doi

    preprints = sorted({
        r.asserted_doi.strip().lower()
        for r in records
        if r.asserted_doi and is_preprint_doi(r.asserted_doi)
    })
    stats = {"preprints": len(preprints), "linked": 0, "resolved": 0}
    for pre in preprints:
        cached = cache.get(pre)
        if cached and cached.get("vor_doi"):
            # Settled link - but the symmetric reverse entry may still be
            # missing (e.g. lost to a concurrent flush); re-settle it.
            vor = cached["vor_doi"]
            vrec = cache.get(vor)
            if ResolutionCache.is_usable(vrec) and not vrec.get("preprint_doi"):
                cache.put(vor, {**vrec, "preprint_doi": pre})
                stats["resolved"] += 1
            continue
        rec, _ = resolve_doi_record(pre, cache)
        if not ResolutionCache.is_usable(rec):
            continue
        vor = openalex_vor_doi(openalex_work(pre), pre)
        if not vor:
            continue
        cache.put(pre, {**rec, "vor_doi": vor})
        stats["linked"] += 1
        vor_rec, _ = resolve_doi_record(vor, cache)
        if ResolutionCache.is_usable(vor_rec):
            stats["resolved"] += 1
            # Symmetric link: a file asserting the published DOI may carry the
            # preprint text, and adjudicate needs the sibling to check it.
            cache.put(vor, {**vor_rec, "preprint_doi": pre})
    cache.flush()
    return stats


def _parse_work(message: dict) -> dict:
    """Flatten a Crossref work message into a cache record."""
    container = message.get("container-title") or []
    issued = (message.get("issued") or {}).get("date-parts") or [[None]]
    titles = message.get("title") or []
    authors = []
    for author in message.get("author") or []:
        name = " ".join(part for part in (author.get("family"), author.get("given")) if part).strip()
        if name:
            authors.append(name)
    return {
        "doi": (message.get("DOI") or "").lower(),
        "title": (titles[0] if titles else "") or "",
        "journal": (container[0] if container else "") or "",
        "year": issued[0][0] if issued and issued[0] else None,
        "authors": authors,
        "notfound": False,
    }


def query_key(title: str) -> str:
    """Deduplication key for a bibliographic title query."""
    from audit_corpus_labels import normalize

    return QUERY_PREFIX + normalize(title)


class RateGovernor:
    """Global request pacing for Crossref, tuned to the measured limit.

    Measured on this corpus from this IP: ~1 request/second sustains without
    throttling, ~2/second draws a 23% rejection rate, and 20/second (the obvious
    "20-30 in flight" setting) was rejected 97% of the time. Concurrency therefore
    buys nothing here; a global pace slightly under 1.5/second does.

    The pace adapts gently and asymmetrically. Repeated success nudges it down
    towards the floor; a throttled response pushes it up, but the ceiling is low
    enough that the pipeline cannot stall waiting for a rate it will never be
    granted. Individual rejections are absorbed by per-request backoff instead of
    by slowing the whole run.
    """

    FLOOR = 0.45
    CEILING = 2.0

    def __init__(self, interval: float = 0.75):
        self.interval = min(self.CEILING, max(self.FLOOR, interval))
        self._lock = asyncio.Lock()
        self._next_at = 0.0
        self._streak = 0
        self.throttled = 0
        self.served = 0

    async def wait_turn(self) -> None:
        async with self._lock:
            now = time.monotonic()
            delay = max(0.0, self._next_at - now)
            self._next_at = max(now, self._next_at) + self.interval
        if delay > 0:
            await asyncio.sleep(delay)

    def on_success(self) -> None:
        self.served += 1
        self._streak += 1
        if self._streak >= 25:
            self._streak = 0
            self.interval = max(self.FLOOR, self.interval * 0.98)

    def on_throttle(self) -> None:
        self.throttled += 1
        self._streak = 0
        self.interval = min(self.CEILING, self.interval * 1.15 + 0.05)


class CrossrefClient:
    """Concurrent, adaptively paced Crossref client for the residue of stage 2."""

    def __init__(
        self,
        concurrency: int = 3,
        min_interval: float = 0.75,
        timeout: float = 45.0,
        max_retries: int = 6,
        cache: ResolutionCache | None = None,
    ):
        self.concurrency = max(1, concurrency)
        self.timeout = timeout
        self.max_retries = max_retries
        self.cache = cache
        self.governor = RateGovernor(interval=min_interval)
        self.stats = {
            "doi_requests": 0,
            "query_requests": 0,
            "retries": 0,
            "failed": 0,
            "status": {},
        }

    async def _get(self, client: httpx.AsyncClient, url: str, sem: asyncio.Semaphore) -> dict | None:
        for attempt in range(self.max_retries + 1):
            await self.governor.wait_turn()
            async with sem:
                try:
                    response = await client.get(url)
                except httpx.HTTPError:
                    self.stats["failed"] += 1
                    self.stats["retries"] += 1
                    await asyncio.sleep(min(10.0, 0.8 * (attempt + 1)))
                    continue

            key = str(response.status_code)
            self.stats["status"][key] = self.stats["status"].get(key, 0) + 1

            if response.status_code == 404:
                return {"__notfound__": True}
            if response.status_code == 429:
                self.stats["retries"] += 1
                self.governor.on_throttle()
                retry_after = response.headers.get("Retry-After")
                delay = 2.0 * (attempt + 1)
                if retry_after:
                    try:
                        delay = max(delay, float(retry_after))
                    except ValueError:
                        pass
                await asyncio.sleep(min(20.0, delay))
                continue
            if response.status_code >= 500:
                self.stats["retries"] += 1
                await asyncio.sleep(min(20.0, 1.5 * (attempt + 1)))
                continue
            if response.status_code >= 400:
                return None
            self.governor.on_success()
            try:
                return response.json()
            except ValueError:
                return None
        self.stats["failed"] += 1
        return None

    async def _resolve_doi(self, client: httpx.AsyncClient, doi: str, sem: asyncio.Semaphore) -> dict:
        self.stats["doi_requests"] += 1
        # The single-work endpoint rejects `select` (HTTP 400); it returns the
        # full record, which carries every field this pipeline needs.
        url = f"{CROSSREF_API}/works/{urllib.parse.quote(doi, safe='')}"
        payload = await self._get(client, url, sem)
        if payload is None:
            return {"__error__": True}
        if payload.get("__notfound__"):
            record = _empty_record(doi)
            record["notfound"] = True
            return record
        message = payload.get("message") or {}
        if not message:
            return {"__error__": True}
        record = _parse_work(message)
        record["doi"] = record["doi"] or doi
        return record

    async def _search_title(self, client: httpx.AsyncClient, key: str, title: str, sem: asyncio.Semaphore) -> dict:
        self.stats["query_requests"] += 1
        query = urllib.parse.quote(title[:240])
        url = f"{CROSSREF_API}/works?query.bibliographic={query}&rows=3&select={SELECT_FIELDS}"
        payload = await self._get(client, url, sem)
        if payload is None:
            return {"__error__": True}
        items = ((payload.get("message") or {}).get("items")) or []
        # Secondary records (abstracting-journal entries, post-publication
        # reviews) carry the work's title verbatim and outrank the work itself,
        # so they are tried only after every primary record fails to match.
        primary = [item for item in items if not _is_secondary(item)]
        secondary = [item for item in items if _is_secondary(item)]

        def _best(pool: list[dict]) -> tuple[dict | None, float]:
            best, best_score = None, 0.0
            for item in pool:
                cand = _parse_work(item)
                score = title_similarity(title, cand["title"])
                if score is not None and score > best_score:
                    best, best_score = cand, score
            return best, best_score

        best, best_score = _best(primary)
        if best is None:
            best, best_score = _best(secondary)
        candidates = primary + secondary
        return {
            "doi": (best or {}).get("doi", ""),
            "title": (best or {}).get("title", ""),
            "journal": (best or {}).get("journal", ""),
            "year": (best or {}).get("year"),
            "authors": (best or {}).get("authors", []),
            "notfound": not candidates,
            "match_score": round(best_score, 4),
            "candidates": len(candidates),
        }

    async def run(
        self,
        dois: list[str],
        queries: dict[str, str],
        chunk_size: int = 50,
    ) -> tuple[dict[str, dict], dict[str, dict]]:
        """Resolve DOIs then title queries, checkpointing as results land.

        DOI lookups run first: they are the cheapest, highest-confidence requests,
        so an interrupted run still leaves the strongest evidence in the cache.
        """
        headers = {"User-Agent": user_agent(), "Accept": "application/json"}
        sem = asyncio.Semaphore(self.concurrency)
        # keepalive=0: pooled connections are drained at client close, and a
        # wedged drain is exactly what can park loop teardown in kevent.
        limits = httpx.Limits(max_connections=self.concurrency, max_keepalive_connections=0)
        doi_results: dict[str, dict] = {}
        query_results: dict[str, dict] = {}
        done = 0
        started = time.monotonic()

        async with httpx.AsyncClient(
            headers=headers, timeout=self.timeout, limits=limits, follow_redirects=True
        ) as client:
            for offset in range(0, len(dois), chunk_size):
                block = dois[offset : offset + chunk_size]
                results = await asyncio.gather(*(self._resolve_doi(client, d, sem) for d in block))
                for doi, record in zip(block, results):
                    doi_results[doi] = record
                    if not record.get("__error__"):
                        self._store(doi, record)
                done += len(block)
                self._flush()
                self._report(done, len(dois) + len(queries), started, "doi")

            items = list(queries.items())
            for offset in range(0, len(items), chunk_size):
                block = items[offset : offset + chunk_size]
                results = await asyncio.gather(
                    *(self._search_title(client, key, title, sem) for key, title in block)
                )
                for (key, _), record in zip(block, results):
                    query_results[key] = record
                    if not record.get("__error__"):
                        self._store(key, record)
                done += len(block)
                self._flush()
                self._report(done, len(dois) + len(queries), started, "query")

            self._flush()

        return doi_results, query_results

    def _store(self, key: str, record: dict) -> None:
        if self.cache is not None:
            self.cache.put(key, normalise_record(record, key if not key.startswith(QUERY_PREFIX) else ""))

    def _flush(self) -> None:
        if self.cache is not None:
            self.cache.flush()

    def _report(self, done: int, total: int, started: float, phase: str) -> None:
        if done % 50 and done != total:
            return
        elapsed = time.monotonic() - started
        rate = done / elapsed if elapsed > 0 else 0.0
        remaining = (total - done) / rate if rate > 0 else 0.0
        print(
            f"  stage 3    {done}/{total} ({phase}) {rate:.2f} req/s, interval "
            f"{self.governor.interval:.2f}s, 429s {self.governor.throttled}, "
            f"~{remaining/60:.1f} min left",
            flush=True,
        )


def run_stage3(
    cache: ResolutionCache,
    dois: list[str],
    queries: dict[str, str],
    concurrency: int = 4,
    min_interval: float = 0.7,
) -> tuple[dict[str, dict], dict[str, dict]]:
    """Synchronous entry point for the async Crossref stage.

    Uses ``run_until_complete`` rather than ``asyncio.run``: every record is
    flushed to the cache before ``run()`` returns, and ``asyncio.run``'s teardown
    (executor join + async-generator drain) was measured wedging the process in
    ``kevent`` after all work had completed. The loop is left unclosed; its
    daemon threads die with the process instead of being joined.
    """
    client = CrossrefClient(concurrency=concurrency, min_interval=min_interval, cache=cache)
    started = time.monotonic()
    loop = asyncio.new_event_loop()
    try:
        doi_results, query_results = loop.run_until_complete(client.run(dois, queries))
    finally:
        cache.flush()
    elapsed = time.monotonic() - started

    ok = sum(1 for r in doi_results.values() if not r.get("__error__"))
    ok_q = sum(1 for r in query_results.values() if not r.get("__error__"))
    print(
        f"stage 3    resolved {ok}/{len(doi_results)} DOIs and {ok_q}/{len(query_results)} title queries "
        f"in {elapsed/60:.1f} min ({client.stats['retries']} retries, "
        f"{client.stats['failed']} failed, status {client.stats['status']})"
    )
    return doi_results, query_results


def write_resolution_artefact(rows: list[dict], path: Path = RESOLUTION_PATH) -> None:
    """Persist the stage-3 network results as JSONL for auditability."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)
