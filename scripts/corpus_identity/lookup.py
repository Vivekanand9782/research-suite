#!/usr/bin/env python3
"""Single-PDF identity resolution - the consumer ``pdf_title.py`` was built for.

Given one source PDF, answer "which work is this": extract ranked title
candidates and printed DOIs from the title pages, resolve the DOI against the
local cache -> Crossref -> (for preprints) OpenAlex, and adjudicate the result
with the same ``judge()`` the corpus manifest uses.

Two cases need more than Crossref:

* A PDF that prints only a *preprint* DOI whose version of record carries a
  different DOI. Crossref does not link them; OpenAlex merges them, so
  ``api.openalex.org/works/doi:<preprint>`` names the published DOI. The upgrade
  is applied only when the merged work provably contains the preprint DOI (its
  ``locations`` list) and its title is not unrelated to the page's - the title
  legitimately differs between preprint and reprint, so the check is a sanity
  floor, not the confirmation threshold.
* A preprint DOI Crossref does not register (the newer bioRxiv prefix). OpenAlex
  indexes it, so it serves as the record of last resort.

A PDF with no printed DOI falls back to ``query.bibliographic`` on its best
title candidates - the same path stage 3 uses for DOI-less corpus files.

The module stays synchronous on purpose: a lookup spends a handful of requests,
and the measured constraint is a global pace, not concurrency. Cache writes go
through ``ResolutionCache`` so a DOI resolved once is never re-fetched.
"""
from __future__ import annotations

import urllib.parse
from pathlib import Path

from .paths import CROSSREF_CACHE, LABEL_CACHE
from .resolve import (
    CONFIRM_THRESHOLD,
    CROSSREF_API,
    SELECT_FIELDS,
    ResolutionCache,
    _fetch_json,
    _parse_work,
    judge,
    normalise_record,
    openalex_vor_doi,
    openalex_work,
    query_key,
    resolve_doi_record,
)
from .titles import TitleCandidate, title_match_metrics, title_similarity

# Sanity floor for the version-of-record upgrade, on token containment. The
# merged work's title is a legitimate rewrite of the preprint's, and character
# ratio cannot separate a rewrite from a different paper (measured: a genuine
# T06 rewrite ratios 0.358-0.571, an unrelated paper 0.375). Containment can:
# the rewrites contain 0.43-1.0 of the shared vocabulary, the unrelated paper
# 0.20. This is a guard against a wrong merge, not an identity proof: the proof
# is the preprint DOI appearing in the merged work's ``locations``.
VOR_MIN_TITLE_CONTAINMENT = 0.30


def vor_doi_for(
    preprint_doi: str,
    work: dict | None,
    candidates: list[TitleCandidate],
) -> str:
    """The version-of-record DOI a printed preprint upgrades to, or ``""``.

    Merge proof is ``openalex_vor_doi``: the queried DOI inside the work's
    ``locations`` and a canonical DOI different from it. On top of that this
    applies one sanity floor: when the merged title is wholly unrelated to every
    title candidate on the page, the upgrade is refused. The floor is
    deliberately low because a reprint legitimately rewrites the title.
    """
    vor = openalex_vor_doi(work, preprint_doi)
    if not vor:
        return ""
    title = (work.get("title") or "").strip()
    if title:
        best = None
        for cand in candidates:
            _, containment = title_match_metrics(cand.text, title)
            if containment is not None and (best is None or containment > best):
                best = containment
        if best is not None and best < VOR_MIN_TITLE_CONTAINMENT:
            return ""
    return vor


def _confirm_search_hit(cand_text: str, record: dict) -> bool:
    """Whether a title-search hit confirms the queried page candidate.

    ``title_similarity`` alone saturates to 1.0 when a glued body-paragraph
    candidate contains a record's vocabulary (measured: an arXiv intro line
    confirmed a Springer chapter at containment 1.0, ratio 0.79). Confirmation
    needs a strong character match, or the truncated-title shape where the
    smaller normalised string is the larger's literal prefix.
    """
    from .titles import normalize

    title = record.get("title") or ""
    score = title_similarity(cand_text, title)
    if score is None or score < CONFIRM_THRESHOLD:
        return False
    ratio, _ = title_match_metrics(cand_text, title)
    # Near-miss titles are the classic bibliographic-search hazard: a query on a
    # famous title returns commentary like "Is Attention All You Need?" whose
    # ratio clears 0.80 but not the strong band.
    if ratio is not None and ratio >= 0.92:
        return True
    # Truncated/glued-title rescue: the smaller ordered content-token sequence
    # must be the larger's literal prefix. A paragraph sharing the record's
    # vocabulary out of order (the Springer-chapter swallow) fails this.
    from .titles import content_tokens

    ta, tb = content_tokens(cand_text), content_tokens(title)
    if len(ta) < 3 or len(tb) < 3:
        return False
    seq_a = [t for t in normalize(cand_text).split() if t in ta]
    seq_b = [t for t in normalize(title).split() if t in tb]
    small, large = (seq_a, seq_b) if len(seq_a) <= len(seq_b) else (seq_b, seq_a)
    return bool(small) and large[: len(small)] == small


def _query_title(query: str, cache: ResolutionCache) -> dict | None:
    """Crossref bibliographic search for one title; returns the best record."""
    key = query_key(query)
    cached = cache.get(key)
    if cached and cached.get("title"):
        return cached
    url = (
        f"{CROSSREF_API}/works?query.bibliographic={urllib.parse.quote(query[:240])}"
        f"&rows=5&select={SELECT_FIELDS}"
    )
    payload = _fetch_json(url)
    if not payload or payload.get("__notfound__"):
        return None
    items = ((payload.get("message") or {}).get("items")) or []
    # Secondary records (ChemInform abstracts, Faculty Opinions recommendations)
    # carry the work's title verbatim and outrank it; try primary records first.
    from .resolve import _is_secondary

    primary = [item for item in items if not _is_secondary(item)]
    secondary = [item for item in items if _is_secondary(item)]

    def _best(pool: list[dict]) -> tuple[dict | None, float]:
        best, best_score = None, 0.0
        for item in pool:
            record = _parse_work(item)
            score = title_similarity(query, record["title"])
            if score is not None and score > best_score:
                best, best_score = record, score
        return best, best_score

    best, best_score = _best(primary)
    if best is None:
        best, best_score = _best(secondary)
    if best is None:
        return None
    record = normalise_record(best)
    record["match_score"] = round(best_score, 4)
    cache.put(key, record)
    cache.flush()
    return record


def resolve_pdf(path: str | Path, cache: ResolutionCache | None = None) -> dict:
    """Resolve one source PDF to the work it is.

    Returns a dict shaped for the lookup testkit scorer - ``file``, ``doi``,
    ``title``, ``tier``, ``confidence`` - plus the adjudication trail (``identity``,
    ``printed_doi``, ``registry``, ``detail``) for audit.
    """
    import pymupdf

    from .pdf_title import (
        choose_doi,
        extract_dois,
        extract_title_candidates,
        is_preprint_doi,
        read_identity_pages,
    )

    path = Path(path)
    cache = cache or ResolutionCache(inputs=(LABEL_CACHE, CROSSREF_CACHE), output=CROSSREF_CACHE)
    out = {
        "file": path.name,
        "doi": "",
        "title": "",
        "tier": "unresolved",
        "confidence": 0.0,
        "identity": "unverified",
        "printed_doi": "",
        "upgraded_from": "",
        "registry": {},
        "detail": "",
    }

    try:
        doc = pymupdf.open(str(path))
    except Exception as exc:
        out["detail"] = f"pdf unreadable: {exc}"
        return out
    try:
        geometries = read_identity_pages(doc)
        candidates = extract_title_candidates(geometries)
        dois = extract_dois(geometries, doc=doc)
    finally:
        doc.close()

    printed_doi, printed_is_preprint = choose_doi(dois)
    out["printed_doi"] = printed_doi
    slug = path.stem

    registry = None
    final_doi = ""
    via = ""

    printed_registry = None
    if printed_doi:
        registry, via = resolve_doi_record(printed_doi, cache)
        printed_registry = registry
        if printed_is_preprint:
            vor = vor_doi_for(printed_doi, openalex_work(printed_doi), candidates)
            if vor:
                vor_registry, vor_via = resolve_doi_record(vor, cache)
                if ResolutionCache.is_usable(vor_registry):
                    registry, final_doi = vor_registry, vor
                    via, out["upgraded_from"] = vor_via, printed_doi
                    out["tier"] = "vor_upgrade"
        if not final_doi and ResolutionCache.is_usable(registry):
            final_doi = printed_doi.lower()
            out["tier"] = "printed_doi"

    if not ResolutionCache.is_usable(registry):
        # No usable DOI path: query Crossref with the best title candidates.
        # High-plausibility candidates first, then low — the size-band sweep can
        # rank a body-paragraph line above a short real title (measured: an
        # arXiv intro line outranked "Attention Is All You Need").
        ordered = [c for c in candidates if c.plausibility == "high"] + [
            c for c in candidates if c.plausibility != "high"
        ]
        from .titles import normalize

        tried = 0
        seen_prefixes: set[str] = set()
        for cand in ordered:
            if len(cand.text.split()) < 3:
                continue
            # Band-prefix variants of one run burn tries without new evidence.
            prefix = normalize(cand.text)[:40]
            if prefix and prefix in seen_prefixes:
                continue
            seen_prefixes.add(prefix)
            tried += 1
            if tried > 10:
                break
            hit = _query_title(cand.text, cache)
            if not hit:
                continue
            if _confirm_search_hit(cand.text, hit):
                registry, final_doi, via = hit, (hit.get("doi") or "").lower(), "crossref_query"
                out["tier"] = "title_search"
                break

    verdict = judge(candidates, registry or {}, slug=slug)
    if verdict.identity != "verified" and out["tier"] == "vor_upgrade" and printed_registry:
        # The published reprint legitimately rewrote its title, so the page may
        # fail against the version-of-record record while being verifiably the
        # preprint text. Confirming against the preprint record proves the work;
        # the DOI upgrade itself already carries locations-membership proof.
        pre = judge(candidates, printed_registry, slug=slug)
        if pre.identity == "verified":
            verdict.identity = "verified"
            verdict.confidence = pre.confidence
            verdict.detail = (
                f"page confirms the preprint record; DOI upgraded to version "
                f"of record {final_doi}"
            )
    out["identity"] = verdict.identity
    out["registry"] = verdict.registry
    out["detail"] = verdict.detail
    out["title_similarity"] = verdict.title_similarity

    if verdict.identity == "verified" and final_doi:
        out["doi"] = final_doi
        out["title"] = verdict.registry.get("title") or ""
        out["confidence"] = 0.95 if verdict.confidence == "high" else 0.75
    elif verdict.identity == "verified":
        out["title"] = verdict.registry.get("title") or ""
        out["confidence"] = 0.5
    elif final_doi and ResolutionCache.is_usable(registry):
        # Registry resolved but judge could not confirm the page against it -
        # still report the resolved DOI; the scorer needs it and ``identity``
        # carries the caveat.
        out["doi"] = final_doi
        out["title"] = verdict.registry.get("title") or (candidates[0].text if candidates else "")
        out["confidence"] = 0.4
    else:
        out["title"] = candidates[0].text if candidates else ""
        out["confidence"] = 0.1
    return out


def resolve_paths(paths: list[Path]) -> list[dict]:
    """Resolve several PDFs, sharing one cache across the batch."""
    cache = ResolutionCache(inputs=(LABEL_CACHE, CROSSREF_CACHE), output=CROSSREF_CACHE)
    return [resolve_pdf(path, cache=cache) for path in paths]


def _iter_pdf_inputs(inputs: list[str]) -> list[Path]:
    """Expand directories into their sorted PDF members."""
    found: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            found.extend(sorted(p.glob("*.pdf")))
        elif p.is_file():
            found.append(p)
    return found
