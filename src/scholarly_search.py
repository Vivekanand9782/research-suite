"""Reliable scholarly keyword search without Google Scholar scraping.

OpenAlex is the primary index. Crossref fills results when OpenAlex is
unavailable or returns too few records. Both are legitimate public scholarly
APIs and return structured identifiers suitable for Inciteful expansion and
PDF resolution.
"""

from __future__ import annotations

import html
import os
import re
import threading
import time
from typing import Any

import requests

import config

_OPENALEX_URL = "https://api.openalex.org/works"
_CROSSREF_URL = "https://api.crossref.org/works"
_SESSION_LOCAL = threading.local()
_OPENALEX_KEY_LOCK = threading.Lock()
_RATE_LOCK = threading.Lock()
# Per-key pacing: bucket (api_key, or "" for the keyless pool) -> monotonic
# time at which the next request on that bucket may start. Reservation-based so
# the sleep happens outside the lock and distinct keys pace concurrently.
_OPENALEX_NEXT_AVAILABLE: dict[str, float] = {}


def _initial_key_index() -> int:
    raw = os.environ.get("OPENALEX_KEY_OFFSET") or os.environ.get(
        "GENERAL_COMPUTE_KEY_OFFSET"
    )
    try:
        return max(0, int(raw)) if raw is not None else 0
    except ValueError:
        return 0


_OPENALEX_KEY_INDEX = _initial_key_index()


def _session() -> requests.Session:
    session = getattr(_SESSION_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=10,
            pool_maxsize=10,
            max_retries=1,
        )
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        _SESSION_LOCAL.session = session
    return session


def _configured_openalex_keys() -> list[str]:
    raw = os.environ.get("OPENALEX_API_KEYS") or os.environ.get(
        "OPENALEX_API_KEY", ""
    )
    if raw:
        return [part.strip() for part in raw.replace(",", " ").split() if part.strip()]
    return list(getattr(config, "OPENALEX_API_KEYS", []) or [])


def _next_openalex_key() -> str:
    global _OPENALEX_KEY_INDEX
    keys = _configured_openalex_keys()
    if not keys:
        return ""
    with _OPENALEX_KEY_LOCK:
        key = keys[_OPENALEX_KEY_INDEX % len(keys)]
        _OPENALEX_KEY_INDEX += 1
    return key


def _openalex_interval() -> float:
    try:
        return max(0.0, float(os.environ.get("OPENALEX_MIN_INTERVAL", "0.75")))
    except ValueError:
        return 0.75


def _reserve_openalex_slot(bucket: str, interval: float) -> float:
    """Reserve the next pacing slot for ``bucket`` and return the wait needed.

    The reservation is done under the lock; the returned sleep is performed by
    the caller *after* releasing it. Two requests on the same bucket serialize
    (the second reserves ``interval`` after the first); requests on different
    buckets are independent.
    """
    with _RATE_LOCK:
        now = time.monotonic()
        scheduled = max(now, _OPENALEX_NEXT_AVAILABLE.get(bucket, 0.0))
        _OPENALEX_NEXT_AVAILABLE[bucket] = scheduled + interval
        return scheduled - now


def _throttle_openalex(key: str | None = None) -> None:
    """Pace OpenAlex traffic without holding the lock during the sleep.

    Previously this slept *inside* ``_RATE_LOCK`` keyed on a single global
    timestamp, so every OpenAlex request serialized at one call per interval
    process-wide — additional OPENALEX_API_KEYS bought no throughput. Now the
    wait is reserved under the lock and slept after releasing it, per key: with
    N keys configured the buckets pace concurrently (~N× throughput), while the
    keyless pool keeps a single conservative interval. Matters more now that
    enrichment is OpenAlex-first.
    """
    sleep_for = _reserve_openalex_slot(key or "", _openalex_interval())
    if sleep_for > 0:
        time.sleep(sleep_for)


def _headers(email: str | None = None) -> dict[str, str]:
    if email is None:
        email = os.environ.get("DEFAULT_EMAIL") or getattr(config, "DEFAULT_EMAIL", "")
    identity = f"; mailto:{email}" if email else ""
    return {
        "User-Agent": f"PaperAgent/1.0 (scholarly literature discovery{identity})",
        "Accept": "application/json",
    }


def _retry_delay(response: requests.Response | None, attempt: int) -> float:
    if response is not None:
        raw = response.headers.get("Retry-After")
        if raw:
            try:
                return min(60.0, max(0.0, float(raw)))
            except ValueError:
                pass
    return min(30.0, float(2**attempt))


def _request_json(
    url: str,
    params: dict[str, Any],
    *,
    openalex: bool,
    max_retries: int = 4,
) -> dict[str, Any] | None:
    last_response: requests.Response | None = None
    for attempt in range(max(1, max_retries)):
        request_params = dict(params)
        if openalex:
            key = _next_openalex_key()
            _throttle_openalex(key)
            if key:
                request_params["api_key"] = key
        try:
            response = _session().get(
                url,
                params=request_params,
                headers=_headers(request_params.get("mailto")),
                timeout=30,
            )
            last_response = response
            if response.status_code == 200:
                payload = response.json()
                return payload if isinstance(payload, dict) else None
            if response.status_code == 404:
                return None
            if response.status_code not in (401, 403, 429) and response.status_code < 500:
                return None
        except (requests.RequestException, ValueError):
            response = None

        if attempt < max_retries - 1:
            time.sleep(_retry_delay(last_response, attempt))
    return None


def _normalise_doi(value: Any) -> str:
    doi = str(value or "").strip()
    doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi, flags=re.IGNORECASE)
    doi = re.sub(r"^doi:\s*", "", doi, flags=re.IGNORECASE)
    return doi.rstrip("./ ") if doi.lower().startswith("10.") else "N/A"


def _abstract_from_inverted_index(index: Any) -> str:
    if not isinstance(index, dict) or not index:
        return ""
    positions: list[tuple[int, str]] = []
    for word, raw_positions in index.items():
        if not isinstance(raw_positions, list):
            continue
        for position in raw_positions:
            if isinstance(position, int) and position >= 0:
                positions.append((position, str(word)))
    if not positions:
        return ""
    positions.sort(key=lambda item: item[0])
    return " ".join(word for _, word in positions)


def _openalex_record(work: dict[str, Any]) -> dict[str, Any] | None:
    title = str(work.get("display_name") or work.get("title") or "").strip()
    if not title:
        return None
    authors = []
    for authorship in work.get("authorships") or []:
        author = authorship.get("author") or {}
        name = str(author.get("display_name") or "").strip()
        if name:
            authors.append(name)

    primary = work.get("primary_location") or {}
    best_oa = work.get("best_oa_location") or {}
    source = primary.get("source") or {}
    pdf_link = str(best_oa.get("pdf_url") or primary.get("pdf_url") or "")
    return {
        "title": title,
        "authors": "; ".join(authors) if authors else "Unknown",
        "doi": _normalise_doi(work.get("doi")),
        "year": str(work.get("publication_year") or ""),
        "abstract": _abstract_from_inverted_index(work.get("abstract_inverted_index")),
        "venue": str(source.get("display_name") or ""),
        "journal": str(source.get("display_name") or ""),
        "citation_count": int(work.get("cited_by_count") or 0),
        "url": str(work.get("id") or ""),
        "pdf_link": pdf_link,
        "source": "openalex",
    }


def _sanitize_openalex_filter_query(query: str) -> str:
    """Sanitize query string for safe interpolation into OpenAlex filter parameters.

    OpenAlex filters use colons (key:value), commas (multiple filters), pipe (OR),
    and quotes for delimiter syntax. We replace these delimiter characters with
    spaces to avoid syntax errors when querying `filter=title_and_abstract.search:...`.
    """
    cleaned = re.sub(r'[:,"\'|]+', " ", str(query or ""))
    return re.sub(r"\s+", " ", cleaned).strip()


def _openalex_targeted_search_enabled() -> bool:
    env_val = os.environ.get("OPENALEX_TARGETED_SEARCH_ENABLED")
    if env_val is not None:
        return env_val.strip().lower() in ("1", "true", "yes", "on")
    return bool(getattr(config, "OPENALEX_TARGETED_SEARCH_ENABLED", True))


def search_openalex(
    query: str, max_results: int = 50, *, email: str | None = None
) -> list[dict[str, Any]]:
    """Search OpenAlex using two-tier targeted and broad retrieval.

    Tier 1 executes a high-precision `title_and_abstract.search` filter query.
    If Tier 1 yields fewer than `max_results` papers, Tier 2 executes a broad
    full-text `search=` query to top up candidates, deduplicating by DOI/title/ID
    while preserving Tier 1 rank order.
    """
    if not query.strip() or max_results <= 0:
        return []

    select_fields = (
        "id,doi,title,display_name,publication_year,authorships,"
        "primary_location,best_oa_location,abstract_inverted_index,cited_by_count"
    )
    if email is None:
        email = os.environ.get("DEFAULT_EMAIL") or getattr(config, "DEFAULT_EMAIL", "")
    per_page = min(200, max(max_results, 20))

    records: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _extract_records(payload: dict[str, Any] | None) -> list[dict[str, Any]]:
        extracted = []
        for work in (payload or {}).get("results") or []:
            if not isinstance(work, dict):
                continue
            rec = _openalex_record(work)
            if rec:
                extracted.append(rec)
        return extracted

    clean_filter_query = _sanitize_openalex_filter_query(query)
    targeted_enabled = _openalex_targeted_search_enabled()

    # Tier 1: Targeted title_and_abstract search
    if targeted_enabled and clean_filter_query:
        targeted_params: dict[str, Any] = {
            "filter": f"title_and_abstract.search:{clean_filter_query}",
            "per-page": per_page,
            "select": select_fields,
        }
        if email:
            targeted_params["mailto"] = email
        try:
            targeted_payload = _request_json(_OPENALEX_URL, targeted_params, openalex=True)
            for rec in _extract_records(targeted_payload):
                key = _dedup_key(rec)
                if key != "empty:" and key not in seen:
                    seen.add(key)
                    records.append(rec)
                if len(records) >= max_results:
                    break
        except Exception:
            # Gracefully continue to Tier 2 on targeted search failure
            pass

    # Tier 2: Broad search top-up
    if len(records) < max_results:
        broad_params: dict[str, Any] = {
            "search": query,
            "per-page": per_page,
            "select": select_fields,
        }
        if email:
            broad_params["mailto"] = email
        try:
            broad_payload = _request_json(_OPENALEX_URL, broad_params, openalex=True)
            for rec in _extract_records(broad_payload):
                key = _dedup_key(rec)
                if key != "empty:" and key not in seen:
                    seen.add(key)
                    records.append(rec)
                if len(records) >= max_results:
                    break
        except Exception:
            pass

    return records[:max_results]


def _crossref_year(item: dict[str, Any]) -> str:
    for key in ("published-print", "published-online", "published", "issued"):
        parts = (item.get(key) or {}).get("date-parts") or []
        if parts and parts[0]:
            return str(parts[0][0])
    return ""


def _plain_abstract(value: Any) -> str:
    text = re.sub(r"<[^>]+>", " ", str(value or ""))
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def _crossref_record(item: dict[str, Any]) -> dict[str, Any] | None:
    raw_title = item.get("title") or []
    title = str(raw_title[0] if isinstance(raw_title, list) and raw_title else raw_title).strip()
    if not title:
        return None
    authors = []
    for author in item.get("author") or []:
        name = " ".join(
            part for part in (str(author.get("given") or "").strip(), str(author.get("family") or "").strip())
            if part
        )
        if name:
            authors.append(name)
    container = item.get("container-title") or []
    venue = str(container[0] if isinstance(container, list) and container else container)
    pdf_link = ""
    for link in item.get("link") or []:
        content_type = str(link.get("content-type") or "").lower()
        if "pdf" in content_type:
            pdf_link = str(link.get("URL") or "")
            break
    return {
        "title": title,
        "authors": "; ".join(authors) if authors else "Unknown",
        "doi": _normalise_doi(item.get("DOI")),
        "year": _crossref_year(item),
        "abstract": _plain_abstract(item.get("abstract")),
        "venue": venue,
        "journal": venue,
        "citation_count": int(item.get("is-referenced-by-count") or 0),
        "url": str(item.get("URL") or ""),
        "pdf_link": pdf_link,
        "source": "crossref",
    }


def search_crossref(
    query: str, max_results: int = 50, *, email: str | None = None
) -> list[dict[str, Any]]:
    if not query.strip() or max_results <= 0:
        return []
    params: dict[str, Any] = {
        "query.bibliographic": query,
        "rows": min(100, max_results),
    }
    if email is None:
        email = os.environ.get("DEFAULT_EMAIL") or getattr(config, "DEFAULT_EMAIL", "")
    if email:
        params["mailto"] = email
    payload = _request_json(_CROSSREF_URL, params, openalex=False)
    items = ((payload or {}).get("message") or {}).get("items") or []
    records = []
    for item in items:
        if not isinstance(item, dict):
            continue
        record = _crossref_record(item)
        if record:
            records.append(record)
    return records[:max_results]


def _dedup_key(record: dict[str, Any]) -> str:
    doi = _normalise_doi(record.get("doi"))
    if doi != "N/A":
        return f"doi:{doi.lower()}"
    title = re.sub(r"[^a-z0-9]+", " ", str(record.get("title") or "").lower()).strip()
    if title:
        return f"title:{title}"
    url = str(record.get("url") or "").strip().lower()
    if url:
        return f"url:{url}"
    return "empty:"


def search_scholarly(
    query: str, max_results: int = 50, *, email: str | None = None
) -> list[dict[str, Any]]:
    """Search OpenAlex (targeted + broad), filling from Crossref when primary results are sparse."""
    contact_options = {"email": email} if email is not None else {}
    primary = search_openalex(query, max_results=max_results, **contact_options)
    records = list(primary)
    minimum_primary = min(max_results, 15)
    if len(primary) < minimum_primary:
        records.extend(search_crossref(query, max_results=max_results, **contact_options))

    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in records:
        key = _dedup_key(record)
        if key == "empty:" or key == "title:" or key in seen:
            continue
        seen.add(key)
        merged.append(record)
        if len(merged) >= max_results:
            break
    return merged
