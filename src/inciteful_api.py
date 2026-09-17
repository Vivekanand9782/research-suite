"""Inciteful API client.

Wraps the public graph endpoint at https://graph.incitefulmed.com/openalex
(and the legacy https://api.inciteful.xyz host) used by the
incitefulmed.com/academic/ and inciteful.xyz Vue front-ends.

Keyless. The host caches built graphs for 24h+, so repeated runs on the
same seed set are cheap. Concurrency is capped client-side.

Public surface (used by recommender.py):
  - IncitefulClient.get_paper(id)
  - IncitefulClient.get_papers(ids, condensed=True)
  - IncitefulClient.search_paper(title)
  - IncitefulClient.query_graph(ids, sql)        # multi-seed if len(ids) > 1
  - IncitefulClient.connector(from_id, to_id, extend=True)
  - sanitize_keyword_query(s)                    # for title_search() inputs
  - fetch_recommendations(seed_dois, channels=("similar",), limit_per_channel=50,
                          min_year=None, keyword_filter=None)

The query SQL templates live in inciteful_queries.sql, loaded at import time.

References (verified live 2026-05-26):
  - GET  /paper/{id}          → Paper{id, doi, authors, citing[], cited_by[], ...}
  - GET  /paper?ids[]=…       → Paper[]    (condensed=true returns just ids)
  - GET  /paper/search?q=…    → Paper[]    (title autosuggest)
  - POST /query/{id}          → row[]      body = SQL string
  - POST /query?ids[]=…       → row[]      body = SQL string  (multi-seed graph)
  - GET  /connector?from=&to= → PaperConnector
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from threading import Lock
try:
    import requests
    from requests.adapters import HTTPAdapter
except ImportError:
    requests = None
    HTTPAdapter = None
from typing import Iterable, List, Optional, Tuple

import config


class IncitefulRequestError(RuntimeError):
    """Raised when a graph channel has no trustworthy API response."""


class IncitefulSeedNotIndexed(IncitefulRequestError):
    """Raised when a syntactically valid seed is absent from Inciteful."""



# ---------------------------------------------------------------------------
# SQL template loading
# ---------------------------------------------------------------------------

_SQL_PATH = Path(__file__).with_name("inciteful_queries.sql")
_SQL_TEMPLATES: dict[str, str] = {}
_SQL_LOCK = Lock()


def _load_sql_templates() -> dict[str, str]:
    """Parse inciteful_queries.sql into {name: sql} on first call. Idempotent."""
    with _SQL_LOCK:
        if _SQL_TEMPLATES:
            return _SQL_TEMPLATES
        if not _SQL_PATH.exists():
            return _SQL_TEMPLATES
        text = _SQL_PATH.read_text(encoding="utf-8")
        # Split on lines starting with "-- @name:". Keep the name; everything
        # until the next @name marker (or EOF) is the template body.
        chunks = re.split(r"^--\s*@name\s*:\s*([\w\-]+)\s*$", text, flags=re.M)
        # re.split with one capturing group yields: [pre, name1, body1, name2, body2, ...]
        if len(chunks) < 3:
            return _SQL_TEMPLATES
        for i in range(1, len(chunks), 2):
            name = chunks[i].strip()
            body = chunks[i + 1] if i + 1 < len(chunks) else ""
            # Strip leading description comments and blank lines.
            body_lines = [
                ln for ln in body.splitlines()
                if not ln.strip().startswith("-- @description")
            ]
            _SQL_TEMPLATES[name] = "\n".join(body_lines).strip()
        return _SQL_TEMPLATES


def get_sql_template(name: str) -> str:
    """Return the SQL body registered under @name in inciteful_queries.sql."""
    tpl = _load_sql_templates()
    if name not in tpl:
        raise KeyError(
            f"Inciteful SQL template '{name}' not found. "
            f"Available: {sorted(tpl)}"
        )
    return tpl[name]


# ---------------------------------------------------------------------------
# Sanitization helpers
# ---------------------------------------------------------------------------

# Keyword filter is interpolated into a single-quoted SQL string argument.
# The grammar Inciteful accepts is words + AND/OR/NOT + parentheses, all
# Porter-stemmed. We allow word chars, spaces, parens, and the boolean operators.
_KEYWORD_ALLOWED = re.compile(r"[A-Za-z0-9_\-\s\(\)]+")


def sanitize_keyword_query(query: str) -> str:
    """Whitelist-sanitize a boolean keyword query before substitution into
    title_search('…'). Returns "" if nothing safe survives.

    Strips anything outside [A-Za-z0-9_\\- ()] and the literal tokens
    AND/OR/NOT. Single quotes are absent by construction → no escape needed.
    """
    if not query:
        return ""
    # Remove any character that isn't whitelisted (drops ; -- ' " etc).
    cleaned = "".join(ch for ch in query if _KEYWORD_ALLOWED.match(ch))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # Reject pathological cases.
    if not cleaned or any(bad in cleaned for bad in ("'", '"', ";", "--")):
        return ""
    return cleaned


def normalize_doi(doi: str) -> str:
    """Same shape as recommender.normalize_doi — strips https://doi.org/ etc."""
    if not doi or doi == "N/A" or str(doi).startswith("NO_DOI"):
        return ""
    s = str(doi).strip()
    if s.startswith("abs/"):
        s = s[4:]
    s = s.lower()
    for prefix in (
        "https://doi.org/", "http://doi.org/",
        "https://dx.doi.org/", "http://dx.doi.org/",
        "doi:",
    ):
        if s.startswith(prefix):
            s = s[len(prefix):]
            break
    return s.strip()


# ---------------------------------------------------------------------------
# HTTP client with bounded concurrency + backoff
# ---------------------------------------------------------------------------

class IncitefulClient:
    """Minimal, robust HTTP client for graph.incitefulmed.com.

    Thread-safe: a shared _sem limits concurrent in-flight queries.
    Transient 429/502/503/504 responses trigger exponential backoff.
    """

    def __init__(
        self,
        base_url: str = "https://graph.incitefulmed.com/openalex",
        prune: int = 10000,
        timeout: float = 60.0,
        max_concurrency: int = 8,
        max_retries: int = 4,
        default_limit: int = 500,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.prune = int(prune)
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.default_limit = int(default_limit)
        self._sem = _BoundedCounter(max_concurrency)
        self._session = None
        if requests is not None:
            self._session = requests.Session()
            if HTTPAdapter is not None:
                adapter = HTTPAdapter(
                    pool_connections=max(4, max_concurrency),
                    pool_maxsize=max(4, max_concurrency),
                    max_retries=1,
                )
                self._session.mount("https://", adapter)
                self._session.mount("http://", adapter)

    # ---- basic HTTP --------------------------------------------------------

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[List[Tuple[str, str]]] = None,
        body: Optional[str] = None,
        body_content_type: str = "text/plain",
    ) -> Optional[object]:
        url = f"{self.base_url}{path}"
        if params:
            qs = "&".join(
                f"{urllib.parse.quote(k, safe='[]')}={urllib.parse.quote(v)}"
                for k, v in params
            )
            url = f"{url}?{qs}"

        session = self._session
        for attempt in range(self.max_retries):
            jitter = (time.time() % 1.0) * 0.4
            try:
                with self._sem:
                    headers = {"User-Agent": "PaperAgent-Inciteful/1.0"}
                    if body is not None:
                        headers["Content-Type"] = body_content_type

                    if session is not None:
                        if method.upper() == "GET":
                            resp = session.get(url, headers=headers, timeout=self.timeout)
                        elif method.upper() == "POST":
                            data_bytes = body.encode("utf-8") if body is not None else None
                            resp = session.post(url, data=data_bytes, headers=headers, timeout=self.timeout)
                        else:
                            resp = session.request(method, url, data=body, headers=headers, timeout=self.timeout)

                        if resp.status_code == 200:
                            if not resp.content:
                                raise IncitefulRequestError(
                                    f"Inciteful returned an empty response for {method} {path}"
                                )
                            return resp.json()
                        elif resp.status_code == 404:
                            raise IncitefulSeedNotIndexed(
                                f"Inciteful seed is not indexed for {method} {path}"
                            )
                        elif resp.status_code in (429, 502, 503, 504):
                            wait = (2 ** attempt) + jitter
                            print(
                                f"  [!] Inciteful {resp.status_code} on {method} {path}. "
                                f"Backing off {wait:.1f}s...",
                            )
                            time.sleep(wait)
                            continue
                        else:
                            err_body = resp.text or ""
                            if (resp.status_code == 500 and "no ids provided" in str(err_body).lower()) or ("no ids provided" in str(err_body).lower()):
                                doi_extracted = path.split("/query/")[-1] if "/query/" in path else ""
                                doi_extracted = urllib.parse.unquote(doi_extracted) if doi_extracted else ""
                                if doi_extracted:
                                    print(f"  [-] DOI {doi_extracted} not indexed in Inciteful database (skipping).")
                                else:
                                    print(f"  [-] Seed not indexed in Inciteful database (skipping).")
                                raise IncitefulSeedNotIndexed(
                                    f"Inciteful seed {doi_extracted!r} is not indexed"
                                )
                            raise IncitefulRequestError(
                                f"Inciteful HTTP {resp.status_code} on {method} "
                                f"{path}: {err_body[:200]}"
                            )
                    else:
                        data: Optional[bytes] = None
                        if body is not None:
                            data = body.encode("utf-8")
                        req = urllib.request.Request(
                            url, data=data, headers=headers, method=method,
                        )
                        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                            raw = resp.read()
                            if not raw:
                                raise IncitefulRequestError(
                                    f"Inciteful returned an empty response for {method} {path}"
                                )
                            return json.loads(raw.decode("utf-8"))
            except IncitefulRequestError:
                raise
            except (urllib.error.HTTPError, requests.exceptions.RequestException) as e:
                # Handle standard lib HTTPError if falling back or used directly
                code = getattr(e, "code", getattr(e.response, "status_code", 0))
                resp_text = ""
                if hasattr(e, "read"):
                    try:
                        resp_text = e.read().decode("utf-8", errors="replace")
                    except Exception:
                        pass
                elif getattr(e, "response", None) is not None:
                    resp_text = getattr(e.response, "text", "")

                if code == 404:
                    raise IncitefulSeedNotIndexed(
                        f"Inciteful seed is not indexed for {method} {path}"
                    ) from e
                if code == 500 and "no ids provided" in str(resp_text).lower():
                    doi_extracted = path.split("/query/")[-1] if "/query/" in path else ""
                    doi_extracted = urllib.parse.unquote(doi_extracted) if doi_extracted else ""
                    if doi_extracted:
                        print(f"  [-] DOI {doi_extracted} not indexed in Inciteful database (skipping).")
                    else:
                        print(f"  [-] Seed not indexed in Inciteful database (skipping).")
                    raise IncitefulSeedNotIndexed(
                        f"Inciteful seed {doi_extracted!r} is not indexed"
                    ) from e
                if code in (429, 502, 503, 504):
                    wait = (2 ** attempt) + jitter
                    print(
                        f"  [!] Inciteful {code} on {method} {path}. "
                        f"Backing off {wait:.1f}s...",
                    )
                    time.sleep(wait)
                    continue
                print(f"  [!] Inciteful HTTP {code} on {method} {path}: {e}")
                return None
            except Exception as e:
                wait = (2 ** attempt) + jitter
                print(f"  [!] Inciteful network error: {e}. Retry in {wait:.1f}s...")
                time.sleep(wait)
        return None

    # ---- public API --------------------------------------------------------

    def get_paper(self, paper_id: str) -> Optional[dict]:
        """GET /paper/{id}. id may be DOI or OpenAlex Work ID (W…)."""
        if not paper_id:
            return None
        paper_id = paper_id.strip()
        if paper_id.startswith("NO_DOI"):
            return None
        if paper_id.startswith("abs/"):
            paper_id = paper_id[4:]
        # The path needs URL encoding because DOIs contain '/'.
        return self._request("GET", f"/paper/{urllib.parse.quote(paper_id, safe='')}")

    def get_papers(self, ids: Iterable[str], condensed: bool = True) -> List[dict]:
        """GET /paper?ids[]=…&condensed=… for batch lookup."""
        clean = []
        for i in (ids or []):
            if not i:
                continue
            i = i.strip()
            if i.startswith("NO_DOI"):
                continue
            if i.startswith("abs/"):
                i = i[4:]
            if i:
                clean.append(i)
        if not clean:
            return []
        params = [("ids[]", i) for i in clean] + [("condensed", "true" if condensed else "false")]
        out = self._request("GET", "/paper", params=params)
        if out is None:
            raise IncitefulRequestError(
                "Inciteful paper batch returned no trustworthy response"
            )
        if not isinstance(out, list):
            raise IncitefulRequestError("Inciteful paper batch was malformed")
        return out

    def search_paper(self, query: str) -> List[dict]:
        """GET /paper/search?q=… for title autosuggest."""
        if not query:
            return []
        out = self._request("GET", "/paper/search", params=[("q", query)])
        return out if isinstance(out, list) else []

    def query_graph(
        self, ids: List[str], sql: str, limit: Optional[int] = None
    ) -> List[dict]:
        """POST /query/{id} or /query?ids[]=… with SQL body. Returns row dicts."""
        clean_ids = []
        for i in (ids or []):
            if not i:
                continue
            i = i.strip()
            if i.startswith("NO_DOI"):
                continue
            if i.startswith("abs/"):
                i = i[4:]
            if i:
                clean_ids.append(i)
        if not clean_ids or not sql:
            return []
        ids = clean_ids
        sql = sql.strip()
        if not sql:
            return []
        limit_val = str(limit or self.default_limit)
        # Multi-seed → POST /query?ids[]=A&ids[]=B&prune=N&limit=N
        # Single-seed → POST /query/{id}?prune=N&limit=N
        if len(ids) == 1:
            path = f"/query/{urllib.parse.quote(ids[0], safe='')}"
            params = [("prune", str(self.prune)), ("limit", limit_val)]
        else:
            path = "/query"
            params = [("ids[]", i) for i in ids] + [
                ("prune", str(self.prune)),
                ("limit", limit_val),
            ]
        out = self._request(
            "POST", path,
            params=params,
            body=sql,
            body_content_type="text/plain",
        )
        if out is None:
            raise IncitefulRequestError(
                "Inciteful graph query returned no trustworthy response"
            )
        if not isinstance(out, list):
            raise IncitefulRequestError(
                "Inciteful graph query returned malformed response data"
            )
        return out

    def connector(
        self, from_id: str, to_id: str, extend: bool = True,
    ) -> Optional[dict]:
        """GET /connector?from=&to=&extend=… → citation paths between two papers."""
        if not from_id or not to_id:
            return None
        params = [
            ("from", from_id),
            ("to", to_id),
            ("extend", "5" if extend else "0"),
        ]
        return self._request("GET", "/connector", params=params)


class _BoundedCounter:
    """Tiny semaphore replacement that works with `with`. (We avoid threading
    primitives that need explicit acquire/release teardown for cleanness.)"""

    def __init__(self, n: int) -> None:
        self._sem = __import__("threading").BoundedSemaphore(max(1, n))

    def __enter__(self) -> None:
        self._sem.acquire()

    def __exit__(self, *exc) -> None:
        self._sem.release()


# ---------------------------------------------------------------------------
# Module-level convenience: shared client + recommendation fetcher
# ---------------------------------------------------------------------------

_client_lock = Lock()
_client: Optional[IncitefulClient] = None


def get_inciteful_client() -> IncitefulClient:
    """Lazy singleton. Reads config.INCITEFUL_* with sane defaults."""
    global _client
    with _client_lock:
        if _client is None:
            _client = IncitefulClient(
                base_url=getattr(
                    config, "INCITEFUL_BASE_URL",
                    "https://graph.incitefulmed.com/openalex",
                ),
                prune=getattr(config, "INCITEFUL_PRUNE", 10000),
                timeout=getattr(config, "INCITEFUL_TIMEOUT", 60.0),
                max_concurrency=getattr(config, "INCITEFUL_MAX_CONCURRENCY", 8),
                default_limit=getattr(config, "INCITEFUL_DEFAULT_LIMIT", 500),
            )
        return _client


def _row_to_rec(row: dict, channel: str) -> Optional[dict]:
    """Coerce an Inciteful SQL-row into the rec dict shape recommender.py expects.

    The S2 path produces:
       {title, authors, doi, year, journal, abstract}
    We add `source` for provenance tracking in decisions.json.
    """
    title = (row.get("title") or "").strip()
    if not title:
        return None
    doi = (row.get("doi") or "").strip()
    year = row.get("published_year") or ""
    journal = (row.get("journal") or "").strip()

    # Extract and format p.authors JSON array from Inciteful SQLite rows into comma-separated string
    authors_raw = row.get("authors") or ""
    authors_str = ""
    if isinstance(authors_raw, str):
        authors_raw = authors_raw.strip()
        if (authors_raw.startswith("[") and authors_raw.endswith("]")) or (
            authors_raw.startswith("{") and authors_raw.endswith("}")
        ):
            try:
                parsed = json.loads(authors_raw)
                if isinstance(parsed, list):
                    authors_list = []
                    for item in parsed:
                        if isinstance(item, str):
                            authors_list.append(item.strip())
                        elif isinstance(item, dict):
                            name = item.get("name") or item.get("author") or ""
                            if name:
                                authors_list.append(str(name).strip())
                    authors_str = ", ".join(filter(None, authors_list))
                elif isinstance(parsed, dict):
                    name = parsed.get("name") or ""
                    authors_str = str(name).strip()
            except Exception:
                authors_str = authors_raw
        else:
            authors_str = authors_raw
    elif isinstance(authors_raw, list):
        authors_list = []
        for item in authors_raw:
            if isinstance(item, str):
                authors_list.append(item.strip())
            elif isinstance(item, dict):
                name = item.get("name") or item.get("author") or ""
                if name:
                    authors_list.append(str(name).strip())
        authors_str = ", ".join(filter(None, authors_list))
    elif isinstance(authors_raw, dict):
        authors_str = str(authors_raw.get("name") or "").strip()

    return {
        "title": title,
        "authors": authors_str,
        "doi": doi,
        "year": str(year) if year else "",
        "journal": journal,
        "abstract": "",  # filled in by the enricher pass that runs after recs
        "source": f"inciteful:{channel}",
        # Diagnostic signals that survive into decisions.json if recommender keeps them:
        "_inciteful_paper_id": row.get("paper_id"),
        "_inciteful_adamic_adar": row.get("adamic_adar"),
        "_inciteful_cocite": row.get("cocite"),
        "_inciteful_page_rank": row.get("page_rank"),
        "_inciteful_num_cited_by": row.get("num_cited_by"),
        "_inciteful_num_citing": row.get("num_citing"),
        "_inciteful_similarity": row.get("similarity"),
    }


def _paper_to_rec(paper: dict, source_label: str) -> Optional[dict]:
    """Convert a full Inciteful paper object (from get_paper / get_papers)
    into the standard rec dict shape used by the discovery pipelines.

    Returns None if the paper has no usable title.
    """
    title = (paper.get("title") or "").strip()
    if not title:
        return None
    doi = (paper.get("doi") or "").strip()
    year = paper.get("published_year") or paper.get("year") or ""
    journal = (paper.get("journal") or "").strip()
    # Author list: get_papers returns 'authors' as a string or list depending
    # on condensed mode.  Normalise to string.
    authors_raw = paper.get("authors") or ""
    if isinstance(authors_raw, list):
        authors_list = []
        for a in authors_raw:
            if isinstance(a, dict):
                authors_list.append(str(a.get("name") or "").strip())
            else:
                authors_list.append(str(a).strip())
        authors_raw = ", ".join(filter(None, authors_list))
    elif isinstance(authors_raw, str) and (
        authors_raw.startswith("[") or authors_raw.startswith("{")
    ):
        try:
            parsed = json.loads(authors_raw)
            if isinstance(parsed, list):
                authors_list = []
                for a in parsed:
                    if isinstance(a, dict):
                        authors_list.append(str(a.get("name") or "").strip())
                    else:
                        authors_list.append(str(a).strip())
                authors_raw = ", ".join(filter(None, authors_list))
        except Exception:
            pass

    # Extract direct PDF links from paper.get("pdf_urls") into pdf_url/pdf_link
    pdf_urls = paper.get("pdf_urls")
    pdf_url = ""
    if isinstance(pdf_urls, list) and pdf_urls:
        pdf_url = str(pdf_urls[0]).strip()
    elif isinstance(pdf_urls, str) and pdf_urls.strip():
        pdf_url = pdf_urls.strip()
    elif paper.get("pdf_url"):
        pdf_url = str(paper.get("pdf_url")).strip()
    elif paper.get("pdf_link"):
        pdf_url = str(paper.get("pdf_link")).strip()

    rec = {
        "title": title,
        "authors": str(authors_raw),
        "doi": doi,
        "year": str(year) if year else "",
        "journal": journal,
        "abstract": (paper.get("abstract") or "").strip(),
        "source": f"inciteful:{source_label}",
        "_inciteful_paper_id": paper.get("id") or paper.get("paper_id"),
    }
    if pdf_url:
        rec["pdf_url"] = pdf_url
        rec["pdf_link"] = pdf_url
    return rec


def fetch_direct_citations(
    seed_doi: str,
    batch_size: int = 50,
) -> List[dict]:
    """Fetch papers directly connected to the seed paper: both papers it
    references (citing) and papers that cite it (cited_by).

    Uses GET /paper/{doi} to obtain the ``citing`` and ``cited_by`` arrays of
    OpenAlex Work-IDs, then batch-fetches metadata via GET /paper?ids[]=….

    Args:
        seed_doi:   DOI (or OpenAlex W… ID) of the seed paper.
        batch_size: Chunk size for get_papers() calls (default 50).

    Returns:
        List of rec dicts in the standard shape consumed by
        IncitefulDiscovery / HybridDiscovery.
    """
    if not seed_doi:
        return []

    client = get_inciteful_client()

    try:
        paper = client.get_paper(seed_doi)
    except IncitefulSeedNotIndexed:
        print(f"  [-] Seed '{seed_doi[:40]}…' is not indexed in Inciteful database (skipping).")
        return []

    if not paper:
        raise IncitefulRequestError(
            f"Inciteful could not resolve seed {seed_doi!r}; "
            "citation expansion is incomplete"
        )

    citing_ids: List[str] = paper.get("citing") or []
    cited_by_ids: List[str] = paper.get("cited_by") or []

    if not citing_ids and not cited_by_ids:
        print(f"  [-] Seed '{seed_doi[:40]}…' has 0 references and 0 citations in Inciteful.")
        return []

    recs: List[dict] = []
    seen_ids: set = set()

    for start in range(0, len(citing_ids), batch_size):
        chunk = citing_ids[start : start + batch_size]
        raw = client.get_papers(chunk, condensed=False)
        for p in raw:
            p_id = p.get("id") or p.get("paper_id") or p.get("doi")
            if p_id and p_id in seen_ids:
                continue
            rec = _paper_to_rec(p, "reference")
            if rec:
                if p_id:
                    seen_ids.add(p_id)
                recs.append(rec)

    for start in range(0, len(cited_by_ids), batch_size):
        chunk = cited_by_ids[start : start + batch_size]
        raw = client.get_papers(chunk, condensed=False)
        for p in raw:
            p_id = p.get("id") or p.get("paper_id") or p.get("doi")
            if p_id and p_id in seen_ids:
                continue
            rec = _paper_to_rec(p, "citation")
            if rec:
                if p_id:
                    seen_ids.add(p_id)
                recs.append(rec)

    print(
        f"  [+] Direct citations for '{seed_doi[:40]}…': {len(recs)} papers "
        f"({len(citing_ids)} references, {len(cited_by_ids)} forward citations)"
    )
    return recs


def fetch_recommendations(
    seed_dois: List[str],
    channels: Tuple[str, ...] = ("similar",),
    limit_per_channel: int = 50,
    min_year: Optional[int] = None,
    keyword_filter: Optional[str] = None,
) -> List[dict]:
    """Run the configured Inciteful query templates against the seed-set graph
    and return rec dicts.

    Args:
        seed_dois: list of DOI strings (or W… OpenAlex IDs). Anything falsy
                   is dropped.
        channels:  template names to run, in priority order. Each must exist
                   in inciteful_queries.sql.
        limit_per_channel: passed into the SQL template's `{limit}` slot.
        min_year:  if given, restricts to p.published_year >= min_year.
        keyword_filter: if given (already sanitized), restricts to
                   p.paper_id IN (SELECT paper_id FROM title_search('…')).

    Returns:
        deduped (by DOI then title-case) rec dicts in channel-priority order.
    """
    seeds = [s for s in (seed_dois or []) if s]
    if not seeds:
        return []

    client = get_inciteful_client()

    # Parametrize distance: single-seed graph has distance >= 1 for direct neighbors,
    # multi-seed graph has synthetic root at 0, seeds at 1, and candidates at distance >= 2.
    min_distance_clause = "p.distance >= 1" if len(seeds) == 1 else "p.distance >= 2"

    # Build the optional clauses once.
    if min_year is not None:
        try:
            min_year_clause = f"AND p.published_year >= {int(min_year)}"
        except (TypeError, ValueError):
            min_year_clause = ""
    else:
        min_year_clause = ""

    if keyword_filter:
        safe_kw = sanitize_keyword_query(keyword_filter)
        keyword_clause = (
            f"AND p.paper_id IN (SELECT paper_id FROM title_search('{safe_kw}'))"
            if safe_kw else ""
        )
    else:
        keyword_clause = ""

    seen_dois: set = set()
    seen_titles: set = set()
    out: List[dict] = []

    for ch in channels:
        try:
            tpl = get_sql_template(ch)
        except KeyError as e:
            print(f"  [!] Inciteful: {e}. Skipping channel.")
            continue
        sql = tpl.format(
            min_distance_clause=min_distance_clause,
            min_year_clause=min_year_clause,
            keyword_clause=keyword_clause,
            limit=int(limit_per_channel),
        )
        try:
            rows = client.query_graph(seeds, sql, limit=int(limit_per_channel))
        except IncitefulSeedNotIndexed:
            seed_label = seeds[0] if len(seeds) == 1 else f"{len(seeds)} seeds"
            print(f"  [-] Inciteful seed '{seed_label[:40]}…' is not indexed in database (skipping).")
            continue
        if not rows:
            print(f"  [-] Inciteful channel '{ch}' returned 0 rows.")
            continue
        added = 0
        for row in rows:
            rec = _row_to_rec(row, ch)
            if not rec:
                continue
            doi_key = normalize_doi(rec["doi"])
            title_key = "".join(c.lower() for c in rec["title"] if c.isalnum())
            if doi_key and doi_key in seen_dois:
                continue
            if title_key and title_key in seen_titles:
                continue
            if doi_key:
                seen_dois.add(doi_key)
            if title_key:
                seen_titles.add(title_key)
            out.append(rec)
            added += 1
        print(f"  [+] Inciteful '{ch}': {added} new unique rows.")
    return out

