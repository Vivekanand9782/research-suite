"""Safe discovery adapter for the optional :mod:`paper_search_mcp` package.

The upstream project exposes MCP and CLI entry points, but Paper Agent only
needs its source connectors.  This module keeps that dependency lazy, converts
its flattened ``Paper.to_dict()`` values into Paper Agent's metadata shape,
and treats every connector failure as non-fatal.
"""

from __future__ import annotations

import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence
from urllib.parse import urlencode, urlparse

# Auto-resolve paper_search_mcp location if available
_ADAPTER_FILE = Path(__file__).resolve()
_PKG_ROOT = _ADAPTER_FILE.parents[1]
if (_PKG_ROOT / "research-wiki").is_dir() or (
    not (_PKG_ROOT.parent / "research-wiki").is_dir()
    and _PKG_ROOT.name not in {"paper_agent", "paper-downloader"}
):
    _WORKSPACE_ROOT = _PKG_ROOT
else:
    _WORKSPACE_ROOT = _ADAPTER_FILE.parents[2]
_MCP_REPO_DIR = _WORKSPACE_ROOT / "paper_search_mcp"
if _MCP_REPO_DIR.is_dir() and str(_MCP_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(_MCP_REPO_DIR))
if str(_WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE_ROOT))

from paper_utils import normalize_doi, normalize_title
from hybrid_precision import add_query_provenance, union_provenance


# Deliberately excludes Unpaywall (DOI lookup, not keyword discovery) and the
# upstream IEEE/ACM skeletons. Unpaywall remains part of the PDF fallback path.
SOURCE_SPECS: Dict[str, tuple[str, str]] = {
    "arxiv": ("paper_search_mcp.academic_platforms.arxiv", "ArxivSearcher"),
    "pubmed": ("paper_search_mcp.academic_platforms.pubmed", "PubMedSearcher"),
    "biorxiv": ("paper_search_mcp.academic_platforms.biorxiv", "BioRxivSearcher"),
    "medrxiv": ("paper_search_mcp.academic_platforms.medrxiv", "MedRxivSearcher"),
    "google_scholar": (
        "paper_search_mcp.academic_platforms.google_scholar",
        "GoogleScholarSearcher",
    ),
    "iacr": ("paper_search_mcp.academic_platforms.iacr", "IACRSearcher"),
    "semantic": (
        "paper_search_mcp.academic_platforms.semantic",
        "SemanticSearcher",
    ),
    "crossref": (
        "paper_search_mcp.academic_platforms.crossref",
        "CrossRefSearcher",
    ),
    "openalex": (
        "paper_search_mcp.academic_platforms.openalex",
        "OpenAlexSearcher",
    ),
    "pmc": ("paper_search_mcp.academic_platforms.pmc", "PMCSearcher"),
    "core": ("paper_search_mcp.academic_platforms.core", "CORESearcher"),
    "europepmc": (
        "paper_search_mcp.academic_platforms.europepmc",
        "EuropePMCSearcher",
    ),
    "dblp": ("paper_search_mcp.academic_platforms.dblp", "DBLPSearcher"),
    "openaire": (
        "paper_search_mcp.academic_platforms.openaire",
        "OpenAiresearcher",
    ),
    "citeseerx": (
        "paper_search_mcp.academic_platforms.citeseerx",
        "CiteSeerXSearcher",
    ),
    "doaj": ("paper_search_mcp.academic_platforms.doaj", "DOAJSearcher"),
    "base": ("paper_search_mcp.academic_platforms.base_search", "BASESearcher"),
    "zenodo": ("paper_search_mcp.academic_platforms.zenodo", "ZenodoSearcher"),
    "hal": ("paper_search_mcp.academic_platforms.hal", "HALSearcher"),
    "ssrn": ("paper_search_mcp.academic_platforms.ssrn", "SSRNSearcher"),
}

# These complement Paper Agent's existing Semantic Scholar/OpenAlex/Crossref
# channels without opting into bot-prone Google Scholar or source APIs whose
# query argument is actually a category/date filter.
DEFAULT_SOURCES: tuple[str, ...] = (
    "pubmed",
    "pmc",
    "europepmc",
)

_PREPRINT_SOURCES = {"arxiv", "biorxiv", "medrxiv"}
_SECRET_PATTERN = re.compile(
    r"(?i)\b(api[_-]?key|token|authorization)(\s*[=:]\s*)[^\s&]+"
)
_YEAR_PATTERN = re.compile(r"\b(?:18|19|20|21)\d{2}\b")


def parse_sources(
    value: Optional[str | Sequence[str]],
    *,
    default: Sequence[str] = DEFAULT_SOURCES,
) -> List[str]:
    """Return supported source names in stable, duplicate-free order."""
    if value is None:
        candidates: Iterable[str] = default
    elif isinstance(value, str):
        candidates = (part.strip() for part in value.split(","))
    else:
        candidates = (str(part).strip() for part in value)

    normalized = [candidate.lower() for candidate in candidates if candidate]
    if "all" in normalized:
        normalized = list(SOURCE_SPECS)

    selected: List[str] = []
    seen: set[str] = set()
    for source in normalized:
        if source in SOURCE_SPECS and source not in seen:
            seen.add(source)
            selected.append(source)
    return selected


def _safe_error(exc: BaseException) -> str:
    message = _SECRET_PATTERN.sub(r"\1\2<redacted>", str(exc)).strip()
    if len(message) > 240:
        message = message[:237] + "..."
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


def _safe_http_url(value: Any) -> str:
    candidate = str(value or "").strip()
    if not candidate:
        return ""
    try:
        parsed = urlparse(candidate)
    except ValueError:
        return ""
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return ""
    return candidate


def _authors_text(value: Any) -> str:
    if isinstance(value, str):
        return "; ".join(part.strip() for part in value.split(";") if part.strip())
    if not isinstance(value, (list, tuple)):
        return str(value).strip() if value else ""

    names: List[str] = []
    for author in value:
        if isinstance(author, Mapping):
            name = (
                author.get("name")
                or author.get("authorName")
                or author.get("display_name")
                or ""
            )
        else:
            name = author
        clean_name = str(name or "").strip()
        if clean_name:
            names.append(clean_name)
    return "; ".join(names)


def _list_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple, set)):
        return "; ".join(str(item).strip() for item in value if str(item).strip())
    return str(value).strip() if value else ""


def _extract_year(*values: Any) -> str:
    for value in values:
        if value is None:
            continue
        year = getattr(value, "year", None)
        if isinstance(year, int) and 1800 <= year <= 2199:
            return str(year)
        match = _YEAR_PATTERN.search(str(value))
        if match:
            return match.group(0)
    return ""


def normalize_paper(raw_paper: Any, source: str) -> Optional[Dict[str, Any]]:
    """Convert an upstream Paper/dict into Paper Agent's metadata contract."""
    if hasattr(raw_paper, "to_dict"):
        raw_paper = raw_paper.to_dict()
    if not isinstance(raw_paper, Mapping):
        return None

    title = str(raw_paper.get("title") or "").strip()
    if not title:
        return None

    doi = normalize_doi(raw_paper.get("doi") or raw_paper.get("DOI"))
    pdf_url = _safe_http_url(
        raw_paper.get("pdf_url") or raw_paper.get("pdf_link")
    )
    landing_url = _safe_http_url(raw_paper.get("url"))
    if not landing_url and doi:
        landing_url = f"https://doi.org/{doi}"

    paper: Dict[str, Any] = {
        "title": title,
        "source": f"paper_search_mcp:{source}",
        "mcp_source": source,
    }

    authors = _authors_text(raw_paper.get("authors"))
    abstract = str(raw_paper.get("abstract") or "").strip()
    year = _extract_year(
        raw_paper.get("year"),
        raw_paper.get("published_date"),
        raw_paper.get("publication_date"),
    )
    paper_id = str(raw_paper.get("paper_id") or "").strip()

    if authors:
        paper["authors"] = authors
    if abstract:
        paper["abstract"] = abstract
    if doi:
        paper["doi"] = doi
    if year:
        paper["year"] = year
    if paper_id:
        paper["paper_id"] = paper_id
    if landing_url:
        paper["url"] = landing_url
    if pdf_url:
        # Keep both aliases because Paper Agent's downloader accepts either.
        paper["pdf_link"] = pdf_url
        paper["pdf_url"] = pdf_url

    for upstream_key, local_key in (
        ("categories", "categories"),
        ("keywords", "keywords"),
        ("references", "references"),
    ):
        text = _list_text(raw_paper.get(upstream_key))
        if text:
            paper[local_key] = text

    citations = raw_paper.get("citations")
    if citations not in (None, ""):
        try:
            paper["citations"] = max(0, int(citations))
        except (TypeError, ValueError):
            pass

    if source in _PREPRINT_SOURCES:
        paper["_status"] = "preprint"
    return paper


def _is_missing(value: Any) -> bool:
    return value is None or str(value).strip().lower() in {
        "",
        "n/a",
        "none",
        "unknown",
        "unknowndoi",
    }


def _merge_sources(first: Any, second: Any) -> str:
    parts: set[str] = set()
    for value in (first, second):
        parts.update(
            part.strip() for part in str(value or "").split("+") if part.strip()
        )
    return "+".join(sorted(parts))


def _merge_record(existing: Dict[str, Any], incoming: Mapping[str, Any]) -> None:
    union_provenance(existing, incoming)
    existing["source"] = _merge_sources(
        existing.get("source"), incoming.get("source")
    )
    for field, value in incoming.items():
        if field in {"source", "doi"} or _is_missing(value):
            continue
        current = existing.get(field)
        if _is_missing(current):
            existing[field] = value
        elif field in {"abstract", "authors", "references"}:
            if len(str(value)) > len(str(current)):
                existing[field] = value
        elif field == "citations":
            try:
                existing[field] = max(int(current), int(value))
            except (TypeError, ValueError):
                pass

    incoming_doi = normalize_doi(incoming.get("doi"))
    if incoming_doi and not normalize_doi(existing.get("doi")):
        existing["doi"] = incoming_doi


def deduplicate_papers(papers: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deduplicate by DOI, then title when identifiers do not conflict."""
    merged: List[Dict[str, Any]] = []
    doi_index: Dict[str, Dict[str, Any]] = {}
    title_index: Dict[str, Dict[str, Any]] = {}

    for raw_paper in papers:
        paper = dict(raw_paper)
        doi = normalize_doi(paper.get("doi"))
        title_key = normalize_title(paper.get("title"))
        if doi:
            paper["doi"] = doi

        existing = doi_index.get(doi) if doi else None
        if existing is None and title_key:
            title_match = title_index.get(title_key)
            title_match_doi = normalize_doi(
                title_match.get("doi") if title_match else None
            )
            # Never collapse two records whose valid identifiers disagree.
            if title_match is not None and (
                not doi or not title_match_doi or doi == title_match_doi
            ):
                existing = title_match

        if existing is None:
            merged.append(paper)
            existing = paper
        else:
            _merge_record(existing, paper)

        canonical_doi = normalize_doi(existing.get("doi"))
        canonical_title = normalize_title(existing.get("title"))
        if canonical_doi:
            doi_index[canonical_doi] = existing
        if canonical_title and canonical_title not in title_index:
            title_index[canonical_title] = existing

    return merged


def configure_searcher_contact(source: str, searcher: Any, email: str) -> None:
    """Apply contact information to one paper-search-mcp connector instance."""
    if source == "pubmed":
        for attribute in ("SEARCH_URL", "FETCH_URL"):
            url = getattr(searcher, attribute)
            query = urlencode({"tool": "PaperAgent", "email": email})
            setattr(searcher, attribute, f"{url}{'&' if '?' in url else '?'}{query}")
        return
    if source not in {"arxiv", "core", "crossref", "europepmc", "openalex", "pmc"}:
        return

    session = searcher.session
    if source == "arxiv" and searcher.BASE_URL.startswith("http://"):
        searcher.BASE_URL = "https://" + searcher.BASE_URL[len("http://"):]
    session.headers["User-Agent"] = f"PaperAgent/1.0 (mailto:{email})"
    if source in {"crossref", "openalex", "pmc"}:
        get = session.get

        def get_with_contact(url, params=None, **kwargs):
            params = dict(params or {})
            if source != "pmc":
                params["mailto"] = email
            elif urlparse(url).hostname == "eutils.ncbi.nlm.nih.gov":
                params["email"] = email
            return get(url, params=params, **kwargs)

        session.get = get_with_contact


def _run_contact_cli() -> None:
    from paper_search_mcp import cli

    email = os.environ.pop("PAPER_AGENT_MCP_CONTACT_EMAIL")
    cli._init_searchers()
    for source, searcher in cli.SEARCHERS.items():
        configure_searcher_contact(source, searcher, email)
    cli.main()


def _find_subprocess_python() -> Optional[str]:
    """Find a viable python interpreter capable of running paper_search_mcp CLI."""
    candidates = [
        _MCP_REPO_DIR / ".venv" / "bin" / "python3",
        _MCP_REPO_DIR / ".venv" / "bin" / "python",
        _WORKSPACE_ROOT / ".venv" / "bin" / "python3",
        _WORKSPACE_ROOT / ".venv" / "bin" / "python",
        _WORKSPACE_ROOT / "paper_agent" / "venv" / "bin" / "python3",
        _WORKSPACE_ROOT / "paper_agent" / "venv" / "bin" / "python",
        Path(sys.executable),
    ]
    for cand in candidates:
        if cand.exists() and cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return shutil.which("python3") or shutil.which("python")


class PaperSearchMCPAdapter:
    """Run selected paper-search-mcp connectors with isolated failures."""

    def __init__(
        self,
        *,
        sources: Optional[str | Sequence[str]] = None,
        max_results_per_source: int = 20,
        max_workers: int = 8,
        searcher_factories: Optional[Mapping[str, Callable[[], Any]]] = None,
        contact_email: Optional[str] = None,
    ) -> None:
        self.sources = parse_sources(sources)
        self.contact_email = contact_email
        try:
            self.max_results_per_source = max(1, int(max_results_per_source))
        except (TypeError, ValueError):
            self.max_results_per_source = 20
        try:
            self.max_workers = max(1, int(max_workers))
        except (TypeError, ValueError):
            self.max_workers = 8
        self._searcher_factories = dict(searcher_factories or {})
        self.last_report: Dict[str, Any] = self._empty_report()

    def _empty_report(self) -> Dict[str, Any]:
        return {
            "available": False,
            "mode": "unavailable",
            "sources_requested": list(self.sources),
            "sources_active": [],
            "sources_used": [],
            "source_results": {source: 0 for source in self.sources},
            "source_metrics": {
                source: {
                    "queries_attempted": 0,
                    "queries_dispatched": 0,
                    "raw_found": 0,
                    "raw_results": 0,
                    "normalized": 0,
                    "status": "ok",
                    "errors": [],
                }
                for source in self.sources
            },
            "errors": {},
            "raw_total": 0,
            "total": 0,
        }

    def _create_searcher(self, source: str) -> Any:
        factory = self._searcher_factories.get(source)
        if factory is not None:
            return factory()
        module_name, class_name = SOURCE_SPECS[source]
        module = importlib.import_module(module_name)
        searcher = getattr(module, class_name)()
        if self.contact_email:
            configure_searcher_contact(source, searcher, self.contact_email)
        return searcher

    def _search_one(self, searcher: Any, query: str) -> Sequence[Any]:
        # Strip characters that trigger 400 Bad Request on fragile external search APIs
        safe_query = re.sub(r'[\(\)\[\]\{\}\"\']', ' ', str(query)).strip()
        safe_query = re.sub(r'\s+', ' ', safe_query)
        if not safe_query:
            return []
        results = searcher.search(
            safe_query,
            max_results=self.max_results_per_source,
        )
        return results or []

    def _search_queries_subprocess(
        self, clean_queries: List[str]
    ) -> List[Dict[str, Any]]:
        py_exe = _find_subprocess_python()
        if not py_exe:
            self.last_report["errors"]["subprocess"] = [
                "No python interpreter found for subprocess execution."
            ]
            return []

        source_str = ",".join(self.sources)
        all_papers: List[Dict[str, Any]] = []
        source_metrics = self.last_report["source_metrics"]
        source_results = self.last_report["source_results"]
        errors = self.last_report["errors"]
        active_sources_set: set[str] = set()

        query_ids = {
            query: f"q{index:02d}" for index, query in enumerate(clean_queries, 1)
        }

        for query in clean_queries:
            for s in self.sources:
                source_metrics[s]["queries_attempted"] += 1
                source_metrics[s]["queries_dispatched"] += 1

            cmd = [
                py_exe,
                "-m",
                "paper_search_mcp.cli",
                "search",
                query,
                "-s",
                source_str,
                "-n",
                str(self.max_results_per_source),
            ]
            try:
                env = os.environ.copy()
                if str(_MCP_REPO_DIR) not in env.get("PYTHONPATH", ""):
                    env["PYTHONPATH"] = f"{_MCP_REPO_DIR}:{env.get('PYTHONPATH', '')}".rstrip(":")
                if self.contact_email:
                    cmd[1:3] = [
                        "-c",
                        "from paper_search_mcp_adapter import _run_contact_cli; _run_contact_cli()",
                    ]
                    env["PAPER_AGENT_MCP_CONTACT_EMAIL"] = self.contact_email
                    env["PYTHONPATH"] = os.pathsep.join(
                        (str(_ADAPTER_FILE.parent), env["PYTHONPATH"])
                    )
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=90,
                    cwd=str(_WORKSPACE_ROOT),
                    env=env,
                )
                if proc.returncode != 0:
                    err_msg = _safe_error(
                        RuntimeError(
                            f"CLI exited with {proc.returncode}: {proc.stderr.strip()[:200]}"
                        )
                    )
                    for s in self.sources:
                        errors.setdefault(s, []).append(err_msg)
                        source_metrics[s]["errors"].append(err_msg)
                        source_metrics[s]["status"] = "error"
                    continue

                try:
                    payload = json.loads(proc.stdout)
                except json.JSONDecodeError as exc:
                    err_msg = _safe_error(exc)
                    for s in self.sources:
                        errors.setdefault(s, []).append(err_msg)
                        source_metrics[s]["errors"].append(err_msg)
                        source_metrics[s]["status"] = "error"
                    continue

                for s, err in payload.get("errors", {}).items():
                    s_norm = s.lower()
                    if s_norm in self.sources:
                        err_str = _safe_error(RuntimeError(str(err)))
                        errors.setdefault(s_norm, []).append(err_str)
                        source_metrics[s_norm]["errors"].append(err_str)
                        source_metrics[s_norm]["status"] = "error"

                for raw_p in payload.get("papers", []):
                    src = (raw_p.get("source") or "").lower()
                    if not src or src not in self.sources:
                        src = self.sources[0] if self.sources else "unknown"
                    if src in source_metrics:
                        source_metrics[src]["raw_found"] += 1
                        source_metrics[src]["raw_results"] += 1

                    try:
                        norm_p = normalize_paper(raw_p, src)
                    except Exception as exc:
                        err_str = _safe_error(exc)
                        errors.setdefault(src, []).append(err_str)
                        if src in source_metrics:
                            source_metrics[src]["errors"].append(err_str)
                        continue

                    if norm_p is not None:
                        if src in source_metrics:
                            source_metrics[src]["normalized"] += 1
                            source_results[src] = source_results.get(src, 0) + 1
                            active_sources_set.add(src)
                        all_papers.append(
                            add_query_provenance(
                                norm_p,
                                query_ids[query],
                                query,
                                src,
                                len(all_papers) + 1,
                            )
                        )
            except Exception as exc:
                err_msg = _safe_error(exc)
                for s in self.sources:
                    errors.setdefault(s, []).append(err_msg)
                    source_metrics[s]["errors"].append(err_msg)
                    source_metrics[s]["status"] = "error"

        deduplicated = deduplicate_papers(all_papers)
        active_sources = (
            sorted(active_sources_set)
            if active_sources_set
            else [s for s in self.sources if s not in errors]
        )
        self.last_report.update(
            {
                "available": bool(active_sources or deduplicated),
                "mode": (
                    "subprocess"
                    if (active_sources or deduplicated)
                    else "unavailable"
                ),
                "sources_active": active_sources,
                "sources_used": active_sources,
                "source_results": source_results,
                "source_metrics": source_metrics,
                "errors": errors,
                "raw_total": len(all_papers),
                "total": len(deduplicated),
            }
        )
        return deduplicated

    def search_queries(self, queries: Sequence[str]) -> List[Dict[str, Any]]:
        """Search every selected source/query pair and return normalized papers."""
        self.last_report = self._empty_report()
        clean_queries = list(
            dict.fromkeys(str(query).strip() for query in queries if str(query).strip())
        )
        if not clean_queries or not self.sources:
            if not self.sources:
                self.last_report["errors"] = {
                    "sources": ["No supported paper-search-mcp sources selected."]
                }
            return []

        searchers: Dict[str, Any] = {}
        errors: Dict[str, List[str]] = {}
        source_metrics = self.last_report["source_metrics"]
        source_results = self.last_report["source_results"]

        for source in self.sources:
            try:
                searchers[source] = self._create_searcher(source)
            except Exception as exc:
                err_msg = _safe_error(exc)
                errors.setdefault(source, []).append(err_msg)
                source_metrics[source]["errors"].append(err_msg)
                source_metrics[source]["status"] = "error"

        if not searchers and not self._searcher_factories:
            fallback_res = self._search_queries_subprocess(clean_queries)
            if self.last_report.get("available"):
                return fallback_res

        self.last_report["available"] = bool(searchers)
        self.last_report["mode"] = "in_process" if searchers else "unavailable"
        self.last_report["sources_active"] = list(searchers)
        self.last_report["sources_used"] = list(searchers)
        if not searchers:
            self.last_report["errors"] = errors
            return []

        tasks: List[tuple[int, str, str]] = []
        task_index = 0
        for query in clean_queries:
            for source in self.sources:
                if source in searchers:
                    tasks.append((task_index, source, query))
                    task_index += 1

        outputs: Dict[int, List[Dict[str, Any]]] = {}
        connector_locks: Dict[int, threading.Lock] = {}
        source_locks: Dict[str, threading.Lock] = {}
        for source, searcher in searchers.items():
            source_locks[source] = connector_locks.setdefault(
                id(searcher), threading.Lock()
            )

        for source in searchers:
            source_metrics[source]["queries_dispatched"] = 0
            source_metrics[source]["queries_attempted"] = 0

        def _search_serialized(source: str, query: str) -> Sequence[Any]:
            with source_locks[source]:
                return self._search_one(searchers[source], query)

        worker_count = min(self.max_workers, max(1, len(tasks)))
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            future_map = {
                executor.submit(_search_serialized, source, query): (
                    index,
                    source,
                    query,
                )
                for index, source, query in tasks
            }
            for future in as_completed(future_map):
                index, source, query = future_map[future]
                source_metrics[source]["queries_attempted"] += 1
                source_metrics[source]["queries_dispatched"] += 1
                try:
                    raw_results = future.result()
                except Exception as exc:
                    error = _safe_error(exc)
                    if error not in errors.setdefault(source, []):
                        errors[source].append(error)
                    source_metrics[source]["errors"].append(error)
                    source_metrics[source]["status"] = (
                        "error" if source_metrics[source]["normalized"] == 0 else "partial"
                    )
                    outputs[index] = []
                    continue

                source_metrics[source]["raw_found"] += len(raw_results or [])
                source_metrics[source]["raw_results"] += len(raw_results or [])

                normalized_results: List[Dict[str, Any]] = []
                for raw_result in raw_results:
                    try:
                        paper = normalize_paper(raw_result, source)
                    except Exception as exc:
                        error = _safe_error(exc)
                        if error not in errors.setdefault(source, []):
                            errors[source].append(error)
                        source_metrics[source]["errors"].append(error)
                        continue
                    if paper is not None:
                        normalized_results.append(paper)
                outputs[index] = normalized_results
                source_results[source] += len(normalized_results)
                source_metrics[source]["normalized"] += len(normalized_results)

        normalized: List[Dict[str, Any]] = []
        query_ids = {query: f"q{index:02d}" for index, query in enumerate(clean_queries, 1)}
        for index, source, query in tasks:
            for provider_rank, paper in enumerate(outputs.get(index, []), 1):
                normalized.append(
                    add_query_provenance(
                        paper,
                        query_ids[query],
                        query,
                        source,
                        provider_rank,
                    )
                )
        deduplicated = deduplicate_papers(normalized)

        for source in searchers:
            if source_metrics[source]["errors"]:
                source_metrics[source]["status"] = (
                    "error" if source_metrics[source]["normalized"] == 0 else "partial"
                )
            else:
                source_metrics[source]["status"] = "ok"

        self.last_report.update(
            {
                "available": bool(searchers),
                "mode": "in_process",
                "sources_active": list(searchers),
                "sources_used": list(searchers),
                "source_results": source_results,
                "source_metrics": source_metrics,
                "errors": errors,
                "raw_total": len(normalized),
                "total": len(deduplicated),
            }
        )
        return deduplicated

    def search(
        self,
        queries: Sequence[str] | str,
        *,
        max_results_per_source: Optional[int] = None,
        sources: Optional[str | Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Convenience method matching the PROJECT.md interface contract."""
        if isinstance(queries, str):
            query_list = [queries]
        else:
            query_list = list(queries)

        if max_results_per_source is not None:
            self.max_results_per_source = max(1, int(max_results_per_source))
        if sources is not None:
            self.sources = parse_sources(sources)

        papers = self.search_queries(query_list)
        return {
            "available": self.last_report.get("available", False),
            "mode": self.last_report.get("mode", "unavailable"),
            "papers": papers,
            "metrics": {
                "sources_requested": self.last_report.get("sources_requested", []),
                "sources_active": self.last_report.get("sources_active", []),
                "source_metrics": self.last_report.get("source_metrics", {}),
                "errors": self.last_report.get("errors", {}),
                "raw_total": self.last_report.get("raw_total", 0),
                "total": self.last_report.get("total", 0),
            },
        }
