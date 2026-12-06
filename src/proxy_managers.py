"""Proxy and credential rotation managers for paper agent."""

from __future__ import annotations

import os
from threading import Lock
from typing import Any

import config
from async_utils import (
    _FIRECRAWL_ENABLED,
    _bounded_timeout,
    _raise_if_cancelled,
    _safe_print,
)
from ssrf_policy import UnsafeURLError, _validate_public_url

try:
    import requests as req_lib
except ImportError:
    req_lib = None


class OpenAlexKeyManager:
    """Round-robin rotation of OpenAlex API keys."""

    def __init__(self) -> None:
        self.keys = list(getattr(config, "OPENALEX_API_KEYS", []) or [])
        self.keys = [k for k in self.keys if k and k != "YOUR_OPENALEX_API_KEY_HERE"]
        self.current_index = 0
        self.lock = Lock()

    def get_key(self) -> str | None:
        with self.lock:
            if not self.keys:
                return None
            key = self.keys[self.current_index]
            self.current_index = (self.current_index + 1) % len(self.keys)
            return key

    def rotate(self) -> None:
        # get_key() already advances the round-robin index on every call, so
        # the failed key is past the cursor already. An extra advance here
        # would skip a healthy key (same contract as ScraperAPI/BrightData).
        pass


openalex_key_manager = OpenAlexKeyManager()


def _openalex_url_with_key(url: str) -> str:
    """Append &api_key=<rotated> (or ?api_key= for keyless URLs)."""
    key = openalex_key_manager.get_key()
    if not key:
        return url
    sep = '&' if '?' in url else '?'
    return f"{url}{sep}api_key={key}"


def _get_openalex_work(doi: str, *, email: str | None = None) -> dict[str, Any] | None:
    """Return one OpenAlex Work record for a DOI, with safe key rotation."""
    import urllib.parse
    from paper_utils import normalize_doi
    from ssrf_policy import _get_session

    doi_clean = normalize_doi(doi)
    if not doi_clean or not req_lib:
        return None
    url = (
        "https://api.openalex.org/works/https://doi.org/"
        + urllib.parse.quote(doi_clean, safe="")
    )
    if email is None and config.is_valid_contact_email(config.DEFAULT_EMAIL):
        email = config.DEFAULT_EMAIL
    if email:
        url += "?" + urllib.parse.urlencode({"mailto": email})
    url = _openalex_url_with_key(url)
    try:
        session = _get_session()
        if session is None:
            return None
        response = session.get(url, timeout=15)
        if response.status_code != 200:
            if response.status_code in (401, 403, 429):
                openalex_key_manager.rotate()
            return None
        data = response.json()
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _openalex_pdf_candidates(work: Any) -> list[str]:
    candidates: list[str] = []
    if not isinstance(work, dict):
        return candidates
    best = work.get("best_oa_location") or {}
    locations = [best] + list(work.get("locations") or work.get("oa_locations") or [])
    for location in locations:
        if not isinstance(location, dict):
            continue
        for key in ("pdf_url", "url_for_pdf"):
            value = location.get(key)
            if value and value not in candidates:
                candidates.append(value)
    return candidates



class ScraperAPIManager:
    """Manages rotation of ScraperAPI keys on every request."""

    def __init__(self) -> None:
        self.keys = [k.strip() for k in config.SCRAPERAPI_KEYS.split(',') if k.strip()]
        self.current_index = 0
        self.lock = Lock()

    def get_key(self) -> str | None:
        with self.lock:
            if not self.keys:
                return None
            key = self.keys[self.current_index]
            self.current_index = (self.current_index + 1) % len(self.keys)
            return key

    def rotate(self) -> None:
        pass


scraper_api_manager = ScraperAPIManager()


class BrightDataManager:
    """Manages rotation of Bright Data API tokens on every request."""

    def __init__(self) -> None:
        self.keys = [k.strip() for k in config.BRIGHTDATA_KEYS.split(',') if k.strip()]
        self.current_index = 0
        self.lock = Lock()

    def get_key(self) -> str | None:
        with self.lock:
            if not self.keys:
                return None
            key = self.keys[self.current_index]
            self.current_index = (self.current_index + 1) % len(self.keys)
            return key

    def rotate(self) -> None:
        pass


bright_data_manager = BrightDataManager()


class FirecrawlManager:
    """Manages rotation of Firecrawl API keys."""

    def __init__(self) -> None:
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except Exception:
            pass
        self.keys: list[str] = []
        for i in range(1, 7):
            key = os.getenv(f'FIRECRAWL_KEY_{i}')
            if key and key.strip():
                self.keys.append(key.strip())
        self.current_index = 0
        self.lock = Lock()

    def get_key(self) -> str | None:
        with self.lock:
            if not self.keys:
                return None
            key = self.keys[self.current_index]
            self.current_index = (self.current_index + 1) % len(self.keys)
            return key

    def rotate(self) -> None:
        # get_key() already advances the round-robin index on every call, so
        # a key rejected with 401/403 is past the cursor already. Advancing
        # again here would skip a healthy key — and with two configured keys
        # it would keep retrying the same rejected key.
        pass


firecrawl_manager = FirecrawlManager()


def _fetch_landing_html_with_firecrawl(url: str, timeout: int = 60) -> tuple[str | None, str | None]:
    """Fetch a publisher landing-page through Firecrawl as a Cloudflare-bypass proxy."""
    if not req_lib or not firecrawl_manager.keys or not _FIRECRAWL_ENABLED:
        return None, None

    try:
        url = _validate_public_url(url)
    except UnsafeURLError:
        return None, None

    max_attempts = len(firecrawl_manager.keys)
    for _ in range(max_attempts):
        _raise_if_cancelled()
        key = firecrawl_manager.get_key()
        if not key:
            break
        try:
            resp = req_lib.post(
                'https://api.firecrawl.dev/v1/scrape',
                json={
                    "url": url,
                    "formats": ["rawHtml"],
                    "onlyMainContent": False,
                },
                headers={
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                },
                timeout=_bounded_timeout(timeout),
            )
            if resp.status_code == 429:
                break
            if resp.status_code in (401, 403):
                firecrawl_manager.rotate()
                continue
            if resp.status_code != 200:
                break
            data = resp.json() or {}
            if not data.get("success"):
                break
            d = data.get("data") or {}
            meta = d.get("metadata") or {}
            page_status = meta.get("statusCode")
            if isinstance(page_status, int) and page_status >= 400:
                break
            raw_html = d.get("rawHtml") or d.get("html") or ""
            final_url = meta.get("url") or meta.get("sourceURL") or url
            if raw_html:
                return raw_html, final_url
            break
        except Exception as exc:
            _safe_print(
                f"      [!] Firecrawl landing-page fetch error: {type(exc).__name__}"
            )
            break
    return None, None


_OPENALEX_CONTENT_BUDGET_LOCK = Lock()


def _reserve_openalex_content_download() -> bool:
    """Atomically reserve one content request under an absolute 90/day cap."""
    import json
    import time
    from pathlib import Path
    from async_utils import _atomic_write_json

    enabled = os.environ.get(
        "PAPER_AGENT_OPENALEX_CONTENT_ENABLED", "true"
    ).strip().lower() in {"1", "true", "yes", "on"}
    if not enabled or not openalex_key_manager.keys:
        return False
    try:
        configured_limit = int(
            os.environ.get("PAPER_AGENT_OPENALEX_CONTENT_DAILY_LIMIT", "90")
        )
    except ValueError:
        configured_limit = 90
    daily_limit = max(0, min(90, configured_limit))
    if daily_limit == 0:
        return False

    default_path = Path(config.SHARED_PDF_DIR) / ".openalex_content_budget.json"
    budget_path = Path(
        os.environ.get("PAPER_AGENT_OPENALEX_CONTENT_BUDGET_PATH", default_path)
    ).expanduser()
    lock_path = budget_path.with_name(budget_path.name + ".lock")
    today = time.strftime("%Y-%m-%d", time.gmtime())
    with _OPENALEX_CONTENT_BUDGET_LOCK:
        budget_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+", encoding="utf-8") as lock_handle:
            try:
                import fcntl
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            except (ImportError, OSError) as exc:
                raise OSError(
                    "Could not acquire the OpenAlex content budget lock"
                ) from exc
            try:
                record: dict[str, Any] = {}
                if budget_path.exists():
                    try:
                        loaded = json.loads(
                            budget_path.read_text(encoding="utf-8")
                        )
                        if not isinstance(loaded, dict):
                            raise ValueError("budget ledger is not an object")
                        required = {"version", "date", "reserved", "daily_limit"}
                        if not required.issubset(loaded):
                            raise ValueError("budget ledger fields are missing")
                        if type(loaded["version"]) is not int or loaded["version"] != 1:
                            raise ValueError("budget ledger version is invalid")
                        if not isinstance(loaded["date"], str):
                            raise ValueError("budget ledger date is invalid")
                        parsed_date = time.strptime(loaded["date"], "%Y-%m-%d")
                        if time.strftime("%Y-%m-%d", parsed_date) != loaded["date"]:
                            raise ValueError("budget ledger date is invalid")
                        if type(loaded["reserved"]) is not int or not 0 <= loaded["reserved"] <= 90:
                            raise ValueError("budget ledger count is invalid")
                        if type(loaded["daily_limit"]) is not int or not 0 <= loaded["daily_limit"] <= 90:
                            raise ValueError("budget ledger limit is invalid")
                        if loaded["date"] > today:
                            raise ValueError("budget ledger date is in the future")
                        record = loaded
                    except (OSError, TypeError, ValueError) as exc:
                        raise OSError(
                            "OpenAlex content budget ledger is unreadable"
                        ) from exc
                reserved = record["reserved"] if record.get("date") == today else 0
                if reserved >= daily_limit:
                    return False
                _atomic_write_json(
                    budget_path,
                    {
                        "version": 1,
                        "date": today,
                        "reserved": reserved + 1,
                        "daily_limit": daily_limit,
                    },
                )
                return True
            finally:
                try:
                    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass


def _openalex_content_pdf_url(work: Any) -> str | None:
    if not isinstance(work, dict):
        return None
    has_content = work.get("has_content") or {}
    content_urls = work.get("content_urls") or {}
    content_url = content_urls.get("pdf") if isinstance(content_urls, dict) else None
    if not content_url and isinstance(has_content, dict) and has_content.get("pdf"):
        work_id = str(work.get("id") or "").rstrip("/").rsplit("/", 1)[-1]
        if work_id.startswith("W"):
            content_url = f"https://content.openalex.org/works/{work_id}.pdf"
    return content_url
