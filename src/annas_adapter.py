"""Anna's Archive access via Playwright + system Chrome.

Plain HTTP clients (curl, requests, node) get a DDoS-Guard JS challenge on
every Anna's endpoint, so the node biblio-mcp provider cannot reach Anna's.
A real browser passes the challenge, which makes this adapter the working
Anna's path: search result pages and /md5 record pages load, and "Slow
Partner Server" links yield real file downloads after a ~4-minute timer.

Mirror: ``ANNAS_BASE_URL`` (default ``https://annas-archive.gl``, the
operator-confirmed working mirror). ``annas-archive.li`` is a parked
trap domain — never use it.

Slow but functional: budget ~30-90s per search (challenge) and ~6-10min
per book download (challenge + slow-server timer + transfer). Every
failure returns empty/None; callers fall through to the next source.

Environment:
    ANNAS_ENABLED            master switch (default: true)
    ANNAS_BASE_URL           mirror base (default: https://annas-archive.gl)
    ANNAS_SLOW_ATTEMPTS      slow servers to try per download (default: 2)
    ANNAS_TIMEOUT_SECONDS    per-download budget incl. timer (default: 600)
"""

from __future__ import annotations

import html as html_lib
import os
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from ssrf_policy import _safe_get

_CHROME_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
_MD5_RE = re.compile(r"/md5/([a-f0-9]{32})", re.I)
_SLOW_RE = re.compile(r'href="(/slow_download/[a-f0-9]{32}/\d+/\d+)"', re.I)
_CID_RE = re.compile(r"\b(Qm[A-Za-z0-9]{44}|bafy[A-Za-z0-9]{50,100})\b")
_TITLE_RE = re.compile(r"<title>(.*?)</title>", re.S | re.I)
_ANCHOR_RE = re.compile(
    r'<a\b[^>]*href="(/md5/[a-f0-9]{32})"[^>]*>(.*?)</a>', re.S | re.I
)
# Title anchors carry js-vim-focus and hold the clean title text; cover
# anchors (same href) wrap images/hidden fallback divs instead.
_TITLE_ANCHOR_RE = re.compile(
    r'<a\b[^>]*href="(/md5/[a-f0-9]{32})"[^>]*js-vim-focus[^>]*>(.*?)</a>',
    re.S | re.I,
)
_YEAR_RE = re.compile(r"\b(1[5-9]\d{2}|20\d{2})\b")
_FORMAT_RE = re.compile(r"\b(pdf|epub|mobi|djvu|azw3|fb2)\b", re.I)
_SIZE_RE = re.compile(r"(\d+(?:\.\d+)?\s?(?:KB|MB|GB))", re.I)


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _int_env(name: str, default: int) -> int:
    try:
        return max(1, int(os.environ.get(name, default)))
    except (TypeError, ValueError):
        return default


def annas_enabled() -> bool:
    return _env_flag("ANNAS_ENABLED", True)


def annas_base() -> str:
    return os.environ.get("ANNAS_BASE_URL", "https://annas-archive.gl").rstrip("/")


def _playwright_modules() -> Optional[tuple[Any, Optional[str]]]:
    """Return (sync_playwright, executable) or None when unusable."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return None
    try:
        from browser_utils import _BROWSER_EXECUTABLE

        executable = _BROWSER_EXECUTABLE
    except ImportError:
        executable = None
    if not executable or not Path(executable).exists():
        return None
    return sync_playwright, executable


def annas_available() -> bool:
    """Return True when the channel is enabled and launchable."""
    if not annas_enabled():
        return False
    return _playwright_modules() is not None


@contextmanager
def _annas_page(
    timeout_ms: int = 45000, accept_downloads: bool = False
) -> Iterator[tuple[Any, Any]]:
    """Yield (page, context) on a fresh stealth browser; closes everything."""
    modules = _playwright_modules()
    if modules is None:
        raise RuntimeError("Anna's channel unavailable (no Playwright/Chrome)")
    sync_playwright, executable = modules
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=executable,
            headless=True,
            args=[
                "--disable-blink-features=AutomationControlled",
                "--no-sandbox",
                "--disable-dev-shm-usage",
            ],
        )
        try:
            context = browser.new_context(
                user_agent=_CHROME_UA,
                locale="en-US",
                accept_downloads=accept_downloads,
            )
            try:
                context.add_init_script(
                    "Object.defineProperty(navigator, 'webdriver',"
                    " {get: () => undefined});"
                )
                page = context.new_page()
                try:
                    from browser_utils import _apply_stealth
                except ImportError:
                    _apply_stealth = None
                if _apply_stealth is not None:
                    try:
                        _apply_stealth(page)
                    except Exception:
                        pass
                page.set_default_timeout(timeout_ms)
                yield page, context
            finally:
                context.close()
        finally:
            browser.close()


def _wait_for_challenge(page: Any, timeout_ms: int = 90000) -> bool:
    """Wait until the DDoS-Guard challenge clears; False on timeout."""
    try:
        page.wait_for_function(
            "() => document.title.indexOf('DDoS-Guard') === -1",
            timeout=timeout_ms,
        )
        return True
    except Exception:
        return "ddos-guard" not in page.title().lower()


def _strip_tags(fragment: str) -> str:
    text = re.sub(r"<[^>]+>", " ", fragment)
    return html_lib.unescape(text)


def parse_search_results(
    html: str, base: str, limit: int = 10
) -> List[Dict[str, Any]]:
    """Extract book records from an Anna's search page (pure function)."""
    results: List[Dict[str, Any]] = []
    seen: set[str] = set()
    html = html or ""
    matches = list(_TITLE_ANCHOR_RE.finditer(html))
    if not matches:
        matches = list(_ANCHOR_RE.finditer(html))
    for index, match in enumerate(matches):
        if len(results) >= max(1, limit):
            break
        md5 = match.group(1).split("/")[-1].lower()
        if md5 in seen:
            continue
        text = _strip_tags(match.group(2))
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        # Title = first substantial line (cards lead with the title).
        title = next(
            (line for line in lines if len(line) > 3 and not line.startswith("[")),
            "",
        )
        if not title:
            continue
        seen.add(md5)
        # Card metadata (author/year/format/size) often sits just outside
        # the anchor; scan a trailing window bounded at the next card so
        # metadata never bleeds across records.
        window_end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else match.end() + 600
        )
        trailing = _strip_tags(html[match.end():min(window_end, match.end() + 600)])
        joined = " ".join(lines) + " " + " ".join(trailing.split())
        year_match = _YEAR_RE.search(joined)
        format_match = _FORMAT_RE.search(joined)
        size_match = _SIZE_RE.search(joined)
        results.append({
            "source": "annas",
            "md5": md5,
            "title": title[:300],
            "year": year_match.group(1) if year_match else None,
            "format": format_match.group(1).upper() if format_match else None,
            "size": size_match.group(1) if size_match else None,
            "url": f"{base}/md5/{md5}",
        })
    return results


def parse_md5_page(html: str, base: str) -> Dict[str, Any]:
    """Extract title, slow-server links, and IPFS CIDs (pure function)."""
    html = html or ""
    title_match = _TITLE_RE.search(html)
    title = ""
    if title_match:
        title = _strip_tags(title_match.group(1)).strip()
        title = re.sub(r"\s*[–-]\s*Anna[’']s Archive\s*$", "", title).strip()
    slow_links = [
        f"{base}{href}"
        for href in dict.fromkeys(_SLOW_RE.findall(html))
    ]
    cids = list(dict.fromkeys(_CID_RE.findall(html)))
    # bafy CIDs resolve far more reliably than legacy Qm CIDs.
    cids.sort(key=lambda cid: (not cid.startswith("bafy"), cid))
    return {
        "title": title,
        "slow_links": slow_links,
        "ipfs_cids": cids,
        "ipfs_cid": cids[0] if cids else None,
    }


def annas_ipfs_gateways() -> List[str]:
    """Ordered IPFS gateways (filebase first: verified from this network)."""
    raw = os.environ.get("ANNAS_IPFS_GATEWAYS", "")
    if raw.strip():
        return [entry.strip().rstrip("/") for entry in raw.split(",") if entry.strip()]
    return [
        "https://ipfs.filebase.io/ipfs",
        "https://gateway.pinata.cloud/ipfs",
        "https://dweb.link/ipfs",
        "https://ipfs.io/ipfs",
        "https://nftstorage.link/ipfs",
        "https://4everland.io/ipfs",
        "https://cloudflare-ipfs.com/ipfs",
        "https://gateway.ipfs.io/ipfs",
        "https://w3s.link/ipfs",
    ]


def _sniff_extension(head: bytes) -> Optional[str]:
    """Map magic bytes to a file extension (pure function)."""
    head = bytes(head or b"")
    if head.startswith(b"%PDF"):
        return ".pdf"
    if head.startswith(b"PK"):
        return ".epub" if b"epub" in head[:300].lower() else ".zip"
    return None


def search_annas_books(query: str, limit: int = 10) -> List[Dict[str, Any]]:
    """Search Anna's via browser; returns [] on any failure."""
    query = (query or "").strip()
    if not query or not annas_available():
        return []
    import urllib.parse

    base = annas_base()
    try:
        with _annas_page() as (page, _context):
            page.goto(
                f"{base}/search?q={urllib.parse.quote(query)}",
                wait_until="domcontentloaded",
                timeout=60000,
            )
            if not _wait_for_challenge(page):
                return []
            try:
                # Title anchors (not sidebar cover links) prove the result
                # list itself rendered.
                page.wait_for_selector("a.js-vim-focus", timeout=45000)
            except Exception:
                return []
            page.wait_for_timeout(3000)
            return parse_search_results(page.content(), base, limit=limit)
    except Exception:
        return []


def annas_book_details(md5: str) -> Dict[str, Any]:
    """Fetch an /md5 record page; returns {} on any failure."""
    md5 = (md5 or "").strip().lower()
    if not md5 or not annas_available():
        return {}
    base = annas_base()
    try:
        with _annas_page() as (page, _context):
            page.goto(
                f"{base}/md5/{md5}",
                wait_until="domcontentloaded",
                timeout=60000,
            )
            if not _wait_for_challenge(page):
                return {}
            try:
                page.wait_for_selector('a[href^="/slow_download/"]', timeout=30000)
            except Exception:
                pass
            page.wait_for_timeout(2000)
            details = parse_md5_page(page.content(), base)
            details["md5"] = md5
            details["url"] = f"{base}/md5/{md5}"
            return details
    except Exception:
        return {}


def _reveal_direct_href(page: Any, base: str, deadline_s: float) -> Optional[str]:
    """Wait for the slow page to reveal its direct partner file URL.

    The control is an anchor with target=_blank, so clicking would open a
    new tab; reading the href and fetching it (with the session's cookies)
    is equivalent and far more robust. Tolerates timer-page navigations.
    """
    import time as _time

    end = _time.monotonic() + max(30, deadline_s)
    while _time.monotonic() < end:
        try:
            url = page.url
        except Exception:
            url = ""
        if url.startswith("http") and not url.startswith(base):
            return url
        try:
            hrefs = page.eval_on_selector_all(
                "a",
                "els => els"
                " .filter(e => /download now/i.test((e.innerText||''))"
                " && (e.getAttribute('href')||'').startsWith('http'))"
                " .map(e => e.getAttribute('href'))",
            )
        except Exception:
            hrefs = []
        if hrefs:
            return hrefs[0]
        try:
            page.wait_for_timeout(5000)
        except Exception:
            break
    return None


def _fetch_direct_file(
    url: str, cookies: List[Dict[str, Any]], output_path: str, timeout: int = 180
) -> Tuple[bool, Optional[str]]:
    """Stream a partner file URL to disk with browser cookies.

    TLS verification is never skipped: a host with a broken certificate
    fails here and the caller moves to the next slow server.
    """
    import requests

    jar: Dict[str, str] = {}
    for cookie in cookies or []:
        name = cookie.get("name")
        value = cookie.get("value")
        if name and value is not None:
            jar[name] = value
    try:
        session = requests.Session()
        session.headers["User-Agent"] = _CHROME_UA
        session.headers["Referer"] = annas_base() + "/"
        session.headers["Accept"] = "*/*"
        with _safe_get(session, url, timeout=timeout, cookies=jar) as resp:
            status = int(resp.status_code)
            if status != 200:
                return False, f"HTTP {status}"
            content_type = (resp.headers.get("content-type") or "").lower()
            if "text/html" in content_type:
                return False, "partner returned HTML, not a file"
            total = 0
            with open(output_path, "wb") as handle:
                for chunk in resp.iter_content(chunk_size=256 * 1024):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    total += len(chunk)
            if total < 1024:
                Path(output_path).unlink(missing_ok=True)
                return False, f"file too small ({total}B)"
            with open(output_path, "rb") as handle:
                head = handle.read(64).lstrip().lower()
            if head.startswith(b"<!doctype") or head.startswith(b"<html"):
                Path(output_path).unlink(missing_ok=True)
                return False, "partner returned HTML, not a file"
            return True, None
    except Exception as exc:
        Path(output_path).unlink(missing_ok=True)
        return False, f"{type(exc).__name__}: {str(exc)[:200]}"


def _page_says_queue_full(page: Any) -> bool:
    try:
        text = (
            (page.inner_text("body", timeout=10000) or "") + " " + (page.title() or "")
        ).lower()
    except Exception:
        return False
    return any(
        marker in text
        for marker in ("queue is full", "server is busy", "try another server", "all slots")
    )


def download_annas_ipfs(
    cid: str,
    output_path: str,
    timeout: int = 120,
) -> Tuple[Optional[str], Optional[str]]:
    """Fetch a CID through rotated IPFS gateways; returns (path, error)."""
    cid = (cid or "").strip()
    if not cid:
        return None, "empty CID"
    errors: List[str] = []
    for gateway in annas_ipfs_gateways():
        url = f"{gateway}/{cid}"
        ok, reason = _fetch_direct_file(url, [], output_path, timeout=timeout)
        if ok:
            final_path = _with_sniffed_suffix(output_path)
            return final_path, None
        errors.append(f"{gateway.split('/')[2]}: {reason}")
    return None, "; ".join(errors)[:400] or "all gateways failed"


def _with_sniffed_suffix(path: str) -> str:
    """Rename a fresh download by magic bytes when its suffix is generic."""
    current = Path(path)
    if current.suffix.lower() not in ("", ".annas", ".dat"):
        return path
    try:
        with open(path, "rb") as handle:
            suffix = _sniff_extension(handle.read(512))
    except OSError:
        return path
    if not suffix:
        return path
    target = current.with_suffix(suffix)
    try:
        os.replace(path, target)
    except OSError:
        return path
    return str(target)


def download_annas_book(
    md5: str,
    output_path: str,
    timeout: Optional[int] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Download a book: IPFS fast path first, Slow Servers second.

    Returns (path, error). Budget covers challenge + record page +
    slow-server timer + transfer. Tries up to ANNAS_SLOW_ATTEMPTS
    servers before giving up.
    """
    md5 = (md5 or "").strip().lower()
    if not md5:
        return None, "empty md5"
    if not annas_available():
        return None, "Anna's channel unavailable (no Playwright/Chrome)"
    budget = timeout if timeout is not None else _int_env("ANNAS_TIMEOUT_SECONDS", 600)
    attempts = _int_env("ANNAS_SLOW_ATTEMPTS", 2)
    base = annas_base()
    last_error = "no slow server yielded a file"
    try:
        with _annas_page(timeout_ms=60000, accept_downloads=True) as (page, _context):
            page.goto(
                f"{base}/md5/{md5}",
                wait_until="domcontentloaded",
                timeout=60000,
            )
            if not _wait_for_challenge(page):
                return None, "DDoS-Guard challenge did not clear"
            try:
                page.wait_for_selector('a[href^="/slow_download/"]', timeout=20000)
            except Exception:
                pass
            try:
                record = parse_md5_page(page.content(), base)
            except Exception:
                record = {}
            # Fast path: IPFS CID via public gateways (no timer, no
            # ISP-intercepted partner hosts). Minutes faster when it hits.
            for cid in record.get("ipfs_cids") or []:
                path, error = download_annas_ipfs(cid, output_path)
                if path:
                    return path, None
                last_error = f"IPFS: {error}"
            try:
                page.wait_for_selector(
                    'a[href^="/slow_download/"]', timeout=45000
                )
            except Exception:
                return None, _diagnose_record_page(page)
            hrefs = page.eval_on_selector_all(
                'a[href^="/slow_download/"]',
                "els => els.map(e => e.getAttribute('href'))",
            ) or []
            hrefs = [href for href in dict.fromkeys(hrefs) if href]
            if not hrefs:
                return None, "no slow-server links on record page"
            record_url = f"{base}/md5/{md5}"
            for index in range(min(max(1, attempts), len(hrefs))):
                # Click through from the record page (never goto the slow
                # URL directly): the timer page requires record-page
                # referer/JS state, else it serves a dead page.
                try:
                    page.goto(record_url, wait_until="domcontentloaded", timeout=60000)
                    page.wait_for_selector('a[href^="/slow_download/"]', timeout=30000)
                    page.locator('a[href^="/slow_download/"]').nth(index).click()
                except Exception as exc:
                    last_error = f"slow server #{index + 1}: navigation failed ({exc})"
                    continue
                try:
                    page.wait_for_load_state("domcontentloaded", timeout=30000)
                except Exception:
                    pass
                if _page_says_queue_full(page):
                    last_error = f"slow server #{index + 1}: queue full, trying next"
                    continue
                # Read the revealed partner href and fetch it directly (with
                # session cookies) instead of clicking: the control opens a
                # new tab, which download listeners miss.
                href = _reveal_direct_href(
                    page, base, max(300, budget // max(1, attempts))
                )
                if href is None:
                    last_error = (
                        f"slow server #{index + 1}: no file link revealed "
                        f"({_describe_page(page)})"
                    )
                    continue
                final_path = output_path
                if Path(output_path).suffix.lower() in ("", ".annas"):
                    import urllib.parse as _urlparse

                    url_suffix = Path(
                        _urlparse.unquote(_urlparse.urlparse(href).path)
                    ).suffix
                    if url_suffix and len(url_suffix) <= 6:
                        final_path = str(Path(output_path).with_suffix(url_suffix))
                try:
                    cookies = _context.cookies()
                except Exception:
                    cookies = []
                ok, reason = _fetch_direct_file(href, cookies, final_path)
                if not ok:
                    last_error = f"slow server #{index + 1}: {reason}"
                    continue
                return final_path, None
    except Exception as exc:
        last_error = f"browser session failed: {type(exc).__name__}: {str(exc)[:150]}"
    return None, last_error


def _describe_page(page: Any) -> str:
    """One-line snapshot of a page for error messages."""
    try:
        title = (page.title() or "").strip()
    except Exception:
        title = ""
    try:
        body = " ".join((page.inner_text("body", timeout=10000) or "").split())[:220]
    except Exception:
        body = ""
    return f"title={title[:80]!r} body={body!r}"


def _diagnose_record_page(page: Any) -> str:
    """Describe a record page that never showed slow-server links."""
    try:
        title = page.title() or ""
    except Exception:
        title = ""
    try:
        body = (page.inner_text("body") or "")[:500].lower()
    except Exception:
        body = ""
    if "ddos" in title.lower() or "ddos" in body:
        return "DDoS-Guard challenge did not clear"
    for marker in ("rate limit", "too many requests", "try again later", "blocked"):
        if marker in body or marker in title.lower():
            return f"Anna's is throttling this IP ({marker}); wait and retry"
    if "not found" in title.lower() or "404" in body[:100]:
        return "record page not found (bad md5?)"
    return f"no slow-server links on record page (title: {title[:80] or 'empty'})"
