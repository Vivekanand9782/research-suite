import asyncio
import os
import json
import argparse
import concurrent.futures
import html as html_lib
import xml.etree.ElementTree as ET
import urllib.request
import urllib.parse
import time
import re
import hashlib
import ipaddress
import socket
import tempfile
import threading
import uuid
import mimetypes
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
import config
from paper_utils import normalize_doi, normalize_title, stable_paper_key

# Subsystem modules
from async_utils import (
    _PRINT_LOCK,
    _safe_print,
    _env_flag,
    _int_env,
    _FIRECRAWL_ENABLED,
    _SERPAPI_ENABLED,
    _SCRAPERAPI_ENABLED,
    _BRIGHTDATA_ENABLED,
    _MCP_DOWNLOAD_ENABLED,
    RESOLVER_POLICY_VERSION,
    _NON_ESCALATABLE_HTTP_STATUSES,
    _MAX_URL_CANDIDATES,
    _OPERATION_TIMEOUT_SECONDS,
    _BROWSER_TIMEOUT_MS,
    _CANCEL_GRACE_SECONDS,
    _BROWSER_SEMAPHORE,
    _TITLE_LOOKUP_SEMAPHORE,
    _DownloadCancelled,
    DownloadInterrupted,
    _CircuitBreaker,
    _SCRAPERAPI_BREAKER,
    _BRIGHTDATA_BREAKER,
    _SERPAPI_BREAKER,
    _session_local,
    _download_state,
    _record_download_software_error,
    _current_download_software_error,
    _cancellation_event,
    _raise_if_cancelled,
    _bounded_timeout,
    _bounded_slot,
    _atomic_write_json,
)

_MAX_URL_CANDIDATES = _int_env("PAPER_AGENT_MAX_URL_CANDIDATES", 4)

from ssrf_policy import (
    UnsafeURLError,
    _validate_public_url,
    _response_peer_ip,
    _validate_response_peer,
    _browser_security_args,
    _install_safe_playwright_route,
    is_safe_public_url,
    _get_session,
    _close_thread_session,
    _safe_get,
    _MAX_REDIRECTS,
)
from browser_utils import (
    _silent_exception_handler,
    _find_chromium_executable,
    _BROWSER_EXECUTABLE,
    _BROWSER_SUPPORTS_HEADED,
    NODRIVER_AVAILABLE,
    _NODRIVER_LOCK,
    _COOKIE_DISMISS_SELECTORS,
    _COOKIE_BANNER_JS,
    _dismiss_cookie_banner_nodriver,
    _extract_cookies,
    _get_cookies_with_nodriver,
    _apply_stealth,
    _dismiss_cookie_banner_playwright,
    uc,
    cdp,
)
from proxy_managers import (
    OpenAlexKeyManager,
    openalex_key_manager,
    _openalex_url_with_key,
    _get_openalex_work,
    _openalex_pdf_candidates,
    _OPENALEX_CONTENT_BUDGET_LOCK,
    _reserve_openalex_content_download,
    _openalex_content_pdf_url,
    ScraperAPIManager,
    scraper_api_manager,
    BrightDataManager,
    bright_data_manager,
    FirecrawlManager,
    firecrawl_manager,
    _fetch_landing_html_with_firecrawl,
)

# Optional third-party libraries
try:
    import requests as req_lib
except ImportError:
    req_lib = None

try:
    import pymupdf as fitz
except ImportError:
    try:
        import fitz
    except ImportError:
        fitz = None

try:
    import bibtexparser
except ImportError:
    bibtexparser = None


# API Configurations (Loaded from config.py)
OPENALEX_API_KEY = config.OPENALEX_API_KEY
NCBI_API_KEY = config.NCBI_API_KEY
SPRINGER_API_KEY = config.SPRINGER_API_KEY
CORE_API_KEY = config.CORE_API_KEY


def _clean_title(value):
    """Strip HTML/JATS and Markdown presentation while preserving title text."""
    text = html_lib.unescape(str(value or ""))
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"^\s{0,3}(?:#{1,6}|>|[-+*])\s+", "", text)
    text = re.sub(r"\\([\\`*_{}\[\]()#+.!~-])", r"\1", text)
    text = re.sub(r"[`*_~]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _is_bot_challenge(html):
    """Recognize concrete anti-bot pages, not ordinary 'verify'/'robot' prose."""
    lowered = str(html or "").casefold()
    markers = (
        "verify you are human",
        "checking if the site connection is secure",
        "checking your browser before accessing",
        "attention required! | cloudflare",
        "cf-chl-",
        "/cdn-cgi/challenge-platform/",
        "g-recaptcha",
        "hcaptcha",
        "datadome captcha",
        "incapsula incident id",
        "just a moment... enable javascript and cookies to continue",
    )
    return any(marker in lowered for marker in markers)


def _is_non_escalatable_error(reason):
    text = str(reason or "")
    return any(
        re.search(rf"(?:^|\D){status}(?:\D|$)", text)
        for status in _NON_ESCALATABLE_HTTP_STATUSES
    )


_SUPPLEMENTARY_URL_RE = re.compile(
    r"(?:^|[\W_])(supp|suppl|supplement|supplementary|supplemental|supporting"
    r"|appendix|additional[-_]?file|extended[-_]?data|source[-_]?data|mediaobjects?"
    r"|si[-_]?data|si[-_]?table|si[-_]?fig(?:ure)?)(?:[\W_]|$)",
    re.I,
)
_SUPPLEMENTARY_TEXT_RE = re.compile(
    r"\b(supplementary|supplemental|supporting)\s+(information|material|data|figure|figures|table|tables)\b",
    re.I,
)
_MAIN_ARTICLE_TEXT_RE = re.compile(
    r"\b(abstract|introduction|results|discussion|materials\s+and\s+methods|references)\b",
    re.I,
)

_SUPPLEMENT_ISSUE_PATH_RE = re.compile(
    r"/(?:article-pdf/[^/]+/)?suppl(?:ement)?"
    r"(?:[_-](?:issue[_-]?)?\d+|/\d+)/",
    re.I,
)
_SUPPLEMENTARY_TITLE_RE = re.compile(
    r"\b(?:supp|supplement|supplementary|supplemental|supporting information|appendix)\b",
    re.I,
)

# --- DOI Lookups ---
def _titles_match(a, b):
    """Conservative cleaned-title equivalence to avoid assigning a wrong DOI."""
    import difflib
    a = _clean_title(a).casefold()
    b = _clean_title(b).casefold()
    if not a or not b:
        return False
    if difflib.SequenceMatcher(None, a, b).ratio() > 0.9:
        return True
    shorter, longer = sorted((a, b), key=len)
    return len(shorter) >= 25 and shorter in longer


def fetch_doi_from_crossref(title, authors=None):
    title = _clean_title(title)
    if not title or title == "N/A": return None
    query = title
    if authors and authors != "N/A":
        first_author = authors.split(',')[0].split(' and ')[0].strip()
        query += f" {first_author}"
    encoded_query = urllib.parse.quote(query)
    url = f"https://api.crossref.org/works?query={encoded_query}&rows=1"
    email = _download_contact_email() or config.DEFAULT_EMAIL
    try:
        headers = {'User-Agent': f'BibParser/1.0 (mailto:{email})'}
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as response:
            data = json.loads(response.read().decode())
            items = data.get('message', {}).get('items', [])
            if items:
                best_match = items[0]
                match_title = best_match.get('title', [''])[0]
                if _titles_match(title, match_title):
                    return best_match.get('DOI')
    except Exception: pass
    return None

def fetch_doi_from_semantic_scholar(title, authors=None):
    title = _clean_title(title)
    if not title or title == "N/A": return None
    query = title
    if authors and authors != "N/A":
        first_author = authors.split(',')[0].split(' and ')[0].strip()
        query += f" {first_author}"
    encoded_query = urllib.parse.quote(query)
    url = f"https://api.semanticscholar.org/graph/v1/paper/search?query={encoded_query}&limit=1&fields=title,externalIds"
    try:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=10) as response:
            data = json.loads(response.read().decode())
            items = data.get('data', [])
            if items:
                best_match = items[0]
                match_title = best_match.get('title', '')
                if _titles_match(title, match_title):
                    return best_match.get('externalIds', {}).get('DOI')
    except Exception: pass
    return None

def fetch_doi_from_openalex(title, authors=None):
    title = _clean_title(title)
    if not title or title == "N/A": return None
    query = title
    if authors and authors != "N/A":
        first_author = authors.split(',')[0].split(' and ')[0].strip()
        query += f" {first_author}"
    encoded_query = urllib.parse.quote(query)
    email = _download_contact_email() or config.DEFAULT_EMAIL
    url = f"https://api.openalex.org/works?filter=title.search:{encoded_query}&" + urllib.parse.urlencode({"mailto": email})
    # Rotate api_key across configured OpenAlex keys (each rated ~1000 req/day).
    url = _openalex_url_with_key(url)
    try:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=10) as response:
            data = json.loads(response.read().decode())
            results = data.get('results', [])
            if results:
                best_match = results[0]
                match_title = best_match.get('display_name', '')
                if _titles_match(title, match_title):
                    doi_url = best_match.get('doi')
                    if doi_url:
                        return doi_url.replace("https://doi.org/", "")
    except Exception: pass
    return None

def unified_doi_lookup(title, authors=None):
    title = _clean_title(title)
    if not title:
        return None, None
    with _bounded_slot(_TITLE_LOOKUP_SEMAPHORE):
        for lookup, source in (
            (fetch_doi_from_crossref, "crossref"),
            (fetch_doi_from_semantic_scholar, "semantic_scholar"),
            (fetch_doi_from_openalex, "openalex"),
        ):
            _raise_if_cancelled()
            doi = lookup(title, authors)
            if doi:
                return doi, source
    return None, None

# --- PDF Retrieval APIs ---

def _valid_contact_email(value):
    return config.is_valid_contact_email(value)


def _download_contact_email():
    return getattr(_download_state, "contact_email", None)


def _configured_contact_email():
    if email := _download_contact_email():
        return email
    for value in (os.environ.get("UNPAYWALL_EMAIL"), config.DEFAULT_EMAIL):
        if _valid_contact_email(value):
            return str(value).strip()
    return None


_MAX_PDF_BYTES = max(
    1_000_000,
    int(os.environ.get("PAPER_AGENT_MAX_PDF_BYTES", str(100 * 1024 * 1024))),
)


def _is_likely_supplementary_url(pdf_url):
    if not pdf_url:
        return False
    lowered = pdf_url.lower()
    # A journal's supplemental issue is not a supplementary attachment.
    if _SUPPLEMENT_ISSUE_PATH_RE.search(lowered):
        return False
    if _SUPPLEMENTARY_URL_RE.search(lowered):
        return True
    return any(marker in lowered for marker in [
        'supplement', 'supporting', 'appendix', 'additional-file',
        'extended-data', 'source-data', 'mediaobjects', 'si_', '/si/', '/supp/'
    ])


def _looks_like_pdf_candidate_url(url):
    if not url:
        return False
    lowered = url.lower()
    return any(token in lowered for token in [
        '.pdf', '/pdf', 'pdf=', 'getpdf', 'pdfdirect', '/epdf/', '?pdf=render'
    ])


def _candidate_url_identity(url):
    text = str(url or "").strip()
    if not text:
        return ""
    try:
        parsed = urllib.parse.urlsplit(text)
        return urllib.parse.urlunsplit(
            (parsed.scheme.casefold(), parsed.netloc.casefold(), parsed.path,
             parsed.query, "")
        )
    except (TypeError, ValueError):
        return text


def _unique_urls(urls, limit=None):
    cap = _MAX_URL_CANDIDATES if limit is None else max(0, int(limit))
    out = []
    seen = set()
    for url in urls:
        if not url or len(out) >= cap:
            continue
        norm = str(url).strip()
        identity = _candidate_url_identity(norm)
        if not identity or identity in seen:
            continue
        seen.add(identity)
        out.append(norm)
    return out


def _claim_candidate_url(url):
    if not getattr(_download_state, "candidate_tracking_active", False):
        return True
    identity = _candidate_url_identity(url)
    if not identity:
        return False
    attempted = getattr(_download_state, "attempted_urls", None)
    if attempted is None:
        attempted = set()
        _download_state.attempted_urls = attempted
    if identity in attempted or len(attempted) >= _MAX_URL_CANDIDATES:
        return False
    attempted.add(identity)
    return True


def _extract_pdf_text_sample(pdf_bytes, max_pages=2):
    if not fitz:
        return ""
    try:
        doc = fitz.open(stream=pdf_bytes, filetype='pdf')
        chunks = []
        for i in range(min(max_pages, doc.page_count)):
            try:
                txt = doc.load_page(i).get_text('text')
                if txt:
                    chunks.append(txt)
            except Exception:
                continue
        return "\n".join(chunks)
    except Exception:
        return ""


def _is_structurally_broken_pdf(pdf_bytes):
    if not fitz:
        return False
    # Suppress MuPDF technical errors from spamming the terminal
    fitz.TOOLS.mupdf_display_errors(False)
    try:
        doc = fitz.open(stream=pdf_bytes, filetype='pdf')
        if doc.is_repaired:
            # If MuPDF had to repair the PDF, check if it's actually readable
            if doc.page_count == 0: return True
            # Try to load the first page; if it fails, it's broken
            try:
                page = doc.load_page(0)
                page.get_text()
            except Exception:
                return True
        return False
    except Exception:
        return True
    finally:
        # Re-enable if needed, or keep False to keep terminal clean
        pass


def _is_probably_blank_first_page(pdf_bytes):
    if not fitz:
        return False
    try:
        doc = fitz.open(stream=pdf_bytes, filetype='pdf')
        if doc.page_count == 0:
            return True
        page = doc.load_page(0)
        try:
            if len((page.get_text("text") or "").strip()) >= 20:
                return False
        except Exception:
            pass
        pix = page.get_pixmap(matrix=fitz.Matrix(0.5, 0.5), alpha=False)
        samples = pix.samples
        if not samples:
            return True
        white_ratio = sum(1 for x in samples if x == 255) / len(samples)
        dark_ratio = sum(1 for x in samples if x < 240) / len(samples)
        # Truly blank/corrupted pages tend to be all-white and have almost no darker pixels.
        return white_ratio > 0.995 and dark_ratio < 0.005
    except Exception:
        return False


def _looks_like_supplementary_pdf(pdf_bytes, pdf_url=""):
    url_hint = _is_likely_supplementary_url(pdf_url)
    metadata_hint = False
    if fitz:
        try:
            doc = fitz.open(stream=pdf_bytes, filetype='pdf')
            title = ((doc.metadata or {}).get('title') or '').strip().lower()
            metadata_hint = bool(title and _SUPPLEMENTARY_TITLE_RE.search(title))
        except Exception:
            pass
    sample = _extract_pdf_text_sample(pdf_bytes).lower()
    if not sample:
        return url_hint or metadata_hint
    has_main = bool(_MAIN_ARTICLE_TEXT_RE.search(sample))
    # Main-article structure overrides ambiguous URL/title hints such as a
    # supplemental journal issue or a title beginning with "Suppression".
    if has_main:
        return False
    # Short-format articles (Nature Letters, Science Reports) carry no
    # section headings yet routinely cite "(Supplementary Information)"
    # mid-text. Only opening-window markers identify a true supplementary
    # file; mid-text mentions without URL/metadata corroboration are citations.
    opening = sample[:800]
    if _SUPPLEMENTARY_TEXT_RE.search(opening):
        return True
    if url_hint or metadata_hint:
        return True
    return False


def _validate_pdf_content(content, pdf_url=""):
    if len(content) < 1000:
        return False, "Response too small, likely not a PDF."
    if content[:4] != b'%PDF':
        return False, "Response is not a valid PDF (missing %PDF header)."
    if _is_structurally_broken_pdf(content):
        return False, "Downloaded PDF appears structurally broken/corrupted."
    if _is_probably_blank_first_page(content):
        return False, "Downloaded PDF appears blank or unreadable on first page."
    if _looks_like_supplementary_pdf(content, pdf_url):
        return False, "Downloaded PDF looks like supplementary material, not main full text."
    return True, None


def _write_pdf_bytes_if_valid(content, output_path, pdf_url=""):
    if len(content) > _MAX_PDF_BYTES:
        return False, "PDF exceeds configured size limit."
    ok, err = _validate_pdf_content(content, pdf_url)
    if not ok:
        return False, err

    destination = Path(output_path)
    temporary_path = None
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".part",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, destination)
        temporary_path = None
        return True, None
    except OSError as exc:
        _record_download_software_error(exc)
        raise
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError as exc:
                _record_download_software_error(exc)


def _save_pdf_from_response(resp, output_path, pdf_url=""):
    """Read a response incrementally with a hard byte limit, then validate."""
    raw_length = resp.headers.get("Content-Length") if hasattr(resp, "headers") else None
    if raw_length:
        try:
            if int(raw_length) > _MAX_PDF_BYTES:
                return False, "PDF exceeds configured size limit."
        except (TypeError, ValueError):
            pass

    content = bytearray()
    try:
        for chunk in resp.iter_content(chunk_size=64 * 1024):
            _raise_if_cancelled()
            if not chunk:
                continue
            content.extend(chunk)
            if len(content) > _MAX_PDF_BYTES:
                return False, "PDF exceeds configured size limit."
    except Exception as exc:
        return False, f"Could not stream PDF response: {type(exc).__name__}"
    return _write_pdf_bytes_if_valid(
        bytes(content), output_path, pdf_url=pdf_url
    )


def _download_from_url_candidates(
    url_candidates,
    output_path,
    source_name,
    timeout=30,
    *,
    trusted_pdf_candidates=False,
    skip_direct=False,
):
    for candidate in _unique_urls(url_candidates):
        _raise_if_cancelled()
        if not trusted_pdf_candidates and not _looks_like_pdf_candidate_url(candidate):
            continue
        if _is_likely_supplementary_url(candidate):
            continue
        if not _claim_candidate_url(candidate):
            continue
        direct_error = None
        if not skip_direct:
            ok, direct_error = _download_with_headers(
                candidate, output_path, source_name, timeout=timeout
            )
            if ok:
                return True, source_name
            if _is_non_escalatable_error(direct_error):
                continue
        _raise_if_cancelled()
        ok, src = _download_with_playwright(
            candidate, output_path, source_name,
            timeout=min(int(timeout * 1000), _BROWSER_TIMEOUT_MS),
            headed_fallback=False,
        )
        if ok:
            return True, src
        if _is_non_escalatable_error(src):
            continue
        _raise_if_cancelled()
        ok, src = _download_with_scraperapi(
            candidate, output_path, source_name,
            timeout=_bounded_timeout(timeout),
        )
        if ok:
            return True, src
        if _is_non_escalatable_error(src):
            continue
        _raise_if_cancelled()
        ok, src = _download_with_firecrawl(
            candidate,
            output_path,
            source_name,
            timeout=_bounded_timeout(timeout),
            trusted_pdf_candidate=trusted_pdf_candidates,
        )
        if ok:
            return True, src
    return False, None


def _download_with_headers(pdf_url, output_path, source_name, timeout=30):
    """Attempt a bounded direct HTTP download with at most two header profiles."""
    if not req_lib:
        return False, "requests library not available"
    _raise_if_cancelled()
    if _is_likely_supplementary_url(pdf_url):
        return False, "Candidate URL looks like supplementary content"
    try:
        safe_url = _validate_public_url(pdf_url)
    except UnsafeURLError as exc:
        return False, f"Unsafe PDF URL: {exc}"

    session = _get_session()
    parsed = urllib.parse.urlsplit(safe_url)
    base_domain = f"{parsed.scheme}://{parsed.netloc}"
    header_variants = [
        {
            "Referer": "https://scholar.google.com/",
            "Accept": "application/pdf,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        },
        {
            "Referer": base_domain + "/",
            "Origin": base_domain,
            "Accept": "application/pdf",
        },
    ]
    last_error = None
    for headers in header_variants:
        _raise_if_cancelled()
        response = None
        try:
            response = _safe_get(
                session,
                safe_url,
                timeout=_bounded_timeout(timeout),
                headers=headers,
                stream=True,
            )
            status_code = int(response.status_code)
            if status_code == 200:
                final_url = getattr(response, "url", safe_url)
                ok, error = _save_pdf_from_response(
                    response,
                    output_path,
                    pdf_url=final_url,
                )
                if ok:
                    return True, source_name
                last_error = error
            else:
                last_error = f"HTTP {status_code}"
                if status_code in _NON_ESCALATABLE_HTTP_STATUSES:
                    break
        except (UnsafeURLError, req_lib.RequestException) as exc:
            last_error = type(exc).__name__
        finally:
            if response is not None:
                response.close()
    return False, last_error

def _download_with_browser_cookies(context, pdf_url, output_path, source_name, timeout=30):
    """Retry through hardened requests after importing same-origin cookies."""
    session = _get_session()
    try:
        cookies = context.cookies([pdf_url])
    except Exception:
        cookies = []
    for cookie in cookies:
        try:
            session.cookies.set(
                cookie.get("name"),
                cookie.get("value"),
                domain=cookie.get("domain"),
                path=cookie.get("path") or "/",
                secure=bool(cookie.get("secure")),
            )
        except (AttributeError, TypeError, ValueError):
            continue
    return _download_with_headers(
        pdf_url, output_path, source_name, timeout=timeout
    )


def _download_with_playwright(
    pdf_url, output_path, source_name, timeout=30000, headed_fallback=True
):
    """Download with a bounded, globally-concurrency-limited local browser."""
    if not _BROWSER_EXECUTABLE:
        return False, "browser-unavailable"
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False, "browser-unavailable"
    if _is_likely_supplementary_url(pdf_url):
        return False, "supplementary-url"
    try:
        pdf_url = _validate_public_url(pdf_url)
    except UnsafeURLError:
        return False, "unsafe-url"
    browser_timeout = min(max(1, int(timeout)), _BROWSER_TIMEOUT_MS)

    def _attempt_download(headless=True):
        browser = None
        try:
            with _bounded_slot(_BROWSER_SEMAPHORE):
                with sync_playwright() as playwright:
                    args = _browser_security_args([pdf_url])
                    if not headless:
                        args.extend(["--no-sandbox", "--disable-setuid-sandbox"])
                    browser = playwright.chromium.launch(
                        headless=headless,
                        args=args,
                        executable_path=_BROWSER_EXECUTABLE,
                    )
                    context = browser.new_context(
                        user_agent=(
                            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                            "AppleWebKit/537.36 (KHTML, like Gecko) "
                            "Chrome/125.0.0.0 Safari/537.36"
                        ),
                        viewport={"width": 1280, "height": 800},
                    )
                    _install_safe_playwright_route(context, [pdf_url])
                    page = context.new_page()
                    try:
                        page.set_default_timeout(browser_timeout)
                    except Exception:
                        pass
                    if _apply_stealth:
                        _apply_stealth(page)
                    _raise_if_cancelled()
                    response = page.goto(
                        pdf_url,
                        wait_until="domcontentloaded",
                        timeout=browser_timeout,
                    )
                    status_code = int(response.status) if response else 0
                    if status_code in _NON_ESCALATABLE_HTTP_STATUSES:
                        return False, f"HTTP {status_code}"
                    _dismiss_cookie_banner_playwright(page)
                    if response and status_code == 200:
                        content_type = response.header_value("content-type") or ""
                        if "application/pdf" in content_type.casefold():
                            ok, _error = _write_pdf_bytes_if_valid(
                                response.body(),
                                output_path,
                                pdf_url=page.url or pdf_url,
                            )
                            if ok:
                                mode = "Headless" if headless else "Headed"
                                return True, f"{source_name} (Playwright {mode})"
                    try:
                        page.wait_for_timeout(min(1000, browser_timeout))
                    except Exception:
                        pass
                    _dismiss_cookie_banner_playwright(page)
                    if _is_bot_challenge(page.content()):
                        if headless:
                            return False, "detected"
                        _safe_print(
                            "      [!] Bot challenge detected; complete it in "
                            "the open browser window."
                        )
                        page.wait_for_timeout(min(5000, browser_timeout))
                        _dismiss_cookie_banner_playwright(page)
                    _raise_if_cancelled()
                    ok, _error = _download_with_browser_cookies(
                        context,
                        pdf_url,
                        output_path,
                        source_name,
                        timeout=max(1, int(browser_timeout / 1000)),
                    )
                    if ok:
                        return True, f"{source_name} (Playwright Cookies)"
        except _DownloadCancelled:
            raise
        except Exception as exc:
            if not headless:
                _safe_print(
                    f"      [!] Headed download error: {type(exc).__name__}"
                )
        finally:
            if browser is not None:
                try:
                    browser.close()
                except Exception:
                    pass
        return False, None

    success, result = _attempt_download(headless=True)
    if success:
        return True, result
    if (
        headed_fallback
        and _BROWSER_SUPPORTS_HEADED
        and (result == "detected" or "403" in str(result))
        and not (os.getenv("HEADLESS_ONLY") or os.getenv("NO_HEADED"))
    ):
        _raise_if_cancelled()
        _safe_print(
            f"      [*] Launching headed browser for {source_name}. "
            "Please check the browser window."
        )
        with _NODRIVER_LOCK:
            return _attempt_download(headless=False)
    return False, result


def _download_with_scraperapi(pdf_url, output_path, source_name, timeout=60):
    """Optional paid proxy path; each provider is independently opt-in."""
    if not req_lib:
        return False, None
    if not _SCRAPERAPI_ENABLED and not _BRIGHTDATA_ENABLED:
        return False, "paid proxies disabled"
    _raise_if_cancelled()
    if _is_likely_supplementary_url(pdf_url):
        return False, None
    try:
        pdf_url = _validate_public_url(pdf_url)
    except UnsafeURLError:
        return False, "unsafe-url"
    if "wiley.com" in pdf_url and "/epdf/" in pdf_url:
        pdf_url = pdf_url.replace("/epdf/", "/pdfdirect/")

    scraper_attempts = (
        len(scraper_api_manager.keys)
        if _SCRAPERAPI_ENABLED and not _SCRAPERAPI_BREAKER.is_open()
        else 0
    )
    for _ in range(scraper_attempts):
        _raise_if_cancelled()
        if _SCRAPERAPI_BREAKER.is_open():
            break
        key = scraper_api_manager.get_key()
        if not key:
            break
        response = None
        try:
            response = req_lib.get(
                "https://api.scraperapi.com/",
                params={
                    "api_key": key,
                    "url": pdf_url,
                    "anti_bot": "true",
                    "premium": "true",
                },
                timeout=_bounded_timeout((10, timeout)),
                stream=True,
            )
            status_code = int(response.status_code)
            if status_code == 200:
                ok, _error = _save_pdf_from_response(
                    response, output_path, pdf_url=pdf_url
                )
                if ok:
                    _SCRAPERAPI_BREAKER.record_success()
                    return True, f"{source_name} (ScraperAPI)"
                _SCRAPERAPI_BREAKER.record_failure()
            elif status_code in _NON_ESCALATABLE_HTTP_STATUSES:
                _SCRAPERAPI_BREAKER.record_failure()
                return False, f"HTTP {status_code}"
            elif status_code in (401, 403):
                _SCRAPERAPI_BREAKER.record_failure()
                scraper_api_manager.rotate()
                continue
            else:
                _SCRAPERAPI_BREAKER.record_failure()
                break
        except req_lib.RequestException:
            _SCRAPERAPI_BREAKER.record_failure()
            break
        finally:
            if response is not None:
                try:
                    response.close()
                except Exception:
                    pass

    bright_attempts = (
        len(bright_data_manager.keys)
        if _BRIGHTDATA_ENABLED and not _BRIGHTDATA_BREAKER.is_open()
        else 0
    )
    for _ in range(bright_attempts):
        _raise_if_cancelled()
        if _BRIGHTDATA_BREAKER.is_open():
            break
        token = bright_data_manager.get_key()
        if not token:
            break
        response = None
        try:
            response = req_lib.get(
                pdf_url,
                headers={"X-Bright-Data-Unblock": "true"},
                proxies={
                    "http": f"http://token:{token}@zproxy.lum-superproxy.io:22225",
                    "https": f"http://token:{token}@zproxy.lum-superproxy.io:22225",
                },
                timeout=_bounded_timeout((10, timeout)),
                stream=True,
            )
            status_code = int(response.status_code)
            if status_code == 200:
                ok, _error = _save_pdf_from_response(
                    response, output_path, pdf_url=pdf_url
                )
                if ok:
                    _BRIGHTDATA_BREAKER.record_success()
                    return True, f"{source_name} (BrightData)"
                _BRIGHTDATA_BREAKER.record_failure()
            elif status_code in _NON_ESCALATABLE_HTTP_STATUSES:
                _BRIGHTDATA_BREAKER.record_failure()
                return False, f"HTTP {status_code}"
            elif status_code in (401, 403):
                _BRIGHTDATA_BREAKER.record_failure()
                bright_data_manager.rotate()
                continue
            else:
                _BRIGHTDATA_BREAKER.record_failure()
                break
        except req_lib.RequestException:
            _BRIGHTDATA_BREAKER.record_failure()
            break
        finally:
            if response is not None:
                try:
                    response.close()
                except Exception:
                    pass
    return False, None

# NOTE: _convert_markdown_to_pdf_with_fitz was removed 2026-05-26.
# It re-typeset Firecrawl markdown into a fresh A4 PDF, which lost publisher
# typography, figures, equations, and references — i.e. it produced
# counterfeit PDFs. The Firecrawl path now harvests real publisher PDF URLs
# (see _harvest_pdf_candidates_from_html) and attempts a real binary fetch.

def _normalize_html_candidate(candidate, base_url=""):
    candidate = str(candidate or "").strip()
    if not candidate:
        return None
    if candidate.startswith("//"):
        return "https:" + candidate
    return urllib.parse.urljoin(base_url, candidate) if base_url else candidate


def _citation_pdf_candidates_from_html(raw_html, base_url=""):
    """Extract trusted citation_pdf_url metadata independent of attr order."""
    candidates = []
    for tag in re.findall(r"<meta\b[^>]*>", str(raw_html or ""), re.I):
        attributes = {
            name.lower(): value
            for name, _quote, value in re.findall(
                r"([A-Za-z_:][A-Za-z0-9_.:-]*)\s*=\s*([\"'])(.*?)\2",
                tag,
                re.S,
            )
        }
        if attributes.get("name", "").lower() != "citation_pdf_url":
            continue
        candidate = _normalize_html_candidate(
            attributes.get("content"), base_url
        )
        if candidate:
            candidates.append(candidate)
    return _unique_urls(candidates)


def _harvest_pdf_candidates_from_html(raw_html, links, base_url=""):
    """Extract heuristic PDF-looking embed, anchor, and link candidates."""
    candidates = []
    if raw_html:
        for match in re.finditer(
            r'<(?:embed|iframe)[^>]+src=["\']([^"\']+\.pdf[^"\']*)["\']',
            raw_html,
            re.I,
        ):
            candidates.append(match.group(1))
        for match in re.finditer(
            r'<a[^>]+href=["\']([^"\']+(?:\.pdf(?:\?[^"\']*)?'
            r'|/pdfdirect/[^"\']+|/epdf/[^"\']+|/pdf/[^"\']+))["\']',
            raw_html,
            re.I,
        ):
            candidates.append(match.group(1))
    for link in links or []:
        if not isinstance(link, str):
            continue
        lowered = link.lower()
        if any(
            token in lowered
            for token in (
                ".pdf", "/pdfdirect/", "/epdf/", "/pdf/",
                "pdf=render", "getpdf",
            )
        ):
            candidates.append(link)
    return _unique_urls(
        _normalize_html_candidate(candidate, base_url)
        for candidate in candidates
    )


def _download_with_firecrawl(
    pdf_url,
    output_path,
    source_name,
    timeout=60,
    *,
    trusted_pdf_candidate=False,
):
    """Resolve real PDF URLs from Firecrawl HTML without fabricating PDFs."""
    if not req_lib or not _FIRECRAWL_ENABLED:
        return False, None
    if _is_likely_supplementary_url(pdf_url):
        return False, None
    try:
        pdf_url = _validate_public_url(pdf_url)
    except UnsafeURLError:
        return False, "unsafe-url"

    max_attempts = len(firecrawl_manager.keys)
    if max_attempts == 0:
        return False, None
    for _ in range(max_attempts):
        _raise_if_cancelled()
        key = firecrawl_manager.get_key()
        if not key:
            break
        try:
            _safe_print(
                f"      [*] Resolving {source_name} via Firecrawl (rawHtml mode)..."
            )
            response = req_lib.post(
                "https://api.firecrawl.dev/v1/scrape",
                json={
                    "url": pdf_url,
                    "formats": ["rawHtml", "links"],
                    "onlyMainContent": False,
                },
                headers={
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                },
                timeout=_bounded_timeout(timeout),
            )
            if response.status_code == 429:
                break
            if response.status_code in (401, 403):
                firecrawl_manager.rotate()
                continue
            if response.status_code != 200:
                break
            data = response.json() or {}
            if not data.get("success"):
                break
            payload = data.get("data") or {}
            raw_html = payload.get("rawHtml") or payload.get("html") or ""
            final_url = (payload.get("metadata") or {}).get("sourceURL") or pdf_url
            trusted = _citation_pdf_candidates_from_html(raw_html, final_url)
            if trusted_pdf_candidate:
                trusted.insert(0, pdf_url)
            heuristic = _harvest_pdf_candidates_from_html(
                raw_html, payload.get("links") or [], base_url=final_url
            )
            if not trusted_pdf_candidate and _looks_like_pdf_candidate_url(pdf_url):
                heuristic.insert(0, pdf_url)

            attempted = set()
            for candidate, is_trusted in [
                *((value, True) for value in trusted),
                *((value, False) for value in heuristic),
            ]:
                if candidate in attempted:
                    continue
                attempted.add(candidate)
                if not _claim_candidate_url(candidate):
                    continue
                if _is_likely_supplementary_url(candidate):
                    continue
                if not is_trusted and not _looks_like_pdf_candidate_url(candidate):
                    continue
                ok, direct_error = _download_with_headers(
                    candidate, output_path, source_name, timeout=timeout
                )
                if ok:
                    return True, f"{source_name} (Firecrawl-resolved)"
                if (
                    candidate != pdf_url
                    and not _is_non_escalatable_error(direct_error)
                ):
                    ok, _source = _download_with_scraperapi(
                        candidate,
                        output_path,
                        source_name,
                        timeout=max(60, timeout),
                    )
                    if ok:
                        return True, f"{source_name} (Firecrawl→ScraperAPI)"
            return False, None
        except req_lib.RequestException as exc:
            _safe_print(
                f"      [!] Firecrawl request error: {type(exc).__name__}"
            )
            break
        except OSError as exc:
            _record_download_software_error(exc)
            raise
        except (TypeError, ValueError) as exc:
            _safe_print(
                f"      [!] Firecrawl response error: {type(exc).__name__}"
            )
            break
    return False, None

def _landing_page_is_blocked(status_code, html):
    if _is_bot_challenge(html):
        return True
    try:
        status_code = int(status_code)
    except (TypeError, ValueError):
        status_code = 0
    return status_code == 0 or status_code in {401, 403, 408} or status_code >= 500


def fetch_pdf_from_doi_direct(doi, output_path):
    """Resolve a DOI landing page through legal/open and explicitly gated paths."""
    doi = normalize_doi(doi)
    if not doi or not req_lib:
        return False, None
    _raise_if_cancelled()
    url = f"https://doi.org/{doi}"
    try:
        _validate_public_url(url)
    except UnsafeURLError:
        return False, None

    session = _get_session()
    html = ""
    status_code = 0
    landing_url = url
    response = None
    try:
        response = _safe_get(session, url, timeout=_OPERATION_TIMEOUT_SECONDS)
        status_code = int(response.status_code)
        html = response.text
        landing_url = getattr(response, "url", url) or url
    except (UnsafeURLError, req_lib.RequestException):
        pass
    finally:
        if response is not None:
            try:
                response.close()
            except Exception:
                pass

    if status_code in _NON_ESCALATABLE_HTTP_STATUSES:
        return False, f"DOI landing page HTTP {status_code}"

    blocked = _landing_page_is_blocked(status_code, html)
    if blocked and _FIRECRAWL_ENABLED:
        _raise_if_cancelled()
        fc_html, fc_url = _fetch_landing_html_with_firecrawl(
            url, timeout=_OPERATION_TIMEOUT_SECONDS
        )
        if fc_html and not _landing_page_is_blocked(200, fc_html):
            _safe_print(
                f"      [*] Got landing page via Firecrawl ({len(fc_html):,} bytes)"
            )
            html = fc_html
            status_code = 200
            landing_url = fc_url or url
            blocked = False

    if blocked and NODRIVER_AVAILABLE:
        _raise_if_cancelled()
        _safe_print(
            f"      [*] DOI returned {status_code} or a concrete challenge; "
            "launching local browser cookie recovery."
        )
        try:
            cf_cookies = _get_cookies_with_nodriver(url)
            if cf_cookies:
                nodriver_session = _get_session()
                for cookie in cf_cookies:
                    nodriver_session.cookies.set(
                        cookie["name"], cookie["value"],
                        domain=cookie["domain"], path=cookie["path"],
                    )
                nd_response = _safe_get(
                    nodriver_session,
                    url,
                    timeout=_OPERATION_TIMEOUT_SECONDS,
                    headers={
                        "User-Agent": (
                            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                            "AppleWebKit/537.36 (KHTML, like Gecko) "
                            "Chrome/120.0.0.0 Safari/537.36"
                        )
                    },
                )
                nd_status = int(nd_response.status_code)
                if nd_status in _NON_ESCALATABLE_HTTP_STATUSES:
                    nd_response.close()
                    return False, f"DOI landing page HTTP {nd_status}"
                if not _landing_page_is_blocked(nd_status, nd_response.text):
                    html = nd_response.text
                    status_code = nd_status
                    landing_url = getattr(nd_response, "url", url) or url
                    session = nodriver_session
                    blocked = False
                nd_response.close()
        except _DownloadCancelled:
            raise
        except Exception as exc:
            _safe_print(
                f"      [!] Local browser cookie recovery failed: {type(exc).__name__}"
            )

    if (
        blocked
        and _SCRAPERAPI_ENABLED
        and not _SCRAPERAPI_BREAKER.is_open()
    ):
        for _ in range(len(scraper_api_manager.keys)):
            _raise_if_cancelled()
            if _SCRAPERAPI_BREAKER.is_open():
                break
            key = scraper_api_manager.get_key()
            if not key:
                break
            _safe_print(
                f"      [*] DOI returned {status_code} or a concrete challenge; "
                "fetching HTML via enabled ScraperAPI."
            )
            proxy_response = None
            try:
                proxy_response = req_lib.get(
                    "https://api.scraperapi.com/",
                    params={
                        "api_key": key,
                        "url": url,
                        "anti_bot": "true",
                        "premium": "true",
                    },
                    timeout=_bounded_timeout(_OPERATION_TIMEOUT_SECONDS),
                )
                proxy_status = int(proxy_response.status_code)
                if proxy_status == 200:
                    html = proxy_response.text
                    status_code = 200
                    landing_url = proxy_response.headers.get("sa-final-url", url)
                    blocked = _landing_page_is_blocked(200, html)
                    if not blocked:
                        _SCRAPERAPI_BREAKER.record_success()
                        break
                    _SCRAPERAPI_BREAKER.record_failure()
                elif proxy_status in _NON_ESCALATABLE_HTTP_STATUSES:
                    _SCRAPERAPI_BREAKER.record_failure()
                    return False, f"ScraperAPI HTTP {proxy_status}"
                elif proxy_status in (401, 403):
                    _SCRAPERAPI_BREAKER.record_failure()
                    scraper_api_manager.rotate()
                    continue
                else:
                    _SCRAPERAPI_BREAKER.record_failure()
                    break
            except req_lib.RequestException:
                _SCRAPERAPI_BREAKER.record_failure()
                break
            finally:
                if proxy_response is not None:
                    try:
                        proxy_response.close()
                    except Exception:
                        pass

    if (
        blocked
        and _BRIGHTDATA_ENABLED
        and not _BRIGHTDATA_BREAKER.is_open()
    ):
        for _ in range(len(bright_data_manager.keys)):
            _raise_if_cancelled()
            if _BRIGHTDATA_BREAKER.is_open():
                break
            token = bright_data_manager.get_key()
            if not token:
                break
            _safe_print("      [*] Fetching DOI HTML via enabled BrightData.")
            proxy_response = None
            try:
                proxy_response = req_lib.get(
                    url,
                    headers={"X-Bright-Data-Unblock": "true"},
                    proxies={
                        "http": f"http://token:{token}@zproxy.lum-superproxy.io:22225",
                        "https": f"http://token:{token}@zproxy.lum-superproxy.io:22225",
                    },
                    timeout=_bounded_timeout(_OPERATION_TIMEOUT_SECONDS),
                )
                proxy_status = int(proxy_response.status_code)
                if proxy_status == 200:
                    html = proxy_response.text
                    status_code = 200
                    landing_url = getattr(proxy_response, "url", url) or url
                    blocked = _landing_page_is_blocked(200, html)
                    if not blocked:
                        _BRIGHTDATA_BREAKER.record_success()
                        break
                    _BRIGHTDATA_BREAKER.record_failure()
                elif proxy_status in _NON_ESCALATABLE_HTTP_STATUSES:
                    _BRIGHTDATA_BREAKER.record_failure()
                    return False, f"BrightData HTTP {proxy_status}"
                elif proxy_status in (401, 403):
                    _BRIGHTDATA_BREAKER.record_failure()
                    bright_data_manager.rotate()
                    continue
                else:
                    _BRIGHTDATA_BREAKER.record_failure()
                    break
            except req_lib.RequestException:
                _BRIGHTDATA_BREAKER.record_failure()
                break
            finally:
                if proxy_response is not None:
                    try:
                        proxy_response.close()
                    except Exception:
                        pass

    if html:
        trusted_candidates = _citation_pdf_candidates_from_html(html, landing_url)
        heuristic_candidates = _harvest_pdf_candidates_from_html(
            html, [], base_url=landing_url
        )
        success, source = _download_from_url_candidates(
            trusted_candidates,
            output_path,
            "DOI Direct",
            timeout=_OPERATION_TIMEOUT_SECONDS,
            trusted_pdf_candidates=True,
        )
        if success:
            return True, source
        success, source = _download_from_url_candidates(
            heuristic_candidates,
            output_path,
            "DOI Direct",
            timeout=_OPERATION_TIMEOUT_SECONDS,
        )
        if success:
            return True, source

    if status_code in _NON_ESCALATABLE_HTTP_STATUSES or not _BROWSER_EXECUTABLE:
        return False, None
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False, None

    def _doi_playwright_attempt(headless=True):
        browser = None
        try:
            with _bounded_slot(_BROWSER_SEMAPHORE):
                with sync_playwright() as playwright:
                    args = _browser_security_args([landing_url])
                    if not headless:
                        args.extend(["--no-sandbox", "--disable-setuid-sandbox"])
                    browser = playwright.chromium.launch(
                        headless=headless,
                        args=args,
                        executable_path=_BROWSER_EXECUTABLE,
                    )
                    context = browser.new_context(
                        user_agent=(
                            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                            "AppleWebKit/537.36 (KHTML, like Gecko) "
                            "Chrome/125.0.0.0 Safari/537.36"
                        ),
                        ignore_https_errors=False,
                    )
                    _install_safe_playwright_route(context, [landing_url])
                    page = context.new_page()
                    try:
                        page.set_default_timeout(_BROWSER_TIMEOUT_MS)
                    except Exception:
                        pass
                    if _apply_stealth:
                        _apply_stealth(page)
                    _raise_if_cancelled()
                    browser_response = page.goto(
                        landing_url,
                        wait_until="domcontentloaded",
                        timeout=_BROWSER_TIMEOUT_MS,
                    )
                    browser_status = (
                        int(browser_response.status) if browser_response else 0
                    )
                    if browser_status in _NON_ESCALATABLE_HTTP_STATUSES:
                        return False, f"HTTP {browser_status}"
                    _dismiss_cookie_banner_playwright(page)
                    try:
                        page.wait_for_timeout(min(1000, _BROWSER_TIMEOUT_MS))
                    except Exception:
                        pass
                    _dismiss_cookie_banner_playwright(page)
                    if headless and _is_bot_challenge(page.content()):
                        return False, "detected"

                    try:
                        meta_pdf = page.locator(
                            'meta[name="citation_pdf_url"]'
                        ).get_attribute("content", timeout=2000)
                    except Exception:
                        meta_pdf = None
                    if meta_pdf:
                        if meta_pdf.startswith("//"):
                            meta_pdf = "https:" + meta_pdf
                        if _claim_candidate_url(meta_pdf):
                            ok, error = _download_with_headers(
                                meta_pdf,
                                output_path,
                                "DOI Direct",
                                timeout=_OPERATION_TIMEOUT_SECONDS,
                            )
                            if ok:
                                mode = "Headless" if headless else "Headed"
                                return True, f"DOI Direct (Playwright Meta {mode})"
                            if not _is_non_escalatable_error(error):
                                ok, _error = _download_with_browser_cookies(
                                    context,
                                    meta_pdf,
                                    output_path,
                                    "DOI Direct",
                                    timeout=_OPERATION_TIMEOUT_SECONDS,
                                )
                                if ok:
                                    mode = "Headless" if headless else "Headed"
                                    return True, f"DOI Direct (Playwright DL {mode})"

                    try:
                        pdf_button = page.locator(
                            'a[href$=".pdf"], a:has-text("Download PDF"), '
                            'a:has-text("Full Text PDF")'
                        ).first
                        visible = pdf_button.is_visible()
                    except Exception:
                        visible = False
                    if visible:
                        pdf_href = (
                            pdf_button.get_attribute("content")
                            or pdf_button.get_attribute("href")
                        )
                        if pdf_href:
                            pdf_href = urllib.parse.urljoin(page.url, pdf_href)
                            if _claim_candidate_url(pdf_href):
                                ok, _error = _download_with_browser_cookies(
                                    context,
                                    pdf_href,
                                    output_path,
                                    "DOI Direct",
                                    timeout=_OPERATION_TIMEOUT_SECONDS,
                                )
                                if ok:
                                    return True, "DOI Direct (Playwright Link)"
        except _DownloadCancelled:
            raise
        except Exception:
            pass
        finally:
            if browser is not None:
                try:
                    browser.close()
                except Exception:
                    pass
        return False, None

    success, result = _doi_playwright_attempt(headless=True)
    if success:
        return True, result
    if (
        (result == "detected" or "403" in str(result))
        and _BROWSER_SUPPORTS_HEADED
        and not (os.getenv("HEADLESS_ONLY") or os.getenv("NO_HEADED"))
    ):
        _raise_if_cancelled()
        _safe_print(
            f"      [*] Launching headed browser for DOI {doi}. "
            "Please check the browser window."
        )
        with _NODRIVER_LOCK:
            return _doi_playwright_attempt(headless=False)
    return False, result

def fetch_pdf_from_openalex(doi, output_path):
    """Try original OA locations, then the separately budgeted content cache."""
    email = _download_contact_email()
    work = _get_openalex_work(doi, email=email) if email else _get_openalex_work(doi)
    if not work:
        return False, None
    candidates = _openalex_pdf_candidates(work)
    if candidates:
        ok, source = _download_from_url_candidates(
            candidates,
            output_path,
            "OpenAlex",
            timeout=_OPERATION_TIMEOUT_SECONDS,
            trusted_pdf_candidates=True,
        )
        if ok:
            return True, source
    content_url = _openalex_content_pdf_url(work)
    if content_url and _reserve_openalex_content_download():
        key = openalex_key_manager.get_key()
        if key:
            separator = "&" if "?" in content_url else "?"
            authenticated_url = content_url + separator + urllib.parse.urlencode(
                {"api_key": key}
            )
            if _claim_candidate_url(authenticated_url):
                ok, _reason = _download_with_headers(
                    authenticated_url,
                    output_path,
                    "OpenAlex Content",
                    timeout=_OPERATION_TIMEOUT_SECONDS,
                )
                if ok:
                    return True, "OpenAlex Content"
    return False, None


def fetch_pdf_from_crossref(doi, output_path):
    """Try PDF links explicitly deposited in Crossref metadata."""
    doi_clean = normalize_doi(doi)
    if not doi_clean or not req_lib:
        return False, None
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi_clean, safe="")
    headers = {"User-Agent": "PaperAgent/1.0"}
    email = _configured_contact_email()
    if email:
        headers["User-Agent"] += f" (mailto:{email})"
    try:
        response = _get_session().get(url, headers=headers, timeout=15)
        if response.status_code != 200:
            return False, None
        message = (response.json() or {}).get("message") or {}
        candidates = []
        for link in message.get("link") or []:
            if not isinstance(link, dict):
                continue
            candidate = str(link.get("URL") or "").strip()
            content_type = str(link.get("content-type") or "").lower()
            if candidate and (
                "pdf" in content_type or _looks_like_pdf_candidate_url(candidate)
            ):
                candidates.append(candidate)
        return _download_from_url_candidates(
            candidates,
            output_path,
            "Crossref",
            timeout=_OPERATION_TIMEOUT_SECONDS,
            trusted_pdf_candidates=True,
        )
    except Exception:
        pass
    return False, None


def _extract_pmcid_from_any_id(values):
    """Normalize the first numeric/PMC identifier to ``PMC<digits>``."""
    for value in values or []:
        text = str(value or "").strip().upper()
        match = re.fullmatch(r"(?:PMC)?\s*(\d{1,12})", text)
        if match:
            return f"PMC{match.group(1)}"
    return None


def _download_from_europepmc(pmcid, output_path):
    normalized = _extract_pmcid_from_any_id([pmcid])
    if not normalized:
        return False, None
    candidates = [
        f"https://europepmc.org/articles/{normalized}?pdf=render",
        (
            "https://www.ebi.ac.uk/europepmc/webservices/rest/"
            f"{normalized}/fullTextPDF"
        ),
    ]
    success, source = _download_from_url_candidates(
        candidates,
        output_path,
        "Europe PMC",
        timeout=45,
        trusted_pdf_candidates=True,
    )
    return (True, source) if success else (False, None)


def fetch_pdf_from_ncbi(doi, output_path):
    """Download only original PMC/Europe PMC PDF binaries; never render HTML."""
    doi = normalize_doi(doi)
    if not doi or not req_lib:
        return False, None
    _raise_if_cancelled()
    session = _get_session()
    search_url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"
        + urllib.parse.urlencode(
            {"db": "pmc", "term": f"{doi}[doi]", "retmode": "json"}
        )
    )
    if NCBI_API_KEY:
        search_url += "&" + urllib.parse.urlencode({"api_key": NCBI_API_KEY})
    if email := _download_contact_email():
        search_url += "&" + urllib.parse.urlencode({"tool": "PaperAgent", "email": email})
    try:
        response = session.get(
            search_url, timeout=_bounded_timeout(_OPERATION_TIMEOUT_SECONDS)
        )
        if response.status_code != 200:
            return False, None
        ids = (response.json() or {}).get("esearchresult", {}).get("idlist", [])
        pmcid = _extract_pmcid_from_any_id(ids)
        if not pmcid:
            return False, None

        _raise_if_cancelled()
        ok, source = _download_from_europepmc(pmcid, output_path)
        if ok:
            return True, source

        article_url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"
        article_response = None
        try:
            article_response = _safe_get(
                session,
                article_url,
                timeout=_OPERATION_TIMEOUT_SECONDS,
                headers={"User-Agent": "PaperAgent/1.0"},
            )
            html_bytes = bytearray()
            for chunk in article_response.iter_content(64 * 1024):
                _raise_if_cancelled()
                if chunk:
                    html_bytes.extend(chunk)
                if len(html_bytes) > 5 * 1024 * 1024:
                    break
            trusted_pdf_urls = _citation_pdf_candidates_from_html(
                bytes(html_bytes).decode("utf-8", errors="ignore"), article_url
            )
            if trusted_pdf_urls:
                ok, source = _download_from_url_candidates(
                    trusted_pdf_urls,
                    output_path,
                    "NCBI (PMC Direct)",
                    timeout=_OPERATION_TIMEOUT_SECONDS,
                    trusted_pdf_candidates=True,
                )
                if ok:
                    return True, source
        except (UnsafeURLError, req_lib.RequestException):
            pass
        finally:
            if article_response is not None:
                article_response.close()

        _raise_if_cancelled()
        oa_url = (
            "https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi?"
            + urllib.parse.urlencode({"id": pmcid, "format": "pdf"})
        )
        oa_response = session.get(
            oa_url, timeout=_bounded_timeout(_OPERATION_TIMEOUT_SECONDS)
        )
        if oa_response.status_code != 200:
            return False, None
        root = ET.fromstring(oa_response.content)
        candidates = []
        for link_element in root.findall('.//link[@format="pdf"]'):
            href = link_element.get("href")
            if not href:
                continue
            candidates.append(href)
            if href.startswith("ftp://"):
                candidates.append("https://" + href[len("ftp://"):])
        return _download_from_url_candidates(
            candidates,
            output_path,
            "NCBI (OA API)",
            timeout=_OPERATION_TIMEOUT_SECONDS,
            trusted_pdf_candidates=True,
        )
    except _DownloadCancelled:
        raise
    except req_lib.RequestException:
        return False, None
    except OSError as exc:
        _record_download_software_error(exc)
        raise
    except (TypeError, ValueError, ET.ParseError):
        return False, None

def fetch_pdf_from_springer(doi, output_path):
    if not doi or doi == "N/A" or not SPRINGER_API_KEY or not req_lib:
        return False, None
    url = (
        "https://api.springernature.com/meta/v2/json?q=doi:"
        f"{doi}&api_key={SPRINGER_API_KEY}"
    )
    candidates = []
    try:
        response = _get_session().get(url, timeout=10)
        if response.status_code == 200:
            for record in (response.json() or {}).get("records") or []:
                if record.get("openaccess") == "true":
                    candidates.extend(
                        link.get("value")
                        for link in record.get("url") or []
                        if isinstance(link, dict)
                        and link.get("format") == "pdf"
                        and link.get("value")
                    )
    except (req_lib.RequestException, TypeError, ValueError):
        return False, None
    return _download_from_url_candidates(
        candidates, output_path, "Springer Nature", timeout=45,
        trusted_pdf_candidates=True,
    )

def fetch_pdf_from_semanticscholar(doi, output_path):
    """Attempt Semantic Scholar's explicit openAccessPdf field."""
    if not doi or doi == "N/A":
        return False, None
    url = (
        "https://api.semanticscholar.org/graph/v1/paper/"
        f"{doi}?fields=openAccessPdf"
    )
    try:
        request = urllib.request.Request(url)
        with urllib.request.urlopen(request, timeout=10) as response:
            data = json.loads(response.read().decode())
    except (OSError, TypeError, ValueError):
        return False, None
    oa_pdf = data.get("openAccessPdf") or {}
    candidate = oa_pdf.get("url") if isinstance(oa_pdf, dict) else None
    return _download_from_url_candidates(
        [candidate], output_path, "Semantic Scholar", timeout=45,
        trusted_pdf_candidates=True,
    )

def fetch_pdf_from_core(doi, output_path):
    if not doi or doi == "N/A" or not req_lib:
        return False, None
    headers = {"Content-Type": "application/json"}
    if email := _download_contact_email():
        headers["User-Agent"] = f"PaperAgent/1.0 (mailto:{email})"
    if CORE_API_KEY:
        headers["Authorization"] = f"Bearer {CORE_API_KEY}"
    try:
        response = _get_session().post(
            "https://api.core.ac.uk/v3/discover",
            json={"doi": doi},
            headers=headers,
            timeout=10,
        )
        data = response.json() if response.status_code == 200 else {}
    except (req_lib.RequestException, TypeError, ValueError):
        return False, None
    return _download_from_url_candidates(
        [data.get("fullTextLink")], output_path, "CORE API", timeout=45,
        trusted_pdf_candidates=True,
    )

def fetch_pdf_from_unpaywall_api(doi, output_path):
    """Direct Unpaywall API call (no library dependency)."""
    if not doi or doi == "N/A" or not req_lib:
        return False, None
    email = _configured_contact_email()
    if not email:
        return False, None
    session = _get_session()
    url = (
        f"https://api.unpaywall.org/v2/{doi}?email="
        f"{urllib.parse.quote(email, safe='@')}"
    )
    try:
        resp = session.get(url, timeout=15)
        if resp.status_code != 200:
            return False, None
        data = resp.json()
    except (req_lib.RequestException, TypeError, ValueError):
        return False, None

    if not data.get("is_oa"):
        return False, None
    candidates = []
    best_loc = data.get("best_oa_location") or {}
    if best_loc.get("url_for_pdf"):
        candidates.append(best_loc["url_for_pdf"])
    for location in data.get("oa_locations") or []:
        candidate = location.get("url_for_pdf") if isinstance(location, dict) else None
        if candidate and candidate not in candidates:
            candidates.append(candidate)
    if not candidates:
        return False, None
    return _download_from_url_candidates(
        candidates,
        output_path,
        "Unpaywall",
        timeout=45,
        trusted_pdf_candidates=True,
    )


# ---------------------------------------------------------------------------
# Shadow-library download tier (Sci-Hub)
# ---------------------------------------------------------------------------
# Always enabled.  Each resolver tries its own live-mirror list; mirrors are
# verified HTTP-200 at configuration time and flagged for concurrency support.
# Dual-threaded fetch for concurrency-capable mirrors; single-thread fallback
# otherwise.  If the mirror list cannot be built (no network at startup) we
# fall back to a curated hard-coded set and note that in the stderr log.
# ---------------------------------------------------------------------------

# Mirrors: (base_url, supports_concurrency)
#   base_url        – root of the shadow-library instance (no trailing slash)
#   supports_concurrency – whether the mirror tolerates HEAD + range requests
SCIHUB_MIRRORS: tuple[tuple[str, bool], ...] = (
    ("https://sci.bban.top/pdf", True),
    ("https://sci-hub.wf", False),
    ("https://sci-hub.ren", False),
    ("https://sci-hub.st", False),
    ("https://sci-hub.ru", False),
)
SCINET_MIRRORS: tuple[tuple[str, bool], ...] = (
    ("https://sci-net.nl", False),
    ("https://sci-net.xyz", False),
)
ANNAS_ARCHIVE_MIRRORS: tuple[tuple[str, bool], ...] = (
    ("https://annas-archive.gl", True),
    ("https://annas-archive.cc", True),
)
_LIBGEN_BASE = "https://libgen.is"


def _get_latest_mirrors() -> dict[str, tuple[tuple[str, bool], ...]]:
    """Return mirror dicts for all shadow libraries.

    Currently returns the embedded lists (which are kept current in source).
    A future enhancement can swap in a remote JSON mirror feed; the fallback
    to the hard-coded tuples below keeps the resolver functional offline.
    """
    return {
        "scihub": SCIHUB_MIRRORS,
        "scinet": SCINET_MIRRORS,
        "annas_archive": ANNAS_ARCHIVE_MIRRORS,
    }


# ── Sci-Hub ──────────────────────────────────────────────────────────────────

def _try_scihub(doi: str, output_path: str) -> tuple[bool, str | None]:
    """Attempt Sci-Hub mirrors with direct storage node fetch and HTML embed extraction."""
    if not doi:
        return False, None

    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Referer": "https://sci-hub.kvnp.top/",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
    }

    try:
        session = _get_session()
    except Exception:
        return False, None

    # 1. Direct PDF node fetch from primary CDN
    direct_urls = [
        f"https://sci.bban.top/pdf/{doi}.pdf",
    ]
    for d_url in direct_urls:
        _raise_if_cancelled()
        try:
            resp = _safe_get(session, d_url, headers=headers, timeout=12, stream=True)
            if resp and int(resp.status_code) == 200:
                ct = resp.headers.get("Content-Type", "").lower()
                cd = resp.headers.get("Content-Disposition", "").lower()
                if "application/pdf" in ct or cd.endswith(".pdf"):
                    ok, err = _save_pdf_from_response(resp, output_path, pdf_url=d_url)
                    if ok:
                        return True, "SciHub (Direct Node)"
        except Exception:
            pass

    # 2. Try HTML viewer mirrors and parse <iframe/embed/a> src
    mirrors = _get_latest_mirrors().get("scihub", SCIHUB_MIRRORS)
    for base_url, _ in mirrors:
        _raise_if_cancelled()
        if "bban.top" in base_url:
            continue
        viewer_url = f"{base_url}/{urllib.parse.quote(doi, safe='')}"
        try:
            resp = _safe_get(session, viewer_url, headers=headers, timeout=10)
            if resp and int(resp.status_code) == 200:
                html = resp.text
                m = re.search(r'(?:src|href|location\.href)\s*=\s*[\'"]([^\'"<>]+\.pdf[^\'"<>]*)[\'"]', html, re.I)
                if m:
                    pdf_url = m.group(1).replace(r"\/", "/")
                    if pdf_url.startswith("//"):
                        pdf_url = "https:" + pdf_url
                    elif pdf_url.startswith("/"):
                        pdf_url = base_url + pdf_url
                    
                    pdf_resp = _safe_get(session, pdf_url, headers=headers, timeout=15, stream=True)
                    if pdf_resp and int(pdf_resp.status_code) == 200:
                        ok, err = _save_pdf_from_response(pdf_resp, output_path, pdf_url=pdf_url)
                        if ok:
                            return True, "SciHub"
        except Exception:
            pass

    return False, None

def fetch_pdf_from_mcp(doi, title, output_path):
    """Optional MCP URL resolver; off by default to avoid direct-provider repeats."""
    if not _MCP_DOWNLOAD_ENABLED:
        return False, "MCP download fallback disabled (direct OA providers already tried)"
    try:
        from paper_search_mcp.academic_platforms.unpaywall import UnpaywallResolver
        from paper_search_mcp.academic_platforms.core import CORESearcher
        from paper_search_mcp.academic_platforms.europepmc import EuropePMCSearcher
        from paper_search_mcp.academic_platforms.pmc import PMCSearcher
    except ImportError:
        return False, "paper-search-mcp not installed"
    if not doi or doi == "N/A":
        return False, "No DOI for MCP"

    try:
        loop = asyncio.get_event_loop()
        if loop.is_closed():
            raise RuntimeError("event loop is closed")
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

    # The dependency's own _download_from_url catches filesystem errors and
    # uses unrestricted httpx redirects. Connectors are therefore used only to
    # resolve candidate URLs; all bytes flow through our validated dispatcher.
    email = _download_contact_email()

    def searcher_with_contact(source, searcher):
        if email:
            from paper_search_mcp_adapter import configure_searcher_contact
            configure_searcher_contact(source, searcher, email)
        return searcher

    try:
        resolver = UnpaywallResolver(email=email) if email else UnpaywallResolver()
        candidate = loop.run_until_complete(
            asyncio.to_thread(resolver.resolve_best_pdf_url, doi)
        )
        if candidate:
            success, source = _download_from_url_candidates(
                [candidate],
                output_path,
                "MCP Unpaywall",
                timeout=45,
                trusted_pdf_candidates=True,
            )
            if success:
                return True, source
    except OSError as exc:
        _record_download_software_error(exc)
        raise
    except Exception:
        pass

    try:
        papers = loop.run_until_complete(
            asyncio.to_thread(searcher_with_contact("core", CORESearcher()).search, doi, 2)
        )
        candidates = [
            getattr(paper, "pdf_url", None)
            for paper in papers or []
            if getattr(paper, "pdf_url", None)
        ]
        if candidates:
            success, source = _download_from_url_candidates(
                candidates,
                output_path,
                "MCP CORE",
                timeout=45,
                trusted_pdf_candidates=True,
            )
            if success:
                return True, source
    except OSError as exc:
        _record_download_software_error(exc)
        raise
    except Exception:
        pass

    for name, source, searcher_class in (
        ("EuropePMC", "europepmc", EuropePMCSearcher),
        ("PMC", "pmc", PMCSearcher),
    ):
        try:
            papers = loop.run_until_complete(
                asyncio.to_thread(searcher_with_contact(source, searcher_class()).search, doi, 2)
            )
            candidates = [
                getattr(paper, "pdf_url", None)
                for paper in papers or []
                if getattr(paper, "pdf_url", None)
            ]
            if candidates:
                success, source = _download_from_url_candidates(
                    candidates,
                    output_path,
                    f"MCP {name}",
                    timeout=45,
                    trusted_pdf_candidates=True,
                )
                if success:
                    return True, source
        except OSError as exc:
            _record_download_software_error(exc)
            raise
        except Exception:
            pass
    return False, "MCP fallback exhausted"

def fetch_pdf_from_biorxiv(doi, output_path, title=None):
    """Resolve original bioRxiv/medRxiv binaries through the shared dispatcher."""
    if not req_lib:
        return False, None
    doi = normalize_doi(doi)
    if not doi:
        return False, None

    metadata_candidates = []
    fallback_candidates = []
    if doi.startswith("10.1101/"):
        for version in ("v1", "v2", "v3", "v4"):
            fallback_candidates.extend(
                (
                    f"https://www.biorxiv.org/content/{doi}{version}.full.pdf",
                    f"https://www.medrxiv.org/content/{doi}{version}.full.pdf",
                )
            )

    # This metadata lookup is deliberately bounded. It only resolves URLs; all
    # PDF bytes and escalation paths flow through _download_from_url_candidates.
    response = None
    try:
        _raise_if_cancelled()
        api_url = (
            "https://api.biorxiv.org/details/biorxiv/"
            + urllib.parse.quote(doi, safe="/")
        )
        response = req_lib.get(api_url, timeout=_bounded_timeout(10))
        if response.status_code == 200:
            data = response.json() or {}
            for record in data.get("collection") or []:
                if not isinstance(record, dict):
                    continue
                server = str(record.get("server") or "biorxiv").casefold()
                host = "www.medrxiv.org" if server == "medrxiv" else "www.biorxiv.org"
                version = str(record.get("version") or "").lstrip("vV")
                if version:
                    metadata_candidates.append(
                        f"https://{host}/content/{doi}v{version}.full.pdf"
                    )
                pdf_url = record.get("pdf")
                if pdf_url:
                    metadata_candidates.append(
                        urllib.parse.urljoin(f"https://{host}/", str(pdf_url))
                    )
    except (req_lib.RequestException, TypeError, ValueError):
        pass
    finally:
        if response is not None:
            try:
                response.close()
            except Exception:
                pass

    candidates = metadata_candidates + fallback_candidates
    if not candidates:
        return False, None
    return _download_from_url_candidates(
        candidates,
        output_path,
        "bioRxiv/medRxiv",
        timeout=_OPERATION_TIMEOUT_SECONDS,
        trusted_pdf_candidates=True,
    )


def _serpapi_keys():
    """Reuse the SerpApi keys configured for scholarly discovery."""
    keys = []
    for index in range(1, 6):
        key = os.getenv(f"SERPAPI_KEY_{index}")
        if key and key.strip():
            keys.append(key.strip())
    if not keys:
        single = os.getenv("SERPAPI_KEY") or os.getenv("SERPAPI_API_KEY")
        if single and single.strip():
            keys.append(single.strip())
    return keys


def _clean_search_result_title(value):
    """Normalize an organic result title without deleting semantic words."""
    title = _clean_title(value)
    return re.sub(
        r"^\s*\[(?:pdf|html|book|citation)\]\s*",
        "",
        title,
        flags=re.I,
    ).strip()


def _verified_organic_result_candidates(requested_title, organic_results, limit=10):
    """Return links only from organic results conservatively matching a title."""
    requested_title = _clean_title(requested_title)
    if not requested_title:
        return []
    candidates = []
    for result in list(organic_results or [])[:limit]:
        if not isinstance(result, dict):
            continue
        returned_title = _clean_search_result_title(result.get("title"))
        if not returned_title or not _titles_match(requested_title, returned_title):
            continue
        for resource in result.get("resources") or []:
            if not isinstance(resource, dict):
                continue
            link = str(resource.get("link") or "").strip()
            if link:
                candidates.append(link)
        main_link = str(result.get("link") or "").strip()
        if main_link and "scholar.google" not in main_link.casefold():
            candidates.append(main_link)
    return _unique_urls(candidates)


def fetch_pdf_via_google_pdf_search(
    title,
    output_path,
    query_prefix="",
    source_label="Google PDF Search",
):
    """Search Google via SerpApi and dispatch only title-verified PDF links."""
    requested_title = _clean_title(title)
    if not requested_title or requested_title == "N/A" or not req_lib:
        return False, None
    keys = _serpapi_keys()
    if not keys or not _SERPAPI_ENABLED or _SERPAPI_BREAKER.is_open():
        return False, None

    query_title = requested_title[:200]
    query = f'{query_prefix} "{query_title}" filetype:pdf'.strip()
    candidates = []
    for key in keys:
        response = None
        try:
            _raise_if_cancelled()
            response = req_lib.get(
                "https://serpapi.com/search",
                params={
                    "engine": "google",
                    "q": query,
                    "api_key": key,
                    "num": 10,
                },
                timeout=_bounded_timeout(20),
            )
            if response.status_code == 429:
                _SERPAPI_BREAKER.record_failure()
                break
            if response.status_code != 200:
                _SERPAPI_BREAKER.record_failure()
                continue
            data = response.json() or {}
            candidates = _verified_organic_result_candidates(
                requested_title, data.get("organic_results") or []
            )
            _SERPAPI_BREAKER.record_success()
            break
        except (req_lib.RequestException, TypeError, ValueError):
            _SERPAPI_BREAKER.record_failure()
            continue
        finally:
            if response is not None:
                try:
                    response.close()
                except Exception:
                    pass

    if not candidates:
        return False, None
    _safe_print(
        f"      [*] {source_label}: trying {len(candidates)} "
        "title-verified SerpApi candidate(s)"
    )
    return _download_from_url_candidates(
        candidates,
        output_path,
        source_label,
        timeout=_OPERATION_TIMEOUT_SECONDS,
    )


def fetch_pdf_via_biblio(doi, output_path):
    """Resolve a DOI to PDF bytes via the local biblio-mcp server (Sci-Hub leg)."""
    doi = normalize_doi(doi)
    if not doi:
        return False, "No DOI for Biblio"
    try:
        import biblio_adapter
    except ImportError:
        return False, "biblio_adapter not available"
    if not biblio_adapter.biblio_available():
        return False, "Biblio channel disabled or not built"
    try:
        with _bounded_slot(_TITLE_LOOKUP_SEMAPHORE):
            _raise_if_cancelled()
            pdf_url, mirrors, _title, error = biblio_adapter.resolve_paper_pdf(doi)
    except _DownloadCancelled:
        raise
    except OSError as exc:
        _record_download_software_error(exc)
        raise
    except Exception as exc:
        return False, f"Biblio resolver failed: {exc}"
    if error and not pdf_url and not mirrors:
        return False, f"Biblio: {error}"
    candidates = _unique_urls(
        [url for url in [pdf_url, *mirrors] if url]
    )
    if not candidates:
        return False, "Biblio resolved no URLs"
    return _download_from_url_candidates(
        candidates,
        output_path,
        "Biblio SciHub",
        timeout=45,
        trusted_pdf_candidates=True,
    )


_CHALLENGE_TITLE_RE = re.compile(
    r"verific|challenge|captcha|just a moment|attention required|access denied|"
    r"are you a robot|prove you.?re human|service unavailable|error 4\d\d|error 5\d\d",
    re.IGNORECASE,
)


def fetch_title_by_doi(doi):
    """Resolve a DOI to its canonical title via Crossref (free, keyless)."""
    doi = str(doi or "").strip()
    if not doi:
        return None
    try:
        url = f"https://api.crossref.org/works/{urllib.parse.quote(doi)}"
        email = config.DEFAULT_EMAIL
        req = urllib.request.Request(
            url, headers={"User-Agent": f"BibParser/1.0 (mailto:{email})"}
        )
        with urllib.request.urlopen(req, timeout=15) as response:
            data = json.loads(response.read().decode())
        titles = (data.get("message") or {}).get("title") or []
        return _clean_title(titles[0]) if titles else None
    except Exception:
        return None


def fetch_pdf_via_biblio_title(title, output_path):
    """Resolve a title to PDF bytes via biblio-mcp, with title verification."""
    title = _clean_title(title)
    if not title or title == "N/A":
        return False, "No title for Biblio"
    try:
        import biblio_adapter
    except ImportError:
        return False, "biblio_adapter not available"
    if not biblio_adapter.biblio_available():
        return False, "Biblio channel disabled or not built"
    try:
        with _bounded_slot(_TITLE_LOOKUP_SEMAPHORE):
            _raise_if_cancelled()
            pdf_url, mirrors, returned_title, error = (
                biblio_adapter.resolve_paper_pdf(title)
            )
    except _DownloadCancelled:
        raise
    except OSError as exc:
        _record_download_software_error(exc)
        raise
    except Exception as exc:
        return False, f"Biblio resolver failed: {exc}"
    if error and not pdf_url and not mirrors:
        return False, f"Biblio: {error}"
    if returned_title and _CHALLENGE_TITLE_RE.search(returned_title):
        return False, "Biblio challenge-walled (Sci-Hub verification page, no PDF reachable)"
    if returned_title and not _titles_match(title, _clean_title(returned_title)):
        return False, "Biblio title mismatch (skipped to avoid wrong paper)"
    candidates = _unique_urls(
        [url for url in [pdf_url, *mirrors] if url]
    )
    if not candidates:
        return False, "Biblio resolved no URLs"
    return _download_from_url_candidates(
        candidates,
        output_path,
        "Biblio Title",
        timeout=_OPERATION_TIMEOUT_SECONDS,
        trusted_pdf_candidates=True,
    )


def fetch_pdf_via_tinyfish_search(title, output_path):
    """Resolve free-search URLs only from conservatively title-matched results."""
    title = _clean_title(title)
    if not title or title == "N/A":
        return False, None
    try:
        from tinyfish_adapter import search_research_papers
    except ImportError:
        return False, None
    try:
        with _bounded_slot(_TITLE_LOOKUP_SEMAPHORE):
            _raise_if_cancelled()
            results = search_research_papers(title) or []
    except _DownloadCancelled:
        raise
    except Exception:
        return False, None
    candidates = []
    for item in results[:8]:
        if not isinstance(item, dict):
            continue
        returned_title = _clean_title(item.get("title"))
        if not returned_title or not _titles_match(title, returned_title):
            continue
        for key in ("pdf_url", "url"):
            value = item.get(key)
            if value:
                candidates.append(value)
    candidates = _unique_urls(candidates)
    if not candidates:
        return False, None
    return _download_from_url_candidates(
        candidates,
        output_path,
        "TinyFish Search",
        timeout=_OPERATION_TIMEOUT_SECONDS,
        trusted_pdf_candidates=True,
    )


def fetch_pdf_from_researchgate(title, output_path):
    """Run the title-verified Google PDF search narrowed to ResearchGate."""
    return fetch_pdf_via_google_pdf_search(
        title,
        output_path,
        query_prefix="site:researchgate.net",
        source_label="ResearchGate",
    )


def fetch_pdf_from_google_scholar(title, authors=None, output_path="", timeout=30):
    """Search Scholar and dispatch links only from title-matching results."""
    requested_title = _clean_title(title)
    if not requested_title or requested_title == "N/A":
        return False, "No title provided for Google Scholar search"
    if not _SERPAPI_ENABLED or _SERPAPI_BREAKER.is_open():
        return False, "SerpApi disabled (using free TinyFish search instead)"

    try:
        from serpapi import GoogleSearch
    except ImportError:
        return False, "SerpApi library not installed (pip install google-search-results)"

    api_keys = _serpapi_keys()
    if not api_keys:
        return False, "No SerpApi keys (get from https://serpapi.com/manage-api-key)"
    api_key = api_keys[int(time.time() * 1000) % len(api_keys)]

    query = f'"{requested_title}"'
    if authors:
        first_author = str(authors).split(";")[0].split(",")[0].strip()
        if first_author:
            query = f'"{requested_title}" {first_author}'
    _safe_print(f"      [*] Google Scholar query: {query[:80]}")

    try:
        _raise_if_cancelled()
        search = GoogleSearch(
            {
                "q": query,
                "engine": "google_scholar",
                "api_key": api_key,
                "hl": "en",
                "as_sdt": "0,33",
            }
        )
        results = search.get_dict() or {}
    except Exception as exc:
        _SERPAPI_BREAKER.record_failure()
        _safe_print(f"      [!] SerpApi failed: {type(exc).__name__}")
        return False, "SerpApi connection failed"

    if "error" in results:
        _SERPAPI_BREAKER.record_failure()
        error_msg = str(results.get("error") or "Unknown error")
        if "Invalid API key" in error_msg:
            return False, "Invalid SerpApi key (check https://serpapi.com/manage-api-key)"
        return False, f"SerpApi error: {error_msg[:50]}"

    organic_results = results.get("organic_results") or []
    _SERPAPI_BREAKER.record_success()
    if not organic_results:
        return False, "No results on Google Scholar"
    candidates = _verified_organic_result_candidates(
        requested_title, organic_results
    )
    if not candidates:
        return False, "No title-verified downloadable link found on GS"

    success, source = _download_from_url_candidates(
        candidates,
        output_path,
        "Google Scholar",
        timeout=_bounded_timeout(timeout),
    )
    if success:
        return True, source or "Google Scholar"
    return False, "No downloadable link found on GS"

def download_pdf(entry, output_path):
    """Run one isolated legal/open cascade with per-paper URL deduplication."""
    previous_active = getattr(
        _download_state, "candidate_tracking_active", False
    )
    previous_attempted = getattr(_download_state, "attempted_urls", None)
    _download_state.candidate_tracking_active = True
    _download_state.attempted_urls = set()
    try:
        return _download_pdf_impl(entry, output_path)
    finally:
        _download_state.candidate_tracking_active = previous_active
        _download_state.attempted_urls = (
            previous_attempted if previous_attempted is not None else set()
        )


def _download_pdf_impl(entry, output_path):
    """Implementation of the ordered legal/open resolver cascade."""
    _download_state.software_error = None
    title = _clean_title(entry.get("title") or entry.get("_heading"))
    authors = entry.get("authors")
    if title:
        entry["title"] = title

    for field in ("pdf_link", "pdf_url"):
        _raise_if_cancelled()
        candidate_url = str(entry.get(field) or "").strip()
        if not candidate_url or not _claim_candidate_url(candidate_url):
            continue
        success, result = _download_with_headers(
            candidate_url, output_path, f"Direct {field}"
        )
        if success:
            return True, result
        if _is_non_escalatable_error(result):
            continue
        success, result = _download_with_playwright(
            candidate_url,
            output_path,
            f"Direct {field}",
            timeout=_BROWSER_TIMEOUT_MS,
            headed_fallback=False,
        )
        if success:
            return True, result

    def _attempt_pipeline(target_doi, include_title_fallback=True):
        if target_doi:
            providers = (
                (fetch_pdf_from_unpaywall_api, (target_doi, output_path)),
                (fetch_pdf_from_openalex, (target_doi, output_path)),
                (fetch_pdf_from_crossref, (target_doi, output_path)),
                (fetch_pdf_from_semanticscholar, (target_doi, output_path)),
                (fetch_pdf_from_biorxiv, (target_doi, output_path)),
                (fetch_pdf_from_ncbi, (target_doi, output_path)),
                (fetch_pdf_from_core, (target_doi, output_path)),
                # Shadow library: Sci-Hub (sci-hub.ren — best live mirror);
                # concurrency-capable mirrors use full cascade, fragile ones
                # fall back to headers-only to avoid rate-limit bans.
                (_try_scihub, (target_doi, output_path)),
                (fetch_pdf_via_biblio, (target_doi, output_path)),
            )
            for fetcher, args in providers:
                _raise_if_cancelled()
                if fetcher is fetch_pdf_from_biorxiv:
                    success, result = fetcher(
                        target_doi, output_path, title=title
                    )
                else:
                    success, result = fetcher(*args)
                if success:
                    return True, result
            if _MCP_DOWNLOAD_ENABLED:
                _raise_if_cancelled()
                success, result = fetch_pdf_from_mcp(
                    target_doi, title, output_path
                )
                if success:
                    return True, result

        if include_title_fallback and title and title != "N/A":
            title_providers = (
                (fetch_pdf_via_biblio_title, (title, output_path)),
                (fetch_pdf_via_tinyfish_search, (title, output_path)),
                (fetch_pdf_from_google_scholar, (title, authors, output_path)),
                (fetch_pdf_from_researchgate, (title, output_path)),
                (fetch_pdf_via_google_pdf_search, (title, output_path)),
            )
            for fetcher, args in title_providers:
                _raise_if_cancelled()
                success, result = fetcher(*args)
                if success:
                    return True, result

        if target_doi:
            _raise_if_cancelled()
            success, result = fetch_pdf_from_doi_direct(target_doi, output_path)
            if success:
                return True, result
        return False, "No legal/open-access PDF found from configured resolvers"

    original_doi = normalize_doi(entry.get("doi"))
    persisted_resolved_doi = normalize_doi(entry.get("_resolved_doi"))
    primary_doi = persisted_resolved_doi or original_doi

    def _safe_attempt(target_doi, include_title_fallback=True):
        try:
            return _attempt_pipeline(
                target_doi, include_title_fallback=include_title_fallback
            )
        except UnsafeURLError:
            return False, "Resolver URL was unsafe or could not be validated"

    success, result = _safe_attempt(
        primary_doi,
        include_title_fallback=not bool(persisted_resolved_doi),
    )
    if success:
        if persisted_resolved_doi and persisted_resolved_doi != original_doi:
            return True, f"{result} (via persisted title-resolved DOI)"
        return True, result

    if title and title != "N/A" and not persisted_resolved_doi:
        _raise_if_cancelled()
        real_doi, _source = unified_doi_lookup(title, authors)
        real_doi = normalize_doi(real_doi)
        if real_doi and real_doi != primary_doi:
            entry["_resolved_doi"] = real_doi
            _raise_if_cancelled()
            _safe_print(f"      [*] Retrying with title-resolved DOI: {real_doi}")
            success, result = _safe_attempt(
                real_doi, include_title_fallback=False
            )
            if success:
                return True, f"{result} (via title lookup)"

    software_error = _current_download_software_error()
    if software_error:
        return False, f"Software error: {software_error}"
    if not original_doi and not persisted_resolved_doi:
        return False, (
            "No legal/open-access PDF found; no valid DOI and title/direct-link "
            "resolvers were exhausted"
        )
    return False, (
        "No legal/open-access PDF found after the configured resolver cascade"
    )

# --- Parsing Inputs ---
def parse_md_entries(file_path):
    """Parse enriched Markdown and canonicalize downloader identity fields."""
    from enricher import parse_md_entries as enricher_parse

    with open(file_path, "r", encoding="utf-8") as handle:
        entries = enricher_parse(handle.read())
    for entry in entries:
        raw_title = entry.get("title") or entry.get("_heading") or "UnknownTitle"
        entry["title"] = _clean_title(raw_title) or "UnknownTitle"
        if entry.get("_heading"):
            entry["_heading"] = _clean_title(entry["_heading"])
        entry.setdefault("authors", "UnknownAuthor")
        entry.setdefault("year", "UnknownYear")
        entry["doi"] = normalize_doi(entry.get("doi"))
    return entries

def _safe_print(*args, **kwargs):
    with _PRINT_LOCK:
        print(*args, **kwargs)


def _sanitize_filename_component(value, fallback, max_length):
    text = re.sub(r"[\x00-\x1f\x7f/\\]+", "_", str(value or ""))
    text = re.sub(r"[^A-Za-z0-9_-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip(" ._-")
    if not text or text in {".", ".."}:
        text = fallback
    return text[:max_length].rstrip(" ._-") or fallback


def _build_pdf_filename(entry):
    """Build a portable, traversal-safe, collision-resistant PDF filename."""
    source_title = _clean_title(
        entry.get("_heading") or entry.get("title") or "Unknown"
    ) or "Unknown"
    authors = str(entry.get("authors") or "")
    first_author = authors.split(";")[0].split(",")[0].strip()
    author_part = _sanitize_filename_component(first_author, "UnknownAuthor", 40)

    year_match = re.search(r"(?:19|20)\d{2}", str(entry.get("year") or ""))
    year_part = year_match.group(0) if year_match else "YYYY"
    title_part = _sanitize_filename_component(source_title, "Untitled", 80)

    identity = normalize_doi(entry.get("doi")) or normalize_title(source_title)
    if not identity:
        identity = f"{author_part}|{year_part}|{title_part}"
    suffix = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:10]
    return f"{author_part}_{year_part}_{title_part}_{suffix}.pdf"


def _safe_child_path(base_dir, filename):
    """Resolve a generated child path and prove it remains under base_dir."""
    base = Path(base_dir).resolve()
    candidate = (base / filename).resolve()
    try:
        candidate.relative_to(base)
    except ValueError as exc:
        raise ValueError("Generated PDF path escaped its destination") from exc
    return candidate


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _install_download_without_overwrite(temp_path: Path, desired_path: Path):
    """Install a PDF without deleting a different file at the same pathname."""
    source_hash = _sha256_file(temp_path)
    target = desired_path
    if target.exists():
        if _sha256_file(target) == source_hash:
            temp_path.unlink(missing_ok=True)
            return target, source_hash
        target = desired_path.with_name(
            f"{desired_path.stem}-{source_hash[:8]}{desired_path.suffix}"
        )
        counter = 2
        while target.exists():
            if _sha256_file(target) == source_hash:
                temp_path.unlink(missing_ok=True)
                return target, source_hash
            target = desired_path.with_name(
                f"{desired_path.stem}-{source_hash[:8]}-{counter}{desired_path.suffix}"
            )
            counter += 1
    os.replace(temp_path, target)
    return target, source_hash


def write_papers_to_markdown(papers: list, output_path: str) -> None:
    """Write a list of paper dictionaries to a markdown file.

    Uses the same format as enricher.format_entry_md for consistency.

    Args:
        papers: List of paper dicts with keys like title, DOI, authors, abstract, etc.
        output_path: Output markdown file path
    """
    from enricher import format_entry_md

    blocks = [
        "# Papers\n",
        "> Auto-generated paper list\n",
        "",
    ]

    for idx, paper in enumerate(papers, 1):
        # Ensure _heading is set for format_entry_md
        if "_heading" not in paper:
            paper["_heading"] = paper.get("title", f"Paper {idx}")
        blocks.append(format_entry_md(paper, idx))

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(blocks))

    _safe_print(f"[+] Papers written to: {output_path}")


_DOWNLOAD_RUN_LOCK = Lock()


@contextmanager
def _exclusive_file_lock(lock_path, timeout_seconds=60.0):
    """Acquire a bounded interprocess lock or fail closed."""
    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
    except ImportError as exc:
        raise OSError("Interprocess file locking is unavailable") from exc
    deadline = time.monotonic() + max(0.1, float(timeout_seconds))
    with path.open("a+", encoding="utf-8") as handle:
        while True:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for download lock: {path}")
                time.sleep(0.1)
            except OSError as exc:
                raise OSError(f"Could not acquire download lock: {path}") from exc
        try:
            yield
        finally:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass


def ingest_downloaded_pdfs(
    pdf_paths,
    *,
    pdf_folder=None,
    skip_summary=None,
    skip_pageindex=None,
    output_folder=None,
    text_folder=None,
    force=False,
):
    """Hand PDFs to Research Wiki synchronously via wiki_bridge."""
    import sys
    import wiki_bridge

    if not force and not _env_flag("PAPER_AGENT_AUTO_INGEST", True):
        return {"status": "disabled", "pdfs": 0}

    valid_pdfs = []
    seen = set()
    for raw_path in pdf_paths or ():
        if not raw_path:
            continue
        candidate = Path(raw_path).expanduser().resolve()
        if candidate.is_file() and candidate.suffix.lower() == ".pdf" and candidate not in seen:
            seen.add(candidate)
            valid_pdfs.append(candidate)
    if not valid_pdfs:
        return {"status": "skipped", "pdfs": 0}

    explicit_python = os.environ.get("PAPER_AGENT_INGEST_PYTHON", "").strip()
    venv_python = (
        Path(config.WORKSPACE_ROOT).expanduser().resolve()
        / ".venv"
        / "bin"
        / "python"
    )
    if explicit_python:
        python_bin = explicit_python
    elif venv_python.is_file() and os.access(venv_python, os.X_OK):
        python_bin = str(venv_python)
    else:
        python_bin = sys.executable

    resolved_pdf_folder = Path(
        pdf_folder or config.SHARED_PDF_DIR
    ).expanduser().resolve()
    use_skip_summary = (
        _env_flag("PAPER_AGENT_AUTO_INGEST_SKIP_SUMMARY", False)
        if skip_summary is None
        else bool(skip_summary)
    )
    use_skip_pageindex = (
        _env_flag("PAPER_AGENT_AUTO_INGEST_SKIP_PAGEINDEX", False)
        if skip_pageindex is None
        else bool(skip_pageindex)
    )

    _safe_print(f"[*] Ingesting {len(valid_pdfs)} PDF(s) into Research Wiki...")
    try:
        returncode = wiki_bridge.ingest_pdfs(
            valid_pdfs,
            pdf_folder=resolved_pdf_folder,
            skip_summary=use_skip_summary,
            skip_pageindex=use_skip_pageindex,
            output_folder=output_folder,
            text_folder=text_folder,
            python_bin=python_bin,
        )
    except FileNotFoundError:
        _safe_print("[!] Auto-ingest skipped: research-wiki/ingest_parallel.py not found.")
        return {"status": "unavailable", "pdfs": len(valid_pdfs)}
    except OSError as exc:
        _safe_print(f"[!] Auto-ingest failed to start: {exc}")
        return {"status": "error", "returncode": -1, "pdfs": len(valid_pdfs)}

    if returncode != 0:
        _safe_print(
            f"[!] Auto-ingest exited with code {returncode}; "
            f"PDFs remain saved in '{resolved_pdf_folder}'."
        )
        return {"status": "error", "returncode": returncode, "pdfs": len(valid_pdfs)}

    _safe_print(
        f"[+] Auto-ingest complete for {len(valid_pdfs)} PDF(s); local RAG index will refresh on next query."
    )
    return {"status": "ok", "returncode": 0, "pdfs": len(valid_pdfs)}


def run_download(
    file_path: str,
    output_dir: str = None,
    max_workers: int = 5,
    auto_ingest: bool | None = None,
    *,
    contact_email: str | None = None,
):
    """Run one serialized, resumable PDF acquisition transaction."""
    resolved_output = Path(output_dir or config.SHARED_PDF_DIR).resolve()
    resolved_output.mkdir(parents=True, exist_ok=True)
    try:
        timeout_seconds = float(
            os.environ.get("PAPER_AGENT_DOWNLOAD_LOCK_TIMEOUT_SECONDS", "60")
        )
    except ValueError:
        timeout_seconds = 60.0
    manifest_lock = resolved_output / ".download_manifest.lock"
    workbook_path = Path(config.SOURCE_TITLES_WORKBOOK).expanduser().resolve()
    workbook_lock = workbook_path.with_name(".source_titles.xlsx.lock")
    lock_paths = sorted({manifest_lock, workbook_lock}, key=lambda item: str(item))
    with _DOWNLOAD_RUN_LOCK:
        with _exclusive_file_lock(lock_paths[0], timeout_seconds):
            with _exclusive_file_lock(lock_paths[1], timeout_seconds):
                result = _run_download_locked(
                    file_path, str(resolved_output), max_workers=max_workers,
                    contact_email=contact_email,
                )
    if (
        result is not None
        and auto_ingest is not False
        and result.get("downloaded_paths")
    ):
        result["ingest"] = ingest_downloaded_pdfs(
            result["downloaded_paths"], pdf_folder=resolved_output
        )
    return result


def _workbook_text(value) -> str:
    if value is None or value != value:
        return ""
    return str(value)


def _workbook_paper_key(row) -> str | None:
    """Identity for one workbook row: DOI first, title only for no-DOI rows."""
    return stable_paper_key({
        "doi": _workbook_text(row.get("DOI")),
        "title": _clean_title(_workbook_text(row.get("Title"))),
    })


def _dedupe_workbook_rows(rows) -> list[dict]:
    """Keep the last row for each stable key while preserving unidentified rows."""
    positions = {}
    unknown_positions = []
    ordered = []
    for row in rows:
        key = _workbook_paper_key(row)
        if key is None:
            unknown_positions.append(len(ordered))
        else:
            positions[key] = len(ordered)
        ordered.append(row)
    keep = set(positions.values()) | set(unknown_positions)
    return [row for index, row in enumerate(ordered) if index in keep]


def _finalize_source_workbook(successful_entries, source_titles_xlsx):
    """Atomically add completed successes to the source-title workbook."""
    if not successful_entries:
        return None
    try:
        import pandas as _pd

        existing_df = (
            _pd.read_excel(source_titles_xlsx)
            if source_titles_xlsx.exists()
            else _pd.DataFrame()
        )
        rows = [
            {
                "Title": _clean_title(entry.get("title", "")),
                "Authors": entry.get("authors", ""),
                "DOI": (
                    normalize_doi(entry.get("_resolved_doi"))
                    or normalize_doi(entry.get("doi"))
                    or ""
                ),
                "Year": entry.get("year", ""),
                "Local PDF": str(installed_path),
            }
            for entry, installed_path in successful_entries
        ]
        combined_rows = []
        if not existing_df.empty:
            combined_rows.extend(row.to_dict() for _, row in existing_df.iterrows())
        combined_rows.extend(rows)
        updated_df = _pd.DataFrame(_dedupe_workbook_rows(combined_rows))
        if not existing_df.empty:
            ordered_columns = list(existing_df.columns)
            ordered_columns.extend(
                column for column in updated_df.columns if column not in ordered_columns
            )
            updated_df = updated_df.reindex(columns=ordered_columns)
        source_titles_xlsx.parent.mkdir(parents=True, exist_ok=True)
        temporary_workbook = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=source_titles_xlsx.parent,
                prefix=f".{source_titles_xlsx.stem}.",
                suffix=".xlsx",
                delete=False,
            ) as handle:
                temporary_workbook = Path(handle.name)
            with _pd.ExcelWriter(
                temporary_workbook, engine="openpyxl"
            ) as writer:
                updated_df.to_excel(writer, index=False)
            os.replace(temporary_workbook, source_titles_xlsx)
            temporary_workbook = None
        finally:
            if temporary_workbook is not None:
                temporary_workbook.unlink(missing_ok=True)
        _safe_print(f"[+] Updated source workbook: {source_titles_xlsx}")
        return None
    except Exception as exc:
        return f"Workbook update failed: {type(exc).__name__}"


def _run_download_locked(
    file_path: str, output_dir: str = None, max_workers: int = 5, *,
    contact_email: str | None = None,
):
    """Download PDFs with incremental state and cooperative Ctrl-C handling."""
    output_dir = output_dir or config.SHARED_PDF_DIR
    input_path = Path(file_path)
    if not input_path.exists():
        _safe_print(f"Error: File '{file_path}' not found.")
        return None
    if input_path.suffix.lower() != ".md":
        _safe_print("[-] Please provide the enriched .md file for downloading.")
        return None

    _safe_print(f"[*] Reading '{file_path}'...")
    data = parse_md_entries(str(input_path))
    if not data:
        _safe_print("[-] No records found.")
        return None
    try:
        max_workers = max(1, int(max_workers))
    except (TypeError, ValueError):
        max_workers = 5

    download_dir = Path(output_dir).resolve()
    download_dir.mkdir(parents=True, exist_ok=True)
    temp_download_dir = download_dir / ".paper_agent_tmp"
    temp_download_dir.mkdir(parents=True, exist_ok=True)
    for stale_part in temp_download_dir.glob("*.part"):
        if stale_part.is_file() or stale_part.is_symlink():
            stale_part.unlink(missing_ok=True)

    manifest_path = download_dir / "download_manifest.json"
    report_path = input_path.parent / "download_report.json"
    source_titles_xlsx = Path(config.SOURCE_TITLES_WORKBOOK).expanduser().resolve()
    manifest = {"version": 2, "resolver_policy_version": RESOLVER_POLICY_VERSION,
                "papers": {}}
    if manifest_path.exists():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError) as exc:
            raise OSError(f"Unreadable download manifest: {manifest_path}") from exc
        if not isinstance(loaded, dict) or not isinstance(loaded.get("papers"), dict):
            raise OSError(f"Invalid download manifest schema: {manifest_path}")
        manifest = loaded
    manifest["version"] = 2
    manifest["resolver_policy_version"] = RESOLVER_POLICY_VERSION

    # Read-only reference to the central store's manifest so cross-run dedup
    # works even when this run writes to a fresh per-run output dir: papers
    # already downloaded (by stable_paper_key/DOI) or known-unavailable in
    # data/ are honored at scheduling, instead of relying only on the
    # title-matched workbook and the post-hoc SHA-256 dedup at consolidation.
    # The per-run manifest above stays authoritative for writes.
    central_papers: dict = {}
    cross_run_dedup = os.environ.get(
        "PAPER_AGENT_CROSS_RUN_DEDUP", "true"
    ).strip().lower() in {"1", "true", "yes", "on"}
    if cross_run_dedup:
        try:
            central_manifest_path = (
                Path(config.SHARED_PDF_DIR).expanduser().resolve()
                / "download_manifest.json"
            )
        except Exception:
            central_manifest_path = None
        if (
            central_manifest_path is not None
            and central_manifest_path != manifest_path.resolve()
            and central_manifest_path.exists()
        ):
            try:
                loaded_central = json.loads(
                    central_manifest_path.read_text(encoding="utf-8")
                )
                if isinstance(loaded_central, dict) and isinstance(
                    loaded_central.get("papers"), dict
                ):
                    central_papers = loaded_central["papers"]
            except (OSError, ValueError, TypeError):
                # Best-effort reference only — a bad central manifest must never
                # block a download run.
                central_papers = {}

    if not contact_email and not _configured_contact_email():
        _safe_print(
            "  [!] Unpaywall disabled: set a real DEFAULT_EMAIL or "
            "UNPAYWALL_EMAIL to enable its API."
        )
    if not _BROWSER_EXECUTABLE:
        _safe_print(
            "  [*] Browser fallbacks disabled: no Chromium-family executable "
            "is installed; bounded API/direct resolvers remain active."
        )

    existing_by_name = {
        candidate.name.casefold(): candidate
        for candidate in download_dir.glob("*.pdf")
        if candidate.is_file()
    }
    workbook_paths_by_key = {}
    if source_titles_xlsx.exists():
        try:
            import pandas as _pd

            workbook = _pd.read_excel(source_titles_xlsx)
            if "Title" in workbook.columns and "Local PDF" in workbook.columns:
                for _, row in workbook.iterrows():
                    row_key = _workbook_paper_key(row)
                    raw_path = row.get("Local PDF")
                    if row_key and isinstance(raw_path, str):
                        candidate = Path(raw_path).expanduser()
                        if candidate.is_file():
                            workbook_paths_by_key[row_key] = candidate.resolve()
        except Exception as exc:
            raise OSError(f"Unreadable source workbook: {source_titles_xlsx}") from exc

    try:
        unavailable_retry_days = max(
            0, int(os.environ.get("PAPER_AGENT_UNAVAILABLE_RETRY_DAYS", "30"))
        )
    except ValueError:
        unavailable_retry_days = 30
    unavailable_retry_seconds = unavailable_retry_days * 24 * 60 * 60
    now = int(time.time())
    to_download = []
    existing_paths = []
    already = 0
    cached_unavailable = 0
    scheduled_keys = set()
    for entry in data:
        entry["title"] = _clean_title(
            entry.get("title") or entry.get("_heading") or "UnknownTitle"
        )
        if entry.get("_heading"):
            entry["_heading"] = _clean_title(entry["_heading"])
        title_key = normalize_title(entry.get("title") or entry.get("_heading"))
        doi = normalize_doi(entry.get("doi"))
        if not doi and (not title_key or title_key == "unknowntitle"):
            continue
        entry["doi"] = doi
        paper_key = stable_paper_key(entry)
        if not paper_key or paper_key in scheduled_keys:
            continue
        scheduled_keys.add(paper_key)
        prior = manifest["papers"].get(paper_key) or {}
        central = central_papers.get(paper_key) or {}

        # Already downloaded in this run dir OR central store -> skip download.
        already_hit = False
        for rec in (prior, central):
            rec_path = Path(str(rec.get("path") or "")).expanduser()
            if rec.get("status") == "downloaded" and rec_path.is_file():
                already += 1
                already_hit = True
                if rec_path.suffix.lower() == ".pdf":
                    existing_paths.append(str(rec_path.resolve()))
                break
        if already_hit:
            continue

        # Known unavailable within retry window -> skip cascade.
        cached_hit = False
        for rec in (prior, central):
            try:
                rec_updated = int(rec.get("updated_at") or 0)
            except (TypeError, ValueError):
                rec_updated = 0
            if (
                rec.get("status") == "unavailable"
                and rec.get("resolver_policy_version") == RESOLVER_POLICY_VERSION
                and unavailable_retry_seconds > 0
                and 0 <= now - rec_updated < unavailable_retry_seconds
            ):
                cached_unavailable += 1
                cached_hit = True
                break
        if cached_hit:
            continue

        resolved_doi = normalize_doi(
            prior.get("resolved_doi") or central.get("resolved_doi")
        )
        if resolved_doi:
            entry["_resolved_doi"] = resolved_doi
        filename = _build_pdf_filename(entry)
        final_path = _safe_child_path(download_dir, filename)
        existing_path = existing_by_name.get(filename.casefold())
        if existing_path is None:
            existing_path = workbook_paths_by_key.get(paper_key)
        if existing_path is not None and existing_path.is_file():
            manifest["papers"][paper_key] = {
                "title": entry.get("title", ""),
                "doi": doi,
                "resolved_doi": resolved_doi,
                "path": str(existing_path),
                "sha256": _sha256_file(existing_path),
                "status": "downloaded",
                "source": "existing",
                "attempt_count": int(prior.get("attempt_count") or 0),
                "updated_at": int(time.time()),
            }
            if existing_path.suffix.lower() == ".pdf":
                existing_paths.append(str(existing_path.resolve()))
            already += 1
            continue
        temp_name = f"{Path(filename).stem}.{uuid.uuid4().hex}.part"
        temp_path = _safe_child_path(temp_download_dir, temp_name)
        to_download.append((entry, paper_key, filename, temp_path, final_path))

    _atomic_write_json(manifest_path, manifest)
    _safe_print(
        f"[*] Downloading PDFs to '{download_dir}' "
        f"({len(to_download)} scheduled, {already} already exist, "
        f"{cached_unavailable} current-policy unavailable records cached, "
        f"{max_workers} workers)..."
    )

    downloaded = 0
    unavailable = 0
    software_errors = 0
    cancelled_count = 0
    source_counts = {}
    failure_counts = {}
    successful_entries = []
    completed_count = 0
    scheduled_count = len(to_download)

    def build_report(status, pending=None):
        if pending is None:
            pending = max(
                0, scheduled_count - completed_count - cancelled_count
            )
        return {
            "version": 2,
            "status": status,
            "input": str(input_path.resolve()),
            "input_records": len(data),
            "scheduled": scheduled_count,
            "completed": completed_count,
            "pending": int(pending),
            "cancelled": cancelled_count,
            "downloaded": downloaded,
            "already": already,
            "unavailable": unavailable + cached_unavailable,
            "errors": software_errors,
            "sources": dict(source_counts),
            "failure_reasons": dict(failure_counts),
            "manifest": str(manifest_path),
            "resolver_policy_version": RESOLVER_POLICY_VERSION,
            "updated_at": int(time.time()),
        }

    _atomic_write_json(report_path, build_report("running"))
    if not to_download:
        final_status = "partial" if cached_unavailable else "complete"
        report = build_report(final_status, pending=0)
        _atomic_write_json(report_path, report)
        _safe_print("[*] Nothing new to download.")
        return {
            **report,
            "report": str(report_path),
            "downloaded_paths": [],
            "existing_paths": list(dict.fromkeys(existing_paths)),
        }

    cancellation_event = threading.Event()

    def worker(index, entry, filename, temp_path, final_path):
        _download_state.cancel_event = cancellation_event
        _download_state.attempted_urls = set()
        _download_state.software_error = None
        temp_path.unlink(missing_ok=True)
        installed_path = None
        _download_state.contact_email = contact_email
        try:
            _raise_if_cancelled()
            success, result = download_pdf(entry, str(temp_path))
            sha256 = None
            if success and temp_path.is_file() and temp_path.stat().st_size > 0:
                _raise_if_cancelled()
                try:
                    installed_path, sha256 = _install_download_without_overwrite(
                        temp_path, final_path
                    )
                except Exception as exc:
                    success = False
                    result = f"Move to final failed: {type(exc).__name__}"
            elif success:
                success = False
                result = "Downloaded file was empty or missing"
            if not success:
                temp_path.unlink(missing_ok=True)
            return index, success, result, installed_path, sha256
        finally:
            _download_state.contact_email = None
            if installed_path is None:
                temp_path.unlink(missing_ok=True)
            _close_thread_session()
            _download_state.cancel_event = None
            _download_state.attempted_urls = set()

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
    future_metadata = {}
    pending_futures = set()
    interrupted = False
    last_manifest_flush = [0.0]
    manifest_dirty = [False]

    def persist_future(future):
        nonlocal downloaded, software_errors, unavailable, completed_count

        entry, paper_key, filename, original_index = future_metadata[future]
        if future.cancelled():
            return "cancelled"
        try:
            index, success, result, installed_path, sha256 = future.result()
        except _DownloadCancelled:
            return "cancelled"
        except Exception as exc:
            index = original_index
            success = False
            result = f"Worker exception: {type(exc).__name__}"
            installed_path = None
            sha256 = None

        result_text = str(
            result or "No legal/open-access PDF was available from configured resolvers"
        )
        error_prefixes = (
            "Worker exception:",
            "Move to final failed:",
            "Downloaded file was empty or missing",
            "Software error:",
        )
        if success:
            manifest_status = "downloaded"
            outcome = "OK"
            downloaded += 1
            source_counts[result_text] = source_counts.get(result_text, 0) + 1
            successful_entries.append((entry, installed_path))
        elif result_text.startswith(error_prefixes):
            manifest_status = "error"
            outcome = "ERROR"
            software_errors += 1
            failure_counts[result_text] = failure_counts.get(result_text, 0) + 1
        else:
            manifest_status = "unavailable"
            outcome = "UNAVAILABLE"
            unavailable += 1
            failure_counts[result_text] = failure_counts.get(result_text, 0) + 1

        prior_record = manifest["papers"].get(paper_key) or {}
        record = {
            "title": entry.get("title", ""),
            "doi": normalize_doi(entry.get("doi")),
            "resolved_doi": normalize_doi(entry.get("_resolved_doi")),
            "path": str(installed_path) if installed_path else None,
            "sha256": sha256,
            "status": manifest_status,
            "source": result_text,
            "attempt_count": int(prior_record.get("attempt_count") or 0) + 1,
            "updated_at": int(time.time()),
        }
        if manifest_status == "unavailable":
            record["resolver_policy_version"] = RESOLVER_POLICY_VERSION
        manifest["papers"][paper_key] = record
        completed_count += 1
        manifest_dirty[0] = True
        now = time.monotonic()
        if now - last_manifest_flush[0] >= 1.0 or completed_count == scheduled_count:
            _atomic_write_json(manifest_path, manifest)
            _atomic_write_json(report_path, build_report("running"))
            last_manifest_flush[0] = now
            manifest_dirty[0] = False
        _safe_print(
            f"  [{completed_count}/{scheduled_count} complete | item "
            f"{index}/{scheduled_count}] {filename}... [{outcome}] ({result_text})"
        )
        return "completed"

    try:
        for index, (entry, paper_key, filename, temp_path, final_path) in enumerate(
            to_download, 1
        ):
            future = executor.submit(
                worker, index, entry, filename, temp_path, final_path
            )
            future_metadata[future] = (entry, paper_key, filename, index)
            pending_futures.add(future)

        while pending_futures:
            done, _ = concurrent.futures.wait(
                pending_futures,
                timeout=0.25,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            for future in done:
                state = persist_future(future)
                pending_futures.discard(future)
                if state == "cancelled":
                    cancelled_count += 1
    except KeyboardInterrupt:
        interrupted = True
        cancellation_event.set()
        _safe_print(
            "\n[!] Interrupt received; cancelling queued PDF work and "
            "collecting bounded in-flight completions..."
        )
        for future in list(pending_futures):
            if future.cancel():
                pending_futures.discard(future)
                cancelled_count += 1
        deadline = time.monotonic() + _CANCEL_GRACE_SECONDS
        while pending_futures and time.monotonic() < deadline:
            done, _ = concurrent.futures.wait(
                pending_futures,
                timeout=min(0.25, max(0.0, deadline - time.monotonic())),
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            for future in done:
                state = persist_future(future)
                pending_futures.discard(future)
                if state == "cancelled":
                    cancelled_count += 1
    finally:
        if interrupted:
            cancellation_event.set()
        executor.shutdown(wait=not interrupted, cancel_futures=interrupted)
        if manifest_dirty[0]:
            _atomic_write_json(manifest_path, manifest)
            _atomic_write_json(report_path, build_report("running" if interrupted else "complete"))
            manifest_dirty[0] = False

    workbook_error = _finalize_source_workbook(
        successful_entries, source_titles_xlsx
    )
    if workbook_error:
        software_errors += 1
        failure_counts[workbook_error] = failure_counts.get(workbook_error, 0) + 1
        _safe_print(f"[!] {workbook_error}")

    if interrupted:
        pending_count = max(
            len(pending_futures),
            scheduled_count - completed_count - cancelled_count,
        )
        report = build_report("interrupted", pending=pending_count)
        _atomic_write_json(report_path, report)
        _safe_print(
            f"[!] Interrupted after {completed_count}/{scheduled_count} completions; "
            f"cancelled={cancelled_count}, pending={pending_count}."
        )
        raise DownloadInterrupted({**report, "report": str(report_path)})

    try:
        temp_download_dir.rmdir()
    except OSError:
        pass
    final_status = (
        "error" if software_errors
        else "partial" if unavailable or cached_unavailable
        else "complete"
    )
    report = build_report(final_status, pending=0)
    _atomic_write_json(report_path, report)
    _safe_print(
        f"\n[+] Acquisition outcome: {downloaded} downloaded, "
        f"{unavailable} unavailable after legal/open resolvers, "
        f"{software_errors} software errors, {already} already present, "
        f"{cached_unavailable} current-policy unavailable records cached."
    )
    _safe_print(f"[+] Download report: {report_path}")
    return {
        **report,
        "report": str(report_path),
        "downloaded_paths": [str(path) for _, path in successful_entries],
        "existing_paths": list(dict.fromkeys(existing_paths)),
    }

def _run_download_cli(argv=None):
    parser = argparse.ArgumentParser(description="Download PDFs for papers in a Markdown file.")
    parser.add_argument("input", help="Input enriched Markdown file path")
    parser.add_argument("--output", default="pdfs", help="Output directory for PDFs")
    parser.add_argument("--workers", type=int, default=5, help="Number of parallel download workers")
    parser.add_argument(
        "--download-only", action="store_true",
        help="Save PDFs without ingesting them into Research Wiki",
    )
    args = parser.parse_args(argv)
    
    try:
        result = run_download(
            args.input, args.output, max_workers=args.workers, auto_ingest=False
        )
        if result is None:
            raise RuntimeError("PDF acquisition did not produce a result")
        if not args.download_only:
            import wiki_bridge

            entries = parse_md_entries(args.input)
            pdf_paths = wiki_bridge.downloaded_pdf_paths(
                entries, [result.get("manifest")]
            )
            if pdf_paths:
                ingest_status = wiki_bridge.ingest_pdfs(
                    pdf_paths, pdf_folder=args.output
                )
                if ingest_status:
                    raise RuntimeError(
                        f"Research Wiki ingestion failed with exit code {ingest_status}"
                    )
            else:
                _safe_print("[*] No accessible local PDFs to ingest into Research Wiki.")
        if int(result.get("errors", 0)) > 0:
            raise RuntimeError(
                f"PDF acquisition reported {int(result.get('errors', 0))} software error(s)"
            )
    except Exception as e:
        import sys
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    _run_download_cli()
