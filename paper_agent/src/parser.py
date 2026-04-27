import os
import json
import argparse
import concurrent.futures
import xml.etree.ElementTree as ET
import urllib.request
import urllib.parse
import time
import re
import ssl
from threading import Lock

# Workaround for SSL certificate verification issues in some environments
ssl._create_default_https_context = ssl._create_unverified_context

# --- ISP DNS Bypass ---
# Many ISPs (e.g. Airtel India) DNS-block shadow library domains by redirecting
# them to spam IPs. We patch socket resolution to use Google DNS (8.8.8.8) for
# known-blocked domains, so the pipeline works without a system-wide VPN/DNS change.
import socket

_BLOCKED_DOMAINS = {
    'sci-hub.se', 'sci-hub.st', 'sci-hub.ru', 'sci-hub.su',
    'sci-net.xyz',
    'libgen.rs', 'libgen.is', 'libgen.st', 'libgen.li',
    'library.lol', 'libgen.rocks',
    'annas-archive.gl', 'annas-archive.org', 'annas-archive.se',
}
_DNS_CACHE = {}  # hostname -> real_ip
_original_getaddrinfo = socket.getaddrinfo

def _resolve_via_google_dns(hostname):
    """Resolve a hostname via Google Public DNS to bypass ISP DNS hijacking."""
    if hostname in _DNS_CACHE:
        return _DNS_CACHE[hostname]
    try:
        import subprocess
        result = subprocess.run(
            ['nslookup', hostname, '8.8.8.8'],
            capture_output=True, text=True, timeout=5
        )
        for line in result.stdout.split('\n'):
            line = line.strip()
            if line.startswith('Address:') and '8.8.8.8' not in line and '#' not in line:
                ip = line.split(':', 1)[1].strip()
                if ip and not ip.startswith('127.'):
                    _DNS_CACHE[hostname] = ip
                    return ip
    except Exception:
        pass
    return None

def _patched_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    """Intercept DNS resolution for blocked domains."""
    if isinstance(host, str) and host in _BLOCKED_DOMAINS:
        real_ip = _resolve_via_google_dns(host)
        if real_ip:
            return _original_getaddrinfo(real_ip, port, family, type, proto, flags)
    return _original_getaddrinfo(host, port, family, type, proto, flags)

socket.getaddrinfo = _patched_getaddrinfo

try:
    import requests as req_lib
except ImportError:
    req_lib = None

try:
    import fitz
except ImportError:
    fitz = None

# Attempt to import specialized libraries
try:
    import bibtexparser
except ImportError:
    bibtexparser = None

try:
    import rispy
except ImportError:
    rispy = None

try:
    from unpywall import Unpywall
    # Set a default email for Unpaywall (required by API)
    os.environ['UNPAYWALL_EMAIL'] = 'vivekanand.sirohi@gmail.com'
except ImportError:
    Unpywall = None

# Stealth and browser enhancement (playwright-stealth v2 API)
try:
    from playwright_stealth import Stealth
    _stealth_instance = Stealth()
    def _apply_stealth(page):
        """Apply stealth evasions to a Playwright page."""
        try:
            _stealth_instance.apply_stealth_sync(page)
        except Exception:
            pass
except ImportError:
    _apply_stealth = None

# API Configurations
OPENALEX_API_KEY = os.environ.get('OPENALEX_API_KEY', "xVb5KPRTHyU7DzpNlBS43m")
NCBI_API_KEY = os.environ.get('NCBI_API_KEY', "38d06e60392393258eceb280f03f4796c208")
SPRINGER_API_KEY = os.environ.get('SPRINGER_API_KEY', "fbb25010fc1e763605302c89ef4d3d0b")
CORE_API_KEY = os.environ.get('CORE_API_KEY', "ndYDJvl52jo1FeSIgwNXfGzH8pEQ9KiV")
SCRAPERAPI_KEY = os.environ.get('SCRAPERAPI_KEY', "70554617277d087af6dba45f490f78dc")

_PRINT_LOCK = Lock()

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

_SUPPLEMENTARY_TITLE_HINTS = (
    "supp",
    "supplement",
    "supplementary",
    "supporting",
    "appendix",
)

# --- DOI Lookups (Unchanged) ---
def fetch_doi_from_crossref(title, authors=None):
    if not title or title == "N/A": return None
    query = title
    if authors and authors != "N/A":
        first_author = authors.split(',')[0].split(' and ')[0].strip()
        query += f" {first_author}"
    encoded_query = urllib.parse.quote(query)
    url = f"https://api.crossref.org/works?query={encoded_query}&rows=1"
    email = os.environ.get('UNPAYWALL_EMAIL', 'your-email@example.com')
    try:
        headers = {'User-Agent': f'BibParser/1.0 (mailto:{email})'}
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as response:
            data = json.loads(response.read().decode())
            items = data.get('message', {}).get('items', [])
            if items:
                best_match = items[0]
                match_title = best_match.get('title', [''])[0]
                import difflib
                t_low, m_low = title.lower().strip(), match_title.lower().strip()
                if t_low in m_low or m_low in t_low or difflib.SequenceMatcher(None, t_low, m_low).ratio() > 0.85:
                    return best_match.get('DOI')
    except Exception: pass
    return None

def fetch_doi_from_semantic_scholar(title, authors=None):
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
                import difflib
                t_low, m_low = title.lower().strip(), match_title.lower().strip()
                if t_low in m_low or m_low in t_low or difflib.SequenceMatcher(None, t_low, m_low).ratio() > 0.85:
                    return best_match.get('externalIds', {}).get('DOI')
    except Exception: pass
    return None

def fetch_doi_from_openalex(title, authors=None):
    if not title or title == "N/A": return None
    query = title
    if authors and authors != "N/A":
        first_author = authors.split(',')[0].split(' and ')[0].strip()
        query += f" {first_author}"
    encoded_query = urllib.parse.quote(query)
    email = os.environ.get('UNPAYWALL_EMAIL', 'your-email@example.com')
    url = f"https://api.openalex.org/works?filter=title.search:{encoded_query}&mailto={email}"
    if OPENALEX_API_KEY and OPENALEX_API_KEY != "YOUR_OPENALEX_API_KEY_HERE":
        url += f"&api_key={OPENALEX_API_KEY}"
    try:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=10) as response:
            data = json.loads(response.read().decode())
            results = data.get('results', [])
            if results:
                best_match = results[0]
                match_title = best_match.get('display_name', '')
                import difflib
                t_low, m_low = title.lower().strip(), match_title.lower().strip()
                if t_low in m_low or m_low in t_low or difflib.SequenceMatcher(None, t_low, m_low).ratio() > 0.85:
                    doi_url = best_match.get('doi')
                    if doi_url:
                        return doi_url.replace("https://doi.org/", "")
    except Exception: pass
    return None

def unified_doi_lookup(title, authors=None):
    doi = fetch_doi_from_crossref(title, authors)
    if doi: return doi, "crossref"
    doi = fetch_doi_from_semantic_scholar(title, authors)
    if doi: return doi, "semantic_scholar"
    doi = fetch_doi_from_openalex(title, authors)
    if doi: return doi, "openalex"
    return None, None

# --- PDF Retrieval APIs ---

def _clean_doi(doi_str):
    """Strip markdown link syntax and URL prefixes from a DOI string.
    e.g. '[10.1111/pbi.13894](https://doi.org/10.1111/pbi.13894)' -> '10.1111/pbi.13894'
    """
    if not doi_str or doi_str == 'N/A':
        return doi_str
    # Extract DOI from markdown link: [text](url)
    md_match = re.match(r'\[([^\]]+)\]\([^)]+\)', doi_str)
    if md_match:
        doi_str = md_match.group(1)
    # Strip common URL prefixes
    doi_str = doi_str.strip()
    for prefix in ('https://doi.org/', 'http://doi.org/', 'https://dx.doi.org/', 'http://dx.doi.org/'):
        if doi_str.startswith(prefix):
            doi_str = doi_str[len(prefix):]
            break
    return doi_str.strip()

def _get_session():
    if not req_lib: return None
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    session = req_lib.Session()
    session.headers.update({
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,application/pdf,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.9',
    })
    session.verify = False # Disable SSL verification globally to prevent failures in some environments
    return session

def _is_likely_supplementary_url(pdf_url):
    if not pdf_url:
        return False
    lowered = pdf_url.lower()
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


def _unique_urls(urls):
    out = []
    seen = set()
    for url in urls:
        if not url:
            continue
        norm = str(url).strip()
        if not norm or norm in seen:
            continue
        seen.add(norm)
        out.append(norm)
    return out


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
    try:
        doc = fitz.open(stream=pdf_bytes, filetype='pdf')
        if not getattr(doc, 'is_repaired', False):
            return False
        max_probe = min(2, doc.page_count)
        broken = 0
        extracted_chars = 0
        for i in range(max_probe):
            try:
                page = doc.load_page(i)
                text = page.get_text('text') or ""
                extracted_chars += len(text.strip())
            except Exception:
                broken += 1
        if broken == max_probe and max_probe > 0:
            return True
        # Heuristic: repaired PDFs with no extractable text on first pages are often broken streams.
        if max_probe > 0 and extracted_chars == 0:
            return True
        return False
    except Exception:
        return True


def _is_probably_blank_first_page(pdf_bytes):
    if not fitz:
        return False
    try:
        doc = fitz.open(stream=pdf_bytes, filetype='pdf')
        if doc.page_count == 0:
            return True
        page = doc.load_page(0)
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
    if _is_likely_supplementary_url(pdf_url):
        return True
    if fitz:
        try:
            doc = fitz.open(stream=pdf_bytes, filetype='pdf')
            title = ((doc.metadata or {}).get('title') or '').strip().lower()
            if title and any(token in title for token in _SUPPLEMENTARY_TITLE_HINTS):
                return True
        except Exception:
            pass
    sample = _extract_pdf_text_sample(pdf_bytes).lower()
    if not sample:
        return False
    has_main = bool(_MAIN_ARTICLE_TEXT_RE.search(sample))
    has_supp_phrase = bool(_SUPPLEMENTARY_TEXT_RE.search(sample))
    if has_supp_phrase and not has_main:
        return True
    first_window = sample[:2000]
    if ('supplementary information' in first_window or 'supporting information' in first_window) and not has_main:
        return True
    if has_main:
        return False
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
    ok, err = _validate_pdf_content(content, pdf_url)
    if not ok:
        return False, err
    with open(output_path, 'wb') as f:
        f.write(content)
    return True, None


def _save_pdf_from_response(resp, output_path, pdf_url=""):
    content = resp.content
    return _write_pdf_bytes_if_valid(content, output_path, pdf_url=pdf_url)


def _download_from_url_candidates(url_candidates, output_path, source_name, timeout=30):
    candidates = _unique_urls(url_candidates)
    for candidate in candidates:
        if not _looks_like_pdf_candidate_url(candidate):
            continue
        if _is_likely_supplementary_url(candidate):
            continue
        ok, _ = _download_with_headers(candidate, output_path, source_name, timeout=timeout)
        if ok:
            return True, source_name
        ok, src = _download_with_playwright(candidate, output_path, source_name, timeout=timeout * 1000, headed_fallback=False)
        if ok:
            return True, src
        ok, src = _download_with_scraperapi(candidate, output_path, source_name, timeout=max(60, timeout))
        if ok:
            return True, src
    return False, None


def _get_unpaywall_locations(doi):
    if not doi or doi == "N/A":
        return []
    email = os.environ.get('UNPAYWALL_EMAIL', 'vivekanand.sirohi@gmail.com')
    api_url = f"https://api.unpaywall.org/v2/{doi}?email={email}"
    urls = []
    try:
        req = urllib.request.Request(api_url, headers={'User-Agent': f'BibParser/1.0 (mailto:{email})'})
        with urllib.request.urlopen(req, timeout=10) as response:
            data = json.loads(response.read().decode())
            best = data.get('best_oa_location') or {}
            urls.extend([
                best.get('url_for_pdf'),
                best.get('url'),
            ])
            for loc in data.get('oa_locations', []):
                urls.extend([loc.get('url_for_pdf'), loc.get('url')])
    except Exception:
        return []
    return _unique_urls(urls)


def _get_openalex_locations(doi):
    if not doi or doi == "N/A":
        return []
    url = f"https://api.openalex.org/works/doi:{doi}"
    if OPENALEX_API_KEY:
        url += f"?api_key={OPENALEX_API_KEY}"
    urls = []
    try:
        email = os.environ.get('UNPAYWALL_EMAIL', 'your-email@example.com')
        headers = {'User-Agent': f'BibParser/1.0 (mailto:{email})'}
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as response:
            data = json.loads(response.read().decode())
            best = data.get('best_oa_location') or {}
            urls.extend([best.get('pdf_url'), best.get('landing_page_url')])
            for loc in data.get('locations', []):
                urls.extend([loc.get('pdf_url'), loc.get('landing_page_url')])
    except Exception:
        return []
    return _unique_urls(urls)


def _extract_pmcid_from_any_id(ids):
    for item in ids or []:
        if isinstance(item, str) and item.upper().startswith('PMC'):
            return item.upper()
    for item in ids or []:
        if isinstance(item, str) and item.isdigit():
            return f"PMC{item}"
    return None


def _lookup_pmcid_from_doi(doi):
    if not doi or doi == "N/A" or not req_lib:
        return None
    session = _get_session()
    search_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pmc&term={doi}[doi]&retmode=json"
    if NCBI_API_KEY:
        search_url += f"&api_key={NCBI_API_KEY}"
    try:
        resp = session.get(search_url, timeout=12, verify=False)
        if resp.status_code != 200:
            return None
        ids = (resp.json().get('esearchresult', {}) or {}).get('idlist', [])
        return _extract_pmcid_from_any_id(ids)
    except Exception:
        return None


def _download_from_europepmc(pmcid, output_path):
    if not pmcid:
        return False, None
    candidates = [
        f"https://europepmc.org/articles/{pmcid}?pdf=render",
        f"https://europepmc.org/api/getPdf?pmcid={pmcid}",
    ]
    return _download_from_url_candidates(candidates, output_path, "EuropePMC", timeout=45)


def _fetch_alternative_oa_urls(doi):
    urls = []
    urls.extend(_get_unpaywall_locations(doi))
    urls.extend(_get_openalex_locations(doi))
    return _unique_urls(urls)


def _download_via_alt_oa_or_pmc(doi, output_path):
    if not doi or doi == "N/A":
        return False, None
    alt_urls = _fetch_alternative_oa_urls(doi)
    ok, src = _download_from_url_candidates(alt_urls, output_path, "Alt OA", timeout=45)
    if ok:
        return True, src
    pmcid = _lookup_pmcid_from_doi(doi)
    if pmcid:
        ok, src = _download_from_europepmc(pmcid, output_path)
        if ok:
            return True, src
    return False, None

def _download_with_headers(pdf_url, output_path, source_name, timeout=30):
    if not req_lib: return False, "requests library not available"
    if _is_likely_supplementary_url(pdf_url):
        return False, "Candidate URL looks like supplementary content"
    session = _get_session()
    from urllib.parse import urlparse
    parsed = urlparse(pdf_url)
    base_domain = f"{parsed.scheme}://{parsed.netloc}"
    header_variants = [
        {'Referer': 'https://scholar.google.com/', 'Accept': 'application/pdf,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8'},
        {'Referer': base_domain + '/', 'Origin': base_domain, 'Accept': 'application/pdf'}
    ]
    for attempt in range(2):
        for variant in header_variants:
            try:
                session.headers.update(variant)
                resp = session.get(pdf_url, timeout=timeout, allow_redirects=True, verify=False)
                if resp.status_code == 200:
                    final_url = getattr(resp, 'url', pdf_url)
                    ok, err = _save_pdf_from_response(resp, output_path, pdf_url=final_url)
                    if ok: return True, source_name
                elif resp.status_code == 403: continue 
            except Exception: continue
            
    # Fallback to urllib with curl user-agent if requests fails
    try:
        import urllib.request
        req = urllib.request.Request(pdf_url, headers={'User-Agent': 'curl/8.4.0'})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            content = resp.read()
            final_url = getattr(resp, 'url', pdf_url)
            ok, err = _write_pdf_bytes_if_valid(content, output_path, pdf_url=final_url)
            if ok:
                return True, f"{source_name} (urllib fallback)"
    except Exception:
        pass
        
    # Playwright fallback for aggressive bot protection
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(user_agent='Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36')
            page = context.new_page()
            
            response = page.goto(pdf_url, wait_until='networkidle', timeout=timeout * 1000)
            if response and response.status == 200:
                 # Check if the response is actually a PDF (e.g. by trying to get its body, which might fail for navigation)
                 # Or check the content-type header
                 content_type = response.header_value("content-type")
                 if content_type and "application/pdf" in content_type.lower():
                     content = response.body()
                     ok, err = _write_pdf_bytes_if_valid(content, output_path, pdf_url=page.url or pdf_url)
                     if ok:
                          browser.close()
                          return True, f"{source_name} (Playwright fallback)"
            browser.close()
    except Exception:
        pass
        
    return False, None

def _download_with_playwright(pdf_url, output_path, source_name, timeout=30000, headed_fallback=True):
    """Download a PDF using Playwright with Stealth and Headed fallback for Cloudflare blocks."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False, None

    if _is_likely_supplementary_url(pdf_url):
        return False, "supplementary-url"

    def _attempt_download(headless=True):
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=headless)
                context = browser.new_context(
                    user_agent='Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36',
                    ignore_https_errors=True,
                    viewport={'width': 1280, 'height': 800}
                )
                page = context.new_page()
                if _apply_stealth:
                    _apply_stealth(page)
                
                # Navigate to the URL
                # For some publishers, we might need to go to the page first, then download
                response = page.goto(pdf_url, wait_until='networkidle', timeout=timeout)
                
                if response and response.status == 200:
                    # Check if it's already a PDF response
                    content_type = response.header_value("content-type") or ""
                    if "application/pdf" in content_type.lower():
                        content = response.body()
                        ok, err = _write_pdf_bytes_if_valid(content, output_path, pdf_url=page.url or pdf_url)
                        if ok:
                            browser.close()
                            return True, f"{source_name} (Playwright {'Headless' if headless else 'Headed'})"
                    
                    # If it's HTML, maybe there's an embed or we need to wait
                    # Some sites like Wiley use epdf which is an interactive viewer
                    time.sleep(2)
                    html = page.content().lower()
                    if 'verify' in html or 'cloudflare' in html or 'robot' in html:
                        if headless:
                            print(f"      [!] Bot detection detected on {source_name}. Retrying...")
                            browser.close()
                            return False, "detected"
                        else:
                            print(f"      [!] Bot detection detected. Please solve the captcha in the browser window...")
                            # Wait longer for user interaction in headed mode
                            page.wait_for_timeout(20000)
                
                # Try context.request.get which carries the browser's cookies
                try:
                    resp = context.request.get(pdf_url, timeout=timeout)
                    if resp.status == 200:
                        content = resp.body()
                        ok, err = _write_pdf_bytes_if_valid(content, output_path, pdf_url=resp.url or pdf_url)
                        if ok:
                            browser.close()
                            return True, f"{source_name} (Playwright Request)"
                except: pass
                
                browser.close()
        except Exception as e:
            if not headless:
                print(f"      [!] Headed download error: {e}")
        return False, None

    # Try headless first (with stealth)
    success, result = _attempt_download(headless=True)
    if success: return True, result
    
    # If 403/detected and headed_fallback is enabled, try headed mode
    if headed_fallback and (result == "detected" or "403" in str(result)):
        print(f"      [*] Launching headed browser for {source_name}. Please intervene if prompted.")
        return _attempt_download(headless=False)
        
    return False, None


def _download_with_scraperapi(pdf_url, output_path, source_name, timeout=60):
    if not req_lib or not SCRAPERAPI_KEY: return False, None
    if _is_likely_supplementary_url(pdf_url):
        return False, None
    
    # Special handling for Wiley epdf
    if "wiley.com" in pdf_url and "/epdf/" in pdf_url:
        pdf_url = pdf_url.replace("/epdf/", "/pdfdirect/")
        
    payload = {'api_key': SCRAPERAPI_KEY, 'url': pdf_url, 'anti_bot': 'true', 'premium': 'true'}
    try:
        resp = req_lib.get('https://api.scraperapi.com/', params=payload, timeout=timeout)
        if resp.status_code == 200:
            ok, err = _write_pdf_bytes_if_valid(resp.content, output_path, pdf_url=getattr(resp, 'url', pdf_url))
            if ok:
                return True, f"{source_name} (ScraperAPI)"
    except Exception:
        pass
    return False, None

def fetch_pdf_from_doi_direct(doi, output_path):
    if not doi or doi == "N/A": return False, None
    url = f"https://doi.org/{doi}"
    session = _get_session()
    try:
        # First try simple requests
        resp = session.get(url, timeout=20, allow_redirects=True, verify=False)
        html = resp.text
        
        # If we got a 403 or a captcha page, try getting HTML with ScraperAPI
        if resp.status_code != 200 or 'cloudflare' in html.lower() or 'verify you are human' in html.lower():
            if SCRAPERAPI_KEY:
                print(f"      [*] DOI returned {resp.status_code} or captcha, fetching HTML via ScraperAPI...")
                try:
                    s_resp = req_lib.get('https://api.scraperapi.com/', params={'api_key': SCRAPERAPI_KEY, 'url': url, 'anti_bot': 'true', 'premium': 'true'}, timeout=45)
                    if s_resp.status_code == 200:
                        html = s_resp.text
                        # Update resp.url so relative links work
                        resp.url = s_resp.headers.get('sa-final-url', url)
                except Exception as e:
                    pass

        import re
        match = re.search(r'<meta\s+name=["\']citation_pdf_url["\']\s+content=["\']([^"\']+)["\']', html, re.I)
        candidate_urls = []
        if match:
            pdf_url = match.group(1)
            if pdf_url.startswith('//'): pdf_url = 'https:' + pdf_url
            candidate_urls.append(pdf_url)
        
        # fallback to searching for generic pdf links if meta tag not found
        pdf_links = re.findall(r'href=["\']([^"\']+\.pdf(?:\?[^"\']*)?)["\']', html, re.I)
        for link in pdf_links:
            if not link.startswith('http'):
                from urllib.parse import urljoin
                link = urljoin(resp.url, link)
            candidate_urls.append(link)

        ok, src = _download_from_url_candidates(candidate_urls, output_path, "DOI Direct", timeout=45)
        if ok:
            return True, src
    except Exception:
        pass
    
    # Try playwright as fallback with Stealth and Headed retry
    try:
        from playwright.sync_api import sync_playwright
        def _doi_playwright_attempt(headless=True):
            try:
                with sync_playwright() as p:
                    browser = p.chromium.launch(headless=headless)
                    context = browser.new_context(
                        user_agent='Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36',
                        ignore_https_errors=True
                    )
                    page = context.new_page()
                    if _apply_stealth:
                        _apply_stealth(page)
                    
                    page.goto(url, wait_until='domcontentloaded', timeout=20000)
                    
                    # If we see cloudflare/verify, and we are headless, abort and return "detected"
                    html_check = page.content().lower()
                    if headless and ('cloudflare' in html_check or 'verify' in html_check or 'robot' in html_check):
                        browser.close()
                        return False, "detected"
                    
                    # Try to find meta tag
                    try:
                        meta_pdf = page.locator('meta[name="citation_pdf_url"]').get_attribute('content', timeout=3000)
                        if meta_pdf:
                            if meta_pdf.startswith('//'): meta_pdf = 'https:' + meta_pdf
                            # Try requests first
                            ok, err = _download_with_headers(meta_pdf, output_path, "DOI Direct")
                            if ok:
                                browser.close()
                                return True, f"DOI Direct (Playwright Meta {'Headless' if headless else 'Headed'})"
                            
                            # Use Playwright context request (carries browser cookies)
                            try:
                                pdf_resp = context.request.get(meta_pdf, timeout=30000)
                                if pdf_resp.status == 200:
                                    content = pdf_resp.body()
                                    ok, err = _write_pdf_bytes_if_valid(content, output_path, pdf_url=pdf_resp.url or meta_pdf)
                                    if ok:
                                        browser.close()
                                        return True, f"DOI Direct (Playwright DL {'Headless' if headless else 'Headed'})"
                            except: pass
                    except: pass
                    
                    # Also try looking for buttons/links that look like PDFs
                    try:
                        pdf_btn = page.locator('a[href$=".pdf"], a:has-text("Download PDF"), a:has-text("Full Text PDF")').first
                        if pdf_btn.is_visible():
                            # Download manually or get href
                            pdf_href = pdf_btn.get_attribute('content') or pdf_btn.get_attribute('href')
                            if pdf_href:
                                if not pdf_href.startswith('http'):
                                    from urllib.parse import urljoin
                                    pdf_href = urljoin(page.url, pdf_href)
                                pdf_resp = context.request.get(pdf_href, timeout=30000)
                                if pdf_resp.status == 200:
                                    content = pdf_resp.body()
                                    ok, err = _write_pdf_bytes_if_valid(content, output_path, pdf_url=pdf_resp.url or pdf_href)
                                    if ok:
                                        browser.close()
                                        return True, "DOI Direct (Playwright Link)"
                    except: pass
                    
                    browser.close()
            except Exception: pass
            return False, None

        # 1. Try Headless
        success, res = _doi_playwright_attempt(headless=True)
        if success: return True, res
        
        # 2. Try Headed if detected
        if res == "detected":
            print(f"      [*] Launching headed browser for DOI {doi}. Please solve captcha if prompted.")
            return _doi_playwright_attempt(headless=False)
            
    except Exception:
        pass
    
    return False, None

def fetch_pdf_from_openalex(doi, output_path):
    if not doi or doi == "N/A": return False, None
    candidates = _get_openalex_locations(doi)
    if not candidates:
        return False, None
    ok, src = _download_from_url_candidates(candidates, output_path, "OpenAlex", timeout=45)
    if ok:
        return True, src
    return False, None

def fetch_pdf_from_ncbi(doi, output_path):
    """Attempt to find a PMC ID and download the PDF from NCBI."""
    if not doi or doi == "N/A" or not req_lib: return False, None
    session = _get_session()
    # 1. Convert DOI to PMC ID using E-utilities
    search_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pmc&term={doi}[doi]&retmode=json"
    if NCBI_API_KEY:
        search_url += f"&api_key={NCBI_API_KEY}"
    try:
        resp = session.get(search_url, timeout=10, verify=False)
        if resp.status_code == 200:
            data = resp.json()
            ids = data.get('esearchresult', {}).get('idlist', [])
            if ids:
                pmcid = _extract_pmcid_from_any_id(ids)
                if not pmcid:
                    return False, None

                # 1b. EuropePMC mirror often bypasses region-specific captcha blocks.
                ok, src = _download_from_europepmc(pmcid, output_path)
                if ok:
                    return True, src
                
                # 2. Extract direct PDF URL from the PMC article page meta tags using urllib to bypass bot protection
                article_url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"
                try:
                    import urllib.request
                    req = urllib.request.Request(article_url, headers={'User-Agent': 'curl/8.4.0'})
                    with urllib.request.urlopen(req, timeout=15) as article_resp:
                        html = article_resp.read().decode('utf-8', errors='ignore')
                        import re
                        match = re.search(r'<meta\s+name=["\']citation_pdf_url["\']\s+content=["\']([^"\']+)["\']', html, re.I)
                        if match:
                            pdf_url = match.group(1)
                            if pdf_url.startswith('//'): pdf_url = 'https:' + pdf_url
                            
                            # Download the PDF directly using urllib to bypass Cloudflare
                            pdf_req = urllib.request.Request(pdf_url, headers={'User-Agent': 'curl/8.4.0'})
                            with urllib.request.urlopen(pdf_req, timeout=30) as pdf_resp:
                                content = pdf_resp.read()
                                ok, err = _write_pdf_bytes_if_valid(content, output_path, pdf_url=getattr(pdf_resp, 'url', pdf_url))
                                if ok:
                                    return True, "NCBI (PMC Direct)"
                except Exception: pass
                
                # 3. Fallback to PMC OA API if meta tag extraction fails
                oa_url = f"https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi?id={pmcid}&format=pdf"
                oa_resp = session.get(oa_url, timeout=15, verify=False)
                if oa_resp.status_code == 200:
                    import xml.etree.ElementTree as ET
                    root = ET.fromstring(oa_resp.content)
                    pdf_candidates = []
                    for link_elem in root.findall('.//link[@format="pdf"]'):
                        href = link_elem.get('href')
                        if not href:
                            continue
                        pdf_candidates.append(href)
                        if href.startswith('ftp://'):
                            pdf_candidates.append('https://' + href[len('ftp://'):])
                    ok, src = _download_from_url_candidates(pdf_candidates, output_path, "NCBI (OA API)", timeout=45)
                    if ok:
                        return True, src

                # 4. Brilliant Fallback: If PMC blocks PDF downloads, render the full-text HTML as a PDF!
                try:
                    from playwright.sync_api import sync_playwright
                    with sync_playwright() as p:
                        browser = p.chromium.launch(headless=True)
                        context = browser.new_context(user_agent='Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36')
                        page = context.new_page()
                        page.goto(article_url, wait_until='networkidle', timeout=30000)
                        
                        # Check for bot protection / Captcha before rendering to PDF
                        html_lower = page.content().lower()
                        bot_keywords = ['verify you are human', 'cloudflare', 'attention required', 'incapsula', 'checking if the site connection is secure', 'robot']
                        if any(kw in html_lower for kw in bot_keywords):
                            browser.close()
                            return False, None
                             
                        page.pdf(path=output_path, format='A4')
                        browser.close()
                    # Verify it saved
                    import os
                    if os.path.exists(output_path) and os.path.getsize(output_path) > 1000:
                        try:
                            with open(output_path, 'rb') as f:
                                rendered = f.read()
                            ok, err = _validate_pdf_content(rendered, pdf_url=article_url)
                            if ok:
                                return True, "NCBI (HTML rendered via Playwright)"
                            os.remove(output_path)
                        except Exception:
                            pass
                except Exception: pass
    except Exception as e:
        pass
    return False, None

def fetch_pdf_from_springer(doi, output_path):
    if not doi or doi == "N/A" or not SPRINGER_API_KEY or not req_lib: return False, None
    session = _get_session()
    # The Meta API gives metadata, but for full text we'd need OA links or entitlement.
    # We check if it's Open Access first via the metadata API.
    url = f"https://api.springernature.com/meta/v2/json?q=doi:{doi}&api_key={SPRINGER_API_KEY}"
    try:
        resp = session.get(url, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            records = data.get('records', [])
            if records:
                record = records[0]
                if record.get('openaccess') == 'true':
                    # Find the PDF URL in the 'url' array
                    for link in record.get('url', []):
                        if link.get('format') == 'pdf':
                            pdf_url = link.get('value')
                            ok, src = _download_from_url_candidates([pdf_url], output_path, "Springer Nature", timeout=45)
                            if ok:
                                return True, src
    except Exception: pass
    return False, None

def fetch_pdf_from_semanticscholar(doi, output_path):
    """Attempt to download PDF using Semantic Scholar's Open Access PDF link."""
    if not doi or doi == "N/A": return False, None
    url = f"https://api.semanticscholar.org/graph/v1/paper/{doi}?fields=openAccessPdf"
    try:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=10) as response:
            data = json.loads(response.read().decode())
            oa_pdf = data.get('openAccessPdf')
            if oa_pdf and oa_pdf.get('url'):
                pdf_url = oa_pdf['url']
                # Try downloading with headers
                ok, src = _download_from_url_candidates([pdf_url], output_path, "Semantic Scholar", timeout=45)
                if ok:
                    return True, src
    except Exception:
        pass
    return False, None

def fetch_pdf_from_core(doi, output_path):
    if not doi or doi == "N/A" or not req_lib: return False, None
    session = _get_session()
    url = "https://api.core.ac.uk/v3/discover"
    headers = {"Content-Type": "application/json"}
    if CORE_API_KEY:
        headers["Authorization"] = f"Bearer {CORE_API_KEY}"
    
    payload = {"doi": doi}
    try:
        resp = session.post(url, json=payload, headers=headers, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            full_text_link = data.get("fullTextLink")
            if full_text_link:
                ok, src = _download_from_url_candidates([full_text_link], output_path, "CORE API", timeout=45)
                if ok:
                    return True, src
    except Exception:
        pass
    return False, None

def fetch_pdf_from_unpaywall(doi, output_path):
    if not doi or doi == "N/A" or not Unpywall: return False, None
    try:
        url = Unpywall.get_pdf_link(doi)
        if url:
            ok, src = _download_from_url_candidates([url], output_path, "Unpaywall", timeout=45)
            if ok:
                return True, src
    except Exception:
        pass
    return False, None

def fetch_pdf_from_unpaywall_api(doi, output_path):
    """Direct Unpaywall API call (no library dependency)."""
    if not doi or doi == "N/A": return False, None
    candidates = _get_unpaywall_locations(doi)
    if not candidates:
        return False, None
    ok, src = _download_from_url_candidates(candidates, output_path, "Unpaywall", timeout=45)
    if ok:
        return True, src
    return False, None

# --- Shadow Libraries ---
SCIHUB_MIRRORS = ["https://sci-hub.su", "https://sci-hub.se", "https://sci-hub.st", "https://sci-hub.ru"]
SCINET_MIRRORS = ["https://sci-net.xyz"]
ANNAS_ARCHIVE_MIRRORS = ["https://annas-archive.gl", "https://annas-archive.org", "https://annas-archive.se"]

def _extract_scihub_pdf_url(html):
    """Extract the PDF URL from a Sci-Hub HTML page.
    Handles multiple DOM structures: <iframe src>, <embed src>, <object data>,
    <a href=...pdf>, and <button onclick=location.href>.
    """
    pdf_url = None
    # 1. <iframe src="...">
    m = re.search(r'<iframe[^>]+src=["\']([^"\']+)["\']', html)
    if m: pdf_url = m.group(1)
    # 2. <embed src="...pdf...">
    if not pdf_url:
        m = re.search(r'<embed[^>]+src=["\']([^"\']+\.pdf[^"\']*)["\']', html)
        if m: pdf_url = m.group(1)
    # 3. <object data="...pdf..."> (sci-hub.su uses this)
    if not pdf_url:
        m = re.search(r'<object[^>]+data=["\']([^"\']+\.pdf[^"\']*)["\']', html)
        if m: pdf_url = m.group(1)
    # 4. <a href="...pdf"> (download link)
    if not pdf_url:
        m = re.search(r'href=["\']([^"\']+\.pdf(?:\?[^"\']*)?)["\']', html)
        if m: pdf_url = m.group(1)
    # 5. <button onclick="location.href='...'">
    if not pdf_url:
        m = re.search(r'onclick=["\']location\.href=[\'"]([^\'"]+)[\'"]', html)
        if m: pdf_url = m.group(1)
    # Clean up fragment/query params from the URL for downloading
    if pdf_url:
        pdf_url = pdf_url.split('#')[0]
    return pdf_url


def _normalize_candidate_url(url, base):
    if not url:
        return url
    if url.startswith('//'):
        return 'https:' + url
    if url.startswith('/'):
        return base + url
    return url


def _extract_scihub_pdf_candidates(html):
    candidates = []
    patterns = [
        r'<iframe[^>]+src=["\']([^"\']+)["\']',
        r'<embed[^>]+src=["\']([^"\']+\.pdf[^"\']*)["\']',
        r'<object[^>]+data=["\']([^"\']+\.pdf[^"\']*)["\']',
        r'href=["\']([^"\']+\.pdf(?:\?[^"\']*)?)["\']',
        r'onclick=["\']location\.href=[\'\"]([^\'\"]+)[\'\"]',
    ]
    for pattern in patterns:
        for found in re.findall(pattern, html, re.I):
            if found:
                candidates.append(found.split('#')[0])
    return _unique_urls(candidates)

def _try_scihub(doi, output_path):
    try:
        from playwright.sync_api import sync_playwright
        PLAYWRIGHT_AVAILABLE = True
    except ImportError:
        PLAYWRIGHT_AVAILABLE = False

    if PLAYWRIGHT_AVAILABLE:
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                context = browser.new_context(
                    user_agent='Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36',
                    ignore_https_errors=True
                )
                page = context.new_page()
                for mirror in SCIHUB_MIRRORS:
                    try:
                        url = f"{mirror}/{doi}"
                        page.goto(url, wait_until="domcontentloaded", timeout=20000)
                        html = page.content()
                        
                        # Check if SciHub says article not available
                        if 'not found' in html.lower() or 'статья не найдена' in html.lower() or 'not available' in html.lower():
                            continue
                        
                        candidate_links = _extract_scihub_pdf_candidates(html)
                        for raw_link in candidate_links:
                            pdf_url = _normalize_candidate_url(raw_link, mirror)

                            # Skip publisher URLs that SciHub just redirects to (they'll 403)
                            _BLOCKED_PUBLISHERS = ['academic.oup.com', 'onlinelibrary.wiley.com', 'link.springer.com', 'www.nature.com']
                            if any(pub in pdf_url for pub in _BLOCKED_PUBLISHERS):
                                continue

                            if _is_likely_supplementary_url(pdf_url):
                                continue

                            pdf_resp = context.request.get(pdf_url, timeout=30000)
                            if pdf_resp.status == 200:
                                content = pdf_resp.body()
                                ok, err = _write_pdf_bytes_if_valid(content, output_path, pdf_url=pdf_resp.url or pdf_url)
                                if ok:
                                    browser.close()
                                    return True, f"SciHub-Playwright ({mirror.split('//')[1]})"
                    except Exception:
                        continue
                browser.close()
        except Exception:
            pass

    if not req_lib: return False, "requests library not available"
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    session = _get_session()
    for mirror in SCIHUB_MIRRORS:
        try:
            url = f"{mirror}/{doi}"
            resp = session.get(url, timeout=20, allow_redirects=True, verify=False)
            if resp.status_code != 200: continue
            html = resp.text
            # Check if the response itself is a PDF
            if resp.content[:4] == b'%PDF':
                ok, err = _save_pdf_from_response(resp, output_path, pdf_url=getattr(resp, 'url', url))
                if ok: return True, f"SciHub ({mirror.split('//')[1]})"
                continue
            candidate_links = _extract_scihub_pdf_candidates(html)
            for raw_link in candidate_links:
                pdf_url = _normalize_candidate_url(raw_link, mirror)
                if _is_likely_supplementary_url(pdf_url):
                    continue
                pdf_resp = session.get(pdf_url, timeout=30, verify=False)
                if pdf_resp.status_code == 200:
                    ok, err = _save_pdf_from_response(pdf_resp, output_path, pdf_url=getattr(pdf_resp, 'url', pdf_url))
                    if ok: return True, f"SciHub ({mirror.split('//')[1]})"
        except Exception: continue
    return False, "Not found on SciHub"

def _try_annas_archive(doi, output_path):
    """Try Anna's Archive scidb for scientific articles by DOI.
    Extracts download links from the scidb page including partner mirrors and IPFS links."""
    if not req_lib: return False, "requests library not available"
    session = _get_session()
    for mirror in ANNAS_ARCHIVE_MIRRORS:
        try:
            scidb_url = f"{mirror}/scidb/{doi}"
            resp = session.get(scidb_url, timeout=20)
            if resp.status_code != 200: continue
            
            html = resp.text
            
            # Strategy 1: Find direct download links on the scidb page
            # Anna's Archive uses various external mirrors (partner sites, IPFS, etc.)
            # These are full external URLs, not relative paths
            all_links = re.findall(r'href=["\']([^"\'>]+)["\']', html)
            
            # Prioritize: (1) known download mirrors, (2) IPFS links, (3) MD5 page links
            download_urls = []
            for link in all_links:
                # Skip internal navigation and irrelevant links
                if link.startswith('/') or link.startswith('#') or link.startswith('javascript'):
                    continue
                if 'annas-archive' in link or 'search?' in link:
                    continue
                # Keep external links that look like download sources
                if any(kw in link.lower() for kw in ['ipfs', '.pdf', '/d3/', '/dl/', '/get', 'download', 'cloudflare-ipfs', 'filebase']):
                    download_urls.append(link)
                # Also keep links to unknown external domains (likely mirrors)
                elif link.startswith('http') and not any(skip in link for skip in ['google.', 'twitter.', 'reddit.', 'doi.org', 'oup.com', 'wiley.com', 'springer.com', 'nature.com']):
                    download_urls.append(link)
            
            for dl_url in download_urls:
                try:
                    if _is_likely_supplementary_url(dl_url):
                        continue
                    dl_resp = session.get(dl_url, timeout=30, verify=False, allow_redirects=True)
                    if dl_resp.status_code != 200: continue
                    if '/login' in dl_resp.url or '/register' in dl_resp.url: continue
                    ok, err = _write_pdf_bytes_if_valid(dl_resp.content, output_path, pdf_url=getattr(dl_resp, 'url', dl_url))
                    if ok:
                        return True, f"SciDB (Anna's Archive)"
                except Exception: continue
            
            # Strategy 2: Follow MD5 page for more download links
            md5_match = re.search(r'href=["\'](/md5/[^"\']+)["\']', html)
            if md5_match:
                md5_url = mirror + md5_match.group(1)
                try:
                    md5_resp = session.get(md5_url, timeout=20)
                    if md5_resp.status_code == 200:
                        md5_links = re.findall(r'href=["\']([^"\'>]+)["\']', md5_resp.text)
                        for link in md5_links:
                            if link.startswith('/') or link.startswith('#'): continue
                            if not link.startswith('http'): continue
                            if 'annas-archive' in link: continue
                            if _is_likely_supplementary_url(link):
                                continue
                            try:
                                dl_resp = session.get(link, timeout=30, verify=False, allow_redirects=True)
                                if dl_resp.status_code != 200: continue
                                ok, err = _write_pdf_bytes_if_valid(dl_resp.content, output_path, pdf_url=getattr(dl_resp, 'url', link))
                                if ok:
                                    return True, f"SciDB (Anna's Archive MD5)"
                            except Exception: continue
                except Exception: pass
        except Exception: continue
    return False, "Not found on SciDB"

def _try_scinet(doi, output_path):
    """Try sci-net.xyz — a SciHub-like service that serves PDFs by DOI."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False, "Playwright not available"
    
    for mirror in SCINET_MIRRORS:
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                context = browser.new_context(
                    user_agent='Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36',
                    ignore_https_errors=True
                )
                page = context.new_page()
                url = f"{mirror}/{doi}"
                page.goto(url, wait_until="domcontentloaded", timeout=30000)
                html = page.content()
                
                # Extract PDF URL (same patterns as SciHub)
                pdf_url = _extract_scihub_pdf_url(html)
                if pdf_url:
                    if pdf_url.startswith('//'): pdf_url = 'https:' + pdf_url
                    elif pdf_url.startswith('/'): pdf_url = mirror + pdf_url
                    
                    pdf_resp = context.request.get(pdf_url, timeout=30000)
                    if pdf_resp.status == 200:
                        content = pdf_resp.body()
                        ok, err = _write_pdf_bytes_if_valid(content, output_path, pdf_url=pdf_resp.url or pdf_url)
                        if ok:
                            browser.close()
                            return True, f"SciNet ({mirror.split('//')[1]})"
                
                # Fallback: check if the page itself redirected to a PDF
                if page.url.endswith('.pdf') or '/pdf/' in page.url:
                    pdf_resp = context.request.get(page.url, timeout=30000)
                    if pdf_resp.status == 200:
                        content = pdf_resp.body()
                        ok, err = _write_pdf_bytes_if_valid(content, output_path, pdf_url=pdf_resp.url or page.url)
                        if ok:
                            browser.close()
                            return True, f"SciNet ({mirror.split('//')[1]})"
                
                browser.close()
        except Exception:
            continue
    return False, "Not found on SciNet"

def _try_libgen(doi, output_path):
    """Try LibGen scimag for scientific articles by DOI."""
    if not req_lib: return False, "requests library not available"
    session = _get_session()
    
    libgen_mirrors = ["https://libgen.li", "https://libgen.rs", "https://libgen.is", "https://libgen.st"]
    
    for mirror in libgen_mirrors:
        try:
            # Search by DOI
            search_url = f"{mirror}/scimag/?q={doi}"
            resp = session.get(search_url, timeout=15, verify=False)
            if resp.status_code != 200: continue
            if doi not in resp.text: continue
            
            # Find download/GET links in results
            get_links = re.findall(r'href=["\']([^"\']*/get[^"\']*)["\']', resp.text, re.I)
            if not get_links:
                get_links = re.findall(r'href=["\']([^"\']*/scimag/get[^"\']*)["\']', resp.text, re.I)
            
            for link in get_links[:3]:
                try:
                    if link.startswith('/'): link = mirror + link
                    if _is_likely_supplementary_url(link):
                        continue
                    dl_resp = session.get(link, timeout=30, verify=False, allow_redirects=True)
                    if dl_resp.status_code == 200:
                        ok, err = _write_pdf_bytes_if_valid(dl_resp.content, output_path, pdf_url=getattr(dl_resp, 'url', link))
                        if ok:
                            return True, f"LibGen ({mirror.split('//')[1]})"
                except Exception: continue
        except Exception: continue
    
    # Also try library.lol (LibGen download portal)
    try:
        lol_url = f"https://library.lol/scimag/{doi}"
        resp = session.get(lol_url, timeout=15, verify=False)
        if resp.status_code == 200:
            dl_links = re.findall(r'href=["\']([^"\']*/get[^"\']*)["\']', resp.text, re.I)
            for link in dl_links[:3]:
                try:
                    if _is_likely_supplementary_url(link):
                        continue
                    dl_resp = session.get(link, timeout=30, verify=False, allow_redirects=True)
                    if dl_resp.status_code == 200:
                        ok, err = _write_pdf_bytes_if_valid(dl_resp.content, output_path, pdf_url=getattr(dl_resp, 'url', link))
                        if ok:
                            return True, "LibGen (library.lol)"
                except Exception: continue
    except Exception: pass
    
    return False, "Not found on LibGen"

def download_pdf(entry, output_path):
    """Prioritized download pipeline: SciHub -> SciNet -> SciDB -> LibGen -> Unpaywall -> CORE -> NCBI -> DOI Direct -> OpenAlex"""
    
    def _attempt_pipeline(target_doi):
        # 1. Unpaywall API (direct, Open Access usually bypasses bot protection)
        success, result = fetch_pdf_from_unpaywall_api(target_doi, output_path)
        if success: return True, result

        # 2. CORE API (Open Access aggregator)
        success, result = fetch_pdf_from_core(target_doi, output_path)
        if success: return True, result

        # 3. NCBI / PubMed Central (Medical / Biology Open Access)
        success, result = fetch_pdf_from_ncbi(target_doi, output_path)
        if success: return True, result

        # 4. SciNet (sci-net.xyz)
        success, result = _try_scinet(target_doi, output_path)
        if success: return True, result

        # 5. SciHub
        success, result = _try_scihub(target_doi, output_path)
        if success: return True, result

        # 6. LibGen (scimag)
        success, result = _try_libgen(target_doi, output_path)
        if success: return True, result

        # 7. SciDB (Anna's Archive)
        success, result = _try_annas_archive(target_doi, output_path)
        if success: return True, result

        # 8. DOI Direct (requests + Playwright + ScraperAPI fallback for Cloudflare)
        success, result = fetch_pdf_from_doi_direct(target_doi, output_path)
        if success: return True, result

        # 9. OpenAlex (fallback)
        success, result = fetch_pdf_from_openalex(target_doi, output_path)
        if success: return True, result
        
        return False, "Not found in any source"

    original_doi = _clean_doi(entry.get('doi'))
    if original_doi and original_doi != 'N/A':
        success, result = _attempt_pipeline(original_doi)
        if success: return True, result

        # Retry with broad OA alternatives (extra OA locations + EuropePMC mirror)
        success, result = _download_via_alt_oa_or_pmc(original_doi, output_path)
        if success: return True, result

    # Fallback: The original DOI might be hallucinated or incorrect. 
    # Try looking up the real DOI by title.
    title = entry.get('title')
    if title and title != 'N/A':
        real_doi, src = unified_doi_lookup(title, entry.get('authors'))
        if real_doi and _clean_doi(real_doi) != original_doi:
            real_doi = _clean_doi(real_doi)
            print(f" [Retrying with real DOI: {real_doi}]", end="", flush=True)
            success, result = _attempt_pipeline(real_doi)
            if success: return True, f"{result} (via title lookup)"

            success, result = _download_via_alt_oa_or_pmc(real_doi, output_path)
            if success: return True, f"{result} (via title lookup)"
            
    if not original_doi or original_doi == 'N/A':
        return False, "No DOI available and title lookup failed"
        
    return False, "Not found in any source (even with title lookup)"

# --- Parsing Inputs ---
def parse_md_entries(file_path):
    """Parse the enriched Markdown format into dictionaries."""
    from src.enricher import parse_md_entries as enricher_parse
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()
    entries = enricher_parse(text)
    # Map the parsed keys to ensure compatibility with parser's expected keys
    for entry in entries:
        # Markdown parsing might not set defaults to 'N/A'
        entry.setdefault('title', entry.get('_heading', 'N/A'))
        entry.setdefault('authors', 'N/A')
        entry.setdefault('doi', 'N/A')
        entry.setdefault('year', 'N/A')
        # Clean DOI at parse time too
        if entry.get('doi') and entry['doi'] != 'N/A':
            entry['doi'] = _clean_doi(entry['doi'])
    return entries

def _safe_print(*args, **kwargs):
    with _PRINT_LOCK:
        print(*args, **kwargs)


def _build_pdf_filename(entry):
    first_author = entry.get('authors', 'Unknown').split(';')[0].split(',')[0].strip() if entry.get('authors') else "Unknown"
    clean_title = "".join([c if c.isalnum() else "_" for c in str(entry.get('title', 'Unknown'))[:50]])
    year = entry.get('year', 'YYYY') or 'YYYY'
    return f"{first_author}_{year}_{clean_title}.pdf"


def run_download(file_path: str, output_dir: str = "pdfs", max_workers: int = 5):
    """Main programmatic entry point for the download command."""
    if not os.path.exists(file_path):
        print(f"Error: File '{file_path}' not found.")
        return

    ext = file_path.split('.')[-1].lower()
    print(f"[*] Reading '{file_path}'...")
    
    if ext == 'md':
        data = parse_md_entries(file_path)
    else:
        print("[-] Please provide the enriched .md file for downloading.")
        return

    if not data:
        print("[-] No records found.")
        return
        
    print(f"[+] Successfully loaded {len(data)} records.")

    try:
        max_workers = max(1, int(max_workers))
    except (TypeError, ValueError):
        max_workers = 5
    
    download_dir = output_dir
    if not os.path.exists(download_dir):
        os.makedirs(download_dir)
    
    entries_with_doi = [e for e in data if e.get('doi') and e['doi'] != 'N/A']
    to_download = []
    for entry in entries_with_doi:
        filename = _build_pdf_filename(entry)
        fp = os.path.join(download_dir, filename)
        if not os.path.exists(fp):
            to_download.append((entry, filename, fp))
    
    already = len(entries_with_doi) - len(to_download)
    print(f"[*] Downloading PDFs to '{download_dir}' ({len(to_download)} to download, {already} already exist, {max_workers} workers)...")
    print(f"    Sequence: Unpaywall → CORE → NCBI → SciNet → SciHub → LibGen → SciDB → DOI Direct → OpenAlex")

    if not to_download:
        print("[*] Nothing new to download.")
        return
    
    downloaded = 0
    source_counts = {}

    def _download_one(idx, total, entry, filename, fp):
        success, result = download_pdf(entry, fp)
        status = "OK" if success else "FAILED"
        _safe_print(f"  [{idx}/{total}] {filename}... [{status}] ({result})")
        return success, result

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_entry = {
            executor.submit(_download_one, idx, len(to_download), entry, filename, fp): (entry, filename)
            for idx, (entry, filename, fp) in enumerate(to_download, 1)
        }

        for future in concurrent.futures.as_completed(future_to_entry):
            entry, filename = future_to_entry[future]
            try:
                success, result = future.result()
            except Exception as e:
                success, result = False, f"Worker exception: {e}"
                _safe_print(f"  [!] {filename}... [FAILED] ({result})")

            if success:
                downloaded += 1
                source_counts[result] = source_counts.get(result, 0) + 1
    
    print(f"\n[+] Successfully downloaded {downloaded}/{len(to_download)} PDFs.")
    if source_counts:
        print("[+] Download sources:")
        for src, count in sorted(source_counts.items(), key=lambda x: -x[1]):
            print(f"    - {src}: {count} papers")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download PDFs for papers in a Markdown file.")
    parser.add_argument("input", help="Input enriched Markdown file path")
    parser.add_argument("--output", default="pdfs", help="Output directory for PDFs")
    parser.add_argument("--workers", type=int, default=5, help="Number of parallel download workers")
    args = parser.parse_args()
    
    try:
        run_download(args.input, args.output, max_workers=args.workers)
    except Exception as e:
        import sys
        sys.exit(f"Error: {e}")
