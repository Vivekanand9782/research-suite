# Paper Agent Configuration File
# Modify these values to update settings across all scripts.

import os
import re
from pathlib import Path

PAPER_AGENT_ROOT = Path(__file__).resolve().parents[1]
if (PAPER_AGENT_ROOT / "research-wiki").is_dir() or (
    not (PAPER_AGENT_ROOT.parent / "research-wiki").is_dir()
    and PAPER_AGENT_ROOT.name not in {"paper_agent", "paper-downloader"}
):
    WORKSPACE_ROOT = PAPER_AGENT_ROOT
else:
    WORKSPACE_ROOT = Path(__file__).resolve().parents[2]

# Load local Paper Agent settings first, then the workspace root. Existing
# process environment values always win.
_env_paths = [PAPER_AGENT_ROOT / ".env", WORKSPACE_ROOT / ".env"]
for _env_path in _env_paths:
    if _env_path.exists():
        try:
            with _env_path.open("r", encoding="utf-8") as _f:
                for _line in _f:
                    _line = _line.strip()
                    if _line and not _line.startswith("#") and "=" in _line:
                        _k, _v = _line.split("=", 1)
                        _k, _v = _k.strip(), _v.strip().strip("'\"")
                        if _k not in os.environ:
                            os.environ[_k] = _v
        except OSError:
            pass

import sys
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))
_mcp_root = WORKSPACE_ROOT / "paper_search_mcp"
if _mcp_root.is_dir() and str(_mcp_root) not in sys.path:
    sys.path.insert(0, str(_mcp_root))

try:
    import llm_config
except ImportError:
    llm_config = None

# --- Unified LLM Hub Settings ---
# All scripts route through llm_config. Legacy names preserved for backward compatibility.
GENERAL_COMPUTE_BASE_URL = (
    llm_config.get_base_url()
    if llm_config is not None
    else os.environ.get(
        "AEROLINK_BASE_URL",
        os.environ.get(
            "HCN_SEC_BASE_URL",
            os.environ.get("GENERAL_COMPUTE_BASE_URL", "https://api.generalcompute.com/v1"),
        ),
    )
)
GENERAL_COMPUTE_MODEL = (
    llm_config.get_model()
    if llm_config is not None
    else os.environ.get(
        "AEROLINK_MODEL",
        os.environ.get("HCN_SEC_MODEL", os.environ.get("GENERAL_COMPUTE_MODEL", "minimax-m2.7")),
    )
)
GENERAL_COMPUTE_LONG_CONTEXT_MODEL = (
    llm_config.get_long_context_model()
    if llm_config is not None
    else os.environ.get(
        "AEROLINK_LONG_CONTEXT_MODEL",
        os.environ.get("GENERAL_COMPUTE_LONG_CONTEXT_MODEL", "claude-opus-5-thinking"),
    )
)

AI_MODEL = GENERAL_COMPUTE_MODEL
# Model used for paper relevance filtering/ranking (separate from the general chat model)
FILTERING_MODEL = (
    llm_config.get_filter_model()
    if llm_config is not None
    else (os.environ.get("PAPER_AGENT_FILTERING_MODEL") or GENERAL_COMPUTE_MODEL)
)
SANDBOXED = True

# --- API Politeness / Identity ---
# Your email is used for Crossref, Unpaywall, and OpenAlex.
DEFAULT_EMAIL = os.environ.get("DEFAULT_EMAIL", "")


def is_valid_contact_email(value):
    """Return true only for a usable, non-placeholder contact address."""
    text = str(value or "").strip()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", text):
        return False
    lowered = text.lower()
    return not any(
        placeholder in lowered
        for placeholder in ("example.com", "your.email", "changeme")
    )

# --- API Keys (loaded from paper_agent/.env via the loader at the top of this file) ---
SCRAPERAPI_KEYS           = os.environ.get("SCRAPERAPI_KEYS", "")
PAPER_AGENT_SCRAPERAPI_ENABLED = os.environ.get(
    "PAPER_AGENT_SCRAPERAPI_ENABLED", "false"
).strip().lower() in ("1", "true", "yes", "on")
BRIGHTDATA_KEYS           = os.environ.get("BRIGHTDATA_KEYS", "")
# OpenAlex: prefer plural OPENALEX_API_KEYS (comma-separated for round-robin
# rotation), fall back to legacy singular OPENALEX_API_KEY for backward compat.
# Each key is rated for ~1000 requests/day; rotate to spread load.
_openalex_keys_raw        = os.environ.get("OPENALEX_API_KEYS", "") or os.environ.get("OPENALEX_API_KEY", "")
OPENALEX_API_KEYS         = [k.strip() for k in _openalex_keys_raw.split(",") if k.strip()]
OPENALEX_API_KEY          = OPENALEX_API_KEYS[0] if OPENALEX_API_KEYS else ""
NCBI_API_KEY              = os.environ.get("NCBI_API_KEY", "")
ELSEVIER_API_KEY          = os.environ.get("ELSEVIER_API_KEY", "")
SPRINGER_API_KEY          = os.environ.get("SPRINGER_API_KEY", "")
CORE_API_KEY              = os.environ.get("CORE_API_KEY", "")
# CORE_API_KEYS (comma-separated) for round-robin rotation across multiple keys.
_core_keys_raw            = os.environ.get("CORE_API_KEYS", "") or os.environ.get("CORE_API_KEY", "")
CORE_API_KEYS             = [k.strip() for k in _core_keys_raw.split(",") if k.strip()]
# Sync the first key to singular CORE_API_KEY for backward compat.
if CORE_API_KEYS and not CORE_API_KEY:
    CORE_API_KEY = CORE_API_KEYS[0]
    os.environ["CORE_API_KEY"] = CORE_API_KEY
SEMANTIC_SCHOLAR_API_KEYS = os.environ.get("SEMANTIC_SCHOLAR_API_KEYS", "")
# TinyFish accepts a single key, while Paper Agent supports comma- or
# whitespace-separated keys for round-robin rotation across requests.
_tinyfish_keys_raw        = os.environ.get("TINYFISH_API_KEYS", "") or os.environ.get("TINYFISH_API_KEY", "")
TINYFISH_API_KEYS         = [k.strip() for k in _tinyfish_keys_raw.replace(",", " ").split() if k.strip()]
TINYFISH_API_KEY          = TINYFISH_API_KEYS[0] if TINYFISH_API_KEYS else ""
if TINYFISH_API_KEY and not os.environ.get("TINYFISH_API_KEY"):
    os.environ["TINYFISH_API_KEY"] = TINYFISH_API_KEY
TINYFISH_ENABLED          = os.environ.get("TINYFISH_ENABLED", "true").lower() in ("1", "true", "yes", "on") and bool(TINYFISH_API_KEYS)

# --- paper-search-mcp federated discovery ---
# Reuse existing workspace credentials while preserving explicit prefixed
# values. Unpaywall requires a contact email rather than an API key.
_unpaywall_email = next(
    (
        candidate
        for candidate in (os.environ.get("UNPAYWALL_EMAIL", ""), DEFAULT_EMAIL)
        if is_valid_contact_email(candidate)
    ),
    "",
)
if _unpaywall_email and not os.environ.get("PAPER_SEARCH_MCP_UNPAYWALL_EMAIL"):
    os.environ["PAPER_SEARCH_MCP_UNPAYWALL_EMAIL"] = _unpaywall_email
if CORE_API_KEYS:
    os.environ.setdefault("PAPER_SEARCH_MCP_CORE_API_KEY", CORE_API_KEYS[0])
_semantic_scholar_keys = [
    key.strip() for key in SEMANTIC_SCHOLAR_API_KEYS.split(",") if key.strip()
]
if _semantic_scholar_keys:
    os.environ.setdefault(
        "PAPER_SEARCH_MCP_SEMANTIC_SCHOLAR_API_KEY",
        _semantic_scholar_keys[0],
    )

PAPER_SEARCH_MCP_DISCOVERY_ENABLED = os.environ.get(
    "PAPER_SEARCH_MCP_DISCOVERY_ENABLED", "true"
).lower() in ("1", "true", "yes", "on")
PAPER_SEARCH_MCP_DISCOVERY_SOURCES = tuple(
    source.strip().lower()
    for source in os.environ.get(
        "PAPER_SEARCH_MCP_DISCOVERY_SOURCES",
        "pubmed,pmc,europepmc",
    ).split(",")
    if source.strip()
)
try:
    PAPER_SEARCH_MCP_MAX_RESULTS_PER_SOURCE = max(
        1, int(os.environ.get("PAPER_SEARCH_MCP_MAX_RESULTS_PER_SOURCE", "20"))
    )
except ValueError:
    PAPER_SEARCH_MCP_MAX_RESULTS_PER_SOURCE = 20
try:
    PAPER_SEARCH_MCP_MAX_WORKERS = max(
        1, int(os.environ.get("PAPER_SEARCH_MCP_MAX_WORKERS", "8"))
    )
except ValueError:
    PAPER_SEARCH_MCP_MAX_WORKERS = 8

# --- Scholarly Search (OpenAlex / Crossref) Settings ---
try:
    SCHOLARLY_SEARCH_MAX_RESULTS = max(
        10, min(100, int(os.environ.get("SCHOLARLY_SEARCH_MAX_RESULTS", "50")))
    )
except ValueError:
    SCHOLARLY_SEARCH_MAX_RESULTS = 50

OPENALEX_TARGETED_SEARCH_ENABLED = os.environ.get(
    "OPENALEX_TARGETED_SEARCH_ENABLED", "true"
).lower() in ("true", "1", "yes", "on")


# --- Inciteful (citation-graph recommendation channel) ---
# Free, keyless. Used by recommender.py + paper_agent/src/inciteful_api.py.
# See https://help.inciteful.xyz/paper-disovery-explained for graph algorithm details.
INCITEFUL_BASE_URL       = os.environ.get(
    "INCITEFUL_BASE_URL",
    "https://graph.incitefulmed.com/openalex",
)
INCITEFUL_ENABLED        = os.environ.get("INCITEFUL_ENABLED", "true").lower() in (
    "1", "true", "yes", "on",
)
INCITEFUL_PRUNE          = int(os.environ.get("INCITEFUL_PRUNE", "10000"))
INCITEFUL_TIMEOUT        = float(os.environ.get("INCITEFUL_TIMEOUT", "60"))
INCITEFUL_MAX_CONCURRENCY = int(os.environ.get("INCITEFUL_MAX_CONCURRENCY", "8"))
# Channels to run, in priority order. Names must match @name markers in
# paper_agent/src/inciteful_queries.sql.
# Default = similar (Adamic/Adar) + important (PageRank) + bridge (co-citation) + review (out-degree).
INCITEFUL_CHANNELS       = tuple(
    c.strip() for c in os.environ.get(
        "INCITEFUL_CHANNELS", "similar,important,bridge,review",
    ).split(",")
    if c.strip()
)

# --- Hybrid Discovery Settings ---
HYBRID_STAGE2_SHORTLIST_LIMIT = int(
    os.environ.get("HYBRID_STAGE2_SHORTLIST_LIMIT", "500")
)
HYBRID_STAGE2_PREFILTER_LIMIT = int(
    os.environ.get("HYBRID_STAGE2_PREFILTER_LIMIT", "1000")
)
HYBRID_INCITEFUL_MULTISEED = os.environ.get(
    "HYBRID_INCITEFUL_MULTISEED", "true"
).strip().lower() in ("1", "true", "yes", "on")


# --- Performance Settings ---
DEFAULT_WORKERS = 10

# --- LLM transport tuning (ported from research-wiki, tuned for HCN SEC) ---
# Bound transport attempts independently of higher-level ranking/repair passes.
# Five attempts with 2/4/8/16-second backoff gives a transient provider outage
# time to recover without letting one prompt retry forever.
AI_MAX_TRANSPORT_ATTEMPTS = max(
    1,
    int(
        os.environ.get("PAPER_AGENT_AI_MAX_TRANSPORT_ATTEMPTS")
        or os.environ.get("RESEARCH_WIKI_AI_MAX_TRANSPORT_ATTEMPTS")
        or os.environ.get("GENERAL_COMPUTE_MAX_RETRIES")
        or "5"
    ),
)
GENERAL_COMPUTE_CONNECT_TIMEOUT_SECONDS = max(
    0.1, float(os.environ.get("GENERAL_COMPUTE_CONNECT_TIMEOUT_SECONDS", "10"))
)
GENERAL_COMPUTE_READ_TIMEOUT_SECONDS = max(
    1.0, float(os.environ.get("GENERAL_COMPUTE_READ_TIMEOUT_SECONDS", "300"))
)
GENERAL_COMPUTE_RETRY_BASE_SECONDS = max(
    0.1, float(os.environ.get("GENERAL_COMPUTE_RETRY_BASE_SECONDS", "2"))
)
GENERAL_COMPUTE_RETRY_MAX_SECONDS = max(
    GENERAL_COMPUTE_RETRY_BASE_SECONDS,
    float(os.environ.get("GENERAL_COMPUTE_RETRY_MAX_SECONDS", "30")),
)
# This gate covers ranking, enrichment, query generation, and filtering.
# Tuned for HCN SEC limits (800 RPM / 320K TPM per key x 4 keys): 18 in-flight
# is well inside 4x800 RPM while saturating the 4-key round-robin pool. Measured
# 2026-08-01 (research-wiki): 18 PDFs in 149s at 32 in-flight, 0 x 429.
GENERAL_COMPUTE_MAX_IN_FLIGHT = max(
    1, int(os.environ.get("GENERAL_COMPUTE_MAX_IN_FLIGHT", "18"))
)
# kat-coder-pro-v2.5 supports up to 32768 output tokens and 256K (262,144) context tokens.
GENERAL_COMPUTE_MAX_OUTPUT_TOKENS = min(
    32768,
    max(1, int(os.environ.get("GENERAL_COMPUTE_MAX_OUTPUT_TOKENS", "32768"))),
)
# HCN SEC per-key token budget (186K TPM, 470 RPM, 9.3K RPD per key).
GENERAL_COMPUTE_MAX_TPM_PER_KEY = max(
    1, int(os.environ.get("GENERAL_COMPUTE_MAX_TPM_PER_KEY", "186000"))
)
GENERAL_COMPUTE_MAX_RPM_PER_KEY = max(
    1, int(os.environ.get("GENERAL_COMPUTE_MAX_RPM_PER_KEY", "470"))
)
# HCN SEC request-count budget per window across keys.
GENERAL_COMPUTE_MAX_REQ_PER_WINDOW = max(
    1, int(os.environ.get("GENERAL_COMPUTE_MAX_REQ_PER_WINDOW", "9300"))
)
GENERAL_COMPUTE_CONTEXT_GUARD_CHARS = max(
    1, int(os.environ.get("GENERAL_COMPUTE_CONTEXT_GUARD_CHARS", "1000000"))
)
# Once one request exhausts all transient retries, already-running workers fail
# fast during this cooldown instead of each replaying the same provider outage.
GENERAL_COMPUTE_OUTAGE_COOLDOWN_SECONDS = max(
    0.0, float(os.environ.get("GENERAL_COMPUTE_OUTAGE_COOLDOWN_SECONDS", "30"))
)

# --- LangChain / LangSmith Tracing ---
# External tracing is opt-in; merely having a provider key must not transmit
# prompts or metadata unexpectedly.
if os.environ.get("PAPER_AGENT_ENABLE_TRACING", "false").lower() in (
    "1", "true", "yes", "on"
):
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGCHAIN_PROJECT", "paper-agent-research")

# --- biblio-mcp (Anna's Archive / LibGen / Sci-Hub / Z-Library) ---
# Local MCP server at <workspace>/biblio-mcp (stdio transport). Paper Agent
# shells out to it as a free, keyless PDF fallback; every failure is non-fatal.
# Mirror overrides (BIBLIO_ANNAS_MIRRORS, BIBLIO_LIBGEN_MIRRORS,
# BIBLIO_SCIHUB_MIRRORS, BIBLIO_ZLIB_MIRRORS, BIBLIO_IPFS_GATEWAYS) are read
# by the node process itself and inherited from this environment.
BIBLIO_ENABLED = os.environ.get("BIBLIO_ENABLED", "true").strip().lower() in (
    "1", "true", "yes", "on",
)
BIBLIO_SERVER_PATH = os.environ.get(
    "BIBLIO_SERVER_PATH", str(WORKSPACE_ROOT / "biblio-mcp" / "dist" / "index.js")
)
BIBLIO_NODE_BIN = os.environ.get("BIBLIO_NODE_BIN", "node")
try:
    BIBLIO_TIMEOUT_SECONDS = max(
        1, int(os.environ.get("BIBLIO_TIMEOUT_SECONDS", "90"))
    )
except ValueError:
    BIBLIO_TIMEOUT_SECONDS = 90

# --- Central Shared Download Settings ---
SHARED_PDF_DIR = os.environ.get(
    "SHARED_PDF_DIR", str(WORKSPACE_ROOT / "data")
)
SOURCE_TITLES_WORKBOOK = Path(
    os.environ.get(
        "SOURCE_TITLES_WORKBOOK",
        str(PAPER_AGENT_ROOT / "src" / "source_titles.xlsx"),
    )
)

_source_titles_set = None

def _load_source_titles():
    global _source_titles_set
    if _source_titles_set is not None:
        return _source_titles_set
    _source_titles_set = set()
    xlsx_path = SOURCE_TITLES_WORKBOOK
    if xlsx_path.exists():
        try:
            import pandas as pd
            import re
            df = pd.read_excel(xlsx_path)
            if "Title" in df.columns:
                for t in df["Title"].dropna():
                    clean_t = re.sub(r'[^a-z0-9]+', '', str(t).lower())
                    if clean_t:
                        _source_titles_set.add(clean_t)
            print(f"[*] Loaded {len(_source_titles_set)} unique titles from source_titles.xlsx to avoid duplicate downloads.")
        except Exception as e:
            print(f"  [!] Error loading source_titles.xlsx: {e}")
    return _source_titles_set

_dir_pdf_cache = {}  # target_dir -> (mtime, [(filename, fn_lower, fn_words), ...])


def _get_dir_pdf_entries(target_dir):
    import os
    import re
    try:
        mtime = os.path.getmtime(target_dir)
    except OSError:
        return []
    cached = _dir_pdf_cache.get(target_dir)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    entries = []
    try:
        for filename in os.listdir(target_dir):
            if filename.lower().endswith(".pdf"):
                fn_lower = filename.lower()
                fn_words = set(re.findall(r'[a-z0-9]+', fn_lower))
                entries.append((filename, fn_lower, fn_words))
    except OSError:
        pass
    _dir_pdf_cache[target_dir] = (mtime, entries)
    return entries


_source_workbook_cache = None  # (path, mtime_ns, records by stable key)


def _source_workbook_records():
    """Read source workbook identities without trusting missing Local PDF paths."""
    global _source_workbook_cache
    from paper_utils import normalize_doi, normalize_title, stable_paper_key

    path = Path(SOURCE_TITLES_WORKBOOK).expanduser().resolve()
    try:
        stat = path.stat()
    except OSError:
        return {}
    if (
        _source_workbook_cache is not None
        and _source_workbook_cache[0] == str(path)
        and _source_workbook_cache[1] == stat.st_mtime_ns
    ):
        return _source_workbook_cache[2]
    records = {}
    try:
        import pandas as pd

        df = pd.read_excel(path)
        if "Local PDF" in df.columns:
            for _, row in df.iterrows():
                def cell_text(value):
                    return "" if value is None or value != value else str(value)
                key = stable_paper_key({
                    "doi": cell_text(row.get("DOI")),
                    "title": cell_text(row.get("Title")),
                })
                raw_path = row.get("Local PDF")
                if key and isinstance(raw_path, str) and raw_path:
                    candidate = Path(raw_path).expanduser()
                    if candidate.is_file():
                        records[key] = str(candidate.resolve())
    except Exception as exc:
        print(f"  [!] Error loading source_titles.xlsx: {exc}")
    _source_workbook_cache = (str(path), stat.st_mtime_ns, records)
    return records


def check_existing_pdf(title, authors, year, pdf_dir=None, doi=None):
    """
    Checks if a PDF for the given paper is already present in pdf_dir,
    even if it was renamed (e.g. by a renamer script).
    Also checks in SHARED_PDF_DIR if pdf_dir is different from SHARED_PDF_DIR.
    Returns the absolute path of the existing file if found, otherwise None.
    """
    import os
    import re

    from paper_utils import normalize_doi, normalize_title, stable_paper_key
    import hashlib

    normalized_doi = normalize_doi(doi)
    paper_key = stable_paper_key({"doi": normalized_doi, "title": title})
    workbook_hit = _source_workbook_records().get(paper_key) if paper_key else None
    if workbook_hit and Path(workbook_hit).is_file():
        return workbook_hit

    # A known DOI may recover its exact DOI-hashed generated filename, but must
    # never fall back to author/title similarity for a different work.
    exact_doi_suffix = (
        f"_{hashlib.sha256(normalized_doi.encode('utf-8')).hexdigest()[:10]}.pdf"
        if normalized_doi else None
    )

    def scan_dir(target_dir):
        if not os.path.exists(target_dir):
            return None

        # 1. Clean and normalize input metadata
        # Clean title: remove non-alphanumeric, split into lowercase words
        title_str = str(title or "").lower()
        title_words = [w for w in re.findall(r'[a-z0-9]+', title_str) if len(w) > 2] # ignore very short words
        # Remove common stop words to focus on content words
        stopwords = {"and", "the", "for", "with", "from", "using", "through", "via", "under", "over", "between", "among", "about", "against", "into", "onto", "upon"}
        title_keywords = {w for w in title_words if w not in stopwords}

        # Extract first author surname
        first_author_surname = ""
        if isinstance(authors, list):
            # Format in scraper: [{"name": "First Last"}, ...]
            if authors and isinstance(authors[0], dict):
                name = authors[0].get("name", "")
                if name:
                    first_author_surname = name.split()[-1].strip().lower()
        elif isinstance(authors, str):
            # Format in parser: "Butt, H.; Jiang, W." or "Butt, H, Jiang, W" or "H Butt, W Jiang"
            first_author_part = authors.split(";")[0].split(",")[0].strip()
            words = re.findall(r'[a-zA-Z]+', first_author_part)
            if words:
                if "," in first_author_part:
                    first_author_surname = words[0].lower()
                else:
                    first_author_surname = words[-1].lower()

        # Normalize year
        year_str = str(year or "").strip()
        year_match = re.search(r'\b(19|20)\d{2}\b', year_str)
        year_clean = year_match.group() if year_match else ""

        # If we don't have enough metadata to match safely, return None
        if not title_keywords and not (first_author_surname and year_clean):
            return None

        # 2. Scan cached target_dir entries and find a match
        entries = _get_dir_pdf_entries(target_dir)
        if exact_doi_suffix:
            for filename, _fn_lower, _fn_words in entries:
                if filename.lower().endswith(exact_doi_suffix):
                    return os.path.join(target_dir, filename)
            return None
        for filename, fn_lower, fn_words in entries:
            # Check Author Match
            author_ok = False
            if first_author_surname:
                if first_author_surname in fn_lower:
                    author_ok = True

            # Check Year Match
            year_ok = False
            if year_clean:
                if year_clean in fn_lower:
                    year_ok = True

            # Check Title Overlap
            overlap = title_keywords.intersection(fn_words)

            if author_ok and year_ok:
                # If both Author and Year match, we just need a small verification of the title to avoid same-author-same-year papers
                if not title_keywords or len(overlap) >= min(2, len(title_keywords)):
                    return os.path.join(target_dir, filename)

            if len(title_keywords) >= 3 and len(overlap) >= max(3, int(len(title_keywords) * 0.6)):
                # Extremely strong title word overlap is sufficient even if author/year is slightly off
                return os.path.join(target_dir, filename)

        return None

    # Determine paths to scan
    dirs_to_check = []
    if pdf_dir is not None:
        dirs_to_check.append(pdf_dir)
        if os.path.abspath(pdf_dir) != os.path.abspath(SHARED_PDF_DIR):
            dirs_to_check.append(SHARED_PDF_DIR)
    else:
        dirs_to_check.append(SHARED_PDF_DIR)

    for d in dirs_to_check:
        found_path = scan_dir(d)
        if found_path:
            return found_path

    return None
