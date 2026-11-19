# Paper Agent Configuration File
# Modify these values to update settings across all scripts.

import os
import re
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
PAPER_AGENT_ROOT = Path(__file__).resolve().parents[1]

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
