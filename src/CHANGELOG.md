# Changelog

## [Unreleased]
### Removed
- **Shadow-library download cascade (supersedes the historical entries retained below):** The active downloader is now legal/open-only and no longer contains or calls Sci-Hub, SciNet, LibGen, or Anna's Archive network paths. Their names remain only as inert, fail-closed compatibility shims. Older mirror/cascade notes below are preserved solely as project history and are not current configuration or operating guidance.

### Fixed
- **Enforced the open-only download policy in code:** `_try_scihub` was still wired into `_download_pdf_impl` with a live network implementation, contradicting the removal documented above. It is now unwired and converted into an inert, fail-closed compatibility shim.
- **Restored the severed Firecrawl landing-page helper:** `proxy_managers._fetch_landing_html_with_firecrawl` had lost its scrape loop body and silently returned `(None, None)` / `None`. The implementation is restored inside the helper.
- **DOI prefix stripping in the enricher:** `fetch_by_doi` / `fetch_abstract_openalex` used `str.lstrip()` (a character-set strip) to remove resolver prefixes, corrupting `dx.doi.org` DOIs. They now use `_strip_doi_prefix()`.
- **Key-manager rotation:** `OpenAlexKeyManager.rotate()` / `FirecrawlManager.rotate()` double-advanced the round-robin cursor that `get_key()` already advances, skipping healthy keys after a 401/403/429. `rotate()` is now a no-op, matching `ScraperAPIManager`/`BrightDataManager`.

### Added
- **Direct Reference Scraping**: Both `scrape-inciteful` and `scrape-hybrid` now fetch the seed paper's direct references (`citing[]` — papers the seed cites) from Inciteful in addition to the existing Adamic-Adar similar-papers query. This ensures no closely related background literature is missed during collection.
  - New API function `fetch_direct_citations()` in `inciteful_api.py` with batched metadata resolution.
  - New CLI flag: `--no-citations` to disable reference fetching.
  - Enabled by default; disable with `--no-citations`.
- **Alzheimer's Transgenic Model Paper Scrape**: Performed a seed-paper-based Inciteful scrape using the DOI of the seminal Salvatore Oddo et al. (2003) 3xTg-AD model paper (`10.1016/s0896-6273(03)00434-3`).
- **Markdown Results Report**: Generated a clean markdown report of the 50 unique related papers found, complete with metadata, links, and an alphabetical reference bibliography, saved to `generated_content/alzheimers-3xtg-inciteful-scrape.md`.
- **Markdown Seed References Report**: Fetched metadata for all 49 papers cited by the seed paper (references) and saved it to `generated_content/alzheimers-3xtg-seed-references.md`.

### Changed
- **Active Key Rotation**: Randomized the initial API key selection to load-balance calls across different keys/processes, and moved key resolution inside the retry loop so that transient or rate-limit failures immediately rotate to the next key.

## 2026-05-28 (batch 9 — multi-seed keyword-filtered pipeline)
### Changed
- **Keyword-Filtered Inciteful List**: Updated `recommender.py` to filter Inciteful recommendations against the dynamically extracted adaptive keywords, keeping only highly relevant papers before querying Semantic Scholar (S2).
- **All Filtered Seeds for Semantic Scholar (S2)**: Enabled forwarding the *entire* filtered Inciteful recommendation list as query seeds to Semantic Scholar, rather than capping it at the top 50, to maximize search coverage.
- **Combined Original + Recommendations Output**: Included the original seed papers in the recommender output list so they go to the next step, ensuring they are preserved and available for downloading.
- **Fully-Enriched Entry Skipping**: Added an optimization in `enricher.py` (`enrich_entry`) to skip API metadata queries and return the entry immediately if it already has all essential metadata (DOI, title, authors, year, journal, and abstract), reducing redundant queries on original seed papers.
- **AI Filtering Original Paper Safeguard**: Programmed `ai_filter.py` to automatically deduplicate candidate recommendations against original seed papers before screening, ensuring original papers are not processed or double-filtered by the LLM.

## 2026-05-28 (batch 8 — high score override)
### Changed
- **High LLM Score Override**: Updated `ai_filter.py` to automatically include papers in the final keep list if their primary LLM score is strictly greater than `0.800` (`llm_score > 0.800`), even if they were otherwise routed to the "uncertain" list due to safety flags, missing abstracts, or pattern matches. Added `high_llm_score_override->keep` flag to safety flags.

## 2026-05-28 (batch 7 — adaptive keyword pre-filtering)
### Added
- **Top 30 Adaptive Keywords**: Expanded the number of dynamically extracted adaptive keywords from the top 20 to the top 30 to capture a richer set of scientific terms.
- **AI-Driven Two-Domain Classification**: Implemented real-time Gemini AI classification inside `recommender.py` to intelligently categorize extracted keywords into "Crop" and "Trait/Other" domains, ensuring high precision across any scientific topic.
- **Model Organism & Taxonomic Intelligence**: Programmed the AI classifier to recognize model organisms and research model crops (e.g., `arabidopsis`, `tobacco`, `yeast`) and taxonomical modifiers (e.g., `bread`, `common`, `durum`) as Crop domain keywords.
- **Robust Offline Fallback**: Retained the local `ORGANISM_VOCAB` dictionary as a failsafe fallback if the AI API is unreachable or returns invalid JSON.
- **Robust Multi-Domain Filtering**: Enhanced the pre-filtering inside `_fetch_one()` to require candidate titles to match at least 1 Crop keyword AND at least 1 Trait keyword when both domains are represented in the seed keywords, drastically improving precision and eliminating single-domain noise.
- **Adaptive Keyword Extractor in Recommender**: Added `extract_adaptive_keywords` helper function in `recommender.py` that dynamically tokenizes seed paper titles and cleans non-alphanumeric characters, ignoring standard English stopwords and a curated list of generic academic terms.
- **Adaptive Matching Thresholds**: Enabled automatic calculation of match thresholds based on keyword richness (threshold of 2 for rich sets, 1 for minimal sets, and disabled if no keywords are extracted), protecting against over-filtering.
- **Pre-Filtering for S2 Recommendations**: Implemented substring-based title matching inside `_fetch_one()` to filter out noisy Semantic Scholar recommendations *before* abstract enrichment, reducing the API and LLM load by up to 80%.

## 2026-05-26 (batch 6 — consolidate AI filtered downloads)
### Added
- **Central PDF Consolidation Step**: Added a `_consolidate_pdfs` helper function that automatically runs at the end of the pipeline execution to move downloaded PDFs from the run-specific output directory to the central shared data directory (`config.SHARED_PDF_DIR`).
- **Cross-Directory Duplicate Detection**: Enhanced `config.check_existing_pdf` to scan both the run-specific download directory and the central shared directory, preventing duplicate downloads if a paper is already present in either folder.

## 2026-05-26 (batch 5 — scraper key validation)
### Fixed
- **SerpApi key validation in `scraper.py`**: Added support and automatic fallback for singular standard environment variables (`SERPAPI_KEY` and `SERPAPI_API_KEY`) when multi-keys (`SERPAPI_KEY_1` to `SERPAPI_KEY_5`) are not defined.
- **Graceful Error Handling**: Replaced the unhandled `IndexError: list index out of range` on an empty SerpApi key list with a clear, descriptive `ValueError` explaining how/where to define the keys to use the Google Scholar scraper.

## 2026-05-26 (batch 4 — shadow library mirror refresh)
### Removed
- **`sci-hub.se`** dropped from `SCIHUB_MIRRORS` and `_BLOCKED_DOMAINS`. Verified NXDOMAIN globally via Cloudflare DoH — domain is dead, not just ISP-blocked. Was costing ~10 s of timeout per failed cascade attempt.
- **`annas-archive.org` and `annas-archive.se`** dropped from `ANNAS_ARCHIVE_MIRRORS` and `_BLOCKED_DOMAINS`. Both NXDOMAIN globally.

### Added
- **Sci-Hub mirrors** verified live (HTTP 200) on 2026-05-26 added to `SCIHUB_MIRRORS` and `_BLOCKED_DOMAINS`: `sci-hub.ee`, `sci-hub.box`, `sci-hub.wf`, `sci-hub.ren`. Cascade now has 7 Sci-Hub mirrors (was 4 — minus the dead one).
- **LibGen mirrors** moved from comment-only to `_try_libgen`'s mirror list: `library.lol`, `libgen.rocks` (both HTTP 200 globally). `libgen.li` kept first as the most reliable; `libgen.rs/is/st` retained as fallbacks despite current flakiness.

### Diagnosed (no code change)
- The existing `_resolve_via_google_dns` + `socket.getaddrinfo` monkey-patch correctly bypasses ISP DNS sinkholes (e.g. Airtel India's `restricted.rpz.airtelspam.com` redirect). It successfully returns real IPs for `sci-hub.st`, `sci-hub.ru`, `sci-net.xyz`, etc.
- However, some ISPs additionally do TCP-RST / SNI-based blocking that this monkey-patch cannot beat. `sci-hub.st` resets at TCP layer; `sci-net.xyz` resets at TCP layer; `sci-hub.ru` returns 403 at the application layer. Users on such networks need a VPN, Tor, or ECH support for shadow-library access. Adding ECH is non-trivial and was deferred — the in-tree DNS bypass is documented and works as far as it can.

## 2026-05-26 (batch 3 — polish pass)
### Added
- **Provenance tracking through the entire pipeline.** Every recommendation now carries a `source` tag (e.g. `s2:forpaper`, `inciteful:similar`, `inciteful:important`, `inciteful:bridge`). New `Source` field added to `enricher.FIELD_ALIASES` / `FIELD_ORDER` / `FIELD_LABELS`. `format_entry_md` renders a `Source:` line; `parse_md_entries` round-trips it. The recommender tags S2 candidates explicitly so decisions.json can attribute kept/rejected papers to S2 vs Inciteful for evaluation.
- **Firecrawl landing-page bypass.** New helper `parser._fetch_landing_html_with_firecrawl(url, timeout)` renders a publisher landing page through Firecrawl's proxy network and returns the rawHtml + final URL. Wired into `fetch_pdf_from_doi_direct` as the **first anti-bot fallback**, before nodriver (~5–10 s vs nodriver's 20+ s) and before ScraperAPI (free credits remaining vs ScraperAPI's paid quota). This is the change that finally activates the 6 Firecrawl keys for their intended purpose: they now fetch the HTML where `<meta name="citation_pdf_url">` actually lives.
- **Bullet-point markdown bibliographies now parse correctly.** `parse_md_entries` strips leading `- `, `* `, or `+ ` bullet markers before splitting `key: value`, so `"- DOI: 10.…"` works alongside the legacy `"DOI: 10.…"` form.
- **Enricher rotates OpenAlex keys.** `enricher.fetch_abstract_openalex` now lazy-imports `parser._openalex_url_with_key` to share the same round-robin pool (~1000 req/day/key × 2 keys = ~2000 req/day) used by parser. Bulk enrichment of 100+ papers no longer exhausts a single key while another sits idle.

### Changed
- **Inciteful default = all 3 channels.** `config.INCITEFUL_CHANNELS` now defaults to `("similar", "important", "bridge")` instead of just `similar`. Smoke test on 2 seeds: 100 unique candidates from Inciteful + 6 from S2 = 106 total in 6.8 s, all tagged with provenance. Set `INCITEFUL_CHANNELS=similar` (env var) or `--inciteful-channels similar` (CLI) to revert to the legacy single-channel behaviour.

### Removed
- `_convert_markdown_to_pdf_with_fitz` deleted from `parser.py`. Was the lossy A4-typeset hack used by the old broken Firecrawl path; no remaining call sites since the 2026-05-26 (batch 1) Firecrawl rewrite. Stub left as a comment explaining the removal.

### Verified
- All 11 smoke checks pass: defaults, dead-code removal, bullet-point parsing, source-field roundtrip, enricher rotation, Firecrawl helper present and ordered before nodriver, S2 provenance tag, bare `python3 main.py` exits 0.
- End-to-end recommender on 2 seeds with 3 channels active: 106 candidates produced, all 106 carry `Source:` lines distributed correctly across `s2:forpaper` / `inciteful:similar` / `inciteful:important` / `inciteful:bridge` (`bridge=0` for unrelated seeds — graceful no-op, not a crash).

## 2026-05-26 (later)
### Added
- **2nd OpenAlex API key + round-robin rotation.** `paper_agent/.env` now uses
  `OPENALEX_API_KEYS=key1,key2` (plural, comma-separated) instead of the legacy
  singular `OPENALEX_API_KEY`. `config.py` parses both forms with backward
  compatibility — `config.OPENALEX_API_KEY` still resolves to the first key for
  any legacy callers that read it directly. New module-level
  `parser.openalex_key_manager` (an `OpenAlexKeyManager` mirroring the shape of
  `ScraperAPIManager`) rotates keys round-robin and exposes a `rotate()` method
  for explicit advancement on 401/403/429 responses. New helper
  `_openalex_url_with_key(url)` appends `&api_key=<rotated>` cleanly.
  Each key is rated for ~1000 requests/day; with 2 keys, the budget doubles
  to ~2000 requests/day before falling through to anonymous quota.

### Fixed
- **`fetch_pdf_from_openalex` was dead code due to a NameError.** It referenced
  `_get_openalex_locations(doi)` which was never defined anywhere in the module.
  In practice the bug never surfaced because the function sat at the very end
  of the download cascade (slot 6, after Sci-Hub / LibGen / Anna's Archive),
  which almost never gets reached. Now properly implemented: queries
  `https://api.openalex.org/works/https://doi.org/{doi}` and pulls
  `best_oa_location.pdf_url` plus `locations[].pdf_url` candidates.
- **Cascade re-ordered: `fetch_pdf_from_openalex` promoted from slot 6 to
  slot 0.1e** — placed alongside Unpaywall, CORE, NCBI/PMC, and S2-OA in the
  free-OA tier, *before* shadow libraries (SciNet/Sci-Hub/LibGen/Anna's Archive)
  and *before* the paid-proxy DOI-direct path. Rationale: OpenAlex is a free,
  legitimate OA aggregator (~250M works) with broad coverage of institutional
  repositories, preprint servers, and university OA mirrors. Returning a free
  legitimate copy beats burning ScraperAPI/BrightData/Firecrawl quota or
  routing through shadow libraries.

### Verified
- Both keys load via `config.OPENALEX_API_KEYS`; manager cycles `…S43m → …tDEV
  → …S43m → …tDEV`.
- `_get_openalex_locations('10.1038/srep11587')` returns the real Nature OA
  PDF URL.
- Existing `fetch_doi_from_openalex` updated to rotate keys via the same
  manager (instead of always using a single key).

## 2026-05-26
### Added
- **Inciteful citation-graph recommendation channel** (new `src/inciteful_api.py` + `src/inciteful_queries.sql`).
  - Talks to the keyless graph API at `https://graph.incitefulmed.com/openalex` (the
    same backend `incitefulmed.com/academic/` and `inciteful.xyz` use).
  - Builds **one localized 2-hop citation graph from all seed DOIs at once** (Inciteful's
    synthetic-node trick) and runs SQL templates against it. PageRank, Adamic/Adar,
    and Salton co-citation are pre-computed server-side.
  - Three SQL templates ship by default: `similar` (Adamic/Adar — closest analogue
    to S2's forpaper recommender), `important` (PageRank — foundational papers your
    bib should cite), `bridge` (cocite — recent reviews tying multiple seeds together).
  - Wired into `recommender.run_recommendation` after the existing S2 fan-out.
    Shares the same `seen_dois`/`seen_titles` dedup sets, so duplicates between S2
    and Inciteful collapse cleanly.
  - Failures are non-fatal: if the Inciteful host is down, S2-only mode still works.
  - SQL keyword filter inputs are whitelist-sanitised (`sanitize_keyword_query`)
    before substitution into `title_search('…')` to prevent injection.
- **CLI flags** on `recommend` and `pipeline` subcommands:
  - `--no-inciteful` — disable the channel for one-off runs.
  - `--inciteful-channels similar,important,bridge` — opt into more channels.
  - Translated into `INCITEFUL_*` env-var overrides before `config` is reloaded.
- **Config knobs** in `src/config.py`: `INCITEFUL_BASE_URL`, `INCITEFUL_ENABLED`,
  `INCITEFUL_PRUNE`, `INCITEFUL_TIMEOUT`, `INCITEFUL_MAX_CONCURRENCY`, `INCITEFUL_CHANNELS`.

### Fixed
- **`parser._download_with_firecrawl` no longer fakes PDFs.** The previous
  implementation asked Firecrawl for `formats:["markdown"]` and then re-typeset
  the markdown into a fresh A4 PDF via `_convert_markdown_to_pdf_with_fitz`,
  losing publisher typography, figures, equations, and references. The new
  implementation:
  - Asks for `formats:["rawHtml","links"]` (plus `onlyMainContent:false` to keep
    publisher meta tags).
  - Uses a new helper `_harvest_pdf_candidates_from_html` to extract the real
    publisher PDF URL from `<meta name="citation_pdf_url">`, embed/iframe srcs,
    and `<a href>` patterns.
  - Falls back to ScraperAPI on harvested candidates that differ from the
    original input (Cloudflare clearance via Firecrawl, binary fetch via
    ScraperAPI).
  - Returns `False` cleanly when no real PDF is recoverable — never produces
    a fake.
- The unused `_convert_markdown_to_pdf_with_fitz` function is left in the
  module for now (zero call sites in the Firecrawl path) to keep the diff small.

### Setup
- 6 Firecrawl API keys plumbed into `paper_agent/.env` as `FIRECRAWL_KEY_1..6`.
  `parser.FirecrawlManager` rotates them round-robin across the cascade.

### Smoke tests run
- All 6 Firecrawl keys load; key 1 returns HTTP 200 from
  `api.firecrawl.dev/v1/scrape`.
- Inciteful single-seed query (`10.1038/nature12373`) returned 48 valid recs in
  5.6 s with proper Adamic/Adar ranking.
- End-to-end recommender on a 3-DOI synthetic bib: S2 → 11 recs, Inciteful →
  50 new uniques, merged 61 in **5.4 s**, no crashes, output md well-formed.

### Known follow-ups
- The cascade currently passes pre-resolved PDF URLs to `_download_with_firecrawl`.
  When the input is already a PDF URL, Firecrawl auto-parses it as a PDF and
  returns markdown only (no rawHtml) — the harvester finds nothing. The richer
  fix is to pass the DOI **landing page** to Firecrawl and let it resolve the
  PDF URL from the publisher meta tag. Tracked as a follow-up to
  `_download_from_url_candidates`.
- `format_entry_md` does not render the new `source` / `_inciteful_*` fields
  on rec dicts. Provenance survives in memory through `ai_filter` but doesn't
  reach `decisions.json`. Add a `Source:` line if/when the AI filter starts
  using provenance signals.

## 2026-04-27
### Added
- **Semantic Scholar Integration:** Created a new module `src/s2_api.py` that interfaces with the Semantic Scholar Graph API.
  - The script prioritizes unauthenticated requests to use their public pool (1000 requests/sec).
  - It safely falls back to a provided API key (from `.env` via `SEMANTIC_SCHOLAR_API_KEYS`) when rate limits (`429 Too Many Requests`) are hit.
  - Includes automatic exponential backoff on API rate-limiting.
- **New `recommend` Command:** Added a `recommend` command to `src/main.py`.
  - Usage: `python src/main.py recommend your_papers.bib --limit 5`
  - Fetches highly relevant recommendations for all DOIs in a given input file (`.bib` or `.md`) using Semantic Scholar.
  - Guarantees 100% unique recommendations by tracking and ignoring papers that were in the original input file or previously recommended in the same run.
- **Enhanced `enrich` Command:** The enrichment process (`src/enricher.py`) now prioritizes Semantic Scholar's database for finding DOIs and matching titles before falling back to Crossref or OpenLibrary. This significantly improves DOI match rates.

### Changed
- Refactored `src/main.py` entry point.
- Removed the standalone `summarize` command component, making the CLI strictly focused on parsing bibliographies, enriching metadata, discovering recommendations, and downloading PDFs.
- Updated `src/parser.py` logic to better integrate with the new CLI structure.

## 2026-04-28
### Changed
- **Ensemble Bug Fix:** `ai_filter.py` now correctly ignores failed embedding scores (0.0) when calculating ensemble scores, falling back to LLM-only scoring.
- **Enhanced AI Filtering:** `ai_filter.py` now generates a structured `Research Context Document` to explicitly define in-scope and out-of-scope signals based solely on seed papers, replacing the generic fingerprint prompt.
- **Improved Review Routing:** The AI filtering process now correctly flags high-LLM-score papers that fail ensembling as 'uncertain' and writes them to a dedicated review queue with their evaluation reason, preventing silent discards.

## 2026-04-30
- Pipeline overhaul: implemented dynamic research context generation, gene-specific filtering, and verified pipeline flow for starch research.
