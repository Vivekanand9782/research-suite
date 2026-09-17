# Paper Agent — User & Developer Usage Guide

`paper_agent` is an autonomous academic literature discovery, ranking, recommendation, enrichment, and PDF acquisition platform.

The unified entry point for all workflows is **[`src/main.py`](src/main.py)**.

---

## 1. Environment & Setup

Activate the workspace virtual environment from the workspace root:

```bash
cd ~/Desktop/antigravity
source .venv/bin/activate
cd paper_agent
```

### Essential Environment Variables (`.env`)

```env
# General Compute LLM API Keys (comma-separated for key rotation)
GENERAL_COMPUTE_API_KEYS=key1,key2,key3
AI_MODEL=gpt-oss-120b

# Academic APIs (Optional but recommended)
DEFAULT_EMAIL=researcher@example.org
SEMANTIC_SCHOLAR_API_KEYS=s2-key1,s2-key2
OPENALEX_API_KEYS=openalex-key1,openalex-key2
TINYFISH_API_KEYS=tinyfish-key1

# Shared PDF storage directory
SHARED_PDF_DIR=../data
```

---

## 2. Core CLI Commands

### 🌟 1. End-to-End Discovery, Ranking & Download (`pipeline` / `scrape-hybrid`)

Runs the precision-first 2-stage discovery workflow:
1. **Scope Contract → Validated Queries → Federated Search**: Creates a structured mandatory-facet/exclusion contract, accepts strict JSON query output only, and records matched-query/provider/rank provenance through deduplication. One repair attempt is allowed; otherwise a literal user-scope fallback is validated before any provider call.
2. **Stage 1 Ranking → Eligible Seeds → Constrained Inciteful Expansion**: A paper becomes a citation seed only when ranking succeeded, all mandatory facets have lexical evidence, no exclusion matched, and the score clears the Stage 1 boundary. Inciteful receives a scope-derived keyword filter.
3. **Stage 2 Enrichment → Final Decisions**: Rechecks title + abstract evidence and assigns `auto-download`, `review`, or `reject`. Citation proximity and score cannot override scope. Incomplete runs produce review/reject states only.
4. **Invariant-Gated PDF Download**: Recomputes evidence against the trusted scope and downloads only `auto-download` records using traversal-safe deterministic filenames.

`--yes` only skips interactive confirmation; it never skips scope/query/gate validation. `--synthesize` is opt-in and does not affect discovery or decisions.

```bash
# Full end-to-end pipeline
python3 src/main.py pipeline "TaMFT wheat seed dormancy" --output-dir data/tamft_run

# Discovery and ranking only (skips PDF downloading)
python3 src/main.py scrape-hybrid "TaMFT wheat seed dormancy" --output-dir data/tamft_run --rank-only
```

#### Key Options:
| Flag | Description | Default |
| :--- | :--- | :--- |
| `--output-dir DIR` | Output directory for markdown lists and PDFs | `pipeline_output/hybrid_discovery` |
| `--stage1-threshold N` | Score (0–100) for a scope-passing paper to become a Stage 2 seed | `80` |
| `--stage2-num-related N` | Related papers per Inciteful seed (1–500) | `30` |
| `--final-threshold N` | Auto-download score boundary (safe range 60–100; scope still mandatory) | `80` |
| `--rank-only` | Write rankings/decisions without downloading PDFs | `false` |
| `--synthesize` | Run optional ASTA + Feynman analysis on approved papers | `false` |
| `--no-paper-search-mcp` | Disable complementary MCP connectors for this run | `false` |
| `--paper-search-sources` | Comma-separated list of MCP sources (`pubmed,pmc,core,hal`) | Default curated set |

Precision artifacts are written beside the ranked Markdown files: `precision_manifest.json`, `research_scope.json`, `queries.json`, `stage1_rejected.json`, `stage1_seed_report.json`, `stage2_gate_report.json`, `final_decisions.json`, `retrieval_metrics.json`, `hybrid_review.md`, and `hybrid_rejected.md`. The downloader input `hybrid_final_to_download.md` contains only invariant-approved `auto-download` records; batch/resume helpers revalidate the sidecars against the current query, threshold, and model before reuse. A manual `download` invocation for this filename must pass `--hybrid-keywords` and `--hybrid-min-threshold`.

**Focused-scope note:** mandatory facets are evaluated per paper. Split technical and jurisdiction-specific evidence into separate runs; otherwise every downloaded paper must satisfy both tracks. Literal fallback removes conversational filler while retaining substantive constraints and hard exclusions. A high-ranked paper without a valid DOI is routed to review before Inciteful seed selection, while eligible DOI seeds continue through Stage 2.

For internal-only threshold calibration, point `HYBRID_PRECISION_LABELS_PATH` at a local JSON label fixture (`score` 0–100 plus boolean `relevant`). `HYBRID_TARGET_PRECISION` defaults to `0.95`; unsafe calibration disables auto-download rather than weakening the boundary.

---

### 🌟 2. Citation Network Recommendation (`recommend`)

Expands a set of known seed papers or a `.bib` file through dual pathways: Inciteful co-citation graphs and Semantic Scholar recommendation APIs, filtered against dynamically extracted domain keywords.

```bash

# From a markdown list of papers
python3 src/main.py recommend seeds.md --output-dir data/recs

# From a BibTeX file
python3 src/main.py recommend references.bib --output-dir data/recs --limit 40
```

#### Key Options:
| Flag | Description | Default |
| :--- | :--- | :--- |
| `--limit N` | Maximum recommendations to fetch per seed | `30` |
| `--workers N` | Number of concurrent network workers | `10` |

---

### 🌟 3. Metadata & Abstract Enrichment (`enrich`)

Takes a Markdown file with partial paper details (e.g. titles only or missing abstracts) and queries Crossref, OpenAlex, and Semantic Scholar using HTTP Keep-Alive connection pooling to fill in abstracts, authors, DOIs, and venues.

```bash
# Enrich in-place (overwriting with complete metadata)
python3 src/main.py enrich candidates.md candidates.md --overwrite

# Enrich to a new file
python3 src/main.py enrich partial_list.md enriched_list.md --workers 12
```

#### Key Options:
| Flag | Description | Default |
| :--- | :--- | :--- |
| `-o, --output FILE` | Target output markdown file | Same as input |
| `--workers N` | Number of parallel enrichment worker threads | `8` |
| `--overwrite` | Overwrite destination file if it already exists | `false` |
| `--skip-abstract` | Only fetch bibliographic metadata, skipping abstract lookup | `false` |

---

### 🌟 4. PDF Download Cascade (`download`)

Acquires open-access PDFs for papers listed in any markdown file through a multi-provider fallback cascade:
- Direct PDF URLs -> OpenAlex content -> Unpaywall -> PubMed Central / Europe PMC -> bioRxiv / medRxiv -> CORE -> Springer -> Browser fallback.

```bash
python3 src/main.py download enriched_papers.md --output-dir ../data
```

#### Key Options:
| Flag | Description | Default |
| :--- | :--- | :--- |
| `--output-dir DIR` | Destination directory for downloaded `.pdf` files | `../data` |
| `--max-workers N` | Number of concurrent download workers | `4` |
| `--retries N` | Maximum download retry attempts per paper | `2` |

---

### 🌟 5. Ensemble AI Filtering (`filter`)

Evaluates candidate papers using a calibrated 3-signal ensemble:
- **LLM Semantic Relevance (45%)**
- **Local SPECTER2 / MiniLM Vector Embeddings (35%)**
- **Domain Keywords (20%)**

```bash
python3 src/main.py filter original_seeds.md candidate_recs.md filtered_output.md
```

---

### 🌟 6. ASTA Science Agents & Feynman Synthesis

Generate structured literature synthesis matrices, comparative tables, and contradictory evidence analyses:

```bash
# ASTA 6-column comparative literature table (Crop, Gene, Tool, Phenotype, DOI)
python3 src/main.py asta "CRISPR genome editing in potato for late blight" --mode table_digest --output potato_matrix.md

# ASTA ScholarQA multi-section synthesis report
python3 src/main.py asta "mechanisms of drought tolerance in wheat" --mode scholar_qa --output drought_report.md

# Feynman 3-agent scientific consensus & contradiction review
python3 src/main.py feynman "transgene-free CRISPR delivery methods in plants" --output feynman_review.md
```

---

### 🌟 7. Convert Markdown Lists to BibTeX (`bib`)

Exports all paper entries in a markdown file to a standard `.bib` bibliography:

```bash
python3 src/main.py bib candidates_ranked.md -o references.bib
```

---

## 3. Production Batch Runners

For unattended large-scale sweeps across predefined research themes:

| Script | Command | Description |
| :--- | :--- | :--- |
| **All Themes** | `bash scripts/run_crispr_then_vpc.sh` | Sequentially runs both CRISPR and VPC theme corpora with lock safety. |
| **CRISPR Corpus** | `bash scripts/run_crispr_wheat_searches.sh` | Runs the 10 CRISPR wheat themes with automated DNS health checks. |
| **VPC Corpus** | `bash scripts/run_vpc_searches.sh` | Runs the 24 VPC crop improvement themes with process concurrency guards. |
| **Single Theme** | `ONLY=14_potato bash scripts/run_vpc_searches.sh` | Runs only the specified theme without modifying shell script arrays. |
| **Batch PDF Repair** | `python3 download_remaining.py` | Retries missing PDF downloads across all generated pipeline directories. |

---

## 4. Performance & Concurrency Tuning

These optional environment variables tune pipeline throughput and resource consumption:

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `GENERAL_COMPUTE_MAX_IN_FLIGHT` | `6` | Maximum concurrent LLM requests for title ranking & batch filtering. |
| `HYBRID_NETWORK_WORKERS` | `8` | Worker pool size for concurrent API metadata fetches. |
| `PAPER_AGENT_TITLE_BATCH_SIZE` | `100` | Number of paper titles scored per LLM ranking batch. |
| `PAPER_AGENT_MAX_URL_CANDIDATES`| `4` | Maximum candidate PDF URLs resolved per paper before download fallback. |
| `SEMANTIC_SCHOLAR_ENABLED` | `true` | Set to `false` to disable Semantic Scholar network calls while retaining other providers. |
| `DNS_READINESS_ENABLED` | `1` | Verifies DNS resolution for critical providers before starting batch production runs. |

---

## 5. Running Automated Tests

Run the full pytest suite from the workspace root or `paper_agent/`:

```bash
cd ~/Desktop/antigravity/paper_agent
pytest tests/ -v
```
