# Paper Agent: Academic Literature Discovery, Ranking & Synthesis Engine

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-460%20passed-success.svg)](tests/)
[![License: All Rights Reserved](https://img.shields.io/badge/License-All%20Rights%20Reserved-red.svg)](LICENSE)
[![CI](https://github.com/Vivekanand9782/research-suite/actions/workflows/ci.yml/badge.svg)](https://github.com/Vivekanand9782/research-suite/actions)

Paper Agent is an autonomous academic literature discovery, ranking, and scientific synthesis platform. It combines multi-channel paper discovery (Semantic Scholar, Inciteful citation graphs, TinyFish, OpenAlex, Crossref, and curated `paper-search-mcp` connectors), AI-powered relevance scoring, AllenAI's **ASTA Science Agents** strategies, and **Feynman Research Skills** into a unified research CLI.

```mermaid
flowchart TD
    Q[Research query] --> DISC[Discover and rank]
    DISC -->|Approved papers| DL[Download PDFs]
    DISC -->|--rank-only| RANKED[Save ranked list]
    DL -->|Default| ING[Run Research Wiki ingestion now]
    DL -->|--download-only| LOCAL[Keep PDFs in local store]
    DOI[DOI or BibTeX] --> D2[Download PDFs]
    D2 --> ING
    DOI --> MATCH[Match already-downloaded PDFs]
    PDF[Independent PDF or folder] --> ING
    MATCH --> ING
    ING --> WIKI[Research Wiki sources and entity graph]
    WIKI --> RAG[Local RAG search and evidence]
    DISC --> SYN[Optional ASTA and Feynman synthesis]
```

---

## ⚡ Quickstart

### 1. Installation

Research Wiki search requires Python's built-in `sqlite3` to use **SQLite 3.43.0 or newer**.
See [the Research Wiki installation instructions](research-wiki/README.md#1-installation) to check or update your runtime.

```bash
git clone https://github.com/Vivekanand9782/research-suite.git
cd research-suite

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install both packages from this repository in the same environment
pip install -r requirements.txt
pip install -e . -e research-wiki
```

### 2. Configuration

```bash
cp .env.example .env
# Open .env and add your contact email (required for polite API pools):
# DEFAULT_EMAIL=your_email@institution.edu
# Add any LLM credentials or academic API keys (e.g., Semantic Scholar, CORE, etc.)
```

### 3. Run Autonomous Literature Discovery

```bash
# Using installed console command:
paper-agent scrape-hybrid "genome editing for nitrogen fixation in cereals"

# Or directly via Python:
python3 src/main.py scrape-hybrid "genome editing for nitrogen fixation in cereals"
```

---

## Run the research pipeline from a coding agent

After completing the Quickstart, open this repository in your agent and make sure its terminal can find `paper-agent` and `rag-query` from the configured Python environment. Use `/research` with a topic and, optionally, a more specific Wiki question after `|`:

```text
/research wheat preharvest sprouting
/research wheat preharvest sprouting | Which genetic markers are most consistently associated with resistance?
```

Without a question, the topic doubles as the Wiki query. The command searches for papers, downloads approved PDFs, and ingests available PDFs before querying. If discovery or ingestion exits with an error, the query does not run. The query searches the entire Wiki, including any papers already in it; the agent cites the papers that support its answer.

Each topic has its own directory under `pipeline_output/hybrid_discovery/` for reports and checkpoints. Running the same topic again uses the same directory, even if the Wiki question changes.

| Coding agent | How to invoke it |
| --- | --- |
| [Claude Code](https://code.claude.com/docs/en/skills) | `/research` from the project commands. |
| [Cursor / Grok Build desktop](https://cursor.com/docs/skills) | Type `/` and select `research` (command or project skill). |
| [Grok Build terminal](https://docs.grok.com/build/features/skills-plugins-marketplaces) | Select `/research` from the project skills. |
| [Gemini CLI](https://geminicli.com/docs/cli/custom-commands/) | `/research` from the project commands. |
| [GitHub Copilot in VS Code](https://code.visualstudio.com/docs/copilot/customization/agent-skills) | Select `/research` in chat. The project skill is intended for the Copilot harness; the [prompt file](https://code.visualstudio.com/docs/copilot/customization/prompt-files) also supports the legacy Local harness. |
| [GitHub Copilot CLI](https://docs.github.com/en/copilot/how-tos/copilot-cli/customize-copilot/add-skills) | Invoke the `/research` project skill. |
| [Windsurf / Cascade](https://docs.windsurf.com/windsurf/cascade/workflows) | Select `/research` from the workspace workflows. |
| [OpenCode](https://opencode.ai/docs/commands/) | `/research` from the project commands. |
| [Qwen Code](https://qwenlm.github.io/qwen-code-docs/en/users/features/commands/) | `/research` from the project commands. |
| [Kiro IDE and CLI](https://kiro.dev/docs/skills) | Select `/research` from the workspace skills. |
| [Google Antigravity](https://antigravity.google/docs/migration/workflows-to-skills/) | `/research` from the workspace skills. |
| [Codex CLI or IDE](https://developers.openai.com/codex/skills) | Type `$research` or select `research` from `/skills`. For a direct slash command, see the optional setup below. |
| [Amp](https://ampcode.com/docs/prompting#mentioning-skills) | Say `Use the research skill: <topic> \| <question>`. Amp uses skills rather than custom slash commands. |

For the [legacy Codex slash prompt](https://developers.openai.com/codex/custom-prompts/), copy the template to your personal prompts directory from the repository root, then start a new Codex session in this repository and type `/prompts:research <topic> | <question>`:

```bash
mkdir -p "$HOME/.codex/prompts"
cp -i .codex/prompts/research.md "$HOME/.codex/prompts/research.md"
```

For other agents with terminal access, or to run the same pipeline directly, use this from the repository root (omit the second argument to query the topic):

```bash
python scripts/research_pipeline.py -- "wheat preharvest sprouting" "Which genetic markers are most consistently associated with resistance?"
```

---

## Command Quick Reference

| Command | Subcommand / Syntax | Primary Function |
| :--- | :--- | :--- |
| **Hybrid Discovery** | `paper-agent scrape-hybrid "keywords"` | Discover, rank, download approved PDFs, then ingest available papers into Research Wiki by default |
| **ASTA Science Agents** | `python3 src/main.py asta "query" [--mode MODE]` | ASTA ScholarQA synthesis, DIGESTables comparative table, or intent routing |
| **Feynman Skills** | `python3 src/main.py feynman "query"` | Feynman 3-agent literature review (consensus, contradictions, PI mapping, open questions) |
| **Seed Discovery** | `python3 src/main.py scrape-inciteful seeds.bib` | Citation-graph expansion from a list of known seed DOIs |
| **PDF Download** | `paper-agent download DOI_OR_BIB_OR_MD [--download-only]` | Download from one DOI, a BibTeX file, or enriched Markdown; ingestion follows by default |
| **PDF Ingestion** | `paper-agent ingest [PDF_DIR_OR_FILES_OR_DOI_OR_BIB]` | Ingest independent PDFs, scan the shared PDF folder, or ingest local PDFs matched from the download manifest |
| **Enrichment** | `python3 src/main.py enrich refs.bib -o enriched.md` | Resolves abstracts, DOIs, PMIDs, and authors via OpenAlex/CrossRef/S2 |
| **Recommendations** | `python3 src/main.py recommend enriched.md` | Fetches related paper recommendations from S2 & Inciteful |
| **Filter** | `python3 src/main.py filter orig.md recs.md out.md` | Two-pass self-calibrating threshold filter against positive/negative seeds |
| **Review & Feedback** | `python3 src/main.py review decisions.json` | Exports borderline decisions for human review form & applies feedback back into seeds |
| **Generate Seeds** | `python3 src/main.py generate-seeds final.md` | Extracts `positive_seeds.bib` and `negative_seeds.bib` from pipeline runs |

---

## Detailed Command Documentation

### 1. `scrape-hybrid` — Hybrid Discovery & Synthesis Pipeline

The primary end-to-end command for exploring a research topic.

```bash
python3 src/main.py scrape-hybrid "genome editing for nitrogen fixation in cereals" [OPTIONS]
```

#### Workflow Steps:
1. **Validated Scope & Query Contract**: Builds a structured research scope from the user's keywords and clarifications, then accepts only strict JSON query output. Invalid model output gets one repair attempt and then a literal, locally validated fallback; `--yes` skips confirmation, never validation.
2. **Federated Search with Provenance**: Queries TinyFish/Semantic Scholar, OpenAlex/Crossref, and curated `paper-search-mcp` sources. DOI/title deduplication unions matched query IDs, query text, provider, and provider rank.
3. **Stage 1 AI Ranking + Mandatory-Facet Gate**: Scores candidates (0–100), but only records with an explicit successful ranking, every mandatory facet evidenced, and no hard exclusion can become Inciteful seeds.
4. **Constrained Inciteful Citation Expansion**: Expands eligible seed DOIs using a mandatory-facet keyword filter, preserves source-seed provenance, and rejects exclusion/facet failures before diversity allocation.
5. **Stage 2 Enrichment & Final Ranking**: Enriches bounded pass/uncertain candidates, reruns the deterministic scope gate over title + abstract evidence, and ranks the remaining records.
6. **Evidence-Bearing Final Decisions**: Assigns `auto-download`, `review`, or `reject`. Scores cannot override missing facets or exclusions; incomplete two-stage runs never auto-download.
7. **Pre-Download Invariant**: Recomputes scope evidence against the trusted run contract and verifies ranking status, score/threshold consistency, policy version, and exclusions before writing or downloading the auto-download list.
8. **Optional Synthesis**: `--synthesize` runs ASTA comparative-table/ScholarQA and Feynman analysis only on auto-download papers; synthesis is off by default.
9. **PDF Downloads & Deterministic Naming**: The relevance-agnostic downloader receives only invariant-approved records, writes traversal-safe deterministic filenames, and mirrors successful PDFs into `data/`.
10. **Direct Local RAG Ingestion**: After downloads, available PDFs go straight to Research Wiki. Use `--download-only` to stop after saving PDFs.

#### Options:
* `--output-dir DIR`: Output directory (default: `pipeline_output/hybrid_discovery`).
* `--stage1-threshold N`: Minimum score (0–100) for a scope-passing Stage 2 seed (default: `80`).
* `--stage2-num-related N`: Related papers per Inciteful seed (`1–500`, default: `30`).
* `--final-threshold N`: Auto-download score boundary (`60–100`, default: `80`); scope gates and the invariant remain mandatory.
* `--rank-only`: Write decisions and reports but do not download PDFs.
* `--synthesize`: Opt into ASTA + Feynman synthesis (off by default).
* `--secondary-abstract-ranking`: Retained for CLI compatibility; precision-run review papers are never auto-promoted by this option.
* `--no-citations`: Skip direct reference fetching during expansion.
* `--no-paper-search-mcp`: Disable the complementary federated provider for one run.
* `--paper-search-sources LIST`: Override the curated comma-separated source list, for example `pubmed,pmc,core`. Unpaywall remains a DOI/PDF-resolution fallback rather than a keyword-search source.

#### Precision outputs
Each run writes `precision_manifest.json`, `research_scope.json`, `queries.json`, `stage1_rejected.json`, `stage1_seed_report.json`, `stage2_gate_report.json`, `final_decisions.json`, `retrieval_metrics.json`, `hybrid_review.md`, and `hybrid_rejected.md`. Only `auto-download` records enter `hybrid_final_to_download.md`; reuse and batch download revalidate the manifest, scope, decisions, lineage, model identity, originating query, and effective threshold. Manual `main.py download hybrid_final_to_download.md` calls must provide `--hybrid-keywords` and `--hybrid-min-threshold`; the production wrappers supply them automatically.

Scope facets are conjunctive at the paper level. For compound evidence programs (for example, technical proof-of-concept methods plus India-specific regulatory analysis), run each evidence track in a separate output directory and combine the reviewed corpus afterward. The literal fallback ignores conversational coverage words such as “all approaches” and “any species,” but preserves substantive positive constraints and explicit exclusions. High-ranked records without a valid DOI are placed in review before Stage 2; they do not make the valid-DOI Inciteful expansion incomplete.

Optional local calibration uses no external dataset: set `HYBRID_PRECISION_LABELS_PATH` to a JSON file containing `{"labels": [{"score": 91, "relevant": true}, ...]}` and optionally set `HYBRID_TARGET_PRECISION` (default `0.95`). Calibration may raise the auto-download threshold or disable automatic downloads (`101` internally); it never lowers the configured threshold. `HYBRID_REVIEW_SCORE_FLOOR` controls the review band (default: final threshold minus 20).

---

### 2. `asta` — AllenAI ASTA Science Agents Engine

Executes AllenAI's **ASTA Science Agent** strategies on any query or paper set.

```bash
python3 src/main.py asta "your research question" [--mode MODE] [--output FILE]
```

#### Modes (`--mode`):
* `auto` (Default): Uses the **ASTA-v0 Task Router** to classify query intent (`scholar_qa`, `table_digest`, `paper_finder`, or `code_audit`) and auto-select the workflow.
* `table_digest`: Runs the **ASTA DIGESTables** strategy to construct a structured 6-column comparative literature table.

* `scholar_qa`: Runs the **ASTA ScholarQA** strategy to generate a multi-section grounded literature synthesis report.
* `paper_finder`: Runs the **ASTA PaperFinder** strategy to discover and rank candidate papers by relevance and citation prestige.

#### Examples:
```bash
# Build a comparative literature matrix table
python3 src/main.py asta "CRISPR editing in wheat for drought tolerance" --mode table_digest --output wheat_matrix.md

# Generate a ScholarQA synthesis report
python3 src/main.py asta "how to establish nitrogen fixation in rice" --mode scholar_qa --output rice_synthesis.md
```

---

### 3. `feynman` — Feynman First-Principles Literature Review Engine

Executes the 3-agent **Feynman Literature Review** workflow (Researcher, Verifier, Reviewer).

```bash
python3 src/main.py feynman "your research topic" [--output FILE]
```

#### Outputs & Analyses Provided:
1. **Core Scientific Consensus**: Claims supported across multiple independent papers.
2. **Disagreements & Contradictions**: Conflicting findings, differing yields, or methodological disputes between studies.
3. **PI & Lab Corpus Mapping**: Lead research groups, author networks, and flagship institutions driving the field.
4. **Open Research Questions & Knowledge Gaps**: Unresolved bottlenecks and future experimental targets.
5. **Provenance Sidecar**: Citation index with verified DOIs.

#### Example:
```bash
python3 src/main.py feynman "transgene free genome editing RNP delivery in cereals" --output feynman_rnp_review.md
```

---

### 4. `scrape-inciteful` — Seed-Based Citation Graph Discovery

Expands an existing bibliography (`.bib` file) using Inciteful's citation graph. Because this seed-only route has no user scope contract, it writes ranked candidates to `inciteful_review.md` and does not authorize automatic PDF downloads by score alone; explicitly reviewed lists can be passed to `download`.

```bash
python3 src/main.py scrape-inciteful /path/to/seeds.bib [OPTIONS]
```

#### Options:
* `--output-dir DIR`: Output directory (default: `pipeline_output/inciteful_discovery`).
* `--num-related N`: Number of related papers per seed (default: `50`).
* `--relevance-threshold N`: Legacy score display option; it does not authorize downloads without scope decisions (default: `60`).
* `--rank-only`: Stop after ranking/review output.

---

### 5. `download` — Cascading PDF Downloader & Auto-Renamer

Downloads full-text PDFs from one DOI, a BibTeX bibliography, or an enriched Markdown list using a multi-tier resolution cascade.

```bash
paper-agent download <DOI|references.bib|enriched.md> [--download-only] [--output-dir DIR]
```

#### Features:
* **Legal/Open Resolver Cascade**: Tries discovery-provided links, Unpaywall, OpenAlex OA locations, Crossref-deposited PDF links, Semantic Scholar, bioRxiv, NCBI/Europe PMC, CORE, paper-search-mcp, and DOI/title resolution. Explicit resolver PDF fields may use opaque URLs that do not end in `.pdf`.
* **Capped OpenAlex Content Fallback**: Optionally uses OpenAlex's official cached-content endpoint after free OA locations fail. The default persistent hard cap is 90 requests/day (at most $0.90/day at the documented $0.01/request rate); set the limit to `0` or disable the feature to prevent content requests.
* **Auditable Outcomes**: Writes `download_report.json` beside the input list and a version-2 `download_manifest.json` in the PDF directory. Outcomes are `downloaded`, `unavailable`, or `error`; genuine resolver unavailability produces a successful `partial` pass, while local/software errors make the CLI exit nonzero.
* **Bounded Retry State**: Recently unavailable records are skipped for 30 days by default, while legacy `failed` records are retried once under the new classification.
* **Safe Deterministic Metadata Filenames**: Builds portable, traversal-safe `author_year_title_hash.pdf` names from the input author, year, title, and DOI/normalized-title identity. Collision handling is content-aware; the download command does not invoke `pdf_renamer.py` as a post-download step.
* **Central Mirroring**: Automatically consolidates downloaded PDFs into the configured workspace master database.
* **Synchronous Wiki Handoff**: Available downloaded PDFs go directly to Research Wiki after acquisition. Use `--download-only` to save PDFs without ingestion.

### 6. Research Wiki & Local RAG

`scrape-hybrid` downloads approved papers and ingests available PDFs by default. Ingestion runs before the command exits.

```bash
# Topic query: download, then ingest by default
paper-agent scrape-hybrid "wheat preharvest sprouting"

# Topic query: save PDFs and stop before ingestion
paper-agent scrape-hybrid "wheat preharvest sprouting" --download-only

# Download from DOI or BibTeX, then ingest by default
paper-agent download DOI
paper-agent download references.bib

# Save PDFs without ingesting them
paper-agent download DOI --download-only
paper-agent download references.bib --download-only

# Ingest local independent PDFs or scan a folder
paper-agent ingest /path/to/papers
paper-agent ingest /path/to/paper.pdf

# Ingest PDFs already downloaded by Paper Agent, matched through its manifest
paper-agent ingest references.bib
```

Use `paper-agent download DOI_OR_BIB --download-only` to save PDFs without ingestion. Use `paper-agent ingest DOI_OR_BIB` to ingest only matching PDFs already in the shared store. DOI/BibTeX input alone has no full text; if no matching PDF exists, the command reports that and asks for a download or PDF path.

---

### 7. Utility Commands

#### `enrich` — Metadata Enrichment
Resolves missing abstracts, DOIs, PMIDs, and author lists across OpenAlex, Europe PMC, and CrossRef.
```bash
python3 src/main.py enrich references.bib --output enriched.md
```

#### Discovery and Review Without Downloads
Use `scrape-hybrid --rank-only` to rank candidates and write review files without downloading PDFs. To expand an existing BibTeX bibliography instead, use `scrape-inciteful`.
```bash
paper-agent scrape-hybrid "research topic" --rank-only
paper-agent scrape-inciteful seeds.bib --rank-only
```

#### `generate-seeds` — Seed Generator
Generates `positive_seeds.bib` and `negative_seeds.bib` from pipeline run outputs.
```bash
python3 src/main.py generate-seeds final_list.md
```

---

## Configuration & Environment Variables (`.env`)

In a standard checkout, configuration is loaded from `.env` at the repository root:

```env
# General Compute API (gpt-oss-120b)
GENERAL_COMPUTE_API_KEYS=<comma-separated-general-compute-keys>
GENERAL_COMPUTE_BASE_URL=https://api.generalcompute.com/v1
GENERAL_COMPUTE_MODEL=gpt-oss-120b

# TinyFish Free Search/Fetch API; Paper Agent rotates keys round-robin.
TINYFISH_API_KEYS=tf_key1,tf_key2,tf_key3,tf_key4
# TINYFISH_API_KEY=<tinyfish-api-key>  # legacy single-key fallback

# paper-search-mcp federated discovery
# No key is required for the default sources. DEFAULT_EMAIL is bridged to
# Unpaywall; existing CORE_API_KEYS and SEMANTIC_SCHOLAR_API_KEYS are reused.
PAPER_SEARCH_MCP_DISCOVERY_ENABLED=true
PAPER_SEARCH_MCP_DISCOVERY_SOURCES=pubmed,pmc,europepmc,core,openaire,doaj,zenodo,hal
PAPER_SEARCH_MCP_MAX_RESULTS_PER_SOURCE=5
PAPER_SEARCH_MCP_MAX_WORKERS=8

# Inciteful API Configuration
INCITEFUL_BASE_URL=https://graph.incitefulmed.com/openalex
INCITEFUL_ENABLED=true

# Storage, resolver contact, and bounded paid fallback
# Use a real contact address; placeholders disable Unpaywall cleanly.
DEFAULT_EMAIL=your.email@example.com
UNPAYWALL_EMAIL=your.email@example.com
DEFAULT_WORKERS=10
# Optional; defaults to the data/ directory at the repository root.
# SHARED_PDF_DIR=/path/to/shared/data
PAPER_AGENT_UNAVAILABLE_RETRY_DAYS=30
PAPER_AGENT_OPENALEX_CONTENT_ENABLED=true
PAPER_AGENT_OPENALEX_CONTENT_DAILY_LIMIT=90
# Optional; defaults to $SHARED_PDF_DIR/.openalex_content_budget.json
# PAPER_AGENT_OPENALEX_CONTENT_BUDGET_PATH=/path/to/openalex_content_budget.json
# Optional explicit Chrome/Chromium executable. If omitted, common macOS and
# Playwright-cache locations are detected once at startup.
# PAPER_AGENT_BROWSER_EXECUTABLE=/path/to/chrome
```


---

## Guarded CRISPR and VPC Production Batches

Use the existing curated runners; do not reconstruct their theme arrays:

```bash
# One corpus only
bash scripts/run_crispr_wheat_searches.sh
bash scripts/run_vpc_searches.sh

# Both corpora, always sequential (CRISPR first, then VPC)
bash scripts/run_crispr_then_vpc.sh
```

Never start the CRISPR and VPC batch scripts concurrently. Both corpus runners share `.six_key_discovery.lock`, use the workspace `.venv`, and now run `scripts/check_provider_dns.py` before launch and before every discovery attempt. The seven core provider hostnames must resolve; failures among seven complementary MCP hosts are reported but remain source-isolated. During acquisition the runner owns the active downloader PID and forwards INT/TERM/HUP, so stopping the supervisor cannot orphan it. A successful pass with unresolved access outcomes writes both `.download_complete` and `.download_partial`; software errors write neither completion marker.

DNS controls are bounded and may be overridden for maintenance:

```env
DNS_READINESS_ENABLED=1
DNS_READINESS_ATTEMPTS=18
DNS_READINESS_DELAY_SECONDS=10
DNS_FAILURE_THRESHOLD=10
```

If a completed discovery attempt logs at least `DNS_FAILURE_THRESHOLD` systemic resolver errors, it is treated as temporary failure status `75`: the completion marker is removed, `hybrid_final_to_download.md` is quarantined as `hybrid_final_to_download.dns_degraded_attempt_<n>.md`, and the normal bounded discovery retry applies. Quarantined output is never passed to the download phase.
 
---
 
## 📄 License & Portfolio Notice
 
Copyright © 2026 Vivekanand Sirohi. All Rights Reserved.
 
This repository and software are made publicly accessible on GitHub exclusively as an engineering portfolio and CV demonstration. All rights are reserved. Unauthorized reproduction, distribution, commercial use, modification, or training of third-party models is strictly prohibited.
