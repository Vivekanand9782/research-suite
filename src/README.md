# paper_agent

End-to-end pipeline for academic literature screening: **discover → enrich → screen → review → download.**

The pipeline is **recall-sensitive** by design—biased toward keeping ambiguous papers and surfacing them for human review. All decisions carry full signal-breakdown metadata (LLM + embedding + keyword scores, safety flags, model/prompt versions).

### `scrape-hybrid` precision boundary
The hybrid route preserves **AI Query Generation → Federated Search → Stage 1 AI Ranking → Inciteful Citation Expansion → Stage 2 Final Ranking → PDF Downloads**, but now places deterministic controls between stages: strict JSON scope/query contracts with one repair and literal fallback, query/provider/rank provenance, mandatory-facet and exclusion gates, scope-filtered Inciteful expansion, and `auto-download` / `review` / `reject` decisions. `src/hybrid_precision.py` owns these contracts and the trusted-scope pre-download invariant. Missing evidence is `uncertain`, never an automatic pass; hard exclusions and incomplete two-stage runs cannot be score-overridden.

Run artifacts include `precision_manifest.json`, `research_scope.json`, `queries.json`, gate/seed reports, `final_decisions.json`, `retrieval_metrics.json`, and separate review/reject Markdown. Only invariant-approved records are written to `hybrid_final_to_download.md`; persisted lists are rebuilt from sidecars validated against the current query, threshold, and model before batch download.

---

## 1. System Architecture & Workflow Diagram

This project operates on a multi-stage architecture. Whether starting from keywords or an existing library, papers flow through standard stages of enrichment, graph/database recommendations, pre-filtering, and self-calibrating ensemble screening before downloading.

```mermaid
graph TD
    subgraph Path_A["Path A: Google Scholar Scraper (scrape)"]
        A1["Input: Keywords & Num Pages"] --> A2["Google Scholar Scraping (scraper.py)"]
        A2 --> A3["Scrape-stage AI Relevance Pre-Filter (v3)"]
        A3 --> A4["Download Initial PDFs & Output Excel Sheets"]
        A4 --> A5["Convert Approved Excel to Deduplicated .bib (generate_bib.py)"]
    end

    subgraph Path_B["Path B: Bibliography File (pipeline)"]
        B1["Input: Existing .bib or .md File"]
    end

    A5 --> C1["STEP 1: Original Corpus Enrichment (enricher.py)"]
    B1 --> C1

    subgraph Core_Pipeline["Common Core Pipeline Flow"]
        C1 --> C2["STEP 2: Dual-Pathway Recommendations (recommender.py)"]

        C2 --> D1["1. Raw Inciteful Graph Queries (similar, important, bridge)"]
        C2 --> D2["2. Extract 30 Adaptive Keywords & AI Domain Classification (Crop vs Trait)"]
        D1 --> D3["3. Filter Inciteful Papers through Adaptive Keywords"]
        D2 --> D3

        D3 --> D4["4. Feed ALL original + filtered Inciteful papers as S2 seeds"]
        D4 --> D5["5. Fetch S2 recommendations & filter with keywords on-the-fly"]

        D5 --> C3["STEP 3: Recommendation Enrichment (enricher.py)"]

        C3 --> C4["STEP 4: AI Semantic Screening & Self-Calibration (ai_filter.py)"]
        C4 --> E1["Calibrate thresholds via original seeds"]
        C4 --> E2["Ensemble Scoring (LLM + SPECTER2 Embedding + Keywords)"]
        C4 --> E3["Original Seeds Safeguard: Skip scoring/screening original seeds"]

        C4 --> C5["STEP 5: Multi-Tier PDF Download Cascade (parser.py)"]
        C5 --> F1["Consolidate to Central Shared PDF Directory"]
    end

    C4 --> G1["Active Human-in-the-Loop Review (active_feedback.py)"]
    G1 --> G2["Export Uncertain Papers as JSON/MD Review Forms"]
    G2 --> G3["User labels keep/reject -> Apply Feedback"]
    G3 --> G4["Augment Positive/Negative Seeds for next run"]
```

---

## 2. The Two Discovery Routes (Path A and Path B)

The entrypoint scripts are designed to support two common research paradigms:

### Path A: Scraper-Initiated Pathway (`python3 main.py scrape`)
For initiating a brand-new literature search from query keywords.
1. **Keyword Input & Expansion**: Accepts seed terms and applies LLM-driven expansion to capture related vocabulary.
2. **Google Scholar Scraping** ([scraper.py](file:///Users/vivekanandsirohi/Desktop/antigravity/paper_agent/src/scraper.py)): Scrapes Google Scholar search engine pages (SERPs) in parallel using standard environment variables and round-robin SerpApi key rotation.
3. **Scrape-Stage AI Pre-Filtering**: Screens papers on-the-fly using a tight batch size of 5. It dynamically selects 3+3 positive/negative examples from calibration profiles for the screening prompt. Cross-batch deduplication is computed using Jaccard similarity ($\ge 0.75$).
4. **Excel Partitioning & Initial Download**: Segregates outputs into `Downloaded PDFs` and `No PDF Available` sheets, fetching free open-access PDFs on-the-fly where possible.
5. **Deduplicated `.bib` Conversion** ([generate_bib.py](file:///Users/vivekanandsirohi/Desktop/antigravity/paper_agent/src/generate_bib.py)): Merges both approved sheets into a single deduplicated `.bib` file so that **every** relevance-approved entry continues to enrichment and recommendation.
6. **Pipeline Injection**: Skips redundant step-1 enrichment and proceeds directly into the core dual-pathway recommendation loop.

### Path B: Bibliography-Initiated Pathway (`python3 main.py pipeline`)
For enriching, recommending, and screening based on an existing bibliography corpus.
1. **Input Parsing** ([parser.py](file:///Users/vivekanandsirohi/Desktop/antigravity/paper_agent/src/parser.py)): Parses `.bib` files or markdown bulleted references (handling formats like `- DOI: 10...`, `* Title: ...`, etc.).
2. **Pipeline Injection**: Begins immediately at **Step 1** (Original Bibliography Enrichment) to ensure a complete metadata foundation before recommendations are computed.

---

## 3. Detailed Core Pipeline Stages

The central pipeline is executed as a series of atomic, verifiable modules:

### Step 1: Bibliography Enrichment ([enricher.py](file:///Users/vivekanandsirohi/Desktop/antigravity/paper_agent/src/enricher.py))
Queries external databases (Unpaywall, Europe PMC, NCBI/PubMed, Semantic Scholar, OpenAlex) to retrieve missing metadata, specifically **abstracts** and **DOIs**, creating `<name>_1_original_enriched.md`.

### Step 2: Dual-Pathway Recommendation & Pre-Filtering ([recommender.py](file:///Users/vivekanandsirohi/Desktop/antigravity/paper_agent/src/recommender.py))
A high-precision expansion loop leveraging both graph co-citation structures and semantic search:
1. **Inciteful Citation Graph Expansion**: Queries the Inciteful database with all seed DOIs. It constructs a 2-hop local citation network and ranks neighbors using three SQL templates:
   - `similar` (Adamic/Adar bibliographic coupling)
   - `important` (PageRank in the local graph)
   - `bridge` (Salton co-citation indexing)
2. **Adaptive Keyword Extraction & AI Classification**:
   - Extracts the top 30 diagnostic keywords from the union of original seed titles and raw Inciteful recommendations.
   - Invokes Gemini AI to partition keywords into two mutually exclusive domains: `crop` (organisms, taxa, general species modifiers) and `trait` (phenotypes, processes, chemical components, genetic modifiers).
3. **Keyword Pre-Filtering on Inciteful Results**: Prunes out irrelevant papers. Candidates must match at least 1 Crop keyword **and** at least 1 Trait keyword to proceed.
4. **Semantic Scholar Multi-Seed Recommendations**: Feeds **all** original papers and the **entire** set of filtered Inciteful papers as query seeds to Semantic Scholar (`/papers/forpaper` endpoint) without a strict count limit.
5. **Keyword Pre-Filtering on S2 Results**: Filters the incoming S2 candidate stream on-the-fly inside the query loop using the Crop/Trait keyword classifier.
6. **Abstract Dropping**: Drops abstracts for all newly recommended entries to save local workspace memory, and avoid downstream API/token overhead, while preserving original seed abstracts.
7. **Synthesis**: Writes the combined `original_entries + filtered_inciteful_recs + s2_filtered_recs` into `<name>_2_raw_recs.md`.

### Step 3: Recommendation Enrichment ([enricher.py](file:///Users/vivekanandsirohi/Desktop/antigravity/paper_agent/src/enricher.py))
Enriches metadata (especially abstracts) for the newly recommended papers using `skip_abstract=True`.
* **Skip Optimization**: Original seed papers included in the raw recommendations list are instantly skipped from API lookups, eliminating redundant network requests and saving API quotas. Outputs `<name>_3_enriched_recs.md`.

### Step 4: AI Semantic Screening ([ai_filter.py](file:///Users/vivekanandsirohi/Desktop/antigravity/paper_agent/src/ai_filter.py))
Computes ensemble score assessments for all candidate recommendations:
1. **Dynamic Threshold Calibration**:
   - Computes local scientific embeddings (SPECTER2 with MiniLM fallback) for the original seed papers.
   - Computes embedding similarity and keyword density for seeds to dynamically establish `keep` and `reject` threshold levels.
   - Runs in **two-pass mode** by default: Pass 1 generates negative controls from rejections, and Pass 2 uses those negatives to calibrate precise, recall-targeted thresholds.
2. **Ensemble Scoring Formula**:
   $$\text{Score} = (0.50 \times \text{LLM Score}) + (0.35 \times \text{Embedding Cosine}) + (0.15 \times \text{Keyword Richness})$$
3. **Original Seed Safeguard**: Automatically identifies original seed papers and skips scoring/filtering them. This prevents redundant LLM billing and guarantees original seeds pass intact.
4. **Safety Rules**:
   - If an abstract is missing, the candidate is routed to "uncertain" unless explicit exclusion criteria are met.
   - If an uncertain candidate carries an LLM score $> 0.800$, it is automatically promoted to the final kept list.
5. **Output Compilation**: Writes kept papers into `<name>_4_final_download_list.md` (partitioned into `# 1. Original Bibliography` and `# 2. AI-Verified Recommendations`). Uncertain entries are written to `<name>_uncertain.md`, and rejections to `<name>_rejected.md`.

### Step 5: Multi-Tier PDF Download Cascade ([parser.py](file:///Users/vivekanandsirohi/Desktop/antigravity/paper_agent/src/parser.py))
Downloads papers in the final kept list through a legal/open-only cascade. The downloader accepts only original PDF binaries; HTML article pages are never rendered or repackaged as PDFs.
1. **Direct/Open Sources**: discovery-provided links → Unpaywall → OpenAlex OA locations → Crossref-deposited PDF links → Semantic Scholar → bioRxiv/medRxiv → Europe PMC/PMC → CORE.
2. **Local Browser Recovery**: a bounded, hardened local Playwright browser may recover an original PDF URL from publisher pages. Browser concurrency and timeouts are capped.
3. **Optional Paid/Credit Fallbacks**: Firecrawl, ScraperAPI, Bright Data, and SerpApi are independently gated and disabled unless explicitly enabled. OpenAlex's official cached-content endpoint is enabled by default but protected by a persistent hard cap of 90 requests/day; set `PAPER_AGENT_OPENALEX_CONTENT_ENABLED=false` or `PAPER_AGENT_OPENALEX_CONTENT_DAILY_LIMIT=0` to disable it. Production free-only wrappers disable every paid/credit channel.
4. **Title Fallback**: cleaned-title TinyFish lookup (accepted only after conservative title verification), followed by a persisted title-resolved DOI lookup.
5. **Consolidation**: downloaded PDFs are moved from the run subfolder to the central shared data directory (`config.SHARED_PDF_DIR`).

---

## 4. Active Human Feedback Loop

```bash
# 1. Run the AI Filter (produces final_list.md, final_list_decisions.json, final_list_uncertain.md)
python3 main.py filter original_enriched.md enriched_recs.md final_list.md

# 2. Export uncertain papers for manual review
python3 main.py review final_list_decisions.json --md-output review.md

# 3. Label kept/rejected papers inside final_list_decisions_review_form.json by setting:
#    "label": "keep" OR "label": "reject"

# 4. Apply human labels back to augment positive/negative seeds and context
python3 main.py apply-feedback final_list_decisions_review_form.json research_context.json
```

---

## 5. CLI Command Reference

Execute `python3 main.py <command> --help` for specific argument details.

| Command | Action / Stage | Typical Input | Primary Output |
|---|---|---|---|
| `scrape` | **Path A All-In-One**: Discovery, scraping, pre-filtering, and downloading | Keywords | Deduplicated `.bib` and Excel logs |
| `pipeline` | **Path B All-In-One**: Process, recommend, filter, and download from bibliography | Existing `.bib` or `.md` | Final kept Markdown and downloaded PDFs |
| `enrich` | Enrich bibliography entries with abstracts and DOIs | `.bib` or `.md` file | Enriched `.md` file |
| `recommend` | Dual-pathway recommendation retrieval (Inciteful + S2) | Enriched `.md` | Raw recommendations `.md` |
| `filter` | Ensemble semantic filtering (two-pass self-calibrated) | Original and Rec `.md` | Kept, Uncertain, and Rejected `.md` lists |
| `review` | Export uncertain papers into review JSON & Markdown files | decisions `.json` | Review form `.json` and `.md` |
| `apply-feedback` | Apply reviewer labels to context and seed `.bib` files | Filled review `.json` | Updated `research_context.json` and seeds |
| `compare` | Compute cross-paper comparative LLM reports | Enriched `.md` | Comparison report `.md` |
| `download` | Process a kept-list file through the download cascade | Kept-list `.md` | PDF binaries inside output directory |
| `generate-seeds` | Generate seed files from pipeline output | Enriched `.md` | `positive_seeds.bib` & `negative_seeds.bib` |

---

## 6. CLI Flags & Settings

| Flag | Subcommands | Default | Description |
|---|---|---|---|
| `--limit N` | `pipeline`, `recommend`, `scrape` | `10` | Recommendation depth limit per seed paper (S2 endpoint) |
| `--workers N` | All | `10` | Parallel thread count for downloads, enrichment, and recommendations |
| `--email <addr>`| `pipeline`, `enrich`, `scrape` | config value | Email header registered with Crossref/OpenAlex/Unpaywall |
| `--no-two-pass` | `pipeline`, `filter`, `scrape` | `False` | Disables self-calibrating screening (runs a single-pass filter instead) |
| `--negative-seeds`| `pipeline`, `filter`, `scrape` | `None` | Path to hand-curated negative control seeds |
| `--no-inciteful` | `pipeline`, `recommend` | `False` | Disables Inciteful citation-graph recommendations |
| `--inciteful-channels`| `pipeline`, `recommend` | `similar,important,bridge` | Active Inciteful SQL query templates (comma-separated) |
| `--pages N` | `scrape` | Prompted | Number of Google Scholar search results pages to scrape |
| `--keywords "..."` | `scrape` | Prompted | Bypasses interactive keyword input |
| `--no-keyword-enrich`| `scrape` | `False` | Disables scraper LLM keyword expansion |
| `--scrape-only` | `scrape` | `False` | Halts execution after scraping, pre-filtering, and enrichment |

---

## 7. Environment Setup (`paper_agent/.env`)

Create a `.env` file in the root directory. This file is git-ignored and contains private API credentials. Key lists can be configured as comma-separated values for round-robin rotation.

### 🔄 Shifting LLM Providers (Bluesminds API vs. Vertex AI)
By default, if `BLUESMINDS_API_KEYS` (or `BLUESMINDS_API_KEY`, `OPENAI_API_KEYS`, `OPENAI_API_KEY`) is defined in `paper_agent/.env`, the pipeline automatically routes all LLM completions to the Bluesminds API proxy using the configured rotating keys and the model defined by `BLUESMINDS_MODEL` (defaulting to `gpt-5.5`).

If you want to shift back to using **Google Vertex AI (genai)** in the future:
1. Comment out or delete the `BLUESMINDS_API_KEYS` and `BLUESMINDS_API_KEY` variables in `paper_agent/.env`.
2. Ensure your local environment is authenticated with Google Cloud Platform Application Default Credentials (ADC):
   ```bash
   gcloud auth application-default login
   ```
3. The pipeline will automatically detect the absence of the Bluesminds keys and fall back to calling Vertex AI directly under the model configured in `config.AI_MODEL` (e.g., `gemini-3.5-flash`).

### .env Schema Example
```env
# === Optional paid/credit PDF fallbacks (all explicit opt-ins) ===
PAPER_AGENT_FIRECRAWL_ENABLED=false
PAPER_AGENT_SERPAPI_ENABLED=false
PAPER_AGENT_SCRAPERAPI_ENABLED=false
PAPER_AGENT_BRIGHTDATA_ENABLED=false
PAPER_AGENT_OPENALEX_CONTENT_ENABLED=false
SCRAPERAPI_KEYS=key1,key2,key3                   # Used only when gate=true
BRIGHTDATA_KEYS=token1,token2                    # Used only when gate=true
FIRECRAWL_KEY_1=fc-xxxx...                       # Used only when gate=true
FIRECRAWL_KEY_2=fc-yyyy...

# === Metadata & Discovery API Tokens ===
OPENALEX_API_KEYS=key1,key2                      # Round-robin rotated (~1000 req/day/key)
SEMANTIC_SCHOLAR_API_KEYS=s2k-xxxx...            # Comma-separated S2 key list
NCBI_API_KEY=ncbi-xxxx...                        # Increases Entrez limits to 10 req/sec
SPRINGER_API_KEY=springer-xxxx...                # Springer Nature Meta v2 access
CORE_API_KEY=core-xxxx...                        # CORE Open Access PDF query token

# === Path A: Google Scholar Scraper ===
SERPAPI_KEY_1=serp-xxxx...                       # Up to SERPAPI_KEY_5, rotated
SERPAPI_KEY_2=serp-yyyy...

# === Optional Tracing ===
LANGCHAIN_API_KEY=lsv2_sk_xxxx...

# === Inciteful Configuration Overrides (Optional) ===
# INCITEFUL_BASE_URL=https://graph.incitefulmed.com/openalex
# INCITEFUL_ENABLED=true
# INCITEFUL_CHANNELS=similar
# INCITEFUL_PRUNE=10000
# INCITEFUL_TIMEOUT=60
# INCITEFUL_MAX_CONCURRENCY=8
```

---

## 8. External API Dependencies

| API / Service | Domain | Authentication | Purpose |
|---|---|---|---|
| **Vertex AI (Gemini)** | `google-genai` | gcloud ADC | Screening, title comparison, keyword extraction |
| **Semantic Scholar** | `semanticscholar.org` | API Key | Related papers and abstract enrichment |
| **Inciteful** | `incitefulmed.com` | None | Multi-seed local citation graph analysis |
| **OpenAlex** | `openalex.org` | API Key (Rotated) | Metadata, abstracts, and open-access PDF URLs |
| **NCBI / Entrez** | `ncbi.nlm.nih.gov` | API Key | PubMed/PMC identifiers and full-text searches |
| **Europe PMC** | `europepmc.org` | None | Alternate PMC mirror and region-block fallback |
| **Crossref** | `crossref.org` | Email Header | Standard metadata lookup via DOI |
| **Unpaywall** | `unpaywall.org` | Email Header | Resolving open-access publishing locations |
| **CORE** | `core.ac.uk` | API Key | Querying institution open-access repositories |
| **SerpApi** | `serpapi.com` | API Key (Rotated) | Optional paid search; explicit opt-in only |
| **Firecrawl** | `firecrawl.dev` | API Key (Rotated) | Optional publisher-page extraction; explicit opt-in only |
| **ScraperAPI** | `scraperapi.com` | API Key (Rotated) | Optional proxy fallback; explicit opt-in only |
| **Bright Data** | `brightdata.com` | Token (Rotated) | Optional proxy fallback; explicit opt-in only |

---

## 9. Output File Tree Directory

```
pipeline_output/
 └── <bibliography_base_name>/
      ├── <name>_1_original_enriched.md         # Original seed corpus + enriched abstracts
      ├── <name>_2_raw_recs.md                  # S2 + Inciteful recommendations merged
      ├── <name>_3_enriched_recs.md             # Recommendations with abstracts populated
      ├── <name>_4_final_download_list.md       # Final kept papers (Seeds + Verified Recommendations)
      ├── <name>_4_final_download_list_decisions.json # Scores, safety flags, and signal parameters
      ├── <name>_4_final_download_list_uncertain.md   # Highlighted for human labeling review
      ├── <name>_4_final_download_list_rejected.md    # Failed candidates
      ├── research_context.json                 # Structured project profile (JSON)
      ├── research_context.md                   # Structured project profile (Markdown)
      ├── calibration_report.json               # Dynamic threshold statistics
      ├── positive_seeds.bib                    # Auto-generated positive seeds
      └── negative_seeds.bib                    # Auto-generated negative seeds
```

---

## 10. Troubleshooting Guide

| Symptom | Probable Cause | Corrective Action / Fix |
|---|---|---|
| `ImportError: cannot import name 'Client' from 'serpapi'` | Conflicting PyPI package namespaces | Scraper imports the legacy `google-search-results==2.4.2` library. Ensure you run `pip install google-search-results` and do not have the modern conflicting `serpapi` package installed. |
| Pipeline commands display the standard help prompt | Subcommand is omitted | Specify an active subcommand endpoint: `pipeline`, `scrape`, `enrich`, `recommend`, `filter`, `download`, `review`, `apply-feedback`, `generate-seeds`. |
| `recommend` stage is slow or hits timeouts | Semantic Scholar or Inciteful rate limiting | Check internet connection or make sure S2 API keys are active in `.env`. Inciteful network failures are non-fatal; the system logs `[!] Inciteful parallel querying failed` and proceeds with S2-only results. |
| Vertex AI queries return Permission or Auth errors | Application default credentials (ADC) token has expired | Refresh authentication via: `gcloud auth application-default login` |
| Scraper displays `ValueError` on empty key pools | No SerpApi keys configured | Add SerpApi credentials under standard variables (`SERPAPI_KEY`, `SERPAPI_API_KEY`) or numbered values (`SERPAPI_KEY_1` to `5`) in your `.env`. |
| Bulleted lists in markdown do not parse correctly | Leading bullet formatting mismatch | The parser handles bullet formatting (`- DOI:`, `* DOI:`, `+ DOI:`) and trailing metadata fields cleanly. Ensure colon syntax (`Key: Value`) is intact. |
| Abstract missing flags overload the uncertain list | Publisher abstracts are restricted | Run with `--no-two-pass` or seed several negative controls to refine thresholds, or review them easily using `main.py review` and apply feedback. |
