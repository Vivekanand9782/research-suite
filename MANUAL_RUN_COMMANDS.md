# Paper Agent — Manual Production Commands

Use the curated shell runners. They own the shared batch lock, perform DNS readiness checks, preserve checkpoints, serialize corpus downloads, validate each download report, and forward interruption signals to the active child. Do not reconstruct the CRISPR or VPC theme arrays in ad hoc Python, and never run the two corpus runners concurrently.

> These are operator instructions only. Editing or testing this repository does not launch production.

## Recommended commands

Run both corpora in the required order (CRISPR first, then VPC):

```bash
bash /Users/vivekanandsirohi/Desktop/antigravity/paper_agent/scripts/run_crispr_then_vpc.sh
```

Run one corpus only:

```bash
bash /Users/vivekanandsirohi/Desktop/antigravity/paper_agent/scripts/run_crispr_wheat_searches.sh
bash /Users/vivekanandsirohi/Desktop/antigravity/paper_agent/scripts/run_vpc_searches.sh
```

Both runners ingest each downloaded PDF into Research Wiki after acquisition. Set `DOWNLOAD_ONLY=1` to save PDFs without ingestion.

```bash
DOWNLOAD_ONLY=1 bash /Users/vivekanandsirohi/Desktop/antigravity/paper_agent/scripts/run_crispr_wheat_searches.sh
```

Run one curated theme without copying its prompt:

```bash
ONLY=02_wheat_apigenin_crispr \
  bash /Users/vivekanandsirohi/Desktop/antigravity/paper_agent/scripts/run_crispr_wheat_searches.sh

ONLY=14_potato \
  bash /Users/vivekanandsirohi/Desktop/antigravity/paper_agent/scripts/run_vpc_searches.sh
```

The wrappers use the workspace `.venv` by default and can be started from any directory. `DOWNLOAD_WORKERS` defaults to `4`; an explicit positive integer still overrides it:

```bash
DOWNLOAD_WORKERS=2 ONLY=14_potato \
  bash /Users/vivekanandsirohi/Desktop/antigravity/paper_agent/scripts/run_vpc_searches.sh
```

Useful bounded overrides are `KEY_CONCURRENCY`, `WORKERS_PER_PIPELINE`, `DISCOVERY_ATTEMPTS`, `TITLE_BATCH_SIZE`, `STAGE1_THRESHOLD`, `STAGE2_NUM_RELATED`, `FINAL_THRESHOLD`, `PDF_DIR`, and `OUT_ROOT`. Avoid `FORCE=1` during ordinary recovery: it removes a theme's discovery markers/checkpoints and forces discovery to run again.

## Resume and interruption behavior

- Re-running a wrapper is the normal resume operation. Completed discovery outputs and downloader manifests are reused.
- A clean complete download writes `.download_complete`. A clean partial access outcome writes both `.download_complete` and `.download_partial`; the partial marker intentionally causes a later pass to revisit unresolved records after their TTL.
- A downloader software error or invalid/missing report writes neither completion marker.
- `Ctrl+C`, `TERM`, or `HUP` is forwarded to the active discovery/downloader child. Completed per-paper manifest entries remain durable; an interrupted batch exits nonzero (normally `130`).
- `run_crispr_then_vpc.sh` never overlaps the corpora. An explicit interruption stops the current child and prevents the next corpus from starting.
- Do not bypass `.six_key_discovery.lock` with `ALLOW_CONCURRENT=1` in normal operation.

## DNS readiness controls

Both corpus wrappers check the seven required provider hosts before launch and before every discovery attempt. Required-host failure blocks or retries the run; complementary MCP-host failure remains source-isolated.

```env
DNS_READINESS_ENABLED=1
DNS_READINESS_ATTEMPTS=18
DNS_READINESS_DELAY_SECONDS=10
DNS_FAILURE_THRESHOLD=10
```

If a completed discovery attempt reaches `DNS_FAILURE_THRESHOLD` systemic resolver errors, its ranked list is quarantined and never passed to the downloader; the bounded discovery retry handles the theme again.

## Paid and credit-consuming gates

The downloader's active policy is legal/open-only, but some legal resolvers can consume paid requests or account credits. All such gates are explicit environment flags except the separately capped OpenAlex content fallback, whose historical default is enabled. Set every flag below to `0` for a guaranteed no-credit download pass. The guarded shell wrappers inherit these values from the environment; they do not silently enable a disabled gate.

| Flag | Default | Cost/quota effect when enabled |
|---|---:|---|
| `PAPER_AGENT_FIRECRAWL_ENABLED` | `false` | Uses Firecrawl scrape credits for blocked landing pages and candidate resolution. |
| `PAPER_AGENT_SERPAPI_ENABLED` | `false` | Uses SerpApi credits for title-verified Google/Google Scholar PDF discovery, including the ResearchGate search. |
| `PAPER_AGENT_SCRAPERAPI_ENABLED` | `false` | Uses paid ScraperAPI proxy requests after direct/browser attempts. |
| `PAPER_AGENT_BRIGHTDATA_ENABLED` | `false` | Uses paid Bright Data proxy traffic after other allowed attempts. |
| `PAPER_AGENT_OPENALEX_CONTENT_ENABLED` | `true` | Allows OpenAlex's official cached-content PDF endpoint only after free OA locations fail and only when an OpenAlex key is configured. |
| `PAPER_AGENT_TINYFISH_STEALTH_ENABLED` | `false` | Uses TinyFish stealth-agent credits; ordinary TinyFish/search configuration is separate. |
| `PAPER_AGENT_MCP_DOWNLOAD_ENABLED` | `false` | Enables the optional MCP resolver fan-out, which can consume configured provider quotas and duplicates direct OA providers. |

No-credit example for either guarded wrapper:

```bash
PAPER_AGENT_FIRECRAWL_ENABLED=0 \
PAPER_AGENT_SERPAPI_ENABLED=0 \
PAPER_AGENT_SCRAPERAPI_ENABLED=0 \
PAPER_AGENT_BRIGHTDATA_ENABLED=0 \
PAPER_AGENT_OPENALEX_CONTENT_ENABLED=0 \
PAPER_AGENT_TINYFISH_STEALTH_ENABLED=0 \
PAPER_AGENT_MCP_DOWNLOAD_ENABLED=0 \
DOWNLOAD_WORKERS=4 \
  bash /Users/vivekanandsirohi/Desktop/antigravity/paper_agent/scripts/run_crispr_wheat_searches.sh
```

OpenAlex content requests have an additional persistent budget:

```env
PAPER_AGENT_OPENALEX_CONTENT_DAILY_LIMIT=90
# Optional; defaults to $SHARED_PDF_DIR/.openalex_content_budget.json
PAPER_AGENT_OPENALEX_CONTENT_BUDGET_PATH=/path/to/.openalex_content_budget.json
```

The limit may be lowered or set to `0`, but code enforces an absolute ceiling of 90 reservations per UTC day (at the documented $0.01/request, at most $0.90/day). Reservations are recorded before the request under a file lock. A malformed, future-dated, or unlocked ledger fails closed rather than resetting the budget.

Discovery itself uses configured General Compute and search-provider accounts. `KEY_CONCURRENCY` controls parallel key use; it is not a no-credit switch.

## Unavailable-result TTL semantics

`PAPER_AGENT_UNAVAILABLE_RETRY_DAYS` defaults to `30`:

```env
PAPER_AGENT_UNAVAILABLE_RETRY_DAYS=30
```

- A paper recorded as `unavailable` under the current resolver-policy version is skipped until its `updated_at` age reaches the TTL.
- `PAPER_AGENT_UNAVAILABLE_RETRY_DAYS=0` disables that skip and retries unavailable records immediately.
- `RETRY_UNAVAILABLE=1` is a convenience used by the Python maintenance runners; it sets the TTL to `0` for that process. It does not delete downloaded files or manifest history.
- A future-dated unavailable timestamp is treated as invalid for caching and is retried rather than skipped.
- An unavailable record from an older resolver-policy version is retried once under the current policy, then receives the normal current-policy TTL if it remains unavailable.
- `error` records are software/local failures, not access unavailability; they are not converted into a successful partial pass.
- Valid downloaded records whose files still exist remain skipped regardless of the unavailable TTL.

Use an immediate retry only for an intentional maintenance pass:

```bash
PAPER_AGENT_UNAVAILABLE_RETRY_DAYS=0 ONLY=14_potato \
  bash /Users/vivekanandsirohi/Desktop/antigravity/paper_agent/scripts/run_vpc_searches.sh
```

## Inspect status without launching work

```bash
cat /Users/vivekanandsirohi/Desktop/antigravity/paper_agent/pipeline_output/sequential_batch_status.txt
ps -axo pid=,command= | grep '[p]aper_agent'
```

Per-theme evidence is in `discovery.log`, `download.log`, `download_report.json`, and the shared `download_manifest.json`. Treat `status=complete` and `status=partial` with `errors=0` as clean access outcomes; any `status=error`, positive `errors`, invalid result, or exception requires investigation before production is considered successful.
