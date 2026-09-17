# Paper Agent — Module Instructions

See the **root `AGENTS.md`** for the canonical workspace policy (citation manifest, no-touch dirs, changelog, permanent Git write prohibition, all 15 rules).

This file covers only what is unique to `paper_agent/`.

## Subcommands

```bash
cd ~/Desktop/antigravity/paper_agent && source venv/bin/activate
python src/main.py --help
# enrich  download  scrape-hybrid  scrape-inciteful
# generate-seeds  asta  feynman
```

## Test

```bash
cd ~/Desktop/antigravity/paper_agent && python -m pytest tests/ -v
```

## Key files

| File | Role |
|---|---|
| `src/main.py` | CLI entry point |
| `src/config.py` | Loads `paper_agent/.env` then workspace `.env` |
| `src/genai_client.py` | General Compute client, multi-key round-robin |
| `src/title_ranker.py` | Two-stage ranking (coarse → fine) |
| `src/checkpoint.py` | Resume support for long pipelines |

## Adapters (each wraps one external source)

`tinyfish_adapter.py` · `asta_adapter.py` · `feynman_adapter.py` · `inciteful_discovery.py` · `inciteful_api.py` · `paper_search_mcp_adapter.py` · `s2_api.py` · `scholarly_search.py`

## Constraints

- Active source tree is `src/`; `venv/` is the local virtual env — do not modify
- `pipeline_output/` and `generated_content/` are output dirs — treat as generated, not source
- Citation manifest workflow (Pass 1 → Pass 2 → Pass 3) from root `AGENTS.md` applies to any cited content