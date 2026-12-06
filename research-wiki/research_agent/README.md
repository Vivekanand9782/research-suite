# Research-Wiki Retrieval Agent

Deterministic local retrieval and citation-graph queries over the Antigravity research-wiki. Fully offline: no LLM, no network calls. The coding agent driving the session reads the retrieved evidence and writes the answer.

## Components

| File | Purpose |
|------|---------|
| `wiki_tools.py` | Local tools wrapping `research_retrieval.FullTextSearch` — BM25 search with quality scores, page reading, line-range evidence, wikilink graph traversal, citation-network queries |
| `citation_ingest_hook.py` | Builds/refreshes `wiki/citation_network.json` from raw-corpus metadata (DOI + author-year matches) |
| `agent.py` | CLI: deterministic hit-list retrieval plus direct citation-graph flags |
| `output/` | Per-session artifacts (`transcript.json`, `answer.md`) |

## Quick start

```bash
cd research-wiki
python3 -m research_agent.agent "preharvest sprouting in wheat"
python3 -m research_agent.agent "CRISPR delivery methods potato" --mode evidence --top-k 12
python3 -m research_agent.agent "seed dormancy" --quiet
```

### Query modes

| Flag | What it does |
|------|-------------|
| `--mode evidence` | Return hard evidence (exact lines) instead of summaries |
| `--mode hybrid` | Default — mix of summary + evidence quality scoring |
| `--top-k 12` | More or fewer search results |
| `--quiet` | Suppress console noise and print only the results |
| `--no-llm`, `--turns` | Accepted for backward compatibility; retrieval is always local-only |

### Citation-graph flags

Deterministic, no query interpretation needed:

```bash
python3 -m research_agent.agent --cites zhang_2014_cloning_seed_dormancy
python3 -m research_agent.agent --cited-by liang_2017_efficient_dna_free --json
python3 -m research_agent.agent --related wu_2023_viral_vector_delivery
python3 -m research_agent.agent --chain paper_a paper_b --max-depth 4
```

| Flag | What it does |
|------|-------------|
| `--cites <paper>` | Outgoing references (`papers_i_cite`) |
| `--cited-by <paper>` | Incoming citations (`papers_citing`) |
| `--related <paper>` | Jaccard-similar papers (`related_papers`) |
| `--chain <a> <b>` | Shortest citation path (`citation_chain`) |
| `--json` | Machine-readable output |

## Output format

Each free-text run creates `output/<timestamp>-<slug>/` with:
- `answer.md` — ranked hit list with titles, paths, line ranges, scores, snippets
- `transcript.json` — query metadata

Set `ANTIGRAVITY_ROOT` to override the default `~/Desktop/antigravity` location.

## Notes

- Author-year edges (`tier: 2`) in the citation graph are heuristic matches against paper metadata; verify against source text before citing as lineage proof.
- The standalone `research_agent.citation_ingest_hook` utility reads the local `raw/raw_passage_index.sqlite3` paper metadata table. Build that metadata with `../scripts/build_paper_metadata_index.py` before using the hook. A missing or empty metadata index produces a diagnostic without changing the citation graph.
