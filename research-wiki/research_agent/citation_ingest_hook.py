"""Phase 6: Incremental citation ingest hook.

Extracts a paper's "Key References" citations, matches them against the local
paper metadata database, and updates wiki/citation_network.json with new edges.

Usage (from research-wiki):
    python3 -m research_agent.citation_ingest_hook <paper_stem>
    python3 -m research_agent.citation_ingest_hook --refresh-raw

Idempotent: safe to re-run on the same paper.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from research_retrieval import _is_excluded_path, _parse_frontmatter

WIKI_DIR = Path(os.environ.get("ANTIGRAVITY_ROOT", Path.home() / "Desktop" / "antigravity")) / "research-wiki" / "wiki"
GRAPH_PATH = WIKI_DIR / "citation_network.json"
INDEX_PATH = WIKI_DIR.parent / "raw" / "raw_passage_index.sqlite3"

_CITATION_RE = re.compile(
    r"([A-Z][a-z]+(?:\s+(?:and|[A-Z][a-z]+)|\s+et\s+al\.?)\s*"
    r"(?:\(?[12]\d{3}(?:\s*,\s*[12]\d{3})*\)?"
    r"|\((?:[12]\d{3}(?:\s*,\s*[12]\d{3})+|[12]\d{3})\)))"
)
_DOI_RE = re.compile(r"\b10\.\d{4,9}/[^\s\"'<>\]\)]+", re.IGNORECASE)
_RAW_AUTHOR_YEAR_RES = (
    re.compile(r"([A-Z][a-z]{1,25})\s+et\s+al\.?,?\s*\(?((?:19|20)\d{2})\)?"),
    re.compile(r"\(([A-Z][a-z]{1,25})(?:\s*(?:&|and)\s*[A-Z][a-z]{1,25})?,\s*((?:19|20)\d{2})\)"),
    re.compile(r"([A-Z][a-z]{1,25})\s+(?:&|and)\s+[A-Z][a-z]{1,25}\s*\(((?:19|20)\d{2})\)"),
)


def _normalize_doi(doi: str) -> str:
    return re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi.strip().lower()).rstrip(".,;)]}'\"")


def _load_graph():
    if GRAPH_PATH.exists():
        return json.loads(GRAPH_PATH.read_text())
    return {"version": 1, "papers": {}, "statistics": {}}


def _save_graph(graph):
    papers = graph.get("papers", {})
    total = sum(len(p.get("cites", [])) for p in papers.values())
    with_citations = sum(bool(p.get("cites")) for p in papers.values())
    graph.setdefault("statistics", {}).update({
        "total_papers": len(papers),
        "papers_with_citations": with_citations,
        "papers_cited": sum(bool(p.get("cited_by")) for p in papers.values()),
        "total_edges": total,
        "avg_citations_per_paper": round(total / with_citations, 1) if with_citations else 0.0,
    })
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=GRAPH_PATH.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(graph, handle, indent=2)
        os.replace(temporary, GRAPH_PATH)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _load_index():
    if not INDEX_PATH.is_file():
        raise FileNotFoundError("Paper metadata database is missing; build the local paper metadata index first")
    connection = sqlite3.connect(INDEX_PATH.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        connection.row_factory = sqlite3.Row
        rows = connection.execute("SELECT slug, title, first_author, year, doi FROM paper_metadata").fetchall()
        if not rows:
            raise ValueError("Paper metadata index is empty; populate it before updating citations")
        return {"index": {row["slug"]: {**dict(row), "stem": row["slug"]} for row in rows}}
    finally:
        connection.close()


def _extract_refs_section(text: str) -> str | None:
    m = re.search(r"(?:^|\n)#{1,3}\s*Key References.*?\n", text)
    if not m:
        return None
    rest = text[m.end():]
    for pat in [r"\n#{1,3}\s+", r"\n---\s*\n", r"\*\*Source PDF:"]:
        em = re.search(pat, rest)
        if em:
            rest = rest[:em.start()]
    return rest.strip()


def _parse_citations(section: str) -> list[dict]:
    results = []
    for line in section.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        line = re.sub(r"^\d+[.)]\s*", "", line).lstrip("-•* ")
        if not line:
            continue
        am = re.match(r"([A-Z][a-z]+)", line)
        first_author = am.group(1) if am else "Unknown"
        years = sorted({int(y) for y in re.findall(r"[12]\d{3}", line[:80]) if 1900 <= int(y) <= 2030})
        doi_m = re.search(r"(10\.\d{4,9}/[^\s,)\"'\]]+)", line)
        doi = doi_m.group(1) if doi_m else None
        desc = line.split("—", 1)[1].strip()[:200] if "—" in line else ""
        results.append({"first_author": first_author, "years": years, "doi": doi, "raw": line[:300], "description": desc})
    return results


def _match_citation(cite: dict, index: dict) -> dict | None:
    """Match a citation against the paper index. Returns matched paper data or None."""
    papers = index.get("index", {})

    # Tier 1: DOI exact
    doi = cite.get("doi")
    if doi and doi != "null":
        for stem, paper in papers.items():
            if paper.get("doi") == doi:
                return paper

    # Build author+year index
    author = (cite.get("first_author") or "").lower()
    years = cite.get("years", [])
    if not author or not years:
        return None

    candidates = []
    for stem, paper in papers.items():
        pa = (paper.get("first_author") or "").lower().strip()
        py = paper.get("year")
        if pa == author and py in years:
            candidates.append(paper)

    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        return None

    # Disambiguate by title overlap
    raw_title = re.split(r"—|-", cite.get("raw", ""))[0]
    raw_tokens = set(re.sub(r"[^\w\s]", " ", raw_title.lower()).split())
    stopwords = {"the","a","an","of","in","on","for","and","to","with","by","at","from"}
    raw_tokens -= stopwords

    best, best_score = None, 0.0
    for cand in candidates:
        cand_tokens = set(cand.get("title_tokens", []))
        if not cand_tokens:
            cand_tokens = set(re.sub(r"[^\w\s]", " ", (cand.get("title") or "").lower()).split())
            cand_tokens -= stopwords
        overlap = len(raw_tokens & cand_tokens) / max(1, len(raw_tokens | cand_tokens))
        if overlap > best_score:
            best, best_score = cand, overlap
    return best if best_score > 0.3 else None


def hook_new_paper(stem: str) -> dict:
    """Process a single new paper and update the citation graph.

    Returns: {"stem": str, "outgoing": int, "incoming_updated": int, "errors": list}
    """
    paper_file = None
    for subdir in ["sources/uncategorized", "sources", "entities", "concepts"]:
        candidate = WIKI_DIR / subdir / f"{stem}.md"
        if candidate.exists():
            paper_file = candidate
            break

    if not paper_file:
        return {"stem": stem, "outgoing": 0, "incoming_updated": 0, "errors": [f"file not found for {stem}"]}

    text = paper_file.read_text(encoding="utf-8", errors="replace")
    section = _extract_refs_section(text)
    if not section:
        return {"stem": stem, "outgoing": 0, "incoming_updated": 0, "errors": ["no Key References section"]}

    citations = _parse_citations(section)
    try:
        index = _load_index()
    except (OSError, sqlite3.Error, ValueError) as exc:
        return {"stem": stem, "outgoing": 0, "incoming_updated": 0, "errors": [str(exc)]}
    graph = _load_graph()
    papers = graph.setdefault("papers", {})

    # Ensure this paper is in the graph
    papers.setdefault(stem, {"cites": [], "cited_by": []})

    outgoing = 0
    incoming_updated = 0
    errors = []

    for cite in citations:
        matched = _match_citation(cite, index)
        if not matched:
            continue

        target_stem = matched.get("stem")
        if not target_stem or target_stem == stem:
            continue

        # Check for duplicates (idempotent)
        existing_targets = {c["target"] for c in papers[stem]["cites"]}
        if target_stem in existing_targets:
            continue

        papers[stem]["cites"].append({"target": target_stem, "confidence": 0.8, "tier": 2})
        outgoing += 1

        # Update reverse edge
        papers.setdefault(target_stem, {"cites": [], "cited_by": []})
        existing_sources = {c["source"] for c in papers[target_stem]["cited_by"]}
        if stem not in existing_sources:
            papers[target_stem]["cited_by"].append({"source": stem, "confidence": 0.8, "tier": 2})
            incoming_updated += 1

    _save_graph(graph)
    return {"stem": stem, "outgoing": outgoing, "incoming_updated": incoming_updated, "errors": errors}


def refresh_from_raw_corpus(raw_papers_dir: Path | None = None) -> dict:
    raw_papers_dir = Path(raw_papers_dir) if raw_papers_dir is not None else WIKI_DIR.parent / "raw" / "papers"
    index = _load_index()["index"]
    graph = _load_graph()
    papers = graph.setdefault("papers", {})
    initial_papers = len(papers)
    doi_stems = defaultdict(set)
    author_year_stems = defaultdict(set)
    for stem, paper in index.items():
        doi = _normalize_doi(str(paper.get("doi") or ""))
        if doi:
            doi_stems[doi].add(stem)
        author = str(paper.get("first_author") or "").strip().lower()
        try:
            year = int(paper.get("year"))
        except (TypeError, ValueError):
            continue
        if len(author) >= 2 and author not in {"paper", "unknown"}:
            author_year_stems[(author, year)].add(stem)
    doi_to_stem = {doi: next(iter(stems)) for doi, stems in doi_stems.items() if len(stems) == 1}
    author_year_to_stem = {key: next(iter(stems)) for key, stems in author_year_stems.items() if len(stems) == 1}

    scanned = new_edges = 0
    for md_path in sorted(raw_papers_dir.rglob("*.md")):
        if (_is_excluded_path(md_path) or
                any(".pre-agent" in part.lower() for part in md_path.relative_to(raw_papers_dir).parts) or
                not md_path.is_file()):
            continue
        text = md_path.read_text(encoding="utf-8", errors="replace")
        stem = md_path.stem
        paper = papers.setdefault(stem, {"cites": [], "cited_by": []})
        existing = {edge["target"] for edge in paper.setdefault("cites", [])}
        paper.setdefault("cited_by", [])
        own_doi = _normalize_doi(str(_parse_frontmatter(text).get("doi") or index.get(stem, {}).get("doi") or ""))
        matches = []
        for found in _DOI_RE.findall(text):
            doi = _normalize_doi(found)
            target = doi_to_stem.get(doi)
            if target and doi != own_doi:
                matches.append((target, 0.95, 1))
        for pattern in _RAW_AUTHOR_YEAR_RES:
            for author, year in pattern.findall(text):
                target = author_year_to_stem.get((author.lower(), int(year)))
                if target:
                    matches.append((target, 0.75, 2))
        for target, confidence, tier in matches:
            if target == stem or target in existing:
                continue
            paper["cites"].append({"target": target, "confidence": confidence, "tier": tier})
            existing.add(target)
            cited = papers.setdefault(target, {"cites": [], "cited_by": []})
            incoming = cited.setdefault("cited_by", [])
            if not any(edge["source"] == stem for edge in incoming):
                incoming.append({"source": stem, "confidence": confidence, "tier": tier})
            new_edges += 1
        scanned += 1
    graph["built_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _save_graph(graph)
    return {
        "papers_scanned": scanned,
        "total_papers": len(papers),
        "new_papers": len(papers) - initial_papers,
        "new_edges": new_edges,
        "total_edges": sum(len(paper.get("cites", [])) for paper in papers.values()),
    }


def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <paper_stem> [paper_stem2 ...]")
        sys.exit(1)

    if sys.argv[1:] == ["--refresh-raw"]:
        print(json.dumps(refresh_from_raw_corpus(), indent=2))
        return 0
    stems = sys.argv[1:]
    failed = False
    for stem in stems:
        result = hook_new_paper(stem)
        print(f"  {stem}: +{result['outgoing']} outgoing, +{result['incoming_updated']} incoming updates")
        if result["errors"]:
            failed = True
            print(f"    errors: {result['errors']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
