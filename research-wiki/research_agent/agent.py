"""Deterministic local retrieval and citation-graph queries for the research wiki."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from research_agent import wiki_tools  # noqa: E402
from research_retrieval import UnsupportedSQLiteVersion, require_passage_sqlite  # noqa: E402


def _path_exists(canon: str) -> bool:
    """True when a canonical ``<kind>/….md`` path exists under the wiki root."""
    try:
        return wiki_tools._safe_path(canon).is_file()
    except Exception:  # noqa: BLE001
        return False


def _slug(query: str) -> str:
    keep = re.sub(r"[^a-z0-9]+", "-", query.lower()).strip("-")
    return keep[:60] or "query"


def _save_session(slug: str, transcript: list[dict], answer: str) -> Path:
    parent = HERE / "output"
    parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f"{int(time.time())}-{slug}-", dir=parent))
    (out / "transcript.json").write_text(json.dumps(transcript, indent=2, default=str))
    (out / "answer.md").write_text(answer)
    return out


def _deterministic_hit_list(
    query: str,
    top_k: int = 8,
    mode: str = "hybrid",
    gathered_hits: list[dict] | None = None,
    reason: str = "deterministic local retrieval",
) -> str:
    hits: list[dict] = []
    seen: set[tuple[str | None, str | None]] = set()

    if gathered_hits:
        for h in gathered_hits:
            if not isinstance(h, dict):
                continue
            key = (h.get("path"), h.get("title"))
            if key not in seen and (h.get("path") or h.get("title")):
                seen.add(key)
                hits.append(h)

    if not hits:
        fresh_hits = wiki_tools.wiki_search(query, top_k=top_k, mode=mode)
        for h in fresh_hits:
            key = (h.get("path"), h.get("title"))
            if key not in seen:
                seen.add(key)
                hits.append(h)

    lines = [
        f"# Results for: {query}\n",
        f"Mode: {mode} ({reason})\n",
    ]

    display_hits = hits[:top_k] if top_k else hits
    if not display_hits:
        lines.append("No results found in wiki corpus.\n")
        return "\n".join(lines)

    for rank, h in enumerate(display_hits, start=1):
        title = h.get("title") or "Untitled Document"
        doc_type = h.get("doc_type", "doc")
        score = h.get("score", 0.0)
        quality = h.get("evidence_quality")
        q_flags = [
            f for f in (h.get("quality_flags") or ())
            if str(f).startswith("extraction_")
        ]
        warning = h.get("extraction_warning") or ""
        path = h.get("path")
        lines_info = h.get("lines")
        snippet = (h.get("snippet") or "").strip()

        lines.append(f"## {rank}. {title}")
        meta = f"   [{doc_type}] score={score}"
        if quality is not None:
            meta += f" quality={quality}"
        if q_flags:
            meta += f" flags={','.join(str(f) for f in q_flags)}"
        lines.append(meta)
        if path:
            lines.append(f"   path: {path}" + (f" ({lines_info})" if lines_info else ""))
        if warning:
            lines.append(f"   warning: {warning}")
        elif h.get("extraction_flagged_pages"):
            pdf_note = f" [PDF: {h['extraction_pdf_path']}]" if h.get("extraction_pdf_path") else ""
            lines.append(f"   warning: flagged pages {h['extraction_flagged_pages']}{pdf_note}")
        if snippet:
            lines.append(f"   {snippet}")
        lines.append("")

    return "\n".join(lines)


def _tools_only_listing(query: str, top_k: int, mode: str) -> str:
    return _deterministic_hit_list(query, top_k=top_k, mode=mode, reason="deterministic local retrieval")


def run(query: str, *, top_k: int = 8, mode: str = "hybrid", max_turns: int = 10,
        use_llm: bool = False, quiet: bool = False) -> str:
    if top_k <= 0 or max_turns <= 0:
        raise ValueError("top_k and max_turns must be greater than zero")
    if use_llm:
        raise ValueError("Remote LLM mode has been removed from research_agent; retrieval is local-only")
    if not quiet:
        stats = wiki_tools.wiki_stats()
        print(f"Wiki: {stats['pages']}")
        print(f"Query: {query!r}\n")
    answer = _deterministic_hit_list(query, top_k=top_k, mode=mode, reason="deterministic local retrieval")
    out = _save_session(_slug(query), [{"query": query, "mode": mode, "top_k": top_k}], answer)
    if not quiet:
        print(answer)
        print(f"\nsession: {out}")
    return answer


def run_citation_tool(action: str, targets: list[str], *, top_k: int = 8, max_depth: int = 3) -> dict:
    if action == "cites":
        results = wiki_tools.papers_i_cite(targets[0])
    elif action == "cited_by":
        results = wiki_tools.papers_citing(targets[0])
    elif action == "related":
        results = wiki_tools.related_papers(targets[0], max=top_k)
    elif action == "chain":
        results = wiki_tools.citation_chain(targets[0], targets[1], max_depth=max_depth)
    else:
        raise ValueError(f"Unknown citation action: {action}")
    return {"action": action, "targets": targets, "results": results}


def _format_citation_output(payload: dict) -> str:
    action, targets, results = payload["action"], payload["targets"], payload["results"]
    entries = (results.get("path") or []) if action == "chain" else results
    lines = [
        f"# Citation graph: {action}",
        f"Targets: {', '.join(targets)}",
        f"Count: {len(entries)}",
    ]
    if action == "chain":
        lines.append(f"Path: {' -> '.join(entries)}" if entries else f"Error: {results['error']}")
    else:
        lines.extend(f"- {', '.join(f'{key}: {value}' for key, value in entry.items())}" for entry in entries)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="research_agent", description="Query-retrieval agent for the research-wiki")
    p.add_argument("query", nargs="?", default=None, help="Research query in natural language")
    citation = p.add_mutually_exclusive_group()
    citation.add_argument("--cites", metavar="PAPER")
    citation.add_argument("--cited-by", metavar="PAPER")
    citation.add_argument("--related", metavar="PAPER")
    citation.add_argument("--chain", nargs=2, metavar=("PAPER_A", "PAPER_B"))
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--max-depth", type=int, default=3)
    p.add_argument("--json", action="store_true")
    p.add_argument("--mode", default="hybrid", choices=("summary", "hybrid", "evidence"))
    p.add_argument("--turns", type=int, default=10, help="deprecated no-op kept for backward compatibility; retrieval is always local-only")
    p.add_argument("--no-llm", action="store_true", help="deprecated no-op kept for backward compatibility; retrieval is always local-only")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    if args.top_k <= 0 or args.turns <= 0:
        p.error("--top-k and --turns must be greater than zero")
    if args.max_depth <= 0:
        p.error("--max-depth must be greater than zero")
    for action in ("cites", "cited_by", "related", "chain"):
        target = getattr(args, action)
        if target is not None:
            if args.query is not None:
                p.error("cannot combine positional query with citation-graph flags")
            targets = target if action == "chain" else [target]
            payload = run_citation_tool(action, targets, top_k=args.top_k, max_depth=args.max_depth)
            print(json.dumps(payload, indent=2, ensure_ascii=False) if args.json else _format_citation_output(payload))
            return 0
    if not args.query:
        p.error("query is required unless a citation-graph flag (--cites/--cited-by/--related/--chain) is given")
    try:
        require_passage_sqlite()
    except UnsupportedSQLiteVersion as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.quiet:
        with contextlib.redirect_stdout(io.StringIO()):
            answer = run(query=args.query, top_k=args.top_k, mode=args.mode,
                         max_turns=args.turns, use_llm=False, quiet=True)
        print(answer)
    else:
        run(query=args.query, top_k=args.top_k, mode=args.mode,
            max_turns=args.turns, use_llm=False, quiet=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
