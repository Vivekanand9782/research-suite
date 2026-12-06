#!/usr/bin/env python3
"""Local evidence retrieval CLI for the Antigravity Research Wiki and raw papers."""

from __future__ import annotations

import argparse
import contextlib
import json
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE_ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from rag_engine import CitationBackfillResult, ClaimVerificationResult, RAGEngine
from research_retrieval import UnsupportedSQLiteVersion


def print_banner():
    print("=" * 70)
    print("🔬 ANTIGRAVITY RAG KNOWLEDGE BASE — EVIDENCE QUERY ENGINE")
    print("   Mode: Local SQLite FTS5/BM25 (Direct Cognitive Execution)")
    print("=" * 70)


def print_evidence_drawer(hits: list[dict]):
    print("\n" + "-" * 70)
    print(f"🔍 RETRIEVED EVIDENCE SOURCES ({len(hits)} distinct passages from {len(set(h['path'] for h in hits))} sources):")
    print("-" * 70)
    for h in hits:
        line_info = f" (lines {h['lines']})" if h.get("lines") else ""
        doi_info = f" | DOI: {h.get('doi') or '[NOT REPORTED]'}"
        score_str = f"{h['score']:.2f}" if isinstance(h.get('score'), (int, float)) else str(h.get('score', ''))
        print(f"[{h['rank']}] {h['title']}")
        print(f"    Path: {h['path']}{line_info} | Section: {h['section']}{doi_info} | Score: {score_str}")
        if h.get("extraction_warning"):
            print(f"    Warning: {h['extraction_warning']}")
        elif h.get("extraction_flagged_pages"):
            pdf_note = f" | PDF: {h['extraction_pdf_path']}" if h.get("extraction_pdf_path") else ""
            print(f"    Warning: flagged PDF pages {h['extraction_flagged_pages']}{pdf_note}")
        snippet_text = h.get("snippet", "")
        if len(snippet_text) > 300:
            snippet_text = snippet_text[:300] + "..."
        print(f"    Snippet: {snippet_text}\n")


def print_verification_report(res: ClaimVerificationResult):
    print("=" * 70)
    print("🔬 ANTIGRAVITY CLAIM VERIFICATION AUDIT")
    print("=" * 70)
    print(f"CLAIM: {res.claim!r}\n")
    print(f"VERDICT:          {res.verdict} (Confidence: {res.confidence:.2f})")
    if res.primary_source:
        print(f"PRIMARY SOURCE:   {res.primary_source}")
    if res.path:
        lines_info = f" (lines {res.line_start}-{res.line_end})" if res.line_start and res.line_end else ""
        print(f"PATH:             {res.path}{lines_info}")
    if res.section:
        print(f"SECTION:          {res.section}")
    if res.evidence_snippet:
        print("EVIDENCE SNIPPET:")
        for line in res.evidence_snippet.splitlines()[:8]:
            print(f"  {line}")
    if res.reason:
        print(f"REASON:           {res.reason}")
    if getattr(res, "extraction_warning", ""):
        print(f"WARNING:          {res.extraction_warning}")
    print(f"\nPERFORMANCE:      Total: {res.total_ms:.1f}ms (Retrieval: {res.retrieval_ms:.1f}ms, Audit: {res.verification_ms:.1f}ms)")
    print("=" * 70)


def print_backfill_report(res: CitationBackfillResult):
    print("=" * 70)
    print("📚 ANTIGRAVITY CITATION BACKFILL")
    print("=" * 70)
    print(f"STATEMENT: {res.statement!r}\n")
    if res.markdown_citation:
        print(f"MARKDOWN CITATION: {res.markdown_citation}")
    if res.doi:
        print(f"DOI:               {res.doi}")
    if res.title:
        print(f"PAPER TITLE:       {res.title}")
    if res.authors:
        print(f"AUTHORS:           {res.authors}")
    if res.year:
        print(f"YEAR:              {res.year}")
    if res.path:
        lines_info = f" (lines {res.lines})" if res.lines else ""
        print(f"SOURCE PATH:       {res.path}{lines_info}")
    if res.section:
        print(f"SECTION:          {res.section}")
    if getattr(res, "extraction_warning", ""):
        print(f"WARNING:          {res.extraction_warning}")
    if res.excerpt:
        print("SUPPORTING EXCERPT:")
        for line in res.excerpt.splitlines()[:8]:
            print(f"  {line}")
    print(f"\nPERFORMANCE:       Total: {res.total_ms:.1f}ms")
    print("=" * 70)


def interactive_loop(engine: RAGEngine, top_k: int | None = 10):
    current_top_k = top_k
    show_evidence = True
    print_banner()
    print("Type your question and press Enter. Type 'exit', 'quit', or 'q' to stop.")
    print("Commands: /verify <claim>, /backfill <statement>, /evidence, /topk <n>\n")
    while True:
        try:
            user_input = input("\n🔎 Ask KB > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break
        if user_input.startswith(("/verify", ":verify")):
            parts = user_input.split(maxsplit=1)
            print_verification_report(engine.verify_claim(parts[1] if len(parts) > 1 else ""))
            continue
        if user_input.startswith(("/backfill", ":backfill")):
            parts = user_input.split(maxsplit=1)
            print_backfill_report(engine.backfill_citation(parts[1] if len(parts) > 1 else ""))
            continue
        if user_input.startswith("/evidence"):
            show_evidence = not show_evidence
            print(f"Evidence view: {'ENABLED' if show_evidence else 'DISABLED'}")
            continue
        if user_input.startswith("/topk"):
            parts = user_input.split()
            if len(parts) > 1 and parts[1].isdigit() and int(parts[1]) > 0:
                current_top_k = int(parts[1])
                print(f"Top-K set to: {current_top_k}")
            else:
                print("Usage: /topk <number>")
            continue
        print("\n" + "=" * 70)
        print(f"QUERY: {user_input}")
        print(f"RETRIEVAL: evidence | TOP-K: {'adaptive' if current_top_k is None else current_top_k}")
        print("=" * 70 + "\n")
        res = engine.query(user_input, top_k=current_top_k, mode="evidence")
        print(f"Retrieved {len(res.hits)} evidence passages in {res.retrieval_ms:.1f}ms.")
        if show_evidence:
            print_evidence_drawer(res.hits)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Query the Antigravity Research Wiki & Raw Papers (local evidence)"
    )
    parser.add_argument("query", nargs="*", help="Research query in natural language")
    parser.add_argument("--verify", type=str, default=None, metavar="CLAIM",
                        help="Audit claim against local corpus (SUPPORTED/CONTRADICTED/NOT_FOUND) in <1s")
    parser.add_argument("--backfill", type=str, default=None, metavar="STATEMENT",
                        help="Identify primary citation key, DOI, Markdown link, and excerpt for a statement")
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    parser.add_argument("-i", "--interactive", action="store_true", help="Launch interactive evidence shell")
    parser.add_argument("--mode", default="evidence", choices=("evidence",), help="Retrieval mode (default: evidence)")
    parser.add_argument("--top-k", type=int, default=None, help="Number of evidence chunks to retrieve (default: 10; explicit value always wins over --adaptive-k)")
    parser.add_argument("--adaptive-k", action="store_true", help="Intent-adaptive retrieval depth (survey 15 / paper deep-dive 12 / mechanistic 10 / general 8) with RRF tail truncation")
    parser.add_argument("--gemma", action="store_true", help="Local Gemma source discovery and passage ranking; returns evidence for the coding agent")
    parser.add_argument("--build-embeddings", action="store_true", help="Build or refresh the local Gemma source index, then exit")
    parser.add_argument("--show-evidence", action="store_true", help="Print raw retrieved evidence snippets")
    parser.add_argument("--save", type=str, default=None, help="Optional path to save evidence markdown")
    parser.add_argument("--wiki-dir", type=Path, default=None, help="Wiki directory to query (default: repository wiki/)")
    args = parser.parse_args(argv)
    if args.gemma or args.build_embeddings:
        if args.interactive or args.verify is not None or args.backfill is not None:
            parser.error("Gemma options are non-interactive and evidence-only; no answer model or API is used")
        if args.gemma and not args.build_embeddings and not args.query:
            parser.error("--gemma requires a question; use --build-embeddings for index preparation")
    if args.top_k is not None:
        resolved_top_k: int | None = args.top_k
    elif args.adaptive_k:
        resolved_top_k = None
    else:
        resolved_top_k = 10
    top_k_label = "adaptive" if resolved_top_k is None else str(resolved_top_k)
    engine_kwargs = {"wiki_folder": args.wiki_dir} if args.wiki_dir is not None else {}
    try:
        engine = RAGEngine(gemma=True, **engine_kwargs) if args.gemma else RAGEngine(**engine_kwargs)
    except UnsupportedSQLiteVersion as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.build_embeddings:
        from gemma_retrieval import GemmaError
        try:
            with contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext():
                count = engine.build_embeddings(progress=lambda message: print(message, file=sys.stderr))
        except (GemmaError, OSError, ValueError, sqlite3.Error) as exc:
            print(f"Gemma index build failed: {exc}", file=sys.stderr)
            return 1
        print(json.dumps({"sources": count, "embedding_model": "google/embeddinggemma-2", "evidence_only": True})
              if args.json else f"Gemma index ready: {count} source representations. No answer model used.")
        return 0

    if args.verify is not None:
        claim_str = args.verify if args.verify else (" ".join(args.query) if args.query else "")
        res = engine.verify_claim(claim_str)
        if args.json:
            print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        else:
            print_verification_report(res)
        return 0

    if args.backfill is not None:
        stmt_str = args.backfill if args.backfill else (" ".join(args.query) if args.query else "")
        res = engine.backfill_citation(stmt_str)
        if args.json:
            print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        else:
            print_backfill_report(res)
        return 0

    if args.interactive or not args.query:
        interactive_loop(engine, top_k=resolved_top_k)
        return 0

    query_str = " ".join(args.query)
    if not args.json:
        print_banner()
        print(f"\nQUERY: {query_str}")
        method = "lexical + local Gemma" if args.gemma else "Direct Cognitive Execution"
        print(f"RETRIEVAL: evidence ({method}) | TOP-K: {top_k_label}\n")
    try:
        with contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext():
            res = engine.query(query_str, top_k=resolved_top_k, mode="evidence")
    except (RuntimeError, ValueError, sqlite3.Error) as exc:
        if not args.gemma:
            raise
        print(f"Gemma retrieval failed: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps({"query": query_str, "evidence_only": True,
                          "retrieval": "lexical+gemma" if args.gemma else "lexical",
                          "intent": res.intent, "retrieval_ms": res.retrieval_ms,
                          "hits": res.hits}, ensure_ascii=False, indent=2))
    else:
        print(f"Retrieved {len(res.hits)} evidence passages in {res.retrieval_ms:.1f}ms.")
        print_evidence_drawer(res.hits)

    if args.save:
        save_path = Path(args.save)
        if not save_path.is_absolute():
            save_path = WORKSPACE_ROOT / save_path
        save_path.parent.mkdir(parents=True, exist_ok=True)
        md_lines = [
            f"# Evidence Retrieval: {query_str}\n",
            f"- **Query:** {query_str}",
            f"- **Passages Retrieved:** {len(res.hits)}",
            f"- **Mode:** Local SQLite FTS5/BM25 Evidence Retrieval\n",
            "## Retrieved Evidence Passages\n",
        ]
        for h in res.hits:
            line_info = f" (lines {h['lines']})" if h.get("lines") else ""
            score_str = f"{h['score']:.2f}" if isinstance(h.get('score'), (int, float)) else str(h.get('score', ''))
            doi_str = h.get('doi') or '[NOT REPORTED]'
            md_lines.append(f"### [{h.get('rank', 0)}] {h.get('title', '')}")
            md_lines.append(f"- **Path:** `{h.get('path', '')}`{line_info}")
            md_lines.append(f"- **Section:** {h.get('section', '')}")
            md_lines.append(f"- **DOI:** {doi_str}")
            md_lines.append(f"- **Score:** {score_str}\n")
            if h.get("extraction_warning"):
                md_lines.append(f"- **Extraction Warning:** {h['extraction_warning']}")
            if h.get("extraction_pdf_path"):
                md_lines.append(f"- **Source PDF:** `{h['extraction_pdf_path']}`")
            if h.get("extraction_warning") or h.get("extraction_pdf_path"):
                md_lines.append("")
            md_lines.append("```markdown")
            md_lines.append(h.get("snippet", "").strip())
            md_lines.append("```\n")
        save_path.write_text("\n".join(md_lines), encoding="utf-8")
        print(f"\n💾 Saved response to: {save_path}", file=sys.stderr if args.json else sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
