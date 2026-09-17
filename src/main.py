import sys
import os
import argparse
from contextlib import ExitStack
from pathlib import Path

# Boost process file descriptor limit (ulimit -n) to prevent Errno 24 (Too many open files)
try:
    import resource
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = min(10240, hard if hard > 0 else 10240)
    if soft < target:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
except Exception:
    pass

# Suppress annoying gRPC fork warnings when using Playwright
os.environ["GRPC_ENABLE_FORK_SUPPORT"] = "False"

# Add current directory to path so we can import modules
sys.path.append(os.path.dirname(__file__))

import enricher
import parser as paper_parser
import generate_seeds
import config
import title_ranker
import atexit

def _flush_stdin():
    """Flush any unread input from the terminal to prevent pasted text leaking into the shell."""
    try:
        if sys.stdin and not sys.stdin.closed and sys.stdin.isatty():
            import termios
            termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    except Exception:
        try:
            import select
            while sys.stdin and not sys.stdin.closed and sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
                sys.stdin.readline()
        except Exception:
            pass

atexit.register(_flush_stdin)


def _read_interactive_keywords() -> str:
    """Read keywords interactively, absorbing pasted multi-line text gracefully."""
    try:
        first = input("\nEnter your initial keywords (or paste topic outline): ").strip()
    except (EOFError, KeyboardInterrupt):
        return ""
    lines = [first] if first else []
    try:
        import select
        while sys.stdin and not sys.stdin.closed and sys.stdin.isatty() and select.select([sys.stdin], [], [], 0.05)[0]:
            extra = sys.stdin.readline()
            if not extra:
                break
            extra_clean = extra.strip()
            if extra_clean:
                lines.append(extra_clean)
    except Exception:
        pass
    return " ".join(lines).strip()



def _require_download_result(result):
    """Accept complete/partial acquisition, reject invalid or software-error runs."""
    if result is None:
        raise RuntimeError("PDF acquisition did not produce a result")
    if int(result.get("errors", 0)) > 0:
        raise RuntimeError(
            f"PDF acquisition reported {int(result.get('errors', 0))} software error(s)"
        )
    return result

def _consolidate_pdfs(src_dir, dest_dir):
    """Atomically merge a run's PDFs and state into the central store."""
    import hashlib
    import json
    import shutil
    import tempfile

    source_dir = Path(src_dir).resolve()
    destination_dir = Path(dest_dir).resolve()
    if not source_dir.exists():
        return {"moved": 0, "deduplicated": 0}
    destination_dir.mkdir(parents=True, exist_ok=True)
    if source_dir == destination_dir:
        print("[*] Source and destination PDF directories are identical.")
        return {"moved": 0, "deduplicated": 0}

    def _hash(path):
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _load_manifest(path):
        if not path.exists():
            return {"version": 2, "papers": {}}
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError) as exc:
            raise OSError(f"Unreadable download manifest: {path}") from exc
        if not isinstance(loaded, dict) or not isinstance(
            loaded.get("papers"), dict
        ):
            raise OSError(f"Invalid download manifest schema: {path}")
        loaded["version"] = 2
        return loaded

    def _atomic_write_workbook(dataframe, workbook_path):
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=workbook_path.parent,
                prefix=f".{workbook_path.stem}.",
                suffix=".xlsx",
                delete=False,
            ) as handle:
                temporary = Path(handle.name)
            with _pd.ExcelWriter(temporary, engine="openpyxl") as writer:
                dataframe.to_excel(writer, index=False)
            os.replace(temporary, workbook_path)
            temporary = None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    source_manifest_path = source_dir / "download_manifest.json"
    destination_manifest_path = destination_dir / "download_manifest.json"
    workbook_path = Path(config.SOURCE_TITLES_WORKBOOK).expanduser().resolve()
    lock_paths = sorted(
        {
            source_dir / ".download_manifest.lock",
            destination_dir / ".download_manifest.lock",
            destination_dir / ".paper_agent_store.lock",
            workbook_path.with_name(".source_titles.xlsx.lock"),
        },
        key=lambda item: str(item),
    )

    print(
        f"\n[*] Consolidating downloaded PDFs from '{source_dir}' "
        f"to '{destination_dir}'..."
    )
    with ExitStack() as stack:
        for lock_path in lock_paths:
            stack.enter_context(paper_parser._exclusive_file_lock(lock_path))

        source_manifest = (
            _load_manifest(source_manifest_path)
            if source_manifest_path.exists()
            else None
        )
        destination_manifest = _load_manifest(destination_manifest_path)
        workbook = None
        if workbook_path.exists():
            import pandas as _pd
            try:
                workbook = _pd.read_excel(workbook_path)
            except Exception as exc:
                raise OSError(
                    f"Unreadable source workbook: {workbook_path}"
                ) from exc

        moved_count = 0
        duplicate_count = 0
        path_updates = {}
        for source_path in sorted(source_dir.glob("*.pdf")):
            desired_path = destination_dir / source_path.name
            source_hash = _hash(source_path)
            target_path = desired_path
            if target_path.exists():
                if _hash(target_path) == source_hash:
                    old_path = str(source_path)
                    source_path.unlink()
                    path_updates[old_path] = str(target_path)
                    duplicate_count += 1
                    continue
                target_path = destination_dir / (
                    f"{source_path.stem}-{source_hash[:8]}{source_path.suffix}"
                )
                counter = 2
                while target_path.exists():
                    if _hash(target_path) == source_hash:
                        old_path = str(source_path)
                        source_path.unlink()
                        path_updates[old_path] = str(target_path)
                        duplicate_count += 1
                        break
                    target_path = destination_dir / (
                        f"{source_path.stem}-{source_hash[:8]}-{counter}"
                        f"{source_path.suffix}"
                    )
                    counter += 1
                if not source_path.exists():
                    continue

            old_path = str(source_path)
            shutil.move(str(source_path), str(target_path))
            path_updates[old_path] = str(target_path)
            moved_count += 1

        if source_manifest is not None:
            for record in source_manifest["papers"].values():
                old_path = str(Path(str(record.get("path") or "")).resolve())
                if old_path in path_updates:
                    record["path"] = path_updates[old_path]
            paper_parser._atomic_write_json(
                source_manifest_path, source_manifest
            )
            destination_manifest["papers"].update(source_manifest["papers"])
            paper_parser._atomic_write_json(
                destination_manifest_path, destination_manifest
            )

        if path_updates and workbook is not None and "Local PDF" in workbook.columns:
            workbook["Local PDF"] = workbook["Local PDF"].map(
                lambda value: path_updates.get(
                    str(Path(value).resolve()), value
                )
                if isinstance(value, str) and value
                else value
            )
            _atomic_write_workbook(workbook, workbook_path)

    print(
        f"[+] Consolidated {moved_count} PDFs; "
        f"deduplicated {duplicate_count} identical files in '{destination_dir}'."
    )
    return {"moved": moved_count, "deduplicated": duplicate_count}

def main():
    cli_parser = argparse.ArgumentParser(description="Paper Agent: Automate Bibliography Parsing and Downloading")
    subparsers = cli_parser.add_subparsers(dest="command", help="Available commands")

    # Enrich Command
    enrich_parser = subparsers.add_parser("enrich", help="Parse bibliography and enrich metadata into Markdown")
    enrich_parser.add_argument("file", help="Path to bibliography file (.bib, .md)")
    enrich_parser.add_argument("--output", help="Output Markdown path", default="")
    enrich_parser.add_argument("--email", help="Email for API politeness", default=config.DEFAULT_EMAIL)
    enrich_parser.add_argument("--workers", type=int, help="Number of parallel enrichment workers", default=config.DEFAULT_WORKERS)

    # Download Command
    download_parser = subparsers.add_parser("download", help="Download PDFs from an enriched Markdown file")
    download_parser.add_argument("file", help="Path to the enriched Markdown file (.md)")
    download_parser.add_argument("--output-dir", help="Output directory for downloaded PDFs", default=None)
    download_parser.add_argument("--workers", type=int, help="Number of parallel download workers", default=config.DEFAULT_WORKERS)
    download_parser.add_argument(
        "--hybrid-keywords",
        help="Expected originating scrape-hybrid query for sidecar-bound batch reuse",
        default=None,
    )
    download_parser.add_argument(
        "--hybrid-min-threshold",
        type=int,
        choices=range(60, 101),
        help="Minimum configured hybrid threshold for sidecar-bound batch reuse",
        default=None,
    )

    # Scrape-Hybrid Command (TWO-STAGE HYBRID DISCOVERY)
    scrape_hybrid_parser = subparsers.add_parser("scrape-hybrid",
        help="Hybrid discovery: AI queries -> Semantic Scholar search -> AI rank -> Inciteful expand -> AI rank final -> PDFs")
    scrape_hybrid_parser.add_argument("keywords", nargs="?",
        help="Initial research keywords (e.g., 'agriculture machine learning'). If omitted, you'll be prompted.")
    scrape_hybrid_parser.add_argument("--output-dir", default="pipeline_output/hybrid_discovery",
        help="Directory for output files (default: pipeline_output/hybrid_discovery)")
    scrape_hybrid_parser.add_argument(
        "--stage1-threshold", type=int, choices=range(0, 101), default=80,
        metavar="0-100",
        help="Relevance threshold for Stage 1 seed selection (default: 80)",
    )
    scrape_hybrid_parser.add_argument(
        "--stage2-num-related", type=int, choices=range(1, 501), default=30,
        metavar="1-500",
        help="Number of related papers per seed in Inciteful (default: 30)",
    )
    scrape_hybrid_parser.add_argument("--workers", type=int, default=config.DEFAULT_WORKERS,
        help="Parallel workers for ranking and enrichment (default: 10)")
    scrape_hybrid_parser.add_argument(
        "--final-threshold", type=int, choices=range(60, 101), default=80,
        metavar="60-100",
        help="Auto-download relevance threshold (safe range 60-100; default: 80)",
    )
    scrape_hybrid_parser.add_argument("--email", default=config.DEFAULT_EMAIL,
        help="Email for API politeness")
    scrape_hybrid_parser.add_argument("--rank-only", action="store_true",
        help="Stop after ranking; do not download PDFs.")
    scrape_hybrid_parser.add_argument("--synthesize", action="store_true",
        help="Also run the ASTA + Feynman literature-synthesis agents "
             "(comparison table, ScholarQA synthesis, Feynman analysis). OFF "
             "by default: these analysis files are not used for discovery or "
             "download and add significant LLM cost/latency.")
    scrape_hybrid_parser.add_argument("--secondary-abstract-ranking", action="store_true",
        help="Enable secondary ranking of borderline papers using abstracts.")
    scrape_hybrid_parser.add_argument("--no-citations", action="store_true",
        help="Disable direct reference fetching (papers seeds cite) during Inciteful expansion.")
    scrape_hybrid_parser.add_argument("--yes", "-y", action="store_true",
        help="Run non-interactively: auto-accept generated queries and skip input prompts.")
    scrape_hybrid_parser.add_argument("--no-paper-search-mcp", action="store_true",
        help="Disable the complementary paper-search-mcp discovery channel for this run.")
    scrape_hybrid_parser.add_argument("--paper-search-sources", default=None,
        help="Comma-separated paper-search-mcp sources. Defaults to the curated config list.")

    # Scrape-Inciteful Command (SEED PAPER DISCOVERY)
    scrape_inciteful_parser = subparsers.add_parser("scrape-inciteful",
        help="Inciteful-based discovery: seed papers -> Inciteful expansion (50 per seed) -> dedup -> AI ranking -> PDFs")
    scrape_inciteful_parser.add_argument("seeds",
        help="Path to a .bib file containing seed paper entries with doi and title fields")
    scrape_inciteful_parser.add_argument("--output-dir", default="pipeline_output/inciteful_discovery",
        help="Directory for output files (default: pipeline_output/inciteful_discovery)")
    scrape_inciteful_parser.add_argument("--num-related", type=int, default=50,
        help="Number of related papers to fetch per seed (default: 50)")
    scrape_inciteful_parser.add_argument("--workers", type=int, default=config.DEFAULT_WORKERS,
        help="Parallel workers for enrichment and ranking")
    scrape_inciteful_parser.add_argument("--email", default=config.DEFAULT_EMAIL,
        help="Email for API politeness")
    scrape_inciteful_parser.add_argument("--relevance-threshold", type=int, default=60,
        help="Title relevance threshold (0-100) for downloading PDFs (default: 60)")
    scrape_inciteful_parser.add_argument("--rank-only", action="store_true",
        help="Stop after ranking; do not download PDFs.")
    scrape_inciteful_parser.add_argument("--no-citations", action="store_true",
        help="Disable direct reference fetching (papers seeds cite).")

    # Generate Seeds Command
    seeds_parser = subparsers.add_parser(
        "generate-seeds",
        help="Generate positive_seeds.bib and negative_seeds.bib from pipeline output."
    )
    seeds_parser.add_argument("file", help="Path to enriched MD or final download list")
    seeds_parser.add_argument("--output-dir", default=None,
        help="Directory for seed files (default: auto-detect based on original .bib location)")

    # ASTA Science Agents Command
    asta_parser = subparsers.add_parser(
        "asta",
        help="Run AllenAI ASTA Science Agents strategies (ScholarQA synthesis, DIGESTables matrix, Task Routing)"
    )
    asta_parser.add_argument("query", help="Research query or topic to analyze with ASTA strategies")
    asta_parser.add_argument("--mode", choices=["scholar_qa", "table_digest", "paper_finder", "auto"], default="auto",
        help="ASTA agent mode: scholar_qa (synthesis), table_digest (matrix table), paper_finder (discovery), or auto (router)")
    asta_parser.add_argument(
        "--output",
        default=None,
        help="Optional output markdown file path",
    )
    # Feynman Research Skills Command
    feynman_parser = subparsers.add_parser(
        "feynman",
        help="Run Feynman Research Skills (consensus, contradictions, PI mapping, open questions)"
    )
    feynman_parser.add_argument("query", help="Research query or topic to analyze with Feynman skills")
    feynman_parser.add_argument("--output", default=None, help="Optional output markdown file path")

    args = cli_parser.parse_args()

    if args.command == "enrich":
        enricher.run_enrichment(args.file, args.output, args.email, max_workers=args.workers)

    elif args.command == "download":
        if os.path.basename(args.file) == "hybrid_final_to_download.md":
            from hybrid_precision import load_approved_hybrid_decisions

            if args.hybrid_keywords is None or args.hybrid_min_threshold is None:
                raise RuntimeError(
                    "Hybrid downloads require --hybrid-keywords and "
                    "--hybrid-min-threshold to bind sidecars to this request."
                )
            approved, _scope, _threshold = load_approved_hybrid_decisions(
                os.path.dirname(os.path.abspath(args.file)),
                expected_initial_keywords=args.hybrid_keywords,
                minimum_threshold=args.hybrid_min_threshold,
                expected_ranking_model=config.FILTERING_MODEL,
            )
            paper_parser.write_papers_to_markdown(approved, args.file)
        if args.output_dir is None:
            output_dir = config.SHARED_PDF_DIR
        else:
            output_dir = args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        result = paper_parser.run_download(
            args.file, output_dir, max_workers=args.workers
        )
        if result is None:
            raise SystemExit(2)
        if int(result.get("errors", 0)) > 0:
            raise SystemExit(1)

    elif args.command == "scrape-hybrid":
        """Hybrid discovery: AI generates queries → Semantic Scholar → rank → Inciteful expand → rank final → PDFs."""
        import hybrid_discovery

        os.makedirs(args.output_dir, exist_ok=True)

        keywords = args.keywords
        if not keywords:
            print("\n" + "=" * 60)
            print(" HYBRID DISCOVERY: AI Queries → Semantic Scholar → Inciteful")
            print("=" * 60)
            keywords = _read_interactive_keywords()
            if not keywords:
                print("[!] No keywords provided. Exiting.")
                return

        print("\n" + "=" * 80)
        print("HYBRID DISCOVERY PIPELINE")
        print("=" * 80)
        print(f"\nInitial Keywords: {keywords}")

        # Run hybrid discovery
        discovery = hybrid_discovery.HybridDiscovery(max_workers=args.workers)

        ranked_papers, metadata = discovery.run_discovery(
            keywords,
            output_dir=args.output_dir,
            stage1_threshold=args.stage1_threshold,
            stage2_num_related=args.stage2_num_related,
            final_threshold=args.final_threshold,
            include_citations=not args.no_citations,
            non_interactive=getattr(args, "yes", False),
            run_synthesis=getattr(args, "synthesize", False),
            paper_search_mcp_enabled=(
                config.PAPER_SEARCH_MCP_DISCOVERY_ENABLED
                and not args.no_paper_search_mcp
            ),
            paper_search_mcp_sources=args.paper_search_sources,
        )

        if not ranked_papers:
            print("[!] No papers found. Exiting.")
            return

        # The CLI boundary is fail-closed: scrape-hybrid output without the
        # current scope/decision contract is never converted into downloads.
        if not metadata.get("precision_contract_versions"):
            raise RuntimeError(
                "Hybrid discovery returned no precision contract metadata."
            )
        scope_payload = metadata.get("research_scope")
        if not isinstance(scope_payload, dict):
            raise RuntimeError("Hybrid discovery returned no trusted research scope.")
        trusted_scope = hybrid_discovery.ResearchScopeContract.from_dict(
            scope_payload
        )
        hybrid_discovery.validate_scope_grounding(
            trusted_scope,
            str(metadata.get("initial_keywords") or keywords),
            str(metadata.get("user_answers") or ""),
            extended_grounding=trusted_scope.research_question,
        )
        try:
            effective_threshold = int(metadata["effective_download_threshold"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(
                "Hybrid discovery returned no effective download threshold."
            ) from exc
        if effective_threshold < args.final_threshold:
            raise RuntimeError(
                "Hybrid discovery weakened the configured final threshold."
            )
        if any("precision_decision" not in paper for paper in ranked_papers):
            raise RuntimeError(
                "Hybrid discovery returned papers without precision decisions."
            )
        final_papers = [
            paper for paper in ranked_papers
            if paper.get("precision_decision") == "auto-download"
        ]
        borderline_papers = [
            paper for paper in ranked_papers
            if paper.get("precision_decision") == "review"
        ]
        ranking_model = str(
            metadata.get("ranking_model_version") or config.FILTERING_MODEL
        )
        hybrid_discovery.assert_download_invariant(
            final_papers,
            trusted_scope,
            effective_threshold,
            expected_ranking_model=ranking_model,
        )

        if args.secondary_abstract_ranking and borderline_papers:
            print(
                "[*] Secondary abstract promotion is disabled for precision "
                "runs; review papers remain in hybrid_review.md."
            )

        # Export final list
        final_list = os.path.join(args.output_dir, "hybrid_final_to_download.md")
        paper_parser.write_papers_to_markdown(final_papers, final_list)
        print(f"[+] Final papers for download: {final_list}")

        if args.rank_only:
            print(f"\n[+] Rank-only run complete.")
            print(f"    Stage 1: {args.output_dir}/stage1_ranked_papers.md")
            print(f"    Stage 2: {args.output_dir}/stage2_final_ranked_papers.md")
            return

        # Download PDFs
        if final_papers:
            hybrid_discovery.assert_download_invariant(
                final_papers,
                trusted_scope,
                effective_threshold,
                expected_ranking_model=ranking_model,
            )
            print(f"\n" + "─" * 80)
            print(f"PHASE 3: Downloading {len(final_papers)} Papers")
            print("─" * 80)
            download_result = paper_parser.run_download(
                final_list, args.output_dir, max_workers=args.workers
            )
            _require_download_result(download_result)
            _consolidate_pdfs(args.output_dir, config.SHARED_PDF_DIR)

        print(f"\n[+] Hybrid discovery pipeline complete!")
        print(f"    Output directory: {args.output_dir}")
        print(f"    Central shared directory: {config.SHARED_PDF_DIR}")

    elif args.command == "scrape-inciteful":
        """Inciteful-based seed paper discovery: expand seeds -> dedup -> AI rank -> download PDFs."""
        import inciteful_discovery
        import bibtexparser
        from pathlib import Path

        os.makedirs(args.output_dir, exist_ok=True)

        seeds_input = args.seeds

        if not os.path.exists(seeds_input):
            print(f"[!] File not found: {seeds_input}")
            return

        file_ext = Path(seeds_input).suffix.lower()
        if file_ext != ".bib":
            print(f"[!] Only .bib files are supported. Got: {file_ext}")
            return

        with open(seeds_input, 'r') as f:
            bib_db = bibtexparser.load(f)

        seed_papers = []
        for entry in bib_db.entries:
            doi = entry.get("doi", "").strip()
            if not doi:
                continue
            title = entry.get("title", "Unknown").strip()
            seed_papers.append({"doi": doi, "title": title})

        if not seed_papers:
            print("[!] No seed papers with DOIs found in the .bib file. Exiting.")
            return

        print(f"\n[+] Loaded {len(seed_papers)} seed papers")

        # Run Inciteful discovery workflow
        discovery = inciteful_discovery.IncitefulDiscovery(
            num_related=args.num_related,
            max_workers=args.workers,
            include_citations=not args.no_citations
        )

        ranked_papers, metadata = discovery.run_discovery(
            seed_papers,
            output_dir=args.output_dir
        )

        if not ranked_papers:
            print("[!] No papers discovered. Exiting.")
            return

        # Seed-only Inciteful runs have no user scope contract, so no record
        # can carry download authorization in this command, even if upstream
        # or synthetic data contains a forged precision_decision label.
        kept_papers = []
        review_papers = list(ranked_papers)
        review_list = os.path.join(args.output_dir, "inciteful_review.md")
        paper_parser.write_papers_to_markdown(review_papers, review_list)
        print(
            f"\n[+] Inciteful results require review: {len(review_papers)}; "
            f"auto-download approved: {len(kept_papers)}"
        )

        # Export final list
        final_list = os.path.join(args.output_dir, "inciteful_final_to_download.md")
        paper_parser.write_papers_to_markdown(kept_papers, final_list)
        print(f"[+] Final papers for download: {final_list}")

        if args.rank_only:
            print(f"\n[+] Rank-only run complete. Exiting.")
            return

        # Download PDFs
        if kept_papers:
            print(f"\n" + "─" * 80)
            print(f"PHASE 5: Downloading {len(kept_papers)} Papers")
            print("─" * 80)
            download_result = paper_parser.run_download(
                final_list, args.output_dir, max_workers=args.workers
            )
            _require_download_result(download_result)
            _consolidate_pdfs(args.output_dir, config.SHARED_PDF_DIR)

        print(f"\n[+] Scrape-inciteful pipeline complete!")
        print(f"    Output directory: {args.output_dir}")
        print(f"    Central shared directory: {config.SHARED_PDF_DIR}")

    elif args.command == "generate-seeds":
        generate_seeds.generate_seeds(args.file, output_dir=args.output_dir)

    elif args.command == "asta":
        import asta_adapter
        mode_val = None if args.mode == "auto" else args.mode
        result = asta_adapter.run_asta_workflow(args.query, mode=mode_val)
        print("\n" + "=" * 80)
        print(" ASTA SCIENCE AGENTS RESULT")
        print("=" * 80 + "\n")
        print(result)
        if args.output:
            os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(result)
            print(f"\n[+] Saved ASTA output to: {args.output}")

    elif args.command == "feynman":
        import feynman_adapter
        result = feynman_adapter.run_feynman_workflow(args.query)
        print("\n" + "=" * 80)
        print(" FEYNMAN RESEARCH ANALYSIS")
        print("=" * 80 + "\n")
        print(result)
        if args.output:
            os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(result)
            print(f"\n[+] Saved Feynman output to: {args.output}")

    else:
        cli_parser.print_help()

if __name__ == "__main__":
    main()
