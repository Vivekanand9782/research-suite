import sys
import os
import argparse
import hashlib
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

from network_failures import DiscoveryError, NetworkUnavailable

if __package__:
    from . import enricher
    from . import parser as paper_parser
    from . import generate_seeds
    from . import config
    from . import title_ranker
    from . import wiki_bridge
    from .paper_utils import normalize_doi, stable_paper_key
else:
    import enricher
    import parser as paper_parser
    import generate_seeds
    import config
    import title_ranker
    import wiki_bridge
    from paper_utils import normalize_doi, stable_paper_key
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


def _prepare_download_markdown(source, email, workers):
    """Accept enriched Markdown, BibTeX, DOI list file, or inline DOI(s)."""
    source_text = str(source)
    source_path = Path(source_text).expanduser()
    doi_list_suffixes = {".txt", ".csv", ".tsv", ".list"}

    if source_path.is_file() and source_path.suffix.lower() == ".md":
        return str(source_path.resolve())

    if source_path.is_file():
        suffix = source_path.suffix.lower()
        if suffix == ".bib":
            digest = hashlib.sha256(source_path.read_bytes()).hexdigest()[:16]
            input_path = source_path.resolve()
        elif suffix in doi_list_suffixes:
            dois = wiki_bridge.parse_doi_list(source_path.read_text(encoding="utf-8"))
            if not dois:
                raise ValueError(f"No valid DOIs found in DOI list file: {source_path}")
            digest = hashlib.sha256("\n".join(dois).encode("utf-8")).hexdigest()[:16]
            run_dir = (
                Path(config.PAPER_AGENT_ROOT)
                / "pipeline_output"
                / "direct_downloads"
                / digest
            )
            input_path = Path(
                wiki_bridge.write_doi_list_markdown(dois, run_dir / "doi_input.md")
            )
        else:
            raise ValueError(
                "Download input must be DOI(s), a DOI list (.txt), BibTeX (.bib), or enriched Markdown (.md)."
            )
    else:
        dois = wiki_bridge.parse_doi_list(source_text)
        if not dois:
            doi = normalize_doi(source_text)
            dois = [doi] if doi else []
        if not dois:
            raise FileNotFoundError(
                f"Input not found or not a DOI, DOI list, BibTeX, or Markdown file: {source_text}"
            )
        digest = hashlib.sha256("\n".join(dois).encode("utf-8")).hexdigest()[:16]
        run_dir = (
            Path(config.PAPER_AGENT_ROOT)
            / "pipeline_output"
            / "direct_downloads"
            / digest
        )
        run_dir.mkdir(parents=True, exist_ok=True)
        if len(dois) == 1:
            input_path = run_dir / "doi_input.md"
            if not input_path.exists():
                input_path.write_text(
                    f"# DOI input\n\nDOI: https://doi.org/{dois[0]}\n",
                    encoding="utf-8",
                )
        else:
            input_path = Path(
                wiki_bridge.write_doi_list_markdown(dois, run_dir / "doi_input.md")
            )

    run_dir = (
        Path(config.PAPER_AGENT_ROOT)
        / "pipeline_output"
        / "direct_downloads"
        / digest
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    enriched_path = run_dir / "input_enriched.md"
    return enricher.run_enrichment(
        str(input_path),
        str(enriched_path),
        email=email,
        max_workers=workers,
        skip_abstract=True,
    )


def _pdf_folder_for(paths, preferred=None):
    paths = [Path(path).resolve() for path in paths]
    if preferred is not None:
        root = Path(preferred).expanduser().resolve()
        if all(path.is_relative_to(root) for path in paths):
            return root
    return None


def _ingest_downloaded_entries(entries, download_result, pdf_folder=None):
    manifest_paths = [
        download_result.get("manifest") if download_result else None,
        Path(config.SHARED_PDF_DIR).expanduser().resolve() / "download_manifest.json",
    ]
    pdf_paths = wiki_bridge.downloaded_pdf_paths(entries, manifest_paths)
    if not pdf_paths:
        print("[*] No accessible local PDFs to ingest into Research Wiki.")
        return 0
    print(f"[*] Ingesting {len(pdf_paths)} downloaded PDF(s) into Research Wiki...")
    result = wiki_bridge.ingest_pdfs(
        pdf_paths,
        pdf_folder=_pdf_folder_for(pdf_paths, pdf_folder),
    )
    if result:
        print(f"[!] Research Wiki ingestion failed with exit code {result}; PDFs remain saved.")
    return result


def _report_missing_full_text(missing_entries, report_dir, source_label=""):
    if not missing_entries:
        return
    report_paths = wiki_bridge.write_missing_full_text_report(
        missing_entries, report_dir, source_label=source_label
    )
    print(f"[!] Missing full-text PDFs for {len(missing_entries)} candidate(s):")
    for item in missing_entries[:20]:
        doi_str = f" ({item['doi']})" if item.get("doi") else ""
        print(f"    - {item.get('title', 'Unknown')}{doi_str}")
    if len(missing_entries) > 20:
        print(f"    ... and {len(missing_entries) - 20} more")
    if report_paths:
        print(f"[+] Missing full-text report: {report_paths[1]}")


def _match_entries_for_ingest(entries, manifest_paths, pdf_folders):
    matched = wiki_bridge.downloaded_pdf_paths(entries, manifest_paths)
    matched_set = {Path(p).resolve() for p in matched}
    manifest_resolved = set()
    if matched:
        for entry in entries:
            if wiki_bridge.downloaded_pdf_paths([entry], manifest_paths):
                key = stable_paper_key(entry)
                if key:
                    manifest_resolved.add(key)
    unresolved = [
        entry for entry in entries
        if (stable_paper_key(entry) not in manifest_resolved)
    ]
    if unresolved and matched_set and not manifest_resolved:
        unresolved = []
    extra_paths, missing_entries = wiki_bridge.match_local_pdfs(
        unresolved, manifest_paths=manifest_paths, pdf_folders=pdf_folders
    )
    all_paths = list(matched)
    for path in extra_paths:
        resolved = Path(path).resolve()
        if resolved not in matched_set:
            matched_set.add(resolved)
            all_paths.append(resolved)
    return all_paths, missing_entries


def _run_ingest_existing_entries(
    entries,
    *,
    manifest_paths,
    pdf_folder,
    report_dir,
    source_label="",
    workers=7,
    skip_summary=False,
    skip_pageindex=False,
):
    pdf_paths, missing_entries = _match_entries_for_ingest(
        entries, manifest_paths, [pdf_folder, config.SHARED_PDF_DIR]
    )
    if missing_entries:
        _report_missing_full_text(missing_entries, report_dir, source_label=source_label)
    if not pdf_paths:
        print(
            "[!] No local PDF matches this DOI/DOI-list/BibTeX input. "
            "Download it first or pass PDF files/folder."
        )
        return 2
    return wiki_bridge.ingest_pdfs(
        pdf_paths,
        pdf_folder=_pdf_folder_for(pdf_paths, pdf_folder),
        workers=workers,
        skip_summary=skip_summary,
        skip_pageindex=skip_pageindex,
    )


def _run_enrich_command(args):
    if args.workers <= 0:
        raise ValueError("--workers must be greater than 0")

    source_path = Path(args.file).expanduser()
    if source_path.is_dir():
        raise IsADirectoryError(f"Expected an input file, not a directory: {source_path}")

    enrich_source = args.file
    output = args.output
    if source_path.is_file() and source_path.suffix.lower() in {".txt", ".csv", ".tsv", ".list"}:
        dois = wiki_bridge.parse_doi_list(source_path.read_text(encoding="utf-8"))
        if not dois:
            raise ValueError(f"No valid DOIs found in DOI list file: {source_path}")
        digest = hashlib.sha256("\n".join(dois).encode("utf-8")).hexdigest()[:16]
        staging_dir = Path(config.PAPER_AGENT_ROOT) / "pipeline_output" / "direct_downloads" / digest
        enrich_source = wiki_bridge.write_doi_list_markdown(dois, staging_dir / "doi_input.md")
        output = output or f"{source_path.stem}_enriched.md"

    output_path = Path(output or f"{Path(enrich_source).stem}_enriched.md")
    if output_path.is_dir():
        raise IsADirectoryError(f"Expected an output file, not a directory: {output_path}")

    enricher.run_enrichment(
        enrich_source, output, args.email, max_workers=args.workers,
        overwrite=args.overwrite, skip_abstract=args.skip_abstract,
    )


def _run_ingest_command(args):
    pdf_folder = Path(args.pdf_folder or config.SHARED_PDF_DIR).expanduser().resolve()
    if args.pdf_folder is not None and not pdf_folder.is_dir():
        raise NotADirectoryError(f"PDF folder does not exist or is not a directory: {pdf_folder}")
    sources = args.sources

    if not sources:
        return wiki_bridge.ingest_pdfs(
            pdf_folder=pdf_folder,
            workers=args.workers,
            skip_summary=args.skip_summary,
            skip_pageindex=args.skip_pageindex,
        )

    if len(sources) == 1 and Path(sources[0]).expanduser().is_dir():
        return wiki_bridge.ingest_pdfs(
            pdf_folder=Path(sources[0]).expanduser().resolve(),
            workers=args.workers,
            skip_summary=args.skip_summary,
            skip_pageindex=args.skip_pageindex,
        )

    if all(Path(source).expanduser().suffix.lower() == ".pdf" for source in sources):
        return wiki_bridge.ingest_pdfs(
            sources,
            pdf_folder=_pdf_folder_for(sources, args.pdf_folder),
            workers=args.workers,
            skip_summary=args.skip_summary,
            skip_pageindex=args.skip_pageindex,
        )

    if len(sources) != 1:
        raise ValueError(
            "Use one DOI/DOI-list/BibTeX/Markdown source, or pass PDF files together."
        )

    markdown_path = _prepare_download_markdown(
        sources[0], config.DEFAULT_EMAIL, args.workers
    )
    entries = paper_parser.parse_md_entries(markdown_path)
    if not entries:
        raise ValueError(f"No paper entries found in the input file: {markdown_path}")
    manifest_paths = [
        pdf_folder / "download_manifest.json",
        Path(config.SHARED_PDF_DIR).expanduser().resolve() / "download_manifest.json",
    ]
    return _run_ingest_existing_entries(
        entries,
        manifest_paths=manifest_paths,
        pdf_folder=pdf_folder,
        report_dir=Path(markdown_path).parent,
        source_label=str(sources[0]),
        workers=args.workers,
        skip_summary=args.skip_summary,
        skip_pageindex=args.skip_pageindex,
    )

def _consolidate_pdfs(src_dir, dest_dir):
    """Atomically merge a run's PDFs and state into the central store."""
    import hashlib
    import json
    import shutil
    import tempfile

    source_dir = Path(src_dir).resolve()
    destination_dir = Path(dest_dir).resolve()
    if not source_dir.exists():
        return {"moved": 0, "deduplicated": 0, "published_paths": []}
    destination_dir.mkdir(parents=True, exist_ok=True)
    if source_dir == destination_dir:
        print("[*] Source and destination PDF directories are identical.")
        return {"moved": 0, "deduplicated": 0, "published_paths": []}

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

    def _atomic_write_workbook(dataframe, workbook_path, pandas_module):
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
            with pandas_module.ExcelWriter(temporary, engine="openpyxl") as writer:
                dataframe.to_excel(writer, index=False)
            os.replace(temporary, workbook_path)
            temporary = None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _copy_verified(source_path, target_path, expected_hash):
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=target_path.parent,
                prefix=f".{target_path.stem}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary = Path(handle.name)
            shutil.copy2(source_path, temporary)
            if _hash(temporary) != expected_hash:
                raise OSError(f"Copied PDF hash mismatch: {source_path}")
            os.replace(temporary, target_path)
            temporary = None
            if _hash(target_path) != expected_hash:
                raise OSError(f"Published PDF hash mismatch: {target_path}")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _manifest_path(value):
        path = Path(str(value or "")).expanduser()
        if not path.is_absolute():
            path = source_dir / path
        return str(path.resolve())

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
        pandas_module = None
        if workbook_path.exists():
            import pandas as _pd
            pandas_module = _pd
            try:
                workbook = _pd.read_excel(workbook_path)
            except Exception as exc:
                raise OSError(
                    f"Unreadable source workbook: {workbook_path}"
                ) from exc

        moved_count = 0
        duplicate_count = 0
        path_updates = {}
        published = []
        for source_path in sorted(source_dir.glob("*.pdf")):
            if not source_path.is_file():
                continue
            source_hash = _hash(source_path)
            desired_path = destination_dir / source_path.name
            target_path = desired_path
            target_already_identical = False

            def same_or_alternate(candidate):
                if not candidate.exists():
                    return candidate, False
                if _hash(candidate) == source_hash:
                    return candidate, True
                stem = f"{source_path.stem}-{source_hash[:8]}"
                alternate = destination_dir / f"{stem}{source_path.suffix}"
                counter = 2
                while alternate.exists():
                    if _hash(alternate) == source_hash:
                        return alternate, True
                    alternate = destination_dir / f"{stem}-{counter}{source_path.suffix}"
                    counter += 1
                return alternate, False

            target_path, target_already_identical = same_or_alternate(target_path)
            old_path = str(source_path)
            path_updates[old_path] = str(target_path)
            if target_already_identical:
                duplicate_count += 1
            else:
                _copy_verified(source_path, target_path, source_hash)
                moved_count += 1
            published.append({
                "source": source_path,
                "target": target_path,
                "sha256": source_hash,
            })

        if source_manifest is not None:
            for record in source_manifest["papers"].values():
                old_path = _manifest_path(record.get("path"))
                if old_path in path_updates:
                    record["path"] = path_updates[old_path]
            destination_manifest["papers"].update(source_manifest["papers"])

        workbook_dirty = False
        if path_updates and workbook is not None and "Local PDF" in workbook.columns:
            workbook["Local PDF"] = workbook["Local PDF"].map(
                lambda value: path_updates.get(
                    str(Path(value).expanduser().resolve()), value
                )
                if isinstance(value, str) and value
                else value
            )
            workbook_dirty = True

        if source_manifest is not None:
            paper_parser._atomic_write_json(
                destination_manifest_path, destination_manifest
            )
            paper_parser._atomic_write_json(
                source_manifest_path, source_manifest
            )
        if workbook_dirty:
            _atomic_write_workbook(workbook, workbook_path, pandas_module)

        for item in published:
            source_path = item["source"]
            try:
                if source_path.is_file() and _hash(source_path) == item["sha256"]:
                    source_path.unlink()
            except OSError as exc:
                print(f"[!] Could not remove consolidated source {source_path}: {exc}")

    print(
        f"[+] Consolidated {moved_count} PDFs; "
        f"deduplicated {duplicate_count} identical files in '{destination_dir}'."
    )
    return {
        "moved": moved_count,
        "deduplicated": duplicate_count,
        "published_paths": [str(item["target"]) for item in published],
    }

def main():
    cli_parser = argparse.ArgumentParser(description="Paper Agent: Automate Bibliography Parsing and Downloading")
    subparsers = cli_parser.add_subparsers(dest="command", help="Available commands")

    # Enrich Command
    enrich_parser = subparsers.add_parser("enrich", help="Parse bibliography and enrich metadata into Markdown")
    enrich_parser.add_argument("file", help="Path to a bibliography (.bib, .md) or DOI list (.txt, .csv, .tsv, .list)")
    enrich_parser.add_argument("-o", "--output", help="Output Markdown path (default: <input>_enriched.md)", default="")
    enrich_parser.add_argument("--email", help="Email for API politeness", default=config.DEFAULT_EMAIL)
    enrich_parser.add_argument("--workers", type=int, help="Number of parallel enrichment workers", default=config.DEFAULT_WORKERS)
    enrich_parser.add_argument("--overwrite", action="store_true", help="Replace an existing output file")
    enrich_parser.add_argument("--skip-abstract", action="store_true", help="Skip abstract lookup")

    # Download Command
    download_parser = subparsers.add_parser(
        "download",
        help="Download PDFs from DOI(s), a DOI list (.txt), BibTeX (.bib), or enriched Markdown (.md)",
    )
    download_parser.add_argument(
        "file", help="DOI(s), DOI list (.txt), BibTeX file (.bib), or enriched Markdown file (.md)"
    )
    download_parser.add_argument("--output-dir", help="Output directory for downloaded PDFs", default=None)
    download_parser.add_argument("--workers", type=int, help="Number of parallel download workers", default=config.DEFAULT_WORKERS)
    download_parser.add_argument(
        "--email", default=config.DEFAULT_EMAIL,
        help="Email for metadata resolver API politeness",
    )
    download_parser.add_argument(
        "--download-only", action="store_true",
        help="Save PDFs without ingesting them into Research Wiki",
    )
    download_parser.add_argument(
        "--ingest-existing", action="store_true",
        help="Match already-present local PDFs by DOI or title and ingest them without downloading",
    )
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
    scrape_hybrid_parser.add_argument("--email", type=str.strip,
        help="Email for API politeness")
    scrape_hybrid_parser.add_argument("--rank-only", action="store_true",
        help="Stop after ranking; do not download PDFs.")
    scrape_hybrid_parser.add_argument(
        "--download-only", action="store_true",
        help="Download approved PDFs but skip Research Wiki ingestion.",
    )
    scrape_hybrid_parser.add_argument(
        "--ingest-existing", action="store_true",
        help="Skip downloading; match existing local PDFs by DOI/title and ingest them.",
    )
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
    scrape_inciteful_parser.add_argument("--download-only", action="store_true",
        help="Download approved PDFs without Research Wiki ingestion.")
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

    ingest_parser = subparsers.add_parser(
        "ingest", help="Ingest local PDFs or existing matches for DOI/DOI-list/BibTeX/Markdown into Research Wiki"
    )
    ingest_parser.add_argument(
        "sources", nargs="*",
        help="PDF files, one PDF folder, or DOI/DOI-list/BibTeX/Markdown candidates to match locally",
    )
    ingest_parser.add_argument(
        "--pdf-folder", default=None,
        help="PDF folder to scan or download manifest to use (default: shared PDF folder)",
    )
    ingest_parser.add_argument(
        "--workers", type=int, default=7,
        help="Maximum number of Research Wiki ingestion workers (default: 7)",
    )
    ingest_parser.add_argument(
        "--skip-summary", action="store_true",
        help="Extract PDFs without generating Research Wiki summaries",
    )
    ingest_parser.add_argument(
        "--skip-pageindex", action="store_true",
        help="Skip PageIndex tree generation during ingestion",
    )

    biblio_search_parser = subparsers.add_parser(
        "biblio-search",
        help="Search LibGen scimag (papers) or Anna's/LibGen/Z-Library (books) via biblio-mcp",
    )
    biblio_search_parser.add_argument("query", help="Search query (keywords, title)")
    biblio_search_parser.add_argument(
        "--kind", choices=["papers", "books"], default="papers",
        help="papers (LibGen scimag) or books (Anna's/LibGen/Z-Library). Default: papers",
    )
    biblio_search_parser.add_argument("--limit", type=int, default=10, help="Max results (default: 10)")
    biblio_search_parser.add_argument(
        "--annas", action="store_true",
        help="Books only: search Anna's Archive via browser instead of LibGen/Z-Lib.",
    )

    biblio_get_parser = subparsers.add_parser(
        "biblio-get",
        help="Resolve a paper (DOI/URL/title) or book (MD5) via biblio-mcp and download the file",
    )
    biblio_get_parser.add_argument(
        "identifier", help="Paper DOI, URL, or title; or book MD5 (with --book)",
    )
    biblio_get_parser.add_argument("--book", action="store_true", help="Treat identifier as a book MD5")
    biblio_get_parser.add_argument("--output", default=None, help="Output file path or directory")
    biblio_get_parser.add_argument(
        "--annas", action="store_true", default=None,
        help="Books only: use Anna's Archive browser download instead of LibGen.",
    )
    biblio_get_parser.add_argument(
        "--no-annas", dest="annas", action="store_false",
        help="Books only: fail fast if LibGen fails.",
    )
    biblio_get_parser.add_argument(
        "--download-only", action="store_true",
        help="Save downloaded file without Research Wiki ingestion.",
    )

    args = cli_parser.parse_args()

    if args.command in {"enrich", "ingest"}:
        try:
            if args.command == "enrich":
                _run_enrich_command(args)
            else:
                ingest_code = _run_ingest_command(args)
                if ingest_code:
                    raise SystemExit(ingest_code)
        except (OSError, RuntimeError, ValueError) as exc:
            cli_parser.exit(1, f"{cli_parser.prog} {args.command}: error: {exc}\n")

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
        output_dir = args.output_dir or config.SHARED_PDF_DIR
        os.makedirs(output_dir, exist_ok=True)
        download_input = _prepare_download_markdown(
            args.file, args.email, args.workers
        )
        if getattr(args, "ingest_existing", False):
            entries = paper_parser.parse_md_entries(download_input)
            manifest_paths = [
                Path(output_dir).expanduser().resolve() / "download_manifest.json",
                Path(config.SHARED_PDF_DIR).expanduser().resolve() / "download_manifest.json",
            ]
            ingest_code = _run_ingest_existing_entries(
                entries,
                manifest_paths=manifest_paths,
                pdf_folder=Path(output_dir).expanduser().resolve(),
                report_dir=Path(download_input).parent,
                source_label=str(args.file),
                workers=args.workers,
            )
            if ingest_code:
                raise SystemExit(ingest_code)
            return
        result = paper_parser.run_download(
            download_input, output_dir, max_workers=args.workers, auto_ingest=False
        )
        if result is None:
            raise SystemExit(2)
        ingest_code = 0
        if not args.download_only:
            entries = paper_parser.parse_md_entries(download_input)
            ingest_code = _ingest_downloaded_entries(entries, result)
        if int(result.get("errors", 0)) > 0:
            if paper_parser.DOWNLOAD_NETWORK_ERROR in result.get("failure_reasons", {}):
                raise SystemExit(f"download: {paper_parser.DOWNLOAD_NETWORK_ERROR}")
            raise SystemExit(1)
        if ingest_code:
            raise SystemExit(ingest_code)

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
        contact_options = {"contact_email": args.email} if args.email else {}
        discovery = hybrid_discovery.HybridDiscovery(
            max_workers=args.workers, **contact_options
        )

        try:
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
        except NetworkUnavailable as exc:
            raise SystemExit(f"scrape-hybrid: {exc}") from None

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

        # Download or ingest-existing PDFs
        if final_papers:
            hybrid_discovery.assert_download_invariant(
                final_papers,
                trusted_scope,
                effective_threshold,
                expected_ranking_model=ranking_model,
            )
            if getattr(args, "ingest_existing", False):
                manifest_paths = [
                    Path(args.output_dir).expanduser().resolve() / "download_manifest.json",
                    Path(config.SHARED_PDF_DIR).expanduser().resolve() / "download_manifest.json",
                ]
                ingest_code = _run_ingest_existing_entries(
                    final_papers,
                    manifest_paths=manifest_paths,
                    pdf_folder=Path(config.SHARED_PDF_DIR).expanduser().resolve(),
                    report_dir=Path(args.output_dir).expanduser().resolve(),
                    source_label=f"scrape-hybrid:{keywords}",
                )
                if ingest_code:
                    raise SystemExit(ingest_code)
            else:
                print(f"\n" + "─" * 80)
                print(f"PHASE 3: Downloading {len(final_papers)} Papers")
                print("─" * 80)
                download_result = paper_parser.run_download(
                    final_list, args.output_dir, max_workers=args.workers,
                    auto_ingest=False, **contact_options,
                )
                if download_result is None:
                    raise RuntimeError("PDF acquisition did not produce a result")
                _consolidate_pdfs(args.output_dir, config.SHARED_PDF_DIR)
                if args.download_only:
                    print("[*] Download-only selected; Research Wiki ingestion skipped.")
                else:
                    entries = paper_parser.parse_md_entries(final_list)
                    ingest_code = _ingest_downloaded_entries(
                        entries, download_result, config.SHARED_PDF_DIR
                    )
                    if ingest_code:
                        raise SystemExit(ingest_code)
                _require_download_result(download_result)

        print(f"\n[+] Hybrid discovery pipeline complete!")
        print(f"    Output directory: {args.output_dir}")
        print(f"    Central shared directory: {config.SHARED_PDF_DIR}")

    elif args.command == "scrape-inciteful":
        """Inciteful-based seed paper discovery: expand seeds -> dedup -> AI rank -> download PDFs."""
        import inciteful_discovery
        from enricher import load_bib_entries

        os.makedirs(args.output_dir, exist_ok=True)

        seeds_input = args.seeds

        if not os.path.exists(seeds_input):
            print(f"[!] File not found: {seeds_input}")
            return

        file_ext = Path(seeds_input).suffix.lower()
        if file_ext != ".bib":
            print(f"[!] Only .bib files are supported. Got: {file_ext}")
            return

        seed_papers = []
        for entry in load_bib_entries(seeds_input):
            doi = entry.get("doi", "").strip()
            if not doi:
                continue
            title = entry.get("title", "Unknown").strip()
            seed_papers.append({"doi": doi, "title": title})

        if not seed_papers:
            print("[!] No seed papers with DOIs found in the .bib file. Exiting.")
            return

        print(f"\n[+] Loaded {len(seed_papers)} seed papers")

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

        kept_papers = []
        review_papers = list(ranked_papers)
        review_list = os.path.join(args.output_dir, "inciteful_review.md")
        paper_parser.write_papers_to_markdown(review_papers, review_list)
        print(
            f"\n[+] Inciteful results require review: {len(review_papers)}; "
            f"auto-download approved: {len(kept_papers)}"
        )

        final_list = os.path.join(args.output_dir, "inciteful_final_to_download.md")
        paper_parser.write_papers_to_markdown(kept_papers, final_list)
        print(f"[+] Final papers for download: {final_list}")

        if args.rank_only:
            print(f"\n[+] Rank-only run complete. Exiting.")
            return

        if kept_papers:
            print(f"\n" + "─" * 80)
            print(f"PHASE 5: Downloading {len(kept_papers)} Papers")
            print("─" * 80)
            download_result = paper_parser.run_download(
                final_list, args.output_dir, max_workers=args.workers, auto_ingest=False
            )
            _require_download_result(download_result)
            _consolidate_pdfs(args.output_dir, config.SHARED_PDF_DIR)
            if getattr(args, "download_only", False):
                print("[*] Download-only selected; Research Wiki ingestion skipped.")
            else:
                entries = paper_parser.parse_md_entries(final_list)
                ingest_code = _ingest_downloaded_entries(
                    entries, download_result, config.SHARED_PDF_DIR
                )
                if ingest_code:
                    raise SystemExit(ingest_code)

        print(f"\n[+] Scrape-inciteful pipeline complete!")
        print(f"    Output directory: {args.output_dir}")
        print(f"    Central shared directory: {config.SHARED_PDF_DIR}")

    elif args.command == "generate-seeds":
        generate_seeds.generate_seeds(args.file, output_dir=args.output_dir)

    elif args.command == "asta":
        import asta_adapter
        from genai_client import GeneralComputeError

        mode_val = None if args.mode == "auto" else args.mode
        try:
            result = asta_adapter.run_asta_workflow(args.query, mode=mode_val)
        except (DiscoveryError, GeneralComputeError) as exc:
            raise SystemExit(f"asta: {exc}") from None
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
        from genai_client import GeneralComputeError

        try:
            result = feynman_adapter.run_feynman_workflow(args.query)
        except (DiscoveryError, GeneralComputeError) as exc:
            raise SystemExit(f"feynman: {exc}") from None
        print("\n" + "=" * 80)
        print(" FEYNMAN RESEARCH ANALYSIS")
        print("=" * 80 + "\n")
        print(result)
        if args.output:
            os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(result)
            print(f"\n[+] Saved Feynman output to: {args.output}")

    elif args.command == "biblio-search":
        import biblio_adapter

        if not biblio_adapter.biblio_available():
            print("[!] Biblio channel unavailable: set BIBLIO_ENABLED=true and "
                  "build <workspace>/biblio-mcp (npm install && npm run build).",
                  file=sys.stderr)
            raise SystemExit(1)
        if args.kind == "books" and args.annas:
            import annas_adapter

            if not annas_adapter.annas_available():
                print("[!] Anna's channel unavailable: run with the project "
                      "venv + system Chrome (and ANNAS_ENABLED=true).",
                      file=sys.stderr)
                raise SystemExit(1)
            print("[*] Searching Anna's Archive via browser "
                  "(DDoS-Guard challenge + render, ~30-90s)...")
            results = annas_adapter.search_annas_books(
                args.query, limit=args.limit
            )
        elif args.kind == "books":
            results = biblio_adapter.search_biblio_books(args.query, limit=args.limit)
        else:
            if args.annas:
                print("[*] Note: --annas is books-only; papers use LibGen scimag.")
            results = biblio_adapter.search_biblio_papers(args.query, limit=args.limit)
        if not results:
            print("[!] No results (or all biblio sources failed).")
            return
        print(f"[+] {len(results)} biblio {args.kind} result(s) for: {args.query}\n")
        for item in results:
            title = item.get("title", "Unknown")
            if args.kind == "books":
                print(f"  - {title} ({item.get('year', '?')}) "
                      f"[{item.get('format', '?')}, {item.get('size', '?')}]")
                print(f"    md5: {item.get('md5', '?')}  source: {item.get('source', '?')}")
            else:
                print(f"  - {title}")
                print(f"    doi: {item.get('doi', '?')}  source: {item.get('source', '?')}")

    elif args.command == "biblio-get":
        import biblio_adapter

        if not biblio_adapter.biblio_available():
            print("[!] Biblio channel unavailable: set BIBLIO_ENABLED=true and "
                  "build <workspace>/biblio-mcp (npm install && npm run build).",
                  file=sys.stderr)
            raise SystemExit(1)
        if args.book:
            import annas_adapter

            output_dir = args.output or config.SHARED_PDF_DIR
            os.makedirs(output_dir, exist_ok=True)
            force_annas = args.annas is True
            skip_annas = args.annas is False
            if not force_annas:
                path, error = biblio_adapter.download_book_file(
                    args.identifier, output_dir
                )
                if path:
                    print(f"[+] Saved book to: {path}")
                    if not args.download_only and Path(path).suffix.lower() == ".pdf":
                        wiki_bridge.ingest_pdfs([path], pdf_folder=output_dir)
                    return
                print(f"[!] LibGen download failed: {error}")
            if skip_annas or not annas_adapter.annas_available():
                if not skip_annas:
                    print("[!] Anna's fallback unavailable: run with the project "
                          "venv + system Chrome (and ANNAS_ENABLED=true).")
                raise SystemExit(1)
            print("[*] Using Anna's Archive via browser "
                  "(challenge, then IPFS fast path or ~4min slow-server timer)...")
            annas_name = f"{args.identifier.strip().lower()}.annas"
            annas_path = os.path.join(output_dir, annas_name)
            path, error = annas_adapter.download_annas_book(
                args.identifier, annas_path
            )
            if path:
                print(f"[+] Saved book to: {path}")
                if not args.download_only and Path(path).suffix.lower() == ".pdf":
                    wiki_bridge.ingest_pdfs([path], pdf_folder=output_dir)
            else:
                print(f"[!] Anna's download failed: {error}")
                raise SystemExit(1)
        else:
            output_path = args.output or os.path.join(
                config.SHARED_PDF_DIR, "biblio_paper.pdf"
            )
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            success, source = paper_parser.fetch_pdf_via_biblio(
                args.identifier, output_path
            )
            if success:
                print(f"[+] Saved paper to: {output_path} (via {source})")
                if not args.download_only:
                    wiki_bridge.ingest_pdfs(
                        [output_path],
                        pdf_folder=os.path.dirname(os.path.abspath(output_path)),
                    )
            else:
                lookup = args.identifier
                doi = normalize_doi(args.identifier)
                if doi:
                    resolved_title = paper_parser.fetch_title_by_doi(doi)
                    if resolved_title:
                        print(f"[*] DOI resolved to title: {resolved_title[:90]}")
                        lookup = resolved_title
                success, source = paper_parser.fetch_pdf_via_biblio_title(
                    lookup, output_path
                )
                if success:
                    print(f"[+] Saved paper to: {output_path} (via {source})")
                    if not args.download_only:
                        wiki_bridge.ingest_pdfs(
                            [output_path],
                            pdf_folder=os.path.dirname(os.path.abspath(output_path)),
                        )
                else:
                    print(f"[!] Paper download failed: {source}")
                    raise SystemExit(1)

    else:
        cli_parser.print_help()

if __name__ == "__main__":
    main()
