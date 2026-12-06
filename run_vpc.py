"""Run the VPC corpus (24 themes): discovery + ranking, then PDF download.

Prefer the guarded curated wrapper for production:
    bash scripts/run_vpc_searches.sh

This resumable helper retains the same curated prompts by reading that wrapper.
Optional environment overrides:
    ONLY=14_potato          run a single theme
    START_AT=05             skip themes before this prefix
    RETRY_UNAVAILABLE=1     explicitly bypass the normal unavailable TTL
    DOWNLOAD_WORKERS=4      PDF download concurrency (default: 4)
    SKIP_DOWNLOAD=1         discovery only (no PDF fetching)
    DOWNLOAD_ONLY=1         download PDFs without Research Wiki ingestion

Never run this while a CRISPR or VPC job is active. Both corpora share API-key
pools and the shared PDF manifest lock.
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNNER = ROOT / "scripts" / "run_vpc_searches.sh"
OUT_ROOT = ROOT / "pipeline_output" / "vpc_transgene_free"

STAGE1_THRESHOLD = 75
STAGE2_NUM_RELATED = 30
FINAL_THRESHOLD = 70

_FREE_ONLY_FLAGS = (
    "PAPER_AGENT_FIRECRAWL_ENABLED",
    "PAPER_AGENT_SERPAPI_ENABLED",
    "PAPER_AGENT_SCRAPERAPI_ENABLED",
    "PAPER_AGENT_BRIGHTDATA_ENABLED",
    "PAPER_AGENT_OPENALEX_CONTENT_ENABLED",
    "PAPER_AGENT_TINYFISH_STEALTH_ENABLED",
    "PAPER_AGENT_MCP_DOWNLOAD_ENABLED",
)


def _configure_runtime_environment():
    """Apply the prior bounded, resumable, free/open-only defaults."""
    for flag in _FREE_ONLY_FLAGS:
        os.environ[flag] = "0"
    if os.environ.get("RETRY_UNAVAILABLE", "0") == "1":
        os.environ["PAPER_AGENT_UNAVAILABLE_RETRY_DAYS"] = "0"
    else:
        os.environ.setdefault("PAPER_AGENT_UNAVAILABLE_RETRY_DAYS", "30")

    os.environ.setdefault("HYBRID_MAX_GENERATED_QUERIES", "8")
    os.environ.setdefault("HYBRID_STAGE1_SEED_LIMIT", "20")
    os.environ.setdefault("HYBRID_STAGE2_PREFILTER_LIMIT", "300")
    os.environ.setdefault("HYBRID_NETWORK_WORKERS", "4")
    os.environ.setdefault("HYBRID_RESUME_ENABLED", "true")
    os.environ.setdefault("HYBRID_SCHOLAR_PROVIDER", "openalex")


def _download_workers():
    try:
        return max(1, int(os.environ.get("DOWNLOAD_WORKERS", "4")))
    except ValueError:
        return 4


def _load_runtime_modules():
    src = str(ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    import hybrid_discovery  # noqa: WPS433
    import parser as paper_parser  # noqa: WPS433
    import wiki_bridge  # noqa: WPS433

    return hybrid_discovery, paper_parser, wiki_bridge


def _another_paper_agent_job_running():
    snapshot = subprocess.run(
        ["ps", "-axo", "pid=,command="],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    own_pid = os.getpid()
    markers = (
        "main.py scrape-hybrid",
        "main.py download",
        "download_remaining.py",
        "run_vpc.py",
        "run_crispr_wheat_searches.sh",
        "run_vpc_searches.sh",
        "run_crispr_then_vpc.sh",
    )
    for line in snapshot.splitlines():
        fields = line.strip().split(None, 1)
        if len(fields) != 2:
            continue
        try:
            pid = int(fields[0])
        except ValueError:
            continue
        if pid != own_pid and any(marker in fields[1] for marker in markers):
            return True
    return False


class _BatchLockError(RuntimeError):
    """Raised when another CRISPR/VPC batch owns the shared lock."""


def _batch_lock_dir():
    configured = os.environ.get("LOCK_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    return ROOT / "pipeline_output" / ".six_key_discovery.lock"


def _pid_is_alive(pid):
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OSError, TypeError, ValueError):
        return False
    return True


def _acquire_batch_lock():
    """Acquire/recover the shared lock under an atomic transition guard."""
    lock_dir = _batch_lock_dir()
    guard_dir = Path(f"{lock_dir}.acquire")
    lock_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        guard_dir.mkdir()
    except FileExistsError as exc:
        raise _BatchLockError(
            f"batch-lock acquisition is already in progress at {guard_dir}; "
            "refusing unsafe recovery"
        ) from exc

    try:
        try:
            lock_dir.mkdir()
        except FileExistsError:
            try:
                owner_text = (
                    lock_dir / "pid"
                ).read_text(encoding="utf-8").strip()
            except OSError as exc:
                raise _BatchLockError(
                    f"batch lock {lock_dir} has no valid owner PID; "
                    "refusing unsafe recovery"
                ) from exc
            if not owner_text.isdecimal() or int(owner_text) <= 0:
                raise _BatchLockError(
                    f"batch lock {lock_dir} has no valid owner PID; "
                    "refusing unsafe recovery"
                )
            owner_pid = int(owner_text)
            if _pid_is_alive(owner_pid):
                raise _BatchLockError(
                    f"another six-key batch (PID {owner_pid}) owns {lock_dir}"
                )
            try:
                shutil.rmtree(lock_dir)
                lock_dir.mkdir()
            except OSError as exc:
                raise _BatchLockError(
                    f"could not recover stale batch lock {lock_dir}"
                ) from exc
        try:
            (lock_dir / "pid").write_text(
                f"{os.getpid()}\n", encoding="utf-8"
            )
        except OSError:
            try:
                lock_dir.rmdir()
            except OSError:
                pass
            raise
        return lock_dir
    finally:
        try:
            guard_dir.rmdir()
        except OSError:
            pass


def _release_batch_lock(lock_dir):
    """Remove only a lock still owned by this process."""
    path = Path(lock_dir)
    try:
        owner_pid = int((path / "pid").read_text(encoding="utf-8").strip())
    except (OSError, TypeError, ValueError):
        return
    if owner_pid == os.getpid():
        shutil.rmtree(path, ignore_errors=True)


def _parse_curated_themes(path):
    themes = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if re.match(r'^\s*"[0-9]{2}_', line):
            slug, prompt = line.strip().strip('"').split("|", 1)
            themes.append((slug, prompt))
    return themes


def _result_summary(result):
    """Return validated report fields, or ``None`` for an invalid result."""
    if not isinstance(result, dict):
        return None
    status = result.get("status")
    if not isinstance(status, str) or not status:
        return None
    values = {"status": status}
    try:
        for key in ("downloaded", "unavailable", "errors"):
            values[key] = int(result[key])
            if values[key] < 0:
                return None
        values["pending"] = int(result.get("pending", 0) or 0)
        values["cancelled"] = int(result.get("cancelled", 0) or 0)
    except (KeyError, TypeError, ValueError):
        return None
    return values


def _run_main():
    _configure_runtime_environment()
    try:
        hybrid_discovery, paper_parser, wiki_bridge = _load_runtime_modules()
    except Exception as exc:
        print(f"[abort] Could not load Paper Agent runtime: {type(exc).__name__}: {exc}")
        return 1

    if _another_paper_agent_job_running():
        print("[abort] Another Paper Agent job is running. Let it finish first:")
        print("        CRISPR and VPC must never run concurrently.")
        return 3

    try:
        themes = _parse_curated_themes(RUNNER)
    except Exception as exc:
        print(f"[abort] Could not read curated VPC themes: {type(exc).__name__}: {exc}")
        return 1
    if not themes:
        print(f"[abort] No curated VPC themes found in {RUNNER}")
        return 1

    only = os.environ.get("ONLY", "").strip()
    start_at = os.environ.get("START_AT", "").strip()
    skip_download = os.environ.get("SKIP_DOWNLOAD", "0") == "1"
    download_only = os.environ.get("DOWNLOAD_ONLY", "0") == "1"
    workers = _download_workers()
    pdf_dir = Path(
        os.environ.get("SHARED_PDF_DIR", str(ROOT.parent / "data"))
    ).expanduser().resolve()

    print(f"[*] VPC themes defined: {len(themes)}")
    if only:
        print(f"[*] ONLY={only}")
    if start_at:
        print(f"[*] START_AT={start_at}")
    print(
        f"[*] Free/open-only cascade; download_workers={workers}; "
        "retry_unavailable_ttl="
        f"{os.environ.get('PAPER_AGENT_UNAVAILABLE_RETRY_DAYS', '30')}d"
    )
    if download_only:
        print("[*] DOWNLOAD_ONLY=1; Research Wiki ingestion is disabled.")

    totals = {"downloaded": 0, "unavailable": 0, "errors": 0}
    summary = []
    ingest_entries = []
    manifest_paths = [pdf_dir / "download_manifest.json"]
    started = not start_at
    selected = 0
    clean_access_outcomes = 0
    failed = False
    interrupted = False

    for index, (slug, prompt) in enumerate(themes, 1):
        if only and slug != only:
            continue
        if not started:
            if slug.startswith(start_at):
                started = True
            else:
                continue
        selected += 1

        outdir = OUT_ROOT / slug
        final_list = outdir / "hybrid_final_to_download.md"
        print(f"\n{'=' * 74}")
        print(f"[{index}/{len(themes)}] {slug}")
        print("=" * 74, flush=True)

        if final_list.is_file() and final_list.stat().st_size > 0:
            try:
                kept, _scope, _threshold = (
                    hybrid_discovery.load_approved_hybrid_decisions(
                        outdir,
                        expected_initial_keywords=prompt,
                        minimum_threshold=FINAL_THRESHOLD,
                        expected_ranking_model=hybrid_discovery.config.FILTERING_MODEL,
                    )
                )
                paper_parser.write_papers_to_markdown(kept, str(final_list))
                print("  [reuse] validated precision sidecars; skipping discovery.")
            except Exception as exc:
                print(
                    "  [stale] existing list failed precision validation; "
                    f"rerunning discovery ({type(exc).__name__})."
                )
                final_list.unlink(missing_ok=True)
        if not final_list.is_file() or final_list.stat().st_size == 0:
            outdir.mkdir(parents=True, exist_ok=True)
            try:
                discovery = hybrid_discovery.HybridDiscovery(max_workers=1)
                ranked, run_meta = discovery.run_discovery(
                    prompt,
                    output_dir=str(outdir),
                    stage1_threshold=STAGE1_THRESHOLD,
                    stage2_num_related=STAGE2_NUM_RELATED,
                    final_threshold=FINAL_THRESHOLD,
                    include_citations=True,
                    non_interactive=True,
                    run_synthesis=False,
                )
                if not isinstance(ranked, (list, tuple)):
                    raise TypeError("discovery returned an invalid ranked-paper list")
                kept = [
                    paper
                    for paper in ranked
                    if isinstance(paper, dict)
                    and paper.get("precision_decision") == "auto-download"
                ]
                scope = hybrid_discovery.ResearchScopeContract.from_dict(
                    run_meta["research_scope"]
                )
                effective_threshold = int(
                    run_meta["effective_download_threshold"]
                )
                hybrid_discovery.assert_download_invariant(
                    kept, scope, effective_threshold
                )
                paper_parser.write_papers_to_markdown(kept, str(final_list))
                print(
                    f"  [+] ranked={len(ranked)} "
                    f"kept(>={FINAL_THRESHOLD})={len(kept)}"
                )
            except KeyboardInterrupt:
                interrupted = True
                summary.append((slug, "discovery-interrupted", 0, 0, 0))
                print("\n[stopped] Interrupted during discovery. Checkpoints are saved.")
                break
            except Exception as exc:
                failed = True
                summary.append((slug, "discovery-failed", 0, 0, 0))
                print(f"  [!] discovery failed: {type(exc).__name__}: {exc}")
                continue

            if not final_list.is_file() or final_list.stat().st_size == 0:
                failed = True
                summary.append((slug, "no-list", 0, 0, 0))
                print("  [!] discovery completed without a non-empty ranked list.")
                continue

        if skip_download:
            summary.append((slug, "discovery-only", 0, 0, 0))
            continue
        if not final_list.is_file() or final_list.stat().st_size == 0:
            failed = True
            summary.append((slug, "no-list", 0, 0, 0))
            print("  [!] no ranked list is available for download.")
            continue

        try:
            approved, _scope, _threshold = (
                hybrid_discovery.load_approved_hybrid_decisions(
                    outdir,
                    expected_initial_keywords=prompt,
                    minimum_threshold=FINAL_THRESHOLD,
                    expected_ranking_model=hybrid_discovery.config.FILTERING_MODEL,
                )
            )
            paper_parser.write_papers_to_markdown(approved, str(final_list))
        except Exception as exc:
            failed = True
            summary.append((slug, "precision-invalid", 0, 0, 0))
            print(f"  [!] precision validation failed: {type(exc).__name__}: {exc}")
            continue

        result = None
        try:
            result = paper_parser.run_download(
                str(final_list), str(pdf_dir), max_workers=workers, auto_ingest=False
            )
        except KeyboardInterrupt as exc:
            interrupted = True
            report = getattr(exc, "report", None)
            values = _result_summary(report)
            if values:
                for key in totals:
                    totals[key] += values[key]
                summary.append(
                    (
                        slug,
                        "interrupted",
                        values["downloaded"],
                        values["unavailable"],
                        values["errors"],
                    )
                )
                print(
                    f"  -> status=interrupted downloaded={values['downloaded']} "
                    f"unavailable={values['unavailable']} "
                    f"pending={values['pending']} cancelled={values['cancelled']}"
                )
            else:
                summary.append((slug, "interrupted", 0, 0, 0))
            print("\n[stopped] Interrupted during download. Completed PDFs are saved.")
            result = report
        except Exception as exc:
            failed = True
            summary.append((slug, "download-error", 0, 0, 0))
            print(f"  [!] download failed: {type(exc).__name__}: {exc}")
            continue

        if isinstance(result, dict):
            ingest_entries.extend(approved)
            if result.get("manifest"):
                manifest_paths.append(result["manifest"])
        if interrupted:
            break

        values = _result_summary(result)
        if values is None:
            failed = True
            summary.append((slug, "invalid-result", 0, 0, 0))
            print("  [!] downloader returned no valid acquisition result")
            continue

        for key in totals:
            totals[key] += values[key]
        summary.append(
            (
                slug,
                values["status"],
                values["downloaded"],
                values["unavailable"],
                values["errors"],
            )
        )
        print(
            f"  -> status={values['status']} downloaded={values['downloaded']} "
            f"unavailable={values['unavailable']} errors={values['errors']}"
        )
        if values["status"] in {"complete", "partial"} and values["errors"] == 0:
            clean_access_outcomes += 1
        else:
            failed = True

    if ingest_entries and not skip_download and not download_only:
        try:
            pdf_paths = wiki_bridge.downloaded_pdf_paths(
                ingest_entries, manifest_paths
            )
            if pdf_paths:
                print(
                    f"[*] Ingesting {len(pdf_paths)} downloaded PDF(s) into Research Wiki..."
                )
                if wiki_bridge.ingest_pdfs(pdf_paths, pdf_folder=pdf_dir):
                    failed = True
                    print("[!] Research Wiki ingestion failed; downloaded PDFs remain saved.")
            else:
                print("[*] No accessible local PDFs to ingest into Research Wiki.")
        except Exception as exc:
            failed = True
            print(f"[!] Research Wiki ingestion failed: {type(exc).__name__}: {exc}")
    elif download_only:
        print("[*] Download-only selected; Research Wiki ingestion skipped.")

    if selected == 0:
        failed = True
        print("[!] ONLY/START_AT selected no curated VPC themes.")

    print(f"\n{'=' * 74}")
    print("VPC SUMMARY")
    print("=" * 74)
    for slug, status, downloaded, unavailable, errors in summary:
        print(
            f"  {slug:<38} {status:<22} +{downloaded:<4} "
            f"unavailable={unavailable} errors={errors}"
        )
    print(
        f"\nTotal newly downloaded: {totals['downloaded']}  "
        f"unavailable: {totals['unavailable']}  "
        f"software errors: {totals['errors']}"
    )
    print(f"PDFs now in {pdf_dir}: {len(list(pdf_dir.glob('*.pdf')))}")

    if interrupted:
        return 130
    if failed:
        return 1
    # Explicit discovery-only mode remains a successful discovery command. A
    # normal acquisition run succeeds only after complete/partial clean reports.
    if skip_download:
        return 0
    return 0 if clean_access_outcomes == selected and selected > 0 else 1


def main():
    try:
        lock_dir = _acquire_batch_lock()
    except _BatchLockError as exc:
        print(f"[abort] {exc}")
        return 3
    except OSError as exc:
        print(f"[abort] Could not acquire batch lock: {type(exc).__name__}: {exc}")
        return 3
    try:
        return _run_main()
    finally:
        _release_batch_lock(lock_dir)


if __name__ == "__main__":
    raise SystemExit(main())
