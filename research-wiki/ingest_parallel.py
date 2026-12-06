"""ingest_parallel.py — concurrent ingestion of PDFs with fingerprint-based caching.

Inspired by Understand-Anything's parallel ``file-analyzer`` agents (5 concurrent,
20–30 files per batch). Wraps the existing ``ResearchPaperExtractor`` so we don't
have to refactor it: each PDF runs in a worker thread, gated by an
``asyncio.Semaphore``. The genai client's ``TokenBucket`` already enforces
upstream rate limits, so workers will queue politely on 429s.

Cache keys are content fingerprints (sha256 of PDF bytes + extractor version + prompt
version) rather than file paths — so re-OCR'd PDFs and improved prompts both
invalidate correctly. State persists in ``pipeline_state.json``.

Usage::

    python3 ingest_parallel.py                       # default: ../data, 5 workers
    python3 ingest_parallel.py --pdf-folder /path/to/pdfs
    python3 ingest_parallel.py --workers 3 --skip-summary
    python3 ingest_parallel.py --dry-run             # show plan, don't process
    python3 ingest_parallel.py --force               # ignore cache + existing .md
"""
from __future__ import annotations

import argparse
import asyncio
import functools
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from pdf_extractor import ResearchPaperExtractor, paper_id_for
from pipeline_state import PipelineState, fingerprint_file, pipeline_job_lock

# Bump these to bust the cache after a prompt or extractor change.
EXTRACTOR_VERSION = "extractor:v4"  # v4: hybrid pdftext + title-run merging
SUMMARY_PROMPT_VERSION = "summary-prompt:v1"

DEFAULT_PDF_FOLDER = Path(__file__).resolve().parent.parent / "data"
DEFAULT_OUTPUT_FOLDER = Path(__file__).resolve().parent / "wiki" / "sources"
DEFAULT_TEXT_FOLDER = Path(__file__).resolve().parent / "raw" / "papers"


def _topic_for(pdf_path: Path, root: Path) -> str:
    if pdf_path.parent == root:
        return "uncategorized" if root.name == "data" else root.name
    return pdf_path.parent.name


def _version_tokens(skip_summary: bool, skip_pageindex: bool, paper_id: str) -> list[str]:
    return [
        EXTRACTOR_VERSION,
        RAW_PREPASS_VERSION,
        SUMMARY_PROMPT_VERSION if not skip_summary else "summary:skipped",
        "pageindex:on" if not skip_pageindex else "pageindex:off",
        f"paper-id:{paper_id}",
    ]


def _state_path_for_output(output_folder: str | Path) -> Path:
    """Keep checkpoints and flock scoped to the selected wiki output tree."""
    raw_output = Path(output_folder).expanduser()
    if not raw_output.is_absolute():
        raw_output = Path(__file__).resolve().parent / raw_output
    output = raw_output.resolve()
    wiki_root = output.parent
    return wiki_root / ".understand-anything" / "intermediate" / "pipeline_state.json"


def _stat_stamp(path: Path) -> tuple[int, int, int, int, int] | None:
    """Return the cheap mutable-file identity used before trusting cached bytes."""
    try:
        st = path.stat()
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    except OSError:
        return None


def _stamp_list(stamp) -> list[int] | None:
    return list(stamp) if stamp is not None else None


def _stat_matches(path: Path, stamp) -> bool:
    if stamp is None:
        return False
    current = _stat_stamp(path)
    return current is not None and list(current) == list(stamp)


def _canonical(path: Path) -> str:
    return str(path.expanduser().resolve())


def _run_fingerprint_map(pdfs: list[Path], pdf_root: Path, skip_summary: bool, skip_pageindex: bool) -> dict[Path, dict[str, str]]:
    """Compute both phase fingerprints once, guarded by immutable stat stamps."""
    out: dict[Path, dict[str, str]] = {}
    for pdf in pdfs:
        pid = paper_id_for(pdf, pdf_root)
        before = _stat_stamp(pdf)
        input_error = None
        raw_fp = ""
        ingest_fp = ""
        if before is None:
            input_error = "input missing or unreadable"
        else:
            try:
                raw_fp = fingerprint_file(pdf, RAW_PREPASS_VERSION, f"paper-id:{pid}")
                ingest_fp = fingerprint_file(pdf, *_version_tokens(skip_summary, skip_pageindex, pid))
            except OSError as exc:
                input_error = str(exc)
        after = _stat_stamp(pdf)
        if input_error is None and before != after:
            input_error = "input changed while fingerprinting"
        raw_key = f"{pid}|{RAW_PREPASS_VERSION}|{raw_fp}"
        ingest_key = (
            f"{pid}|{EXTRACTOR_VERSION}|{RAW_PREPASS_VERSION}|"
            f"{'summary' if not skip_summary else 'skip-summary'}|"
            f"{'pageindex' if not skip_pageindex else 'skip-pageindex'}|{ingest_fp}"
        )
        out[pdf] = {
            "paper_id": pid,
            "raw_fp": raw_fp,
            "ingest_fp": ingest_fp,
            "raw_key": raw_key,
            "ingest_key": ingest_key,
            "stat": _stamp_list(before),
            "input_error": input_error,
        }
    return out


def _artifact_paths(extractor: ResearchPaperExtractor, pdf_path: Path, paper_id: str) -> dict[str, Path]:
    if hasattr(extractor, "paper_paths"):
        return extractor.paper_paths(pdf_path, paper_id)
    return {
        "raw": extractor.text_folder / f"{paper_id}.md",
        "summary": extractor.output_folder / "uncategorized" / f"{paper_id}.md",
        "sidecar": extractor.text_folder / f"{paper_id}.summary.json",
        "tree": Path(__file__).resolve().parent.parent / "PageIndex" / "extracted_trees" / f"{paper_id}.tree.json",
    }


def _nonempty_file(path: Path | None) -> bool:
    try:
        return path is not None and path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _outputs_valid(
    payload: dict | None,
    paper_id: str,
    paths: dict[str, Path],
    *,
    skip_summary: bool,
    skip_pageindex: bool,
    allow_no_text: bool = False,
    input_fingerprint: str | None = None,
    raw_fingerprint: str | None = None,
    require_tree: bool | None = None,
) -> bool:
    """Validate ownership of mutable canonical artifacts by exact file stamps.

    Only schema-2 mutable-slot checkpoints are trusted. Older fingerprint-keyed
    entries remain readable on disk but cannot prove that the bytes currently at
    a reusable output path were produced from the same input.
    """
    if not isinstance(payload, dict) or payload.get("schema") != 2:
        return False
    if payload.get("paper_id") != paper_id:
        return False
    if input_fingerprint is not None and payload.get("input_fingerprint") != input_fingerprint:
        return False
    if raw_fingerprint is not None and payload.get("raw_input_fingerprint") != raw_fingerprint:
        return False
    flags = payload.get("flags")
    if flags != {"skip_summary": bool(skip_summary), "skip_pageindex": bool(skip_pageindex)}:
        return False
    recorded_paths = payload.get("paths")
    if not isinstance(recorded_paths, dict):
        return False
    for name in ("raw", "summary", "tree", "sidecar"):
        expected = paths.get(name)
        if expected is not None and recorded_paths.get(name) != _canonical(expected):
            return False
    if payload.get("skipped_no_text"):
        return allow_no_text

    stamps = payload.get("stamps")
    if not isinstance(stamps, dict):
        return False

    def valid_required(name: str) -> bool:
        path = paths.get(name)
        stamp = stamps.get(name)
        return (
            path is not None
            and _nonempty_file(path)
            and isinstance(stamp, list)
            and _stat_matches(path, stamp)
        )

    if not valid_required("raw"):
        return False
    if not skip_summary and not valid_required("summary"):
        return False
    if require_tree is None:
        require_tree = not skip_pageindex
    if require_tree and not valid_required("tree"):
        return False
    # The summary JSON sidecar is optional for successful single-stage summaries.
    # If a completion did produce it, validate its ownership too; absence is fine.
    sidecar_stamp = stamps.get("sidecar")
    if sidecar_stamp is not None:
        sidecar = paths.get("sidecar")
        if sidecar is None or not _nonempty_file(sidecar) or not _stat_matches(sidecar, sidecar_stamp):
            return False
    return True


def _checkpoint_payload(
    ids: dict[str, str],
    paths: dict[str, Path],
    *,
    raw_phase: bool,
    skip_summary: bool,
    skip_pageindex: bool,
    no_text: bool = False,
) -> dict:
    """Small durable checkpoint: paths, stamps, fingerprints, and flags only."""
    payload = {
        "schema": 2,
        "paper_id": ids["paper_id"],
        "input_fingerprint": ids["raw_fp"] if raw_phase else ids["ingest_fp"],
        "raw_input_fingerprint": ids["raw_fp"],
        "ingest_input_fingerprint": ids["ingest_fp"],
        "flags": {"skip_summary": bool(skip_summary), "skip_pageindex": bool(skip_pageindex)},
        "paths": {name: _canonical(path) for name, path in paths.items() if isinstance(path, Path)},
        "stamps": {},
    }
    if no_text:
        payload["skipped_no_text"] = True
        return payload
    for name in ("raw", "summary", "tree", "sidecar"):
        if raw_phase and name == "sidecar":
            continue
        path = paths.get(name)
        if path is not None and _nonempty_file(path):
            stamp = _stat_stamp(path)
            if stamp is not None:
                payload["stamps"][name] = list(stamp)
    return payload


def _raw_slot(paths: dict[str, Path]) -> str:
    return _canonical(paths["raw"])


def _ingest_slot(paths: dict[str, Path]) -> str:
    return _canonical(paths["summary"])


def _process_one(extractor: ResearchPaperExtractor, pdf_path: Path,
                 skip_summary: bool, skip_pageindex: bool = False,
                 paper_id: str | None = None, force_raw: bool = False,
                 pdf_fingerprint: str | None = None) -> tuple[str, dict | None]:
    """Synchronous worker — called via run_in_executor."""
    topic = _topic_for(pdf_path, extractor.pdf_folder)
    try:
        data = extractor.process_single_pdf(
            pdf_path,
            topic,
            skip_summary=skip_summary,
            skip_pageindex=skip_pageindex,
            paper_id=paper_id,
            force_raw=force_raw,
            pdf_fingerprint=pdf_fingerprint,
        )
    except Exception as exc:
        return ("error", {"pdf": str(pdf_path), "error": str(exc)})
    if not data or data.get("extraction_method") == "failed":
        details = {
            "pdf": str(pdf_path),
            "error": (data or {}).get("error") or "paper processing failed",
        }
        if (data or {}).get("raw_refreshed"):
            details["raw_refreshed"] = True
            details["raw_path"] = data.get("raw_path")
        if (data or {}).get("retryable"):
            details["retryable"] = True
            return ("provider_unavailable", details)
        if (data or {}).get("skipped_no_text"):
            # Scanned/junk PDF with no extractable text layer — not a failure.
            return ("no_text", data)
        # A failed paper is an error for process exit status; silently exiting 0
        # made large batches look successful even when every paper failed.
        return ("error", details)
    if not skip_summary and "ai_structured_summary" in data:
        pid = paper_id or data.get("paper_id") or paper_id_for(pdf_path, extractor.pdf_folder)
        md_file = extractor.output_folder / "uncategorized" / f"{pid}.md"
        try:
            extractor.update_wiki_indexes(pid, md_file, data["ai_structured_summary"])
        except Exception as exc:
            return ("error", {"pdf": str(pdf_path), "error": f"index update failed: {exc}"})
    return ("ok", data)


async def _run_all(pdfs: list[Path], extractor: ResearchPaperExtractor,
                    state: PipelineState, workers: int, skip_summary: bool,
                    force: bool, dry_run: bool, skip_pageindex: bool = False,
                    fp_map: dict[Path, dict[str, str]] | None = None,
                    prepass_used: bool = False) -> dict:
    """Schedule PDFs, validating mutable artifact ownership before cache use."""
    sem = asyncio.Semaphore(workers)
    provider_unavailable = asyncio.Event()
    loop = asyncio.get_running_loop()
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ingest")
    results = {"ok": 0, "failed": 0, "error": 0, "skipped_cache": 0,
               "skipped_existing": 0, "skipped_no_text": 0,
               "deferred_provider": 0, "errors": []}
    started = time.monotonic()
    fp_map = fp_map or _run_fingerprint_map(pdfs, extractor.pdf_folder, skip_summary, skip_pageindex)
    terminal_lines: list[str] = []

    def defer(pdf_path: Path) -> None:
        results["deferred_provider"] += 1
        terminal_lines.append(f"__DEFERRED__\t{pdf_path.resolve()}")

    async def _bounded(idx: int, pdf_path: Path) -> None:
        if provider_unavailable.is_set():
            defer(pdf_path)
            return

        ids = fp_map[pdf_path]
        paper_id = ids["paper_id"]
        paths = _artifact_paths(extractor, pdf_path, paper_id)
        if dry_run:
            print(f"  [{idx + 1:>4}/{len(pdfs)}] would process {pdf_path.name}")
            return
        async with sem:
            # Re-check after waiting: a replaced input must not consume the old
            # fingerprint's completion, and a provider outage must not penalize it.
            if provider_unavailable.is_set():
                defer(pdf_path)
                return
            if ids.get("input_error") or not _stat_matches(pdf_path, ids.get("stat")):
                print(f"  [{idx + 1:>4}/{len(pdfs)}] ↺ defer {pdf_path.name} (input changed or unreadable)")
                defer(pdf_path)
                return

            if not force:
                cached = state.get("ingest", _ingest_slot(paths))
                if cached and _outputs_valid(
                    cached.get("payload") if isinstance(cached, dict) else None,
                    paper_id,
                    paths,
                    skip_summary=skip_summary,
                    skip_pageindex=skip_pageindex,
                    allow_no_text=True,
                    input_fingerprint=ids["ingest_fp"],
                    raw_fingerprint=ids["raw_fp"],
                ):
                    results["skipped_cache"] += 1
                    terminal_lines.append(f"__DONE__\t{pdf_path.resolve()}")
                    return

            raw_cached = state.get("raw_prepass", _raw_slot(paths))
            raw_valid = (not force or prepass_used) and _outputs_valid(
                raw_cached.get("payload") if isinstance(raw_cached, dict) else None,
                paper_id,
                paths,
                skip_summary=True,
                skip_pageindex=skip_pageindex,
                allow_no_text=False,
                input_fingerprint=ids["raw_fp"],
                raw_fingerprint=ids["raw_fp"],
                require_tree=False,
            )
            force_raw = not raw_valid
            cached_raw_stamp = _stat_stamp(paths["raw"]) if (raw_valid and not force_raw) else None
            sidecar_stamp_before = _stat_stamp(paths["sidecar"])
            print(f"  [{idx + 1:>4}/{len(pdfs)}] start {pdf_path.name}")
            t0 = time.monotonic()
            status, payload = await loop.run_in_executor(
                pool,
                functools.partial(
                    _process_one,
                    extractor,
                    pdf_path,
                    skip_summary,
                    skip_pageindex,
                    paper_id,
                    force_raw,
                    ids["ingest_fp"],
                ),
            )
            dt = time.monotonic() - t0

            if not _stat_matches(pdf_path, ids.get("stat")):
                print(f"  [{idx + 1:>4}/{len(pdfs)}] ↺ defer {pdf_path.name} (input changed during processing)")
                defer(pdf_path)
                return
            if cached_raw_stamp is not None and not _stat_matches(paths["raw"], cached_raw_stamp):
                print(f"  [{idx + 1:>4}/{len(pdfs)}] ↺ defer {pdf_path.name} (cached raw artifact changed during processing)")
                defer(pdf_path)
                return

            # With --skip-prepass, raw extraction is refreshed inline. Preserve
            # that successful raw phase even when optional summary postprocessing
            # later fails, so the next run does not redo the expensive extraction.
            if (payload or {}).get("raw_refreshed"):
                raw_payload = _checkpoint_payload(
                    ids, paths, raw_phase=True,
                    skip_summary=True, skip_pageindex=skip_pageindex,
                )
                if _outputs_valid(
                    raw_payload, paper_id, paths,
                    skip_summary=True, skip_pageindex=skip_pageindex,
                    input_fingerprint=ids["raw_fp"],
                    raw_fingerprint=ids["raw_fp"],
                    require_tree=False,
                ):
                    state.mark_done("raw_prepass", _raw_slot(paths), payload=raw_payload)

            completion = _checkpoint_payload(
                ids, paths, raw_phase=False,
                skip_summary=skip_summary, skip_pageindex=skip_pageindex,
                no_text=(status == "no_text"),
            )
            sidecar_stamp_after = completion.get("stamps", {}).get("sidecar")
            if (sidecar_stamp_before is not None and sidecar_stamp_after is not None
                    and list(sidecar_stamp_before) == list(sidecar_stamp_after)):
                completion["stamps"].pop("sidecar", None)
            valid_outputs = _outputs_valid(
                completion,
                paper_id,
                paths,
                skip_summary=skip_summary,
                skip_pageindex=skip_pageindex,
                allow_no_text=True,
                input_fingerprint=ids["ingest_fp"],
                raw_fingerprint=ids["raw_fp"],
            )
            if status == "ok" and valid_outputs:
                state.mark_done("ingest", _ingest_slot(paths), payload=completion)
                results["ok"] += 1
                tree_note = f" [tree: {Path(payload['pageindex_tree']).name}]" if (payload and payload.get("pageindex_tree")) else ""
                print(f"  [{idx + 1:>4}/{len(pdfs)}] ✓     {pdf_path.name}  ({dt:.1f}s){tree_note}")
                terminal_lines.append(f"__DONE__\t{pdf_path.resolve()}")
            elif status == "no_text" and valid_outputs:
                state.mark_done("ingest", _ingest_slot(paths), payload=completion)
                results["skipped_no_text"] += 1
                print(f"  [{idx + 1:>4}/{len(pdfs)}] ⤷ skip  {pdf_path.name} (no extractable text)")
                terminal_lines.append(f"__DONE__\t{pdf_path.resolve()}")
            elif status == "provider_unavailable":
                results["error"] += 1
                detail = {
                    "pdf": str(pdf_path),
                    "error": str((payload or {}).get("error") or "provider unavailable"),
                }
                results["errors"].append(detail)
                if not provider_unavailable.is_set():
                    provider_unavailable.set()
                    print("  [!] General Compute is unavailable; deferring all remaining "
                          "uncached PDFs for a safe resume.")
                print(f"  [{idx + 1:>4}/{len(pdfs)}] ↺ defer {pdf_path.name}: {detail['error']}")
                defer(pdf_path)
            elif status in {"error", "failed", "no_text", "ok"}:
                results["error"] += 1
                detail = {
                    "pdf": str((payload or {}).get("pdf") or pdf_path),
                    "error": str((payload or {}).get("error") or "processing failed"),
                }
                if status in {"ok", "no_text"} and not valid_outputs:
                    detail = {"pdf": str(pdf_path), "error": "required output missing, empty, or not owned by this input"}
                results["errors"].append(detail)
                print(f"  [{idx + 1:>4}/{len(pdfs)}] ✗  error  {pdf_path.name}: {detail['error']}")
                terminal_lines.append(f"__FAILED__\t{pdf_path.resolve()}")
            else:
                results["error"] += 1
                results["errors"].append({"pdf": str(pdf_path), "error": "unknown processing state"})
                terminal_lines.append(f"__FAILED__\t{pdf_path.resolve()}")

    try:
        await asyncio.gather(*(_bounded(i, p) for i, p in enumerate(pdfs)))
    finally:
        pool.shutdown(wait=True)

    if not dry_run:
        # Terminal success markers are emitted only after the complete batch of
        # checkpoint deltas is durable. This also avoids rewriting the JSON once
        # per paper.
        state.save()
    for line in terminal_lines:
        print(line)

    results["wall_seconds"] = round(time.monotonic() - started, 1)
    return results


# Phase token for the deterministic raw-extraction step. Bump this when the
# extractor version or the output format changes — that busts the cache and
# triggers re-extraction even on PDFs whose .md file already exists.
#
# v1: raw OpenDataLoader layout-dump JSON, full markdown with pipe-tables and image embeds.
# v2: post-processed slim JSON ({tables, equations} only, structure preserved as
#     2D arrays), markdown rewritten with {{TAB_n_<paper>}}/{{EQ_n_<paper>}}
#     placeholders, image embeds stripped.
# v3: pymupdf4llm primary with Datalab fallback; markdown only, no JSON sidecar.
# v4: hybrid pdftext primary (recovered headings) with pymupdf4llm fallback.
#     Superseded before completion (run crashed; marks from a stale-promoting
#     smoke run made v4 untrustworthy) — v5 is the clean slate.
# v5: hybrid pdftext primary; planner no longer promotes stale .md, so version
#     bumps and crash recovery re-extract exactly the unmarked files.
# v6: title-run merging (wrapped multi-line titles become one `#` section).
# v7: indra-ocr primary with sanitize_ocr_math normalization.
# v8: liteparse + ocria-nano primary (replaces indra-ocr).
# v9: column-aware block re-sort renderer (liteparse_blocks.py).
# v10: PyMuPDF digital-first embedded-text extractor (digital_pdf_extractor.py)
#      with explicit per-page fidelity markers/manifest, booktabs & ruled-table
#      recovery, and currency-safe OCR math sanitization.
RAW_PREPASS_VERSION = "raw-prepass:v10-digital-fidelity"


def _bulk_raw_prepass(extractor: ResearchPaperExtractor, pdfs: list[Path],
                     batch_workers: int,
                     force: bool, state: PipelineState | None = None,
                     skip_pageindex: bool = False,
                     fp_map: dict[Path, dict[str, str]] | None = None) -> dict:
    """Extract raw markdown for all PDFs before the AI worker pool starts."""
    fp_map = fp_map or _run_fingerprint_map(pdfs, extractor.pdf_folder, True, skip_pageindex)
    plan = []
    input_deferred = 0
    for pdf_path in pdfs:
        ids = fp_map[pdf_path]
        paper_id = ids["paper_id"]
        paths = _artifact_paths(extractor, pdf_path, paper_id)
        cache_hit = False
        if ids.get("input_error") or not _stat_matches(pdf_path, ids.get("stat")):
            input_deferred += 1
            continue
        if not force and state is not None:
            cached = state.get("raw_prepass", _raw_slot(paths))
            payload = cached.get("payload") if isinstance(cached, dict) else None
            cache_hit = _outputs_valid(
                payload,
                paper_id,
                paths,
                skip_summary=True,
                skip_pageindex=skip_pageindex,
                allow_no_text=False,
                input_fingerprint=ids["raw_fp"],
                raw_fingerprint=ids["raw_fp"],
                require_tree=False,
            )
        if not cache_hit:
            if force and state is not None:
                state.clear("raw_prepass", _raw_slot(paths))
            plan.append((pdf_path, paths["raw"], paper_id, ids, paths))

    summary = {"prepass_total": len(pdfs), "prepass_to_extract": len(plan),
               "prepass_ok": 0, "prepass_failed": input_deferred,
               "prepass_seconds": 0.0}
    if not plan:
        return summary

    print(f"\n📦 Raw pre-pass: {len(plan)} PDFs (LiteParse/OCRia-nano, Datalab API/4llm fallback)\n")
    t0 = time.monotonic()
    from concurrent.futures import ThreadPoolExecutor as _TPE

    def _do_extract(item):
        pdf_path, text_path, paper_id, ids, paths = item
        t_start = time.monotonic()
        try:
            md = extractor._extract_raw_text(pdf_path, None, text_path, force=True)
        except Exception as exc:
            print(f"  ✗ pre-pass failed: {pdf_path.name}: {exc}")
            return (pdf_path, None, False)
        elapsed = time.monotonic() - t_start
        tree_payload = None
        if md and not skip_pageindex:
            try:
                from pageindex_ingest_hook import hook_pageindex_index
                tree_payload = hook_pageindex_index(
                    pdf_path,
                    md_path=text_path,
                    paper_id=paper_id,
                    pdf_fingerprint=ids["ingest_fp"],
                )
            except Exception:
                tree_payload = None
        payload = _checkpoint_payload(
            ids,
            paths,
            raw_phase=True,
            skip_summary=True,
            skip_pageindex=skip_pageindex,
        )
        ok = bool(md) and _stat_matches(pdf_path, ids.get("stat")) and _outputs_valid(
            payload,
            paper_id,
            paths,
            skip_summary=True,
            skip_pageindex=skip_pageindex,
            allow_no_text=False,
            input_fingerprint=ids["raw_fp"],
            raw_fingerprint=ids["raw_fp"],
            require_tree=False,
        )
        if ok:
            print(f"  ✓ pre-pass: {pdf_path.name} ({elapsed:.1f}s)")
        else:
            print(f"  ✗ pre-pass failed ({elapsed:.1f}s): {pdf_path.name}")
        return (pdf_path, payload, ok)

    with _TPE(max_workers=min(batch_workers, len(plan))) as ex:
        futures = [ex.submit(_do_extract, item) for item in plan]
        for f in futures:
            pdf_path, payload, ok = f.result()
            if not ok:
                summary["prepass_failed"] += 1
                continue
            summary["prepass_ok"] += 1
            if state is not None:
                ids = fp_map[pdf_path]
                paths = _artifact_paths(extractor, pdf_path, ids["paper_id"])
                state.mark_done("raw_prepass", _raw_slot(paths), payload=payload)

    if state is not None:
        state.save()

    summary["prepass_seconds"] = round(time.monotonic() - t0, 1)
    print(f"\n✅ Raw pre-pass done: {summary['prepass_ok']} ok, "
          f"{summary['prepass_failed']} failed, {summary['prepass_seconds']}s wall.\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-folder", default=str(DEFAULT_PDF_FOLDER),
                        help=f"Root folder containing PDFs (default {DEFAULT_PDF_FOLDER})")
    parser.add_argument("--output-folder", default=str(DEFAULT_OUTPUT_FOLDER),
                        help="Where extracted markdown lands (default wiki/sources)")
    parser.add_argument("--text-folder", default=str(DEFAULT_TEXT_FOLDER),
                        help="Where raw extracted markdown lands (default raw/papers)")
    parser.add_argument("--workers", type=int, default=7,
                        help="Max concurrent PDFs in the AI phase (default 7; "
                             "7 workers × 7 GC keys = 1 worker/key, well within "
                             "1M TPM / 100 RPM per key limits)")
    parser.add_argument("--skip-summary", action="store_true",
                        help="Run extraction phases only; skip the LLM summary phase")
    parser.add_argument("--force", action="store_true",
                        help="Ignore the fingerprint cache and existing markdown files")
    parser.add_argument("--limit", type=int, default=0,
                        help="Process at most N PDFs (0 = no limit). Useful for smoke tests.")
    parser.add_argument("--dry-run", action="store_true",
                        help="List what would be processed without doing the work")
    parser.add_argument("--no-rollup", action="store_true",
                        help="Skip the automatic seed-page summary rollup that runs after ingest")
    # Bulk pre-pass tuning. Defaults are tuned for a ~10-core machine.
    parser.add_argument("--skip-prepass", action="store_true",
                        help="Skip the bulk raw pre-pass. "
                             "Per-PDF extraction will then happen inline in each worker, which "
                             "is significantly slower on cold caches.")
    parser.add_argument("--batch-workers", type=int, default=12,
                        help="Max concurrent extractions in the pre-pass (default 12; "
                             "cap at 12 workers per taste guidance).")
    parser.add_argument("--skip-pageindex", action="store_true",
                        help="Skip PageIndex hierarchical tree generation")
    parser.add_argument("pdf_files", nargs="*", default=[],
                        help="Specific PDF files to process (overrides --pdf-folder directory scan)")
    args = parser.parse_args(argv)

    if args.pdf_files:
        resolved_pdfs = [Path(f).expanduser().resolve() for f in args.pdf_files]
        pdfs = list(dict.fromkeys(resolved_pdfs))
        invalid = [p for p in pdfs if not p.exists() or p.suffix.lower() != ".pdf"]
        if invalid:
            print(f"ERROR: Invalid or missing PDF file(s): {[str(p) for p in invalid]}", file=sys.stderr)
            return 2
        pdf_root = Path(args.pdf_folder).expanduser().resolve()
    else:
        pdf_root = Path(args.pdf_folder).expanduser().resolve()
        if not pdf_root.exists():
            print(f"ERROR: pdf folder not found: {pdf_root}", file=sys.stderr)
            return 2
        pdfs = sorted(pdf_root.rglob("*.pdf"))
        if args.limit > 0:
            pdfs = pdfs[:args.limit]

    if not pdfs:
        if args.pdf_files:
            print("No valid PDFs specified.")
        else:
            print(f"No PDFs under {pdf_root}")
        return 0

    if args.dry_run:
        print(f"PDFs found     : {len(pdfs)}")
        for i, pdf in enumerate(pdfs):
            print(f"  [{i + 1:>4}/{len(pdfs)}] would process {pdf}")
        return 0

    state_path = _state_path_for_output(args.output_folder)
    with pipeline_job_lock(state_path):
        fp_map = _run_fingerprint_map(pdfs, pdf_root, args.skip_summary, args.skip_pageindex)
        return_code = _run_locked_job(args, pdfs, pdf_root, fp_map, state_path)
    return return_code


def _run_locked_job(args, pdfs: list[Path], pdf_root: Path, fp_map: dict[Path, dict[str, str]], state_path: Path) -> int:
    extractor = ResearchPaperExtractor(
        pdf_folder=str(pdf_root),
        output_folder=args.output_folder,
        text_folder=args.text_folder,
    )

    state = PipelineState(state_path)
    print(f"PDFs found     : {len(pdfs)}")
    print(f"Output folder  : {args.output_folder}")
    print(f"Workers (AI)   : {args.workers}")
    print(f"Force          : {args.force}")
    print(f"Skip summary   : {args.skip_summary}")
    print(f"Skip pageindex : {args.skip_pageindex}")
    print(f"Skip prepass   : {args.skip_prepass}")
    if not args.skip_prepass:
        print(f"Prepass        : LiteParse/OCRia-nano (Datalab API/4llm fallback), workers={args.batch_workers}")
    print(f"State file     : {state.path}")
    print(f"Cached steps   : {state.stats() or '(empty)'}")
    print()

    # Phase 1: bulk-extract raw markdown via the shared extractor
    # (LiteParse/OCRia-nano, Datalab API/4llm fallback). After this returns, every PDF has a .md
    # file, so the per-PDF AI worker pool below skips extraction and just does
    # summary + seed pages.
    prepass_summary = {"prepass_total": 0, "prepass_to_extract": 0,
                       "prepass_ok": 0, "prepass_failed": 0, "prepass_seconds": 0.0}
    if not args.skip_prepass:
        prepass_summary = _bulk_raw_prepass(
            extractor=extractor, pdfs=pdfs,
            batch_workers=args.batch_workers,
            force=args.force,
            state=state,
            skip_pageindex=args.skip_pageindex,
            fp_map=fp_map,
        )

    results = asyncio.run(_run_all(
        pdfs, extractor, state, args.workers, args.skip_summary, args.force, False, args.skip_pageindex, fp_map,
        prepass_used=not args.skip_prepass,
    ))

    print()
    print("=" * 50)
    print(" PARALLEL INGEST SUMMARY")
    print("=" * 50)
    print(f" Total PDFs       : {len(pdfs)}")
    print(f" Pre-pass extracted: {prepass_summary['prepass_ok']}/{prepass_summary['prepass_to_extract']} "
          f"({prepass_summary['prepass_seconds']}s)")
    print(f" Processed (ok)   : {results['ok']}")
    print(f" Failed           : {results['failed']}")
    print(f" Errors           : {results['error']}")
    print(f" Deferred (provider): {results['deferred_provider']}")
    print(f" Skipped (cache)  : {results['skipped_cache']}")
    print(f" Skipped (exists) : {results['skipped_existing']}")
    print(f" Skipped (no text): {results['skipped_no_text']}")
    print(f" PageIndex synced : {'Disabled (--skip-pageindex)' if args.skip_pageindex else 'Enabled (PageIndex/extracted_trees/)'}")
    print(f" Wall time        : {results['wall_seconds']}s")
    if results["errors"]:
        print("\nFirst errors:")
        for e in results["errors"][:5]:
            print(f"  - {Path(e['pdf']).name}: {e['error']}")
    print("=" * 50)

    # Auto-rollup: refresh the **Summary** of seed pages this run touched, so an
    # entity newly cited by this batch gets its cross-source summary updated
    # without a separate command. Fingerprint-gated in run_rollup, so only pages
    # whose findings actually changed cost an LLM call.
    if (not args.dry_run and not args.skip_summary and not args.no_rollup
            and results["ok"] > 0):
        seed_pages = [p for p in getattr(extractor, "_run_touched_files", set())
                      if p.parent.name in ("entities", "concepts")]
        if seed_pages:
            print(f"\n🔄 Rolling up {len(seed_pages)} touched seed pages (only those with new findings)...")
            from rollup_summaries import run_rollup
            r = run_rollup(apply=True, workers=args.workers, pages=seed_pages)
            print(f" Rolled up {r['done']}; {r['skipped']} unchanged; {r['failed']} failed.")

    return 0 if results["error"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
