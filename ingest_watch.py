#!/usr/bin/env python3
"""ingest_watch.py — auto-ingest pipeline that watches data/ for new PDFs.

Run as a daemon to automatically process new PDFs as they appear:

    python3 ingest_watch.py                    # watch ../data, use defaults
    python3 ingest_watch.py --folder ../data   # explicit folder
    python3 ingest_watch.py --once             # single pass (no daemon)
    python3 ingest_watch.py --limit 5          # process max 5 per batch

The watcher uses simple polling (no external deps). On each poll it:
  1. Scans for *.pdf files under --folder that have mtime newer than last run
  2. Feeds them to ingest_parallel.py in batches
  3. Records the latest mtime as the checkpoint

Logs go to: wiki/.understand-anything/intermediate/ingest_watch.log
"""
from __future__ import annotations

import argparse
import atexit
import datetime
import fcntl
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# Match the PDF renamer's author_year_title convention
CONVENTION_REGEX = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_-]*_(?:unknown|(?:19|20)\d{2})_[A-Za-z0-9][A-Za-z0-9_-]*$')
BUILD_FILENAME_REGEX = re.compile(r'^[A-Za-z0-9_-]{1,40}_(?:YYYY|(?:19|20)\d{2})_[A-Za-z0-9_-]{1,80}_[0-9a-f]{10}$')
PARTIAL_SUFFIXES = ('.part', '.partial', '.tmp', '.download', '.crdownload')


def _accepted_pdf_name(path: Path) -> bool:
    stem = path.stem
    if not stem or stem.startswith('.') or any(part.startswith('.') for part in path.parts):
        return False
    lower = path.name.lower()
    if any(lower.endswith(suffix) for suffix in PARTIAL_SUFFIXES):
        return False
    return bool(CONVENTION_REGEX.match(stem) or BUILD_FILENAME_REGEX.match(stem))


def _stat_stamp(path: Path) -> tuple[int, int, int, int, int] | None:
    """Cheap mutable-file identity: no byte reads and no per-file sleep."""
    try:
        st = path.stat()
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    except OSError:
        return None


def _stamp_equal(left, right) -> bool:
    return isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)) and list(left) == list(right)


def _legacy_record_adopted(path: Path, stamp, since_mtime: float) -> bool:
    """Treat pre-stamp terminal records as complete only for files unchanged then."""
    try:
        return path.stat().st_mtime <= since_mtime
    except OSError:
        return False


def _scan_pdf_stamps(folder: Path, since_mtime: float, processed: dict | set | list | None = None) -> list[tuple[Path, tuple]]:
    """Scan accepted PDFs and return cheap input stamps, oldest first."""
    if not folder.exists():
        return []
    processed = processed or {}
    if isinstance(processed, dict):
        processed_records = processed
    else:
        processed_records = {str(Path(p).resolve()): None for p in processed}
    rows = []
    for p in folder.rglob('*.pdf'):
        if not _accepted_pdf_name(p):
            continue
        stamp = _stat_stamp(p)
        if stamp is None:
            continue
        key = str(p.resolve())
        if key in processed_records:
            record = processed_records.get(key)
            if _stamp_equal(record, stamp):
                continue
            if not isinstance(record, (list, tuple)) and _legacy_record_adopted(p, stamp, since_mtime):
                continue
        rows.append((p, stamp))
    rows.sort(key=lambda item: item[1][3])
    return rows


WIKI_ROOT = Path(__file__).resolve().parent / "research-wiki"
LOG_DIR = WIKI_ROOT / ".understand-anything" / "intermediate"
STATE_FILE = LOG_DIR / "ingest_watch_state.json"
LOG_FILE = LOG_DIR / "ingest_watch.log"
PID_FILE = LOG_DIR / "ingest_watch.pid"
LOCK_FILE = LOG_DIR / "ingest_watch.lock"
_LOCK_HANDLE = None


def _check_and_acquire_lock() -> None:
    """Hold one flock for the watcher lifetime; no PID-file check race."""
    global _LOCK_HANDLE
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    handle = LOCK_FILE.open('a+b')
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        print("ingest_watch.py is already running")
        sys.exit(0)
    _LOCK_HANDLE = handle
    PID_FILE.write_text(str(os.getpid()), encoding='utf-8')

    def _cleanup_pid():
        try:
            PID_FILE.unlink(missing_ok=True)
        except Exception:
            pass

    atexit.register(_cleanup_pid)


def _log(msg: str) -> None:
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _load_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {"last_mtime": 0, "last_run": None, "processed": []}


def _save_state(state: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix='.ingest_watch_state.', suffix='.tmp', dir=str(LOG_DIR))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(state, f, indent=2, default=str)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, STATE_FILE)
    finally:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass


def _find_new_pdfs(folder: Path, since_mtime: float, processed: dict | set | list | None = None) -> list[Path]:
    """Compatibility wrapper returning only paths for existing callers/tests."""
    return [p for p, _stamp in _scan_pdf_stamps(folder, since_mtime, processed)]


def _normalise_legacy_processed(state: dict) -> bool:
    """One-time adoption of legacy terminal path records without reading bytes."""
    processed = state.get("processed", {})
    if not isinstance(processed, dict):
        processed = {str(Path(p).resolve()): None for p in processed}
    since = float(state.get("last_mtime") or 0)
    changed = not isinstance(state.get("processed"), dict)
    for key, record in list(processed.items()):
        if isinstance(record, (list, tuple)) and len(record) == 5:
            continue
        path = Path(key)
        stamp = _stat_stamp(path)
        if stamp is not None and _legacy_record_adopted(path, stamp, since):
            processed[key] = list(stamp)
            changed = True
    state["processed"] = processed
    return changed



def _stabilize_batch(rows: list[tuple[Path, tuple]], delay: float = 0.05) -> list[tuple[Path, tuple]]:
    """One batch-level short stability check for newly seen paths, not per file."""
    if not rows:
        return rows
    time.sleep(delay)
    return [(p, stamp) for p, stamp in rows if _stat_matches_stamp(p, stamp)]


DONE_MARKER = "__DONE__"
FAILED_MARKER = "__FAILED__"
DEFERRED_MARKER = "__DEFERRED__"
MAX_INGEST_ATTEMPTS = 3   # give up on a PDF after this many failed ingest runs


def _run_ingest(pdfs: list[Path], workers: int, dry_run: bool) -> dict[str, set[str]] | None:
    """Run exact existing paths and classify terminal markers.

    Missing markers and timeouts are inconclusive, not failures; only explicit
    __FAILED__ output increments permanent-failure accounting.
    """
    empty = {"done": set(), "failed": set(), "deferred": set()}
    if not pdfs:
        return empty
    existing_pdfs = [p for p in pdfs if p.exists()]
    if not existing_pdfs:
        _log("All detected PDFs were already removed or renamed before processing.")
        return empty
    _log(f"Running ingest_parallel in BULK on {len(existing_pdfs)} PDF(s)")
    if dry_run:
        print(f"dry-run: would process {', '.join(str(p) for p in existing_pdfs)}")
        return None

    cmd = [
        sys.executable, str(WIKI_ROOT / "ingest_parallel.py"),
        "--workers", str(workers),
    ] + [str(p) for p in existing_pdfs]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        markers = {"done": set(), "failed": set(), "deferred": set()}
        requested = {str(p.resolve()) for p in existing_pdfs}
        if result.stdout:
            for line in result.stdout.split("\n"):
                if line.startswith(DONE_MARKER):
                    value = line[len(DONE_MARKER):].strip()
                    if value in requested:
                        markers["done"].add(value)
                elif line.startswith(FAILED_MARKER):
                    value = line[len(FAILED_MARKER):].strip()
                    if value in requested:
                        markers["failed"].add(value)
                elif line.startswith(DEFERRED_MARKER):
                    value = line[len(DEFERRED_MARKER):].strip()
                    if value in requested:
                        markers["deferred"].add(value)
        if result.returncode == 0:
            _log("  ✓ Bulk ingest completed successfully")
            if result.stdout:
                summary_lines = []
                capture = False
                for line in result.stdout.split("\n"):
                    if "PARALLEL INGEST SUMMARY" in line:
                        capture = True
                    if capture and line.strip():
                        summary_lines.append(f"    {line}")
                if summary_lines:
                    _log("Summary:\n" + "\n".join(summary_lines))
        else:
            _log(f"  ✗ Bulk ingest exited with code {result.returncode}; unmarked PDFs will be retried")
            if result.stderr:
                for line in result.stderr.strip().split("\n")[:5]:
                    _log(f"    {line}")
        inconclusive = len(existing_pdfs) - len(markers["done"] | markers["failed"] | markers["deferred"])
        if inconclusive:
            _log(f"  {inconclusive} PDF(s) had no terminal marker; leaving attempts unchanged for next poll")
        return markers
    except subprocess.TimeoutExpired:
        _log("  ✗ Bulk ingest timed out (>30 min); leaving attempts unchanged for next poll")
        return empty
    except Exception as e:
        _log(f"  ✗ Bulk ingest error before terminal markers: {e}")
        return empty


def _record_batch(state: dict, new_pdfs: list[Path], result: dict[str, set[str]] | None,
                  batch_stamps: dict[str, list[int] | tuple] | None = None) -> None:
    """Publish terminal accounting only when the input stamp survived the worker."""
    if result is None:
        return
    done = result.get("done", set())
    failed = result.get("failed", set())
    if batch_stamps is None:
        batch_stamps = {}
        for pdf in new_pdfs:
            stamp = _stat_stamp(pdf)
            if stamp is not None:
                batch_stamps[str(pdf.resolve())] = list(stamp)

    existing_new_pdfs = [p for p in new_pdfs if p.exists()]
    checkpoint = max((p.stat().st_mtime for p in existing_new_pdfs), default=time.time())
    state["last_mtime"] = checkpoint
    state["last_run"] = datetime.datetime.now().isoformat(timespec="seconds")

    def unchanged(path: str) -> bool:
        stamp = batch_stamps.get(path)
        return stamp is not None and _stat_matches_stamp(Path(path), stamp)

    failures = state.get("failures", {})
    if not isinstance(failures, dict):
        failures = {}
    for path in failed:
        if not unchanged(path):
            continue
        stamp_key = list(batch_stamps[path])
        prior = failures.get(path)
        if isinstance(prior, dict) and _stamp_equal(prior.get("stamp"), stamp_key):
            count = int(prior.get("count", 0)) + 1
        elif isinstance(prior, int):
            # Legacy counts belong to unknown input bytes. Do not let a fresh
            # replacement inherit them; one retry is safer than data loss.
            count = 1
        else:
            count = 1
        failures[path] = {"stamp": stamp_key, "count": count}
    for path in done:
        if unchanged(path):
            failures.pop(path, None)

    gave_up: list[tuple[str, list[int]]] = []
    for path, record in list(failures.items()):
        if isinstance(record, dict) and int(record.get("count", 0)) >= MAX_INGEST_ATTEMPTS:
            gave_up.append((path, list(record.get("stamp") or [])))
            failures.pop(path, None)
    state["failures"] = failures

    processed = state.get("processed", {})
    if not isinstance(processed, dict):
        processed = {str(Path(p).resolve()): None for p in processed}
    for path in done:
        if unchanged(path):
            processed[str(Path(path).resolve())] = list(batch_stamps[path])
    for path, stamp in gave_up:
        if stamp and unchanged(path):
            processed[str(Path(path).resolve())] = stamp
    state["processed"] = processed
    if gave_up:
        names = ", ".join(Path(p).name for p, _stamp in sorted(gave_up)[:5])
        _log(f"Giving up on {len(gave_up)} PDF(s) after {MAX_INGEST_ATTEMPTS} explicit failures: {names}")
    _save_state(state)


def _stat_matches_stamp(path: Path, stamp) -> bool:
    current = _stat_stamp(path)
    return current is not None and list(current) == list(stamp)


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", default=str(Path(__file__).resolve().parent / "data"),
                        help="Folder to watch for new PDFs (default: ../data)")
    parser.add_argument("--workers", type=int, default=3,
                        help="Max concurrent PDFs per batch (default: 3)")
    parser.add_argument("--poll-interval", type=float, default=30.0,
                        help="Seconds between polls when running as daemon (default: 30)")
    parser.add_argument("--once", action="store_true",
                        help="Single pass — don't loop; useful for cron or testing")
    parser.add_argument("--limit", type=int, default=0,
                        help="Max PDFs to process per run (0 = no limit)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Don't actually run ingest_parallel")
    parser.add_argument("--background", action="store_true",
                        help="Daemonize (no-op on macOS; use launchd for true daemon)")
    args = parser.parse_args()

    folder = Path(args.folder).expanduser().resolve()
    if not folder.exists():
        print(f"ERROR: folder not found: {folder}", file=sys.stderr)
        return 1

    state = _load_state()
    last_mtime = state.get("last_mtime", 0)
    processed_paths = state.get("processed", {})
    adopted_legacy = _normalise_legacy_processed(state)

    if args.dry_run:
        new_pdfs = _find_new_pdfs(folder, last_mtime, processed_paths)
        if args.limit > 0:
            new_pdfs = new_pdfs[:args.limit]
        for pdf in new_pdfs:
            print(f"dry-run: would process {pdf}")
        if not new_pdfs:
            print("dry-run: no new PDFs found")
        return 0

    # Single-instance lock to prevent duplicate background processes.
    _check_and_acquire_lock()
    if adopted_legacy:
        _save_state(state)
    _log(f"Watching {folder} (last run: {state.get('last_run') or 'never'})")
    _log(f"State file: {STATE_FILE}")

    # Accepted names are processed even if unrelated raw files in the same
    # tree are still awaiting a separate renaming workflow.
    scan_rows = _scan_pdf_stamps(folder, last_mtime, state.get("processed", {}))
    if args.limit > 0:
        scan_rows = scan_rows[:args.limit]
    scan_rows = _stabilize_batch(scan_rows)
    new_pdfs = [pdf for pdf, _stamp in scan_rows]
    batch_stamps = {str(pdf.resolve()): list(stamp) for pdf, stamp in scan_rows}

    if new_pdfs:
        _log(f"Found {len(new_pdfs)} new PDF(s)")
        done = _run_ingest(new_pdfs, args.workers, args.dry_run)
        _record_batch(state, new_pdfs, done, batch_stamps)
    else:
        _log("No new PDFs found")

    if args.once:
        _log("Single pass complete.")
        return 0

    # Daemon loop (Ctrl-C to stop)
    _log(f"Entering poll loop (every {args.poll_interval}s, Ctrl-C to stop)")
    try:
        while True:
            time.sleep(args.poll_interval)
            state = _load_state()  # reload to pick up external changes
            last_mtime = state.get("last_mtime", 0)
            processed_paths = state.get("processed", {})
            scan_rows = _scan_pdf_stamps(folder, last_mtime, state.get("processed", {}))
            if args.limit > 0:
                scan_rows = scan_rows[:args.limit]
            scan_rows = _stabilize_batch(scan_rows)
            new_pdfs = [pdf for pdf, _stamp in scan_rows]
            batch_stamps = {str(pdf.resolve()): list(stamp) for pdf, stamp in scan_rows}
            if new_pdfs:
                _log(f"New PDFs detected: {len(new_pdfs)}")
                done = _run_ingest(new_pdfs, args.workers, args.dry_run)
                _record_batch(state, new_pdfs, done, batch_stamps)
    except KeyboardInterrupt:
        _log("Stopped by user")
        return 0


if __name__ == "__main__":
    sys.exit(_main())