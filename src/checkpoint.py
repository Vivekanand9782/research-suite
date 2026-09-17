"""Resumable checkpoints for long Paper Agent discovery runs.

An interrupted run previously restarted a theme from its first API call. These
helpers persist completed pipeline stages and individual ranking scores so a
restart resumes at the last finished checkpoint instead of repeating work.

Checkpoints are invalidated automatically when the run configuration changes,
so a resumed run can never mix results from different parameters.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from paper_utils import stable_paper_key

CHECKPOINT_VERSION = 1
_AUTO_FLUSH_INTERVAL = 25


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON to a sibling temporary file, then atomically replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, default=str)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _read_json(path: Path) -> Optional[Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def run_fingerprint(values: Dict[str, Any]) -> str:
    """Return a short, stable fingerprint for a run's configuration."""
    encoded = json.dumps(values, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:32]


class CheckpointStore:
    """Persist and restore completed pipeline stages for one output directory."""

    def __init__(
        self,
        output_dir: str | os.PathLike[str],
        fingerprint: str,
        *,
        enabled: bool = True,
    ) -> None:
        self.directory = Path(output_dir) / ".checkpoints"
        self.fingerprint = str(fingerprint)
        self.enabled = bool(enabled)
        self._lock = threading.Lock()
        if self.enabled:
            self._discard_mismatched_run()

    # ── internal helpers ────────────────────────────────────────────────
    def _meta_path(self) -> Path:
        return self.directory / "run_meta.json"

    def _stage_path(self, stage: str) -> Path:
        safe_stage = "".join(
            character if character.isalnum() or character in {"-", "_"} else "_"
            for character in str(stage)
        )
        return self.directory / f"{safe_stage}.json"

    def _discard_mismatched_run(self) -> None:
        meta = _read_json(self._meta_path())
        if (
            isinstance(meta, dict)
            and meta.get("version") == CHECKPOINT_VERSION
            and meta.get("fingerprint") == self.fingerprint
        ):
            return
        self.clear()
        _atomic_write_json(
            self._meta_path(),
            {"version": CHECKPOINT_VERSION, "fingerprint": self.fingerprint},
        )

    # ── public API ──────────────────────────────────────────────────────
    def clear(self) -> None:
        """Remove every checkpoint file for this output directory."""
        if not self.directory.exists():
            return
        for path in sorted(self.directory.glob("*.json")):
            try:
                path.unlink()
            except OSError:
                continue

    def remove(self, stages: Iterable[str]) -> None:
        """Remove selected stage checkpoints while preserving run identity."""
        if not self.enabled:
            return
        with self._lock:
            for stage in stages:
                try:
                    self._stage_path(stage).unlink(missing_ok=True)
                except OSError:
                    continue

    def load(self, stage: str) -> Optional[Dict[str, Any]]:
        """Return a previously saved stage payload, or None."""
        if not self.enabled:
            return None
        record = _read_json(self._stage_path(stage))
        if not isinstance(record, dict):
            return None
        if record.get("version") != CHECKPOINT_VERSION:
            return None
        if record.get("fingerprint") != self.fingerprint:
            return None
        payload = record.get("payload")
        return payload if isinstance(payload, dict) else None

    def save(self, stage: str, payload: Dict[str, Any]) -> None:
        """Persist one completed stage payload."""
        if not self.enabled:
            return
        with self._lock:
            _atomic_write_json(
                self._stage_path(stage),
                {
                    "version": CHECKPOINT_VERSION,
                    "fingerprint": self.fingerprint,
                    "stage": stage,
                    "payload": payload,
                },
            )

    def completed_stages(self, stages: Iterable[str]) -> list[str]:
        """Return the subset of stages that already have valid checkpoints."""
        return [stage for stage in stages if self.load(stage) is not None]


class RankingScoreCache:
    """Reuse individual LLM ranking scores across interrupted attempts."""

    def __init__(self, path: str | os.PathLike[str], *, enabled: bool = True) -> None:
        self.path = Path(path)
        self.enabled = bool(enabled)
        self._lock = threading.Lock()
        self._entries: Dict[str, Dict[str, Any]] = {}
        self._pending_writes = 0
        if self.enabled:
            stored = _read_json(self.path)
            if isinstance(stored, dict):
                entries = stored.get("entries")
                if isinstance(entries, dict):
                    self._entries = {
                        str(key): value
                        for key, value in entries.items()
                        if isinstance(value, dict)
                    }

    @staticmethod
    def _key(mode: str, paper: Dict[str, Any]) -> str:
        # Title-only and title+abstract passes produce different scores, so the
        # ranking mode is part of the identity.
        return f"{mode}:{stable_paper_key(paper)}"

    def get(self, mode: str, paper: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None
        with self._lock:
            entry = self._entries.get(self._key(mode, paper))
            return dict(entry) if isinstance(entry, dict) else None

    def put(self, mode: str, paper: Dict[str, Any], entry: Dict[str, Any]) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._entries[self._key(mode, paper)] = dict(entry)
            self._pending_writes += 1
            should_flush = self._pending_writes >= _AUTO_FLUSH_INTERVAL
        if should_flush:
            self.flush()

    def flush(self) -> None:
        """Persist cached scores so an interruption cannot lose them."""
        if not self.enabled:
            return
        with self._lock:
            if not self._pending_writes and self.path.exists():
                return
            snapshot = {
                "version": CHECKPOINT_VERSION,
                "entries": dict(self._entries),
            }
            self._pending_writes = 0
        _atomic_write_json(self.path, snapshot)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def __bool__(self) -> bool:
        # An empty cache is still a usable cache; without this, `if cache:`
        # would evaluate False on a fresh run and silently disable resume.
        return True
