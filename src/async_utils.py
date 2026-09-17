"""Async and concurrency utilities for paper downloader."""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from threading import Lock
from typing import Any

_PRINT_LOCK = Lock()


def _safe_print(*args: Any, **kwargs: Any) -> None:
    with _PRINT_LOCK:
        print(*args, **kwargs)


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _int_env(name: str, default: int) -> int:
    try:
        return max(1, int(os.environ.get(name, str(default))))
    except (TypeError, ValueError):
        return default


# Paid/credit resolvers are explicit opt-ins. Free/open resolvers and the local
# hardened browser remain the default cascade.
_FIRECRAWL_ENABLED = _env_flag("PAPER_AGENT_FIRECRAWL_ENABLED", False)
_SERPAPI_ENABLED = _env_flag("PAPER_AGENT_SERPAPI_ENABLED", False)
_SCRAPERAPI_ENABLED = _env_flag("PAPER_AGENT_SCRAPERAPI_ENABLED", False)
_BRIGHTDATA_ENABLED = _env_flag("PAPER_AGENT_BRIGHTDATA_ENABLED", False)
_MCP_DOWNLOAD_ENABLED = _env_flag("PAPER_AGENT_MCP_DOWNLOAD_ENABLED", False)

RESOLVER_POLICY_VERSION = 3
_NON_ESCALATABLE_HTTP_STATUSES = frozenset({404, 410, 429})
_MAX_URL_CANDIDATES = _int_env("PAPER_AGENT_MAX_URL_CANDIDATES", 4)
_OPERATION_TIMEOUT_SECONDS = _int_env(
    "PAPER_AGENT_OPERATION_TIMEOUT_SECONDS", 20
)
_BROWSER_TIMEOUT_MS = _int_env("PAPER_AGENT_BROWSER_TIMEOUT_MS", 15000)
_CANCEL_GRACE_SECONDS = _int_env(
    "PAPER_AGENT_CANCEL_GRACE_SECONDS", 20
)
_BROWSER_SEMAPHORE = threading.BoundedSemaphore(
    _int_env("PAPER_AGENT_BROWSER_MAX_CONCURRENCY", 2)
)
_TITLE_LOOKUP_SEMAPHORE = threading.BoundedSemaphore(
    _int_env("PAPER_AGENT_TITLE_LOOKUP_MAX_CONCURRENCY", 2)
)


class _DownloadCancelled(BaseException):
    """Internal cooperative-cancellation signal that provider catch-alls ignore."""


class DownloadInterrupted(KeyboardInterrupt):
    """KeyboardInterrupt-compatible exception carrying the persisted run report."""

    def __init__(self, report: Any) -> None:
        super().__init__("PDF acquisition interrupted")
        self.report = report
        self.result = report


class _CircuitBreaker:
    """Skip a provider for the rest of the session after repeated failures."""

    def __init__(self, threshold: int | float) -> None:
        self._threshold = max(1, int(threshold))
        self._fails = 0
        self._open = False
        self._lock = Lock()

    def is_open(self) -> bool:
        with self._lock:
            return self._open

    def record_failure(self) -> None:
        with self._lock:
            self._fails += 1
            if self._fails >= self._threshold:
                self._open = True

    def record_success(self) -> None:
        with self._lock:
            self._fails = 0
            self._open = False


_SCRAPERAPI_BREAKER = _CircuitBreaker(
    _int_env("PAPER_AGENT_SCRAPERAPI_FAILURE_THRESHOLD", 3)
)
_BRIGHTDATA_BREAKER = _CircuitBreaker(
    _int_env("PAPER_AGENT_BRIGHTDATA_FAILURE_THRESHOLD", 3)
)
_SERPAPI_BREAKER = _CircuitBreaker(
    _int_env("PAPER_AGENT_SERPAPI_FAILURE_THRESHOLD", 3)
)

_session_local = threading.local()
_download_state = threading.local()


def _record_download_software_error(exc: BaseException) -> None:
    _download_state.software_error = (
        f"{type(exc).__name__}: {str(exc)[:160]}"
    )


def _current_download_software_error() -> str | None:
    return getattr(_download_state, "software_error", None)


def _cancellation_event() -> threading.Event | None:
    return getattr(_download_state, "cancel_event", None)


def _raise_if_cancelled() -> None:
    event = _cancellation_event()
    if event is not None and event.is_set():
        raise _DownloadCancelled()


def _bounded_timeout(value: Any) -> Any:
    """Clamp connect/read waits so cancellation cannot inherit huge timeouts."""
    limit = max(1, _OPERATION_TIMEOUT_SECONDS)
    if isinstance(value, tuple):
        return tuple(max(1, min(float(item), limit)) for item in value)
    try:
        return max(1, min(float(value), limit))
    except (TypeError, ValueError):
        return limit


@contextmanager
def _bounded_slot(semaphore: threading.BoundedSemaphore | threading.Semaphore):
    while not semaphore.acquire(timeout=0.1):
        _raise_if_cancelled()
    try:
        _raise_if_cancelled()
        yield
    finally:
        semaphore.release()


def _atomic_write_json(path: Any, data: Any) -> None:
    import json
    import tempfile
    from pathlib import Path

    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, target_path)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            try:
                temporary_path.unlink()
            except OSError:
                pass

