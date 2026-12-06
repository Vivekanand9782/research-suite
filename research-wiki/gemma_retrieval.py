"""Local source discovery and passage ranking using DigUp's embedding helper."""
from __future__ import annotations

import argparse
import base64
import errno
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import select
import signal
import shutil
import socket
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time
from typing import Callable

import numpy as np

from research_retrieval import (
    _canonical_doc_key,
    _is_reference_or_citation_passage,
    _normalize_fidelity_flag,
    _normalize_flagged_pages,
    _sqlite_table_columns,
    _strip_page_markers,
    allows_fidelity_flag,
    build_fidelity_annotations,
    get_extraction_fidelity_policy,
)

_STUB_SECTION_RE = re.compile(r"\b(?:publisher|key\s+messages?|metadata\s+record|article\s+record)\b", re.IGNORECASE)
_HYBRID_RRF_K = 60.0
_STUB_DEMOTION = 0.70
_DEFAULT_MAX_PASSAGES_PER_SOURCE = 3
_SEMANTIC_DISCOVERY_K = 30
_DAEMON_MAX_LINE = 16 * 1024 * 1024


def _is_stub_hit(hit) -> bool:
    stem = Path(hit.get("path") or hit.get("paper") or "").stem.lower()
    return stem.startswith("jit_") or bool(_STUB_SECTION_RE.search(hit.get("section") or ""))


class GemmaError(RuntimeError):
    pass


class _WorkerShutdown(Exception):
    pass


class GemmaWorker:
    """The existing helper embeds text; it never generates answers or calls an API."""

    def __init__(self, command=None, *, use_daemon: bool | None = None, socket_path: str | Path | None = None,
                 should_stop: Callable[[], bool] | None = None):
        self.command = command or [shutil.which("digup") or "/Applications/DigUp.app/Contents/Helpers/digup", "worker", "--text-only"]
        self.use_daemon = (command is None and os.environ.get("GEMMA_WORKER_DAEMON", "1") != "0") if use_daemon is None else use_daemon
        self.socket_path = Path(socket_path or os.environ.get("GEMMA_WORKER_SOCKET") or
                                (Path(tempfile.gettempdir()) / f"antigravity-gemma-{os.getuid()}.sock"))
        self.should_stop = should_stop
        self.messages = queue.Queue()
        self.serial = 0
        self.process = None
        self.socket = None
        self.stream = None
        self.log = None

    def __enter__(self):
        if self.use_daemon and self._open_daemon():
            return self
        self.log = tempfile.TemporaryFile()
        try:
            self.process = subprocess.Popen(
                self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log
            )
            threading.Thread(target=self._read, daemon=True).start()
            ready = self._receive()
            self.info = ready.get("info", {})
            if not ready.get("ready") or self.info.get("model") != "google/embeddinggemma-2" or self.info.get("dim") != 768:
                raise GemmaError(f"Embedding helper did not load EmbeddingGemma 2: {ready}")
            return self
        except (OSError, GemmaError) as exc:
            self.__exit__(None, None, None)
            raise GemmaError(f"Local embedding helper unavailable: {exc}") from exc
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def _open_daemon(self):
        def connect(timeout):
            try:
                details = self.socket_path.lstat()
                if not stat.S_ISSOCK(details.st_mode) or details.st_uid != os.getuid() or details.st_mode & 0o077:
                    return False
                self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                self.socket.settimeout(timeout)
                self.socket.connect(str(self.socket_path))
                self.stream = self.socket.makefile("rwb")
                self.stream.write(b'{"op":"info"}\n')
                self.stream.flush()
                ready = json.loads(self.stream.readline(_DAEMON_MAX_LINE))
                self.info = ready.get("info", {})
                if not ready.get("ready") or self.info.get("model") != "google/embeddinggemma-2" or self.info.get("dim") != 768:
                    raise GemmaError("Invalid daemon readiness response")
                self.socket.settimeout(120)
                return True
            except (OSError, ValueError, AttributeError, GemmaError):
                if self.stream:
                    self.stream.close()
                if self.socket:
                    self.socket.close()
                self.stream = None
                self.socket = None
                return False

        if connect(0.25):
            return True
        try:
            subprocess.Popen(
                [sys.executable, "-m", "gemma_retrieval", "--worker-daemon", "--socket", str(self.socket_path),
                 "--idle", os.environ.get("GEMMA_WORKER_IDLE", "180")],
                cwd=Path(__file__).resolve().parent, start_new_session=True,
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except OSError:
            return False
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if connect(min(0.25, deadline - time.monotonic())):
                return True
            time.sleep(0.05)
        return False

    def _read(self):
        try:
            for line in iter(self.process.stdout.readline, b""):
                self.messages.put(json.loads(line))
        except (ValueError, OSError) as exc:
            self.messages.put(exc)
        finally:
            self.messages.put(EOFError("embedding helper exited"))

    def _receive(self):
        deadline = time.monotonic() + 120
        while True:
            remaining = max(0.0, deadline - time.monotonic())
            if self.should_stop is not None:
                if self.should_stop():
                    raise _WorkerShutdown
                remaining = min(remaining, 0.25)
            try:
                value = self.messages.get(timeout=remaining)
                break
            except queue.Empty as exc:
                if time.monotonic() >= deadline:
                    raise GemmaError("Local embedding helper timed out") from exc
        if isinstance(value, Exception) or not isinstance(value, dict):
            raise GemmaError(f"Invalid embedding helper response: {value}")
        return value

    def embed(self, texts):
        self.serial += 1
        try:
            request = {"id": self.serial, "op": "text", "inputs": texts}
            if self.stream:
                self.stream.write((json.dumps(request) + "\n").encode())
                self.stream.flush()
                response = json.loads(self.stream.readline(_DAEMON_MAX_LINE))
            else:
                self.process.stdin.write((json.dumps(request) + "\n").encode())
                self.process.stdin.flush()
                response = self._receive()
            if response.get("id") != self.serial or not response.get("ok") or response.get("dim") != 768 or response.get("count") != len(texts):
                raise GemmaError(f"Invalid embedding response: {response.get('error', 'shape or request mismatch')}")
            if len(response.get("errors", [])) != len(texts) or any(response["errors"]):
                raise GemmaError("Embedding helper reported an input error")
            raw = base64.b64decode(response["vectors"], validate=True)
            if len(raw) != len(texts) * 768 * 4:
                raise GemmaError("Embedding helper returned an invalid vector length")
            return _unit_vectors(np.frombuffer(raw, dtype="<f4").reshape(len(texts), 768))
        except (OSError, ValueError, KeyError, AttributeError) as exc:
            raise GemmaError(f"Embedding request failed: {exc}") from exc

    def __exit__(self, *_):
        if self.stream:
            self.stream.close()
            self.stream = None
        if self.socket:
            self.socket.close()
            self.socket = None
        if self.process:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            for stream in (self.process.stdin, self.process.stdout):
                if stream:
                    stream.close()
        if self.log:
            self.log.close()


def _unit_vectors(values):
    if values.ndim != 2 or values.shape[1] != 768 or not np.isfinite(values).all():
        raise GemmaError("Invalid cached or generated embedding")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if (norms < 1e-8).any():
        raise GemmaError("Zero embedding")
    return np.asarray(values / norms, dtype="<f4")


def _cached_vector(blob):
    if len(blob) != 768 * 4:
        raise GemmaError("Invalid cached vector length; rebuild the Gemma index")
    return _unit_vectors(np.frombuffer(blob, dtype="<f4").reshape(1, 768))[0]


def _send_daemon_response(conn, response, should_stop):
    pending = memoryview((json.dumps(response) + "\n").encode())
    while pending and not should_stop():
        try:
            written = conn.send(pending)
        except socket.timeout:
            continue
        if not written:
            raise BrokenPipeError("Daemon client disconnected")
        pending = pending[written:]


def _serve_worker_daemon(socket_path, idle_seconds=180.0):
    socket_path = Path(socket_path)
    if not math.isfinite(idle_seconds) or idle_seconds <= 0:
        raise ValueError("idle timeout must be greater than zero")
    lock_fd = os.open(str(socket_path) + ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    listener = None
    bound = None
    previous_handler = None
    shutdown = False
    try:
        def request_shutdown(_signum, _frame):
            nonlocal shutdown
            shutdown = True

        previous_handler = signal.signal(signal.SIGTERM, request_shutdown)
        lock_stat = os.fstat(lock_fd)
        if not stat.S_ISREG(lock_stat.st_mode) or lock_stat.st_uid != os.getuid() or lock_stat.st_mode & 0o077:
            raise PermissionError("Unsafe daemon lock file")
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        try:
            existing = socket_path.lstat()
        except FileNotFoundError:
            existing = None
        if existing:
            if not stat.S_ISSOCK(existing.st_mode) or existing.st_uid != os.getuid():
                raise PermissionError("Unsafe daemon socket path")
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                probe.settimeout(0.25)
                probe.connect(str(socket_path))
                return
            except OSError as exc:
                if exc.errno not in (errno.ECONNREFUSED, errno.ENOENT):
                    raise
                if exc.errno == errno.ECONNREFUSED:
                    current = socket_path.lstat()
                    if (current.st_dev, current.st_ino) != (existing.st_dev, existing.st_ino):
                        raise OSError("Daemon socket changed while checking it")
                    socket_path.unlink()
            finally:
                probe.close()

        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old_umask = os.umask(0o177)
        try:
            listener.bind(str(socket_path))
        finally:
            os.umask(old_umask)
        bound = socket_path.lstat()
        os.chmod(socket_path, 0o600)
        listener.listen(8)

        if shutdown:
            return
        with GemmaWorker(use_daemon=False, should_stop=lambda: shutdown) as worker:
            deadline = time.monotonic() + idle_seconds
            while not shutdown and worker.process.poll() is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                listener.settimeout(min(1.0, remaining))
                try:
                    conn, _ = listener.accept()
                except socket.timeout:
                    continue
                with conn:
                    conn.settimeout(0.25)
                    pending = b""
                    while not shutdown and worker.process.poll() is None:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        ready, _, _ = select.select([conn], [], [], min(1.0, remaining))
                        if not ready:
                            continue
                        try:
                            chunk = conn.recv(65536)
                        except OSError:
                            break
                        if not chunk:
                            break
                        pending += chunk
                        if len(pending) > _DAEMON_MAX_LINE:
                            break
                        while not shutdown and b"\n" in pending:
                            line, pending = pending.split(b"\n", 1)
                            stop_after_response = False
                            try:
                                request = json.loads(line)
                                operation = request.get("op")
                                if operation == "info":
                                    response = {"ready": True, "info": worker.info}
                                elif operation == "text":
                                    inputs = request["inputs"]
                                    if not isinstance(inputs, list) or not all(isinstance(text, str) for text in inputs):
                                        raise ValueError("inputs must be a list of strings")
                                    vectors = worker.embed(inputs)
                                    response = {"id": request.get("id"), "ok": True, "dim": 768, "count": len(inputs),
                                                "vectors": base64.b64encode(np.asarray(vectors, dtype="<f4").tobytes()).decode(),
                                                "errors": [None] * len(inputs)}
                                elif operation == "shutdown":
                                    response = {"ok": True}
                                    stop_after_response = True
                                else:
                                    raise ValueError("unknown operation")
                            except (ValueError, KeyError, AttributeError, GemmaError) as exc:
                                response = {"ok": False, "error": str(exc)}
                            try:
                                _send_daemon_response(conn, response, lambda: shutdown)
                            except OSError:
                                break
                            finally:
                                if stop_after_response:
                                    shutdown = True
                            deadline = time.monotonic() + idle_seconds
    except _WorkerShutdown:
        pass
    finally:
        if previous_handler is not None:
            signal.signal(signal.SIGTERM, previous_handler)
        if listener:
            listener.close()
        if bound:
            try:
                current = socket_path.lstat()
                if (current.st_dev, current.st_ino) == (bound.st_dev, bound.st_ino):
                    socket_path.unlink()
            except FileNotFoundError:
                pass
        os.close(lock_fd)


def _document_input(hit):
    # shortcut: embed the first 2400 characters; expand to chunked vectors if long-passage recall needs it.
    return f"title: {hit['title'][:300]} | text: {hit['full_context'][:2400]}"


class GemmaRetriever:
    def __init__(self, raw_db, cache_path, worker_factory=GemmaWorker, *,
                 max_passages_per_source: int = _DEFAULT_MAX_PASSAGES_PER_SOURCE):
        self.raw = raw_db
        self.cache_path = Path(cache_path)
        self.worker_factory = worker_factory
        self.max_passages_per_source = max(1, int(max_passages_per_source))
        self._cache_observer = None
        self._cache_observer_identity = None
        self._raw_open_identity = self._connection_file_identity(raw_db)
        self._verified_stamp = None
        self._verified = None

    def _open_cache(self):
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.cache_path, timeout=30)
        db.execute("CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, value BLOB NOT NULL)")
        columns = db.execute("PRAGMA table_info(sources)").fetchall()
        if any(row[1] == "path" and row[5] == 1 for row in columns):
            with db:
                db.execute("BEGIN IMMEDIATE")
                columns = db.execute("PRAGMA table_info(sources)").fetchall()
                if any(row[1] == "path" and row[5] == 1 for row in columns):
                    db.execute("DROP TABLE sources")
                    db.execute("CREATE TABLE sources (passage_id INTEGER PRIMARY KEY, path TEXT NOT NULL, input_key TEXT NOT NULL)")
                    db.execute("DELETE FROM state WHERE key='corpus'")
        else:
            db.execute("CREATE TABLE IF NOT EXISTS sources (passage_id INTEGER PRIMARY KEY, path TEXT NOT NULL, input_key TEXT NOT NULL)")
        return db

    @staticmethod
    def _connection_file_identity(conn):
        try:
            row = conn.execute("PRAGMA database_list").fetchone()
            if row is None or not row[2]:
                return None
            st = os.stat(row[2])
            return (st.st_dev, st.st_ino)
        except (OSError, sqlite3.Error):
            return None

    @staticmethod
    def _pragma_data_version(conn):
        try:
            return conn.execute("PRAGMA data_version").fetchone()[0]
        except sqlite3.Error:
            return None

    def _cache_path_identity(self):
        try:
            stat_result = self.cache_path.stat()
        except OSError:
            return None
        return (stat_result.st_dev, stat_result.st_ino)

    def _observer(self):
        current_identity = self._cache_path_identity()
        if self._cache_observer is None or current_identity != self._cache_observer_identity:
            if self._cache_observer is not None:
                try:
                    self._cache_observer.close()
                except Exception:
                    pass
            self._cache_observer = self._open_cache()
            self._cache_observer_identity = self._cache_path_identity()
        return self._cache_observer

    def _raw_snapshot_identity(self):
        identity = self._connection_file_identity(self.raw)
        if self._raw_open_identity is None:
            self._raw_open_identity = identity
        elif identity != self._raw_open_identity:
            raise GemmaError("Raw passage index was replaced; create a new GemmaRetriever")
        return identity

    def _snapshot_stamp(self, state):
        observer = self._observer()
        return (
            state.get("corpus"),
            state.get("representation"),
            state.get("model"),
            self._pragma_data_version(self.raw),
            getattr(self.raw, "total_changes", None),
            self._raw_snapshot_identity(),
            self._pragma_data_version(observer),
            self._cache_observer_identity,
        )

    def close(self):
        if self._cache_observer is not None:
            try:
                self._cache_observer.close()
            except Exception:
                pass
        self._cache_observer = None
        self._cache_observer_identity = None
        self._raw_open_identity = None
        self._verified_stamp = None
        self._verified = None

    @staticmethod
    def _source_snapshot_fingerprint(sources, matrix):
        rows = tuple(
            (hit["passage_id"], hit["path"], hashlib.sha256(_document_input(hit).encode()).hexdigest())
            for hit in sources
        )
        return rows, hashlib.sha256(matrix.tobytes()).hexdigest()

    def _verified_sources(self, cache, stamp):
        if self._verified_stamp == stamp and self._verified is not None:
            return self._verified
        value = self._load_verified_sources(cache)
        self._verified_stamp = stamp
        self._verified = value
        return value

    def _signature(self):
        row = self.raw.execute("SELECT value FROM metadata WHERE key='signature'").fetchone()
        if row is None:
            raise GemmaError("Raw passage index has no corpus signature")
        return row[0]

    def _fidelity_where_clause(self) -> tuple[str, bool, bool]:
        """Build SQL WHERE clause excluding unresolved passages/docs if fidelity columns exist."""
        p_cols = _sqlite_table_columns(self.raw, "passages")
        d_cols = _sqlite_table_columns(self.raw, "raw_documents")
        has_p_fidelity = {"pdf_page", "fidelity_flag", "fidelity_reason"} <= p_cols
        has_d_fidelity = {
            "extraction_status",
            "extraction_pdf_path",
            "extraction_flagged_pages",
            "extraction_flag_reasons",
        } <= d_cols
        clauses: list[str] = []
        if has_p_fidelity:
            clauses.append("COALESCE(p.fidelity_flag, '') != 'unresolved'")
        if has_d_fidelity:
            clauses.append("COALESCE(d.extraction_status, '') != 'unresolved'")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where_sql, has_p_fidelity, has_d_fidelity

    def _sources(self):
        where_sql, _, has_d_fidelity = self._fidelity_where_clause()
        doc_extra = (
            ", d.extraction_status, d.extraction_pdf_path, d.extraction_flagged_pages, d.extraction_flag_reasons"
            if has_d_fidelity
            else ""
        )
        rows = self.raw.execute(f"""
            WITH ranked AS (
                SELECT p.*, d.title{doc_extra}, row_number() OVER (PARTITION BY p.path ORDER BY
                    CASE
                        WHEN length(p.text)>250 AND (lower(p.section) LIKE '%abstract%' OR lower(p.section) LIKE '%summary%') THEN 0
                        WHEN length(p.text)>250 AND (lower(p.section) LIKE '%result%' OR lower(p.section) LIKE '%finding%' OR lower(p.section) LIKE '%conclusion%') THEN 1
                        WHEN length(p.text)>250 AND (lower(p.section) LIKE '%method%' OR lower(p.section) LIKE '%material%' OR lower(p.section) LIKE '%discussion%' OR lower(p.section) LIKE '%protocol%') THEN 2
                        WHEN length(p.text)>250 AND lower(p.section) NOT LIKE '%reference%' AND lower(p.section) NOT LIKE '%bibliograph%' THEN 3
                        ELSE 4
                    END, p.line_start, p.id) AS rn
                FROM passages p JOIN raw_documents d ON d.path=p.path
                {where_sql})
            SELECT * FROM ranked WHERE rn<=? ORDER BY path, id
        """, (self.max_passages_per_source,)).fetchall()
        return [self._hit(row) for row in rows]

    def _load_verified_sources(self, cache):
        indexed = {pid: (path, key) for pid, path, key in cache.execute(
            "SELECT passage_id, path, input_key FROM sources"
        )}
        where_sql, _, has_d_fidelity = self._fidelity_where_clause()
        doc_extra = (
            ", d.extraction_status, d.extraction_pdf_path, d.extraction_flagged_pages, d.extraction_flag_reasons"
            if has_d_fidelity
            else ""
        )
        expected_count = self.raw.execute(
            "SELECT COALESCE(SUM(MIN(cnt, ?)), 0) FROM "
            f"(SELECT COUNT(*) AS cnt FROM passages p JOIN raw_documents d ON d.path=p.path {where_sql} GROUP BY p.path)",
            (self.max_passages_per_source,),
        ).fetchone()[0]
        if not indexed or len(indexed) != expected_count:
            raise GemmaError("Gemma source coverage is incomplete; rerun --build-embeddings")
        ids = list(indexed)
        rows = []
        for start in range(0, len(ids), 900):
            batch = ids[start:start + 900]
            placeholders = ",".join("?" for _ in batch)
            rows.extend(self.raw.execute(
                f"SELECT p.*, d.title{doc_extra} FROM passages p JOIN raw_documents d ON d.path=p.path WHERE p.id IN ({placeholders})",
                batch,
            ).fetchall())
        sources = [self._hit(row) for row in sorted(rows, key=lambda row: (row["path"], row["id"]))]
        if len(sources) != len(indexed) or any(
            indexed.get(h["passage_id"]) != (h["path"], hashlib.sha256(_document_input(h).encode()).hexdigest())
            for h in sources
        ):
            raise GemmaError("Gemma source coverage is incomplete; rerun --build-embeddings")
        vec_by_id = dict(cache.execute(
            "SELECT s.passage_id, v.value FROM sources s JOIN vectors v ON v.key = s.input_key"
        ))
        if len(vec_by_id) != len(sources) or any(h["passage_id"] not in vec_by_id for h in sources):
            raise GemmaError("Gemma source vector is missing; rerun --build-embeddings")
        matrix = _unit_vectors(np.stack([_cached_vector(vec_by_id[h["passage_id"]]) for h in sources]))
        return sources, matrix

    @staticmethod
    def _hit(row):
        keys = set(row.keys()) if hasattr(row, "keys") else set()
        text = _strip_page_markers(str(row["text"]))
        p_flag = _normalize_fidelity_flag(row["fidelity_flag"]) if "fidelity_flag" in keys else ""
        p_reason = str(row["fidelity_reason"] or "") if "fidelity_reason" in keys else ""
        p_page = int(row["pdf_page"]) if ("pdf_page" in keys and row["pdf_page"] is not None) else None
        d_status = str(row["extraction_status"] or "") if "extraction_status" in keys else ""
        d_pdf = str(row["extraction_pdf_path"] or "") if "extraction_pdf_path" in keys else ""
        d_pages = _normalize_flagged_pages(row["extraction_flagged_pages"]) if "extraction_flagged_pages" in keys else []
        d_reasons = str(row["extraction_flag_reasons"] or "") if "extraction_flag_reasons" in keys else ""
        annotations, q_flags = build_fidelity_annotations(
            doc_status=d_status,
            pdf_path=d_pdf,
            flagged_pages=d_pages,
            flag_reasons=d_reasons,
            fidelity_flag=p_flag,
            fidelity_reason=p_reason,
            pdf_page=p_page,
        )
        return {
            "title": row["title"],
            "paper": Path(row["path"]).stem,
            "path": row["path"],
            "section": row["section"],
            "lines": f"{row['line_start']}-{row['line_end']}",
            "passage_id": row["id"],
            "full_context": text,
            "snippet": text[:400],
            "evidence_quality": 0.95,
            "quality_flags": q_flags,
            "doc_type": "paper",
            **annotations,
        }

    @staticmethod
    def _identity(worker):
        return json.dumps({
            key: worker.info.get(key) for key in ("model", "revision", "runtime", "dtype", "dim")
        }, sort_keys=True)

    def _representation_id(self):
        return f"v2:top{self.max_passages_per_source}"

    def _encode(self, cache, worker, inputs):
        keys = [hashlib.sha256(text.encode()).hexdigest() for text in inputs]
        values = {}
        unique = dict(zip(keys, inputs))
        unique_keys = list(unique)
        for start in range(0, len(unique_keys), 900):
            batch = unique_keys[start:start + 900]
            placeholders = ",".join("?" for _ in batch)
            for key, blob in cache.execute(f"SELECT key, value FROM vectors WHERE key IN ({placeholders})", batch):
                values[key] = _cached_vector(blob)
        pending = [(key, text) for key, text in unique.items() if key not in values]
        for start in range(0, len(pending), 8):
            batch = pending[start:start + 8]
            vectors = worker.embed([text for _, text in batch])
            for (key, _), vector in zip(batch, vectors):
                values[key] = vector
                cache.execute("INSERT OR REPLACE INTO vectors VALUES (?,?)", (key, vector.tobytes()))
        cache.commit()
        return keys, np.stack([values[key] for key in keys])

    def build(self, progress: Callable[[str], None] = print):
        signature = self._signature()
        sources = self._sources()
        if self._signature() != signature:
            raise GemmaError("Corpus changed while selecting sources; rerun --build-embeddings")
        if not sources:
            raise GemmaError("No source passages to embed")
        if self._cache_observer is not None:
            try:
                self._cache_observer.close()
            except Exception:
                pass
        self._cache_observer = None
        self._cache_observer_identity = None
        cache = self._open_cache()
        self._verified_stamp = None
        self._verified = None
        try:
            with self.worker_factory() as worker:
                identity = self._identity(worker)
                state = dict(cache.execute("SELECT key,value FROM state"))
                try:
                    old_model = json.loads(state.get("model", "{}"))
                    normalized_model = json.dumps(
                        {key: old_model.get(key) for key in ("model", "revision", "runtime", "dtype", "dim")},
                        sort_keys=True,
                    )
                except (ValueError, AttributeError):
                    normalized_model = None
                if normalized_model != identity:
                    cache.execute("DELETE FROM vectors")
                else:
                    for key, blob in cache.execute("SELECT key,value FROM vectors").fetchall():
                        try:
                            _cached_vector(blob)
                        except GemmaError:
                            cache.execute("DELETE FROM vectors WHERE key=?", (key,))
                cache.execute("DELETE FROM state WHERE key IN ('corpus', 'representation')")
                cache.execute("INSERT OR REPLACE INTO state VALUES ('model',?)", (identity,))
                cache.commit()
                mapping = []
                for start in range(0, len(sources), 64):
                    batch = sources[start:start + 64]
                    keys, _ = self._encode(cache, worker, [_document_input(hit) for hit in batch])
                    mapping.extend((hit["passage_id"], hit["path"], key) for hit, key in zip(batch, keys))
                    progress(f"Gemma sources: {min(start + 64, len(sources))}/{len(sources)}")
                if self._signature() != signature:
                    raise GemmaError("Corpus changed during embedding build; rerun --build-embeddings")
                with cache:
                    cache.execute("DELETE FROM sources")
                    cache.executemany("INSERT INTO sources VALUES (?,?,?)", mapping)
                    cache.execute("INSERT OR REPLACE INTO state VALUES ('corpus',?)", (signature,))
                    cache.execute("INSERT OR REPLACE INTO state VALUES ('representation',?)", (self._representation_id(),))
                return len(sources)
        finally:
            cache.close()

    def rerank(self, query, lexical):
        cache = self._open_cache()
        try:
            state = dict(cache.execute("SELECT key,value FROM state"))
            if state.get("corpus") != self._signature() or state.get("representation") != self._representation_id():
                raise GemmaError("Gemma index is missing or stale; run python3 scripts/rag_query.py --build-embeddings")
            stamp = self._snapshot_stamp(state)
            if self._connection_file_identity(cache) != self._cache_observer_identity:
                raise GemmaError("Gemma cache replaced during retrieval; rerun the query")
            sources, matrix = self._verified_sources(cache, stamp)
            with self.worker_factory() as worker:
                if state.get("model") != self._identity(worker):
                    raise GemmaError("Embedding runtime changed; rerun --build-embeddings")
                query_vector = worker.embed([f"task: search result | query: {query}"])[0]
                active_policy = get_extraction_fidelity_policy()
                order = np.argsort(-(matrix @ query_vector), kind="stable")[:_SEMANTIC_DISCOVERY_K]
                lex_ranks = {(hit["path"], hit["lines"]): idx for idx, hit in enumerate(lexical[:50], 1)}
                candidates = {}
                for hit in [*lexical[:50], *(sources[i] for i in order)]:
                    if _is_reference_or_citation_passage(hit["section"], hit["full_context"]):
                        continue
                    if not allows_fidelity_flag(
                        hit.get("fidelity_flag"),
                        doc_status=hit.get("extraction_status"),
                        text=hit.get("full_context"),
                        policy=active_policy,
                    ):
                        continue
                    candidates[(hit["path"], hit["lines"])] = dict(hit)
                hits = list(candidates.values())
                if not hits:
                    return []
                _, vectors = self._encode(cache, worker, [_document_input(hit) for hit in hits])

                # Cache inserts for non-source rerank candidates advance the
                # observer's data_version. Revalidate source hashes/vectors once
                # against the post-write stamp instead of serving a partial snapshot.
                before_fingerprint = self._source_snapshot_fingerprint(sources, matrix)
                post_stamp = self._snapshot_stamp(state)
                if post_stamp != stamp:
                    sources, matrix = self._verified_sources(cache, post_stamp)
                    if self._source_snapshot_fingerprint(sources, matrix) != before_fingerprint:
                        self._verified_stamp = None
                        self._verified = None
                        raise GemmaError("Corpus changed during retrieval; rerun the query")
                    stable_stamp = self._snapshot_stamp(state)
                    if stable_stamp != post_stamp:
                        self._verified_stamp = None
                        self._verified = None
                        raise GemmaError("Gemma cache changed during retrieval; rerun the query")

                dois = {}
                if self.raw.execute("SELECT 1 FROM sqlite_master WHERE name='paper_metadata'").fetchone():
                    dois = dict(self.raw.execute("SELECT path,doi FROM paper_metadata WHERE doi_verified=1 AND doi IS NOT NULL AND doi!=''"))
                for hit, score in zip(hits, vectors @ query_vector):
                    hit["semantic_score"] = float(score)
                    hit["canonical_key"] = hit.get("canonical_key") or _canonical_doc_key(
                        doc_id=hit["paper"], title=hit["title"], text=hit["full_context"], source_path=hit["path"])
                    if hit["path"] in dois:
                        hit["canonical_key"] = _canonical_doc_key(metadata={"doi": dois[hit["path"]]})
                for sem_rank, hit in enumerate(sorted(hits, key=lambda hit: -hit["semantic_score"]), 1):
                    is_flagged = _normalize_fidelity_flag(hit.get("fidelity_flag")) == "low_fidelity"
                    if lex_ranks:
                        lex_rank = lex_ranks.get((hit["path"], hit["lines"]))
                        fused = 0.65 / (_HYBRID_RRF_K + sem_rank)
                        if lex_rank is not None:
                            fused += 0.35 / (_HYBRID_RRF_K + lex_rank)
                        if _is_stub_hit(hit):
                            fused *= _STUB_DEMOTION
                        if active_policy == "annotate" and is_flagged:
                            fused *= 0.35
                            hit["evidence_quality"] = min(float(hit.get("evidence_quality", 0.95)), 0.35)
                        hit["rrf_score"] = fused
                        hit["score"] = fused * 1000.0
                    else:
                        base = (hit["semantic_score"] + 1) / 2
                        if _is_stub_hit(hit):
                            base *= _STUB_DEMOTION
                        if active_policy == "annotate" and is_flagged:
                            base *= 0.35
                            hit["evidence_quality"] = min(float(hit.get("evidence_quality", 0.95)), 0.35)
                        hit["score"] = base
                current_state = dict(cache.execute("SELECT key,value FROM state"))
                final_stamp = self._snapshot_stamp(current_state)
                if state["corpus"] != self._signature() or any(current_state.get(key) != state[key] for key in ("corpus", "model", "representation")):
                    raise GemmaError("Corpus changed during retrieval; rerun --build-embeddings")
                expected_stamp = post_stamp if post_stamp != stamp else stamp
                if final_stamp != expected_stamp:
                    raise GemmaError("Gemma cache changed during retrieval; rerun the query")
                return sorted(hits, key=lambda hit: (-hit["score"], -hit["semantic_score"]))
        finally:
            cache.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local Gemma embedding worker daemon")
    parser.add_argument("--worker-daemon", action="store_true", required=True)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--idle", type=float, default=180.0)
    args = parser.parse_args()
    _serve_worker_daemon(args.socket, args.idle)
