"""Safe adapter for the local biblio-mcp server (Anna's Archive / LibGen / Sci-Hub / Z-Library).

biblio-mcp speaks MCP over stdio (``node <workspace>/biblio-mcp/dist/index.js``).
This module keeps that dependency lazy, speaks one-shot JSON-RPC per call so it
stays thread-safe under the download worker pool, and treats every failure as
non-fatal: callers fall through to the next resolver in the cascade.

Environment:
    BIBLIO_ENABLED            master switch (default: true)
    BIBLIO_SERVER_PATH        absolute path to biblio-mcp dist/index.js
                              (default: <workspace>/biblio-mcp/dist/index.js)
    BIBLIO_NODE_BIN           node binary (default: "node")
    BIBLIO_TIMEOUT_SECONDS    per-call timeout including node startup (default: 90)
    BIBLIO_*_MIRRORS          passthrough mirror overrides, inherited by the
                              spawned node process (see biblio-mcp README)
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ADAPTER_FILE = Path(__file__).resolve()
_PKG_ROOT = _ADAPTER_FILE.parents[1]
if (_PKG_ROOT / "research-wiki").is_dir() or (
    not (_PKG_ROOT.parent / "research-wiki").is_dir()
    and _PKG_ROOT.name not in {"paper_agent", "paper-downloader"}
):
    _WORKSPACE_ROOT = _PKG_ROOT
else:
    _WORKSPACE_ROOT = _ADAPTER_FILE.parents[2]

_DEFAULT_SERVER_PATH = _WORKSPACE_ROOT / "biblio-mcp" / "dist" / "index.js"

# Direct-PDF CDN shortcut. Sci-Hub viewer mirrors are DNS/TLS-blocked on some
# networks while this node stays reachable. The paper_agent dispatcher always
# validates %PDF bytes on download, so offering this unverified candidate is
# safe: a 403/404 simply falls through to the next resolver.
_BBAN_DIRECT = "https://sci.bban.top/pdf"
_DOI_RE = re.compile(r"10\.\d{4,9}/\S+")


def _extract_doi(identifier: str) -> Optional[str]:
    """Return the DOI embedded in an identifier, if any."""
    match = _DOI_RE.search(identifier or "")
    if not match:
        return None
    return match.group(0).rstrip(").,;")


def bban_direct_url(doi: Optional[str]) -> Optional[str]:
    """Return the direct-PDF URL for a DOI, or None when there is no DOI."""
    doi = (doi or "").strip()
    if not doi:
        return None
    return f"{_BBAN_DIRECT}/{doi}.pdf"


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _int_env(name: str, default: int) -> int:
    try:
        return max(1, int(os.environ.get(name, default)))
    except (TypeError, ValueError):
        return default


def biblio_enabled() -> bool:
    """Return True unless the operator disabled the biblio channel."""
    return _env_flag("BIBLIO_ENABLED", True)


def biblio_server_path() -> Path:
    """Return the configured biblio-mcp server entry point."""
    override = os.environ.get("BIBLIO_SERVER_PATH", "").strip()
    if override:
        return Path(override).expanduser()
    return _DEFAULT_SERVER_PATH


def biblio_timeout() -> int:
    """Return the per-call timeout in seconds (node startup + network)."""
    return _int_env("BIBLIO_TIMEOUT_SECONDS", 90)


def biblio_available() -> bool:
    """Return True when the channel is enabled and runnable."""
    if not biblio_enabled():
        return False
    node = os.environ.get("BIBLIO_NODE_BIN", "node").strip() or "node"
    if shutil.which(node) is None:
        return False
    return biblio_server_path().is_file()


def call_biblio_tool(
    name: str,
    arguments: Optional[Dict[str, Any]] = None,
    timeout: Optional[int] = None,
) -> Dict[str, Any]:
    """Call one biblio-mcp tool over a fresh stdio MCP session.

    Returns ``{"ok": True, "data": <parsed payload>}`` on success or
    ``{"ok": False, "error": <reason>}`` on any failure. Never raises for
    tool-level problems; only ``RuntimeError`` when the channel itself is
    unavailable (caller should treat as skip).
    """
    if not biblio_available():
        raise RuntimeError("biblio channel unavailable (disabled or not built)")
    node = os.environ.get("BIBLIO_NODE_BIN", "node").strip() or "node"
    limit = timeout if timeout is not None else biblio_timeout()

    def _send(proc: subprocess.Popen, payload: Dict[str, Any]) -> None:
        assert proc.stdin is not None
        proc.stdin.write(json.dumps(payload) + "\n")
        proc.stdin.flush()

    def _recv(proc: subprocess.Popen) -> Dict[str, Any]:
        assert proc.stdout is not None
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("biblio server closed stdout")
        return json.loads(line)

    deadline = time.monotonic() + limit
    proc = subprocess.Popen(
        [node, str(biblio_server_path())],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    watchdog = threading.Timer(max(0, deadline - time.monotonic()), proc.kill)
    watchdog.start()
    rpc_error = None
    try:
        _send(proc, {
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "paper-agent", "version": "1.0"},
            },
        })
        _recv(proc)
        _send(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})
        _send(proc, {
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": name, "arguments": arguments or {}},
        })
        response = _recv(proc)
    except Exception as exc:
        rpc_error = exc
    finally:
        remaining = deadline - time.monotonic()
        watchdog.cancel()
        watchdog.join()
        if rpc_error is not None or remaining <= 0:
            proc.kill()
        try:
            if proc.stdin:
                proc.stdin.close()
        except BrokenPipeError:
            pass
        try:
            proc.wait(timeout=max(0, min(5, deadline - time.monotonic())))
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        finally:
            assert proc.stdout is not None
            proc.stdout.close()

    if remaining <= 0:
        return {"ok": False, "error": f"biblio RPC failed: timed out after {limit} seconds"}
    if rpc_error is not None:
        return {"ok": False, "error": f"biblio RPC failed: {rpc_error}"}
    if "error" in response:
        return {"ok": False, "error": str(response["error"])[:300]}
    result = response.get("result", {}) or {}
    if result.get("isError"):
        texts = [
            str(block.get("text", ""))
            for block in result.get("content", [])
            if isinstance(block, dict)
        ]
        return {"ok": False, "error": " ".join(texts)[:500] or "biblio tool error"}
    texts = [
        str(block.get("text", ""))
        for block in result.get("content", [])
        if isinstance(block, dict) and block.get("text")
    ]
    raw = "".join(texts).strip()
    if not raw:
        return {"ok": False, "error": "biblio returned empty content"}
    try:
        return {"ok": True, "data": json.loads(raw)}
    except ValueError:
        return {"ok": True, "data": {"text": raw}}


def resolve_paper_pdf(identifier: str) -> Tuple[Optional[str], List[str], str, Optional[str]]:
    """Resolve a paper (DOI, URL, or title) to PDF candidates via Sci-Hub.

    Returns ``(pdf_url, mirror_urls, title, error)``. ``pdf_url`` is the
    direct PDF link when the server extracted one; ``mirror_urls`` are viewer
    fallbacks. ``error`` is None on success.
    """
    identifier = (identifier or "").strip()
    if not identifier:
        return None, [], "", "empty identifier"
    # Direct-node candidate needs no mirror page, so it survives even when
    # every Sci-Hub viewer mirror is blocked. Verified by byte download.
    bban_url = bban_direct_url(_extract_doi(identifier))
    try:
        response = call_biblio_tool("get_paper", {"identifier": identifier})
    except RuntimeError as exc:
        return None, [], "", str(exc)
    if not response.get("ok"):
        if bban_url is not None:
            return bban_url, [], "", None
        return None, [], "", str(response.get("error", "unknown error"))
    data = response.get("data") or {}
    if not isinstance(data, dict):
        if bban_url is not None:
            return bban_url, [], "", None
        return None, [], "", "unexpected biblio payload"
    pdf_url = str(data.get("pdfUrl") or "").strip() or None
    mirrors = [
        str(url).strip()
        for url in (data.get("mirrors") or [])
        if str(url).strip()
    ]
    page_url = str(data.get("url") or "").strip()
    if page_url and page_url not in mirrors:
        mirrors.insert(0, page_url)
    title = str(data.get("title") or "").strip()
    # Verified server URL first, direct-node guess second, viewer pages last.
    ordered = [pdf_url, bban_url, *mirrors]
    ordered = [url for url in ordered if url]
    ordered = list(dict.fromkeys(ordered))
    if not ordered:
        soft_error = (
            data.get("error") or data.get("text") or "no PDF resolved"
        )
        if isinstance(soft_error, list):
            soft_error = "; ".join(str(item) for item in soft_error)
        return None, [], title, str(soft_error)[:500]
    return ordered[0], ordered[1:], title, None


def search_biblio_papers(query: str, limit: int = 10) -> List[Dict[str, Any]]:
    """Search LibGen scimag for papers; returns [] on any failure."""
    query = (query or "").strip()
    if not query:
        return []
    try:
        response = call_biblio_tool(
            "search_papers", {"query": query, "limit": max(1, min(limit, 50))}
        )
    except RuntimeError:
        return []
    if not response.get("ok"):
        return []
    data = response.get("data") or {}
    results = data.get("results") if isinstance(data, dict) else None
    return [item for item in (results or []) if isinstance(item, dict)]


def search_biblio_books(query: str, limit: int = 10) -> List[Dict[str, Any]]:
    """Search Anna's/LibGen/Z-Library for books; returns [] on any failure."""
    query = (query or "").strip()
    if not query:
        return []
    try:
        response = call_biblio_tool(
            "search_books", {"query": query, "limit": max(1, min(limit, 50))}
        )
    except RuntimeError:
        return []
    if not response.get("ok"):
        return []
    data = response.get("data") or {}
    results = data.get("results") if isinstance(data, dict) else None
    return [item for item in (results or []) if isinstance(item, dict)]


def get_book_download_links(md5: str) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Return every resolvable download link for a book MD5."""
    md5 = (md5 or "").strip().lower()
    if not md5:
        return [], "empty md5"
    try:
        response = call_biblio_tool("get_download_links", {"md5": md5})
    except RuntimeError as exc:
        return [], str(exc)
    if not response.get("ok"):
        return [], str(response.get("error", "unknown error"))
    data = response.get("data") or {}
    links = data.get("links") if isinstance(data, dict) else None
    return [link for link in (links or []) if isinstance(link, dict)], None


def download_book_file(md5: str, output_dir: str) -> Tuple[Optional[str], Optional[str]]:
    """Fetch a book file by MD5 into *output_dir*; returns (path, error).

    biblio-mcp reports soft failures inside a 200-style payload
    (``{"saved": false, "errors": [...]}``), so ``saved``/``errors`` are
    checked explicitly instead of trusting transport success.
    """
    md5 = (md5 or "").strip().lower()
    if not md5:
        return None, "empty md5"
    try:
        before = set(Path(output_dir).iterdir())
    except OSError:
        before = set()
    try:
        response = call_biblio_tool(
            "download_book", {"md5": md5, "output_dir": output_dir}
        )
    except RuntimeError as exc:
        return None, str(exc)
    if not response.get("ok"):
        return None, str(response.get("error", "unknown error"))
    data = response.get("data")
    if not isinstance(data, dict):
        return None, f"unexpected biblio payload: {str(data)[:200]}"
    if "saved" in data and not data.get("saved"):
        errors = data.get("errors") or data.get("reason") or ["download failed"]
        if isinstance(errors, list):
            errors = "; ".join(str(item) for item in errors)
        return None, str(errors)[:500]
    for key in ("path", "file", "output_path", "saved_to"):
        value = str(data.get(key) or "").strip()
        if value and Path(value).is_file():
            return value, None
    # No explicit path: attribute only files created by this call.
    try:
        created = [
            path for path in Path(output_dir).iterdir() if path not in before
        ]
    except OSError:
        created = []
    if created:
        newest = max(created, key=lambda p: p.stat().st_mtime)
        return str(newest), None
    if data.get("saved"):
        return None, "biblio reported saved=true but no new file appeared"
    return None, "biblio returned no file path"
