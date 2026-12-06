#!/usr/bin/env python3
"""
PageIndex Ingestion Hook
========================
Provides seamless synchronization between Local RAG and PageIndex:
- Parses new PDFs or Markdown papers into hierarchical tree structures.
- Persists trees to `PageIndex/extracted_trees/<stem>.tree.json`.
- Synchronizes raw markdown to `PageIndex/extracted_mds/<stem>.md`.
- Atomically updates `PageIndex/indexed_manifest.json` with file-locking safety.
- 100% offline, zero-cloud dependency, fast PyMuPDF AST parsing.
- Safe failure isolation: errors never block or crash core Local RAG ingestion.

Usage:
    # Python API:
    from pageindex_ingest_hook import hook_pageindex_index
    result = hook_pageindex_index(pdf_path, md_path)

    # Standalone CLI:
    python3 pageindex_ingest_hook.py <path_to_pdf_or_md>
    python3 pageindex_ingest_hook.py --sync-all-raw
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

try:
    import pymupdf as fitz
except ImportError:
    try:
        import fitz
    except ImportError:
        fitz = None


# Locate workspace root dynamically
def _get_repo_root() -> Path:
    current = Path(__file__).resolve().parent
    if (current / "PageIndex").is_dir():
        return current
    if (current.parent / "PageIndex").is_dir():
        return current.parent
    # Fallback to current working directory
    cwd = Path.cwd().resolve()
    if (cwd / "PageIndex").is_dir():
        return cwd
    return current.parent


REPO_ROOT = _get_repo_root()
PAGEINDEX_DIR = REPO_ROOT / "PageIndex"
TREES_DIR = PAGEINDEX_DIR / "extracted_trees"
MDS_DIR = PAGEINDEX_DIR / "extracted_mds"
MANIFEST_FILE = PAGEINDEX_DIR / "indexed_manifest.json"
LOCK_FILE = PAGEINDEX_DIR / "indexed_manifest.json.lock"

def ensure_pageindex_dirs() -> None:
    TREES_DIR.mkdir(parents=True, exist_ok=True)
    MDS_DIR.mkdir(parents=True, exist_ok=True)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    finally:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass


def _atomic_write_json(path: Path, payload: dict) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False))


def _sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class ManifestLock:
    """Process-safe file lock for manifest reading and writing."""
    def __init__(self):
        self.lock_path = LOCK_FILE
        self.f = None

    def __enter__(self):
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.lock_path, "w", encoding="utf-8")
        fcntl.flock(self.f, fcntl.LOCK_EX)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            if self.f:
                fcntl.flock(self.f, fcntl.LOCK_UN)
                self.f.close()
        except Exception:
            pass


def load_manifest() -> dict:
    """Load the manifest safely from disk."""
    if MANIFEST_FILE.exists():
        try:
            with open(MANIFEST_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {"indexed": {}, "failed": {}}
    return {"indexed": {}, "failed": {}}


def save_manifest_atomic(manifest: dict) -> None:
    """Save the manifest atomically using a temp file and rename."""
    MANIFEST_FILE.parent.mkdir(parents=True, exist_ok=True)
    temp_file = MANIFEST_FILE.parent / f".tmp_{os.getpid()}_{time.time_ns()}.json"
    try:
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
        os.replace(temp_file, MANIFEST_FILE)
    finally:
        if temp_file.exists():
            try:
                temp_file.unlink()
            except Exception:
                pass


def is_valid_pdf(path: Path) -> bool:
    """Check if file has valid %PDF- header."""
    try:
        with open(path, "rb") as f:
            header = f.read(1024)
            return b"%PDF-" in header
    except Exception:
        return False


def _clean_title(title: str) -> str:
    cleaned = re.sub(r'[*_#`]+', '', title).strip()
    return re.sub(r'\s+', ' ', cleaned)


def parse_pdf_to_tree(pdf_path: Path, paper_id: str | None = None, output_path: Path | None = None) -> dict:
    """Parse a PDF into hierarchical section & page nodes and write tree JSON."""
    stem = paper_id or pdf_path.stem
    name = pdf_path.name

    if not is_valid_pdf(pdf_path):
        return {
            "status": "failed",
            "name": name,
            "error": "File does not contain valid %PDF- header",
        }

    if fitz is None:
        return {
            "status": "failed",
            "name": name,
            "error": "PyMuPDF (fitz) is not installed",
        }

    try:
        doc = fitz.open(str(pdf_path))
        page_count = len(doc)
        if page_count == 0:
            return {
                "status": "failed",
                "name": name,
                "error": "Document contains 0 pages",
            }

        nodes = []
        node_counter = 0
        heading_re = re.compile(
            r"^(\d+(\.\d+)*\s+[A-Z][A-Za-z0-9\s,\-]{2,60}|[A-Z][A-Z\s,\-]{3,50})$",
            re.MULTILINE,
        )

        total_text_chars = 0

        for p_idx, page in enumerate(doc, 1):
            text = page.get_text("text").strip()
            total_text_chars += len(text)
            if not text:
                continue

            lines = text.split("\n")
            current_title = f"Page {p_idx}"
            node_text_buf = []

            for line in lines:
                line_str = line.strip()
                if heading_re.match(line_str) and len(line_str.split()) < 10:
                    if node_text_buf:
                        nodes.append({
                            "node_id": f"{node_counter:04d}",
                            "title": _clean_title(current_title),
                            "page_index": p_idx,
                            "text": "\n".join(node_text_buf)[:2500],
                        })
                        node_counter += 1
                        node_text_buf = []
                    current_title = line_str
                else:
                    node_text_buf.append(line_str)

            if node_text_buf:
                nodes.append({
                    "node_id": f"{node_counter:04d}",
                    "title": _clean_title(current_title),
                    "page_index": p_idx,
                    "text": "\n".join(node_text_buf)[:2500],
                })
                node_counter += 1

        # Fallback if no headings matched
        if not nodes:
            for p_idx, page in enumerate(doc, 1):
                t = page.get_text("text").strip()
                if t:
                    nodes.append({
                        "node_id": f"{p_idx-1:04d}",
                        "title": f"Page {p_idx}",
                        "page_index": p_idx,
                        "text": t[:2500],
                    })

        doc_id = f"pi-local-{stem}"
        tree_payload = {
            "doc_id": doc_id,
            "name": name,
            "pageNum": page_count,
            "char_count": total_text_chars,
            "status": "completed",
            "createdAt": time.strftime("%Y-%m-%d %H:%M:%S"),
            "tree": {
                "doc_id": doc_id,
                "status": "completed",
                "retrieval_ready": True,
                "result": nodes,
            },
        }

        # Write tree file atomically.
        out_file = output_path or (TREES_DIR / f"{stem}.tree.json")
        _atomic_write_json(out_file, tree_payload)

        return {
            "status": "completed",
            "name": name,
            "doc_id": doc_id,
            "pages": page_count,
            "nodes": len(nodes),
            "chars": total_text_chars,
            "tree_file": str(out_file.relative_to(REPO_ROOT)) if out_file.is_relative_to(REPO_ROOT) else str(out_file),
        }

    except Exception as e:
        return {
            "status": "failed",
            "name": name,
            "error": str(e),
        }


def parse_markdown_to_tree(md_path: Path, doc_name: str | None = None, paper_id: str | None = None, output_path: Path | None = None) -> dict:
    """Parse a pure Markdown document into hierarchical section nodes and write tree JSON."""
    stem = paper_id or md_path.stem
    name = doc_name or f"{stem}.md"

    try:
        content = md_path.read_text(encoding="utf-8")
        if not content or len(content.strip()) < 50:
            return {
                "status": "failed",
                "name": name,
                "error": "Markdown file is empty or trivially short",
            }

        lines = content.splitlines()
        header_re = re.compile(r"^(#{1,6})\s+(.+)$")
        code_block_re = re.compile(r"^```")

        nodes = []
        node_counter = 0
        in_code_block = False
        current_title = "Introduction"
        node_text_buf = []

        for line_idx, line in enumerate(lines, 1):
            stripped = line.strip()
            if code_block_re.match(stripped):
                in_code_block = not in_code_block

            if not in_code_block and header_re.match(stripped):
                hm = header_re.match(stripped)
                title = _clean_title(hm.group(2))
                if node_text_buf:
                    nodes.append({
                        "node_id": f"{node_counter:04d}",
                        "title": current_title,
                        "page_index": max(1, (node_counter // 2) + 1),
                        "text": "\n".join(node_text_buf)[:2500],
                    })
                    node_counter += 1
                    node_text_buf = []
                current_title = title
            else:
                if stripped:
                    node_text_buf.append(stripped)

        if node_text_buf:
            nodes.append({
                "node_id": f"{node_counter:04d}",
                "title": current_title,
                "page_index": max(1, (node_counter // 2) + 1),
                "text": "\n".join(node_text_buf)[:2500],
            })
            node_counter += 1

        # Fallback if no headers were found
        if not nodes:
            chunk_size = 2000
            for i in range(0, len(content), chunk_size):
                chunk = content[i : i + chunk_size]
                nodes.append({
                    "node_id": f"{node_counter:04d}",
                    "title": f"Section {node_counter + 1}",
                    "page_index": node_counter + 1,
                    "text": chunk.strip(),
                })
                node_counter += 1

        doc_id = f"pi-local-{stem}"
        est_pages = max(1, (len(nodes) + 1) // 2)
        total_chars = len(content)

        tree_payload = {
            "doc_id": doc_id,
            "name": name,
            "pageNum": est_pages,
            "char_count": total_chars,
            "status": "completed",
            "createdAt": time.strftime("%Y-%m-%d %H:%M:%S"),
            "tree": {
                "doc_id": doc_id,
                "status": "completed",
                "retrieval_ready": True,
                "result": nodes,
            },
        }

        # Write tree file atomically.
        out_file = output_path or (TREES_DIR / f"{stem}.tree.json")
        _atomic_write_json(out_file, tree_payload)

        return {
            "status": "completed",
            "name": name,
            "doc_id": doc_id,
            "pages": est_pages,
            "nodes": len(nodes),
            "chars": total_chars,
            "tree_file": str(out_file.relative_to(REPO_ROOT)) if out_file.is_relative_to(REPO_ROOT) else str(out_file),
        }

    except Exception as e:
        return {
            "status": "failed",
            "name": name,
            "error": str(e),
        }


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    finally:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass


def _stat_stamp(path: Path) -> tuple[int, int, int, int, int] | None:
    try:
        st = path.stat()
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    except OSError:
        return None


def _stat_matches(path: Path, stamp) -> bool:
    current = _stat_stamp(path)
    return stamp is not None and current is not None and list(current) == list(stamp)


def _manifest_key(stem: str, representation: str) -> str:
    return f"{stem}{representation}"


def _synced_markdown_fresh(stem: str, markdown_sha: str | None) -> bool:
    if markdown_sha is None:
        return True
    target = MDS_DIR / f"{stem}.md"
    try:
        return target.is_file() and _sha256_file(target) == markdown_sha
    except OSError:
        return False


def _entry_fresh(entry: dict | None, tree_file: Path, stem: str, pdf_fp: str | None, md_sha: str | None) -> bool:
    try:
        canonical_tree = str(tree_file.relative_to(REPO_ROOT))
    except ValueError:
        canonical_tree = str(tree_file)
    return bool(
        entry
        and tree_file.is_file()
        and entry.get("tree_file") in {canonical_tree, str(tree_file)}
        and entry.get("pdf_fingerprint") == pdf_fp
        and entry.get("markdown_sha256") == md_sha
        and _synced_markdown_fresh(stem, md_sha)
    )


def hook_pageindex_index(
    file_path: Path | str,
    md_path: Path | str | None = None,
    force: bool = False,
    paper_id: str | None = None,
    pdf_fingerprint: str | None = None,
) -> dict:
    """Index one input through private staging, then publish under the manifest lock."""
    stage_tree: Path | None = None
    stage_md: Path | None = None
    try:
        ensure_pageindex_dirs()
        # absolute() intentionally does not resolve symlinks: indexing a wiki alias
        # must not silently migrate the paper identity to its target path.
        path = Path(file_path).expanduser().absolute()
        stem = paper_id or path.stem
        ext = path.suffix.lower()
        tree_file = TREES_DIR / f"{stem}.tree.json"
        rel_tree = str(tree_file.relative_to(REPO_ROOT))
        source_md = Path(md_path).expanduser().absolute() if md_path else None
        is_markdown_input = ext in [".md", ".markdown", ".txt"]
        representation = ".pdf" if ext == ".pdf" else ".md"
        manifest_key = _manifest_key(stem, representation)

        def failure(message: str) -> dict:
            return {"status": "failed", "name": path.name, "paper_id": stem, "error": message}

        if not path.exists():
            result = failure("input file is missing")
            with ManifestLock():
                manifest = load_manifest()
                manifest.setdefault("failed", {})[manifest_key] = {
                    "name": manifest_key,
                    "paper_id": stem,
                    "error": result["error"],
                    "failed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                save_manifest_atomic(manifest)
            return result

        pdf_stat = _stat_stamp(path) if ext == ".pdf" else None
        if ext == ".pdf":
            if pdf_stat is None:
                return failure("PDF input is unreadable")
            try:
                pdf_fp = pdf_fingerprint or _sha256_file(path)
            except OSError:
                return failure("PDF input is unreadable")
        else:
            pdf_fp = None

        sync_source = source_md if source_md and source_md.exists() else (path if is_markdown_input else None)
        md_bytes = None
        md_sha = None
        if sync_source is not None:
            try:
                md_bytes = sync_source.read_bytes()
                import hashlib
                md_sha = hashlib.sha256(md_bytes).hexdigest()
            except OSError:
                return failure("source Markdown is unreadable")
        elif is_markdown_input:
            return failure("source Markdown is unreadable")

        with ManifestLock():
            manifest = load_manifest()
            indexed_entry = manifest.get("indexed", {}).get(manifest_key)
            if not force and _entry_fresh(indexed_entry, tree_file, stem, pdf_fp, md_sha):
                return {
                    "status": "already_indexed",
                    "name": path.name,
                    "paper_id": stem,
                    "tree_file": rel_tree,
                    "doc_id": indexed_entry.get("doc_id"),
                }

        # Stage generated Markdown outside the canonical name. Parse output also
        # goes to a private tree path; neither can be observed as a fresh tree if
        # the input changes before the publication recheck.
        if md_bytes is not None:
            stage_md = MDS_DIR / f".{stem}.{uuid.uuid4().hex}.md.stage"
            _atomic_write_bytes(stage_md, md_bytes)

        stage_tree = TREES_DIR / f".{stem}.{uuid.uuid4().hex}.tree.json.stage"
        if ext == ".pdf":
            result = parse_pdf_to_tree(path, paper_id=stem, output_path=stage_tree)
        elif is_markdown_input:
            result = parse_markdown_to_tree(path, paper_id=stem, output_path=stage_tree)
        elif source_md and source_md.exists():
            result = parse_markdown_to_tree(source_md, doc_name=f"{stem}.md", paper_id=stem, output_path=stage_tree)
        else:
            result = failure(f"Unsupported file extension '{ext}' and no markdown provided")
        result["paper_id"] = stem

        def inputs_unchanged() -> bool:
            if ext == ".pdf":
                if pdf_fingerprint:
                    if not _stat_matches(path, pdf_stat):
                        return False
                else:
                    try:
                        if not path.exists() or _sha256_file(path) != pdf_fp:
                            return False
                    except OSError:
                        return False
            if sync_source is not None:
                try:
                    import hashlib
                    if not sync_source.exists() or hashlib.sha256(sync_source.read_bytes()).hexdigest() != md_sha:
                        return False
                except OSError:
                    return False
            return True

        with ManifestLock():
            manifest = load_manifest()
            input_stable = inputs_unchanged()
            existing_entry = manifest.get("indexed", {}).get(manifest_key)

            if result.get("status") == "completed" and input_stable:
                if not force and _entry_fresh(existing_entry, tree_file, stem, pdf_fp, md_sha):
                    return {
                        "status": "already_indexed",
                        "name": path.name,
                        "paper_id": stem,
                        "tree_file": rel_tree,
                        "doc_id": existing_entry.get("doc_id"),
                    }
                target_md = MDS_DIR / f"{stem}.md"
                if stage_md is not None:
                    os.replace(stage_md, target_md)
                    stage_md = None
                os.replace(stage_tree, tree_file)
                stage_tree = None
                result["tree_file"] = rel_tree
                manifest.setdefault("indexed", {})[manifest_key] = {
                    "doc_id": result["doc_id"],
                    "name": manifest_key,
                    "source_name": path.name,
                    "paper_id": stem,
                    "source_type": representation.lstrip("."),
                    "pages": result.get("pages", 1),
                    "nodes": result.get("nodes", 0),
                    "chars": result.get("chars", 0),
                    "tree_file": rel_tree,
                    "pdf_fingerprint": pdf_fp,
                    "markdown_sha256": md_sha,
                    "indexed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                manifest.get("failed", {}).pop(manifest_key, None)
                save_manifest_atomic(manifest)
            else:
                if result.get("status") == "completed" and not input_stable:
                    result = failure("input changed while PageIndex tree was being built")
                manifest.setdefault("failed", {})[manifest_key] = {
                    "name": manifest_key,
                    "paper_id": stem,
                    "error": result.get("error", "unknown error"),
                    "pdf_fingerprint": pdf_fp,
                    "markdown_sha256": md_sha,
                    "failed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                save_manifest_atomic(manifest)

        return result

    except Exception as e:
        err_msg = f"PageIndex hook exception: {e}"
        print(f"  └─ ⚠️  {err_msg}")
        return {
            "status": "failed",
            "name": str(file_path),
            "paper_id": paper_id or Path(file_path).stem,
            "error": err_msg,
        }
    finally:
        for staged in (stage_tree, stage_md):
            if staged is not None:
                try:
                    staged.unlink(missing_ok=True)
                except OSError:
                    pass


def sync_all_raw_papers(limit: int | None = None) -> None:
    """Backfill PageIndex trees for raw markdown papers whose inputs changed."""
    ensure_pageindex_dirs()
    raw_dir = REPO_ROOT / "research-wiki" / "raw" / "papers"
    if not raw_dir.is_dir():
        print(f"Raw papers directory not found: {raw_dir}")
        return

    md_files = sorted(raw_dir.rglob("*.md"))
    print(f"Found {len(md_files):,} raw markdown papers in {raw_dir}")

    manifest = load_manifest()
    indexed = manifest.get("indexed", {})

    to_process = []
    for md in md_files:
        stem = md.stem
        tree_file = TREES_DIR / f"{stem}.tree.json"
        try:
            md_sha = _sha256_file(md)
        except OSError:
            md_sha = None
        md_entry = indexed.get(_manifest_key(stem, ".md")) or indexed.get(stem)
        pdf_entry = indexed.get(_manifest_key(stem, ".pdf"))
        # A fresh PDF-derived tree already represents this generated Markdown.
        # Do not replace it just because sync-all is visiting the .md form.
        if _entry_fresh(pdf_entry, tree_file, stem, pdf_entry.get("pdf_fingerprint") if pdf_entry else None, md_sha):
            continue
        if not _entry_fresh(md_entry, tree_file, stem, None, md_sha):
            to_process.append(md)

    print(f"Papers without PageIndex trees: {len(to_process):,}")
    if limit:
        to_process = to_process[:limit]
        print(f"Limiting to first {limit} papers")

    success = 0
    fail = 0
    for idx, md in enumerate(to_process, 1):
        res = hook_pageindex_index(md)
        if res.get("status") in ["completed", "already_indexed"]:
            success += 1
            if idx % 100 == 0 or idx == len(to_process):
                print(f"  [{idx:>4}/{len(to_process)}] Indexed {md.name} (nodes: {res.get('nodes', 'N/A')})")
        else:
            fail += 1
            print(f"  [{idx:>4}/{len(to_process)}] Failed {md.name}: {res.get('error')}")

    print(f"\nSync complete. Successfully indexed: {success:,}, Failed: {fail:,}")


def main():
    parser = argparse.ArgumentParser(description="PageIndex Ingestion Hook")
    parser.add_argument("path", nargs="?", help="Path to PDF or Markdown file to index")
    parser.add_argument("--sync-all-raw", action="store_true", help="Sync all raw markdown papers without trees")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of papers for sync")
    parser.add_argument("--force", action="store_true", help="Force re-indexing even if already indexed")
    args = parser.parse_args()

    if args.sync_all_raw:
        sync_all_raw_papers(limit=args.limit)
    elif args.path:
        p = Path(args.path)
        if not p.exists():
            print(f"Error: File not found: {p}")
            sys.exit(1)
        res = hook_pageindex_index(p, force=args.force)
        print(json.dumps(res, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
