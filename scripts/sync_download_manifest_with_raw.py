#!/usr/bin/env python3
"""Sync Paper Agent's central download_manifest.json with research-wiki/raw/papers Markdown.

When source PDFs have been deleted after extraction, this keeps the central
download manifest aligned with the actual full-text Markdown files present in
``research-wiki/raw/papers`` (plus any still-existing PDFs in ``data/``):

- Verified full-text Markdown papers are recorded as ``status: "downloaded"``
  pointing to their live ``.md`` file so Paper Agent skips re-downloading them.
- Abstract-only / metadata-only stubs are never treated as full-text papers.
- Prior manifest records whose PDF is gone and which have no matching full-text
  Markdown are removed so a new query will not skip them (including stale
  ``unavailable`` entries).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
PAPER_AGENT_SRC = (
    WORKSPACE_ROOT / "src"
    if (WORKSPACE_ROOT / "src").is_dir()
    else WORKSPACE_ROOT / "paper_agent" / "src"
)
if str(PAPER_AGENT_SRC) not in sys.path:
    sys.path.insert(0, str(PAPER_AGENT_SRC))

from async_utils import _atomic_write_json  # noqa: E402
from paper_utils import normalize_doi, normalize_title, stable_paper_key  # noqa: E402
import parser as paper_parser  # noqa: E402

DEFAULT_MANIFEST = WORKSPACE_ROOT / "data" / "download_manifest.json"
DEFAULT_RAW_DIR = WORKSPACE_ROOT / "research-wiki" / "raw" / "papers"
DEFAULT_IDENTITY_MANIFEST = (
    WORKSPACE_ROOT / "research-wiki" / "raw" / "corpus_identity_manifest.json"
)

_RECORD_TYPE_STUB_RE = re.compile(
    r"(?im)^\s*\*{0,2}record type(?:\*{0,2}:|:\*{0,2})\s*(?:\*{0,2}\s*)?(?:abstract|metadata)"
)
_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|\Z)", re.DOTALL)
_DOI_IN_LINE_RE = re.compile(r"10\.\d{4,9}/[^\s\"'<>\]\)]+", re.IGNORECASE)
_HEADING_RE = re.compile(r"^\s*#{1,3}\s+(.+?)\s*#*\s*$", re.MULTILINE)


def is_stub_markdown(path: Path) -> bool:
    """Return True for abstract-only / metadata-only stub files rather than full papers."""
    try:
        size = path.stat().st_size
        if size == 0:
            return True
        head = path.open("rb").read(6000).decode("utf-8", errors="replace")
    except OSError:
        return True
    if _RECORD_TYPE_STUB_RE.search(head[:1500]):
        return True
    if "Structured Synthesis & Abstract Card" in head[:1500]:
        return True
    if "Indexed primary reference record for empirical claim verification" in head:
        return True
    if (
        "## Abstract & Findings" in head
        and "Indexed primary reference record for " in head
        and size < 3000
    ):
        return True
    return False


def _is_excluded_raw_path(path: Path) -> bool:
    parts = set(path.parts)
    if any(part.startswith(".attic") for part in parts):
        return True
    lower = path.name.lower()
    return ".pre-agent" in lower


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_frontmatter_identity(path: Path) -> tuple[str | None, str]:
    """Extract verified frontmatter DOI and title for newly extracted raw files."""
    try:
        head = path.open("rb").read(8192).decode("utf-8", errors="replace")
    except OSError:
        return None, ""
    doi = None
    title = ""
    fm_match = _FRONTMATTER_RE.match(head)
    if fm_match:
        for line in fm_match.group(1).splitlines():
            key, sep, value = line.partition(":")
            if not sep:
                continue
            key_l = key.strip().lower()
            val = value.strip().strip("\"'")
            if key_l == "doi" and not doi:
                m = _DOI_IN_LINE_RE.search(val)
                doi = normalize_doi(m.group(0) if m else val)
            elif key_l == "title" and not title:
                title = val
    if not title:
        h_match = _HEADING_RE.search(head)
        if h_match:
            title = h_match.group(1).strip()
    return doi, title


def collect_raw_markdown_inventory(
    raw_dir: Path,
    identity_manifest_path: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, int]]:
    """Build DOI-keyed and normalized-title inventories of live full-text Markdown files."""
    raw_root = raw_dir.expanduser().resolve()
    if not raw_root.is_dir():
        raise FileNotFoundError(f"Raw papers directory not found: {raw_root}")

    identity_files: dict[str, dict[str, Any]] = {}
    if identity_manifest_path is not None and identity_manifest_path.is_file():
        payload = json.loads(identity_manifest_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and isinstance(payload.get("files"), dict):
            identity_files = payload["files"]

    doi_inventory: dict[str, dict[str, Any]] = {}
    title_inventory: dict[str, list[dict[str, Any]]] = defaultdict(list)
    stats = {
        "raw_markdown_files": 0,
        "skipped_excluded": 0,
        "skipped_stub": 0,
        "skipped_unverified": 0,
        "indexed_from_identity_manifest": 0,
        "indexed_from_frontmatter": 0,
    }

    for md_path in sorted(raw_root.rglob("*.md")):
        if not md_path.is_file():
            continue
        rel = md_path.relative_to(raw_root).as_posix()
        if _is_excluded_raw_path(Path(rel)):
            stats["skipped_excluded"] += 1
            continue
        stats["raw_markdown_files"] += 1
        if is_stub_markdown(md_path):
            stats["skipped_stub"] += 1
            continue

        resolved_path = md_path.resolve()
        ident = identity_files.get(rel)
        dois: list[str] = []
        title = ""
        canonical = True

        if ident is not None:
            if ident.get("identity") != "verified" or not ident.get("servable", False):
                stats["skipped_unverified"] += 1
                continue
            for field in ("crossref_doi", "vor_doi"):
                d = normalize_doi(ident.get(field))
                if d and d not in dois:
                    dois.append(d)
            title = str(ident.get("crossref_title") or ident.get("file_title_text") or "").strip()
            canonical = ident.get("canonical_copy_of") is None
            stats["indexed_from_identity_manifest"] += 1
        else:
            fm_doi, fm_title = _parse_frontmatter_identity(resolved_path)
            if fm_doi:
                dois.append(fm_doi)
            title = fm_title
            if not dois and not normalize_title(title):
                stats["skipped_unverified"] += 1
                continue
            stats["indexed_from_frontmatter"] += 1

        primary_doi = dois[0] if dois else None
        item = {
            "path": str(resolved_path),
            "title": title or resolved_path.stem,
            "doi": primary_doi,
            "canonical": canonical,
        }
        for d in dois:
            key = f"doi:{d}"
            existing = doi_inventory.get(key)
            if existing is None or (canonical and not existing["canonical"]):
                doi_inventory[key] = {**item, "doi": d}

        norm_title = normalize_title(item["title"])
        if norm_title:
            title_inventory[norm_title].append(item)

    return doi_inventory, dict(title_inventory), stats


def _record_doi(key: str, record: dict[str, Any]) -> str | None:
    for candidate in (
        record.get("doi"),
        record.get("resolved_doi"),
        key[4:] if key.startswith("doi:") else key,
    ):
        d = normalize_doi(candidate)
        if d:
            return d
    return None


def sync_manifest_with_raw_markdown(
    manifest_path: Path = DEFAULT_MANIFEST,
    raw_dir: Path = DEFAULT_RAW_DIR,
    identity_manifest_path: Path | None = DEFAULT_IDENTITY_MANIFEST,
    *,
    dry_run: bool = False,
    backup_dir: Path | None = None,
) -> dict[str, Any]:
    """Reconcile ``download_manifest.json`` against live raw Markdown and existing PDFs."""
    manifest_file = manifest_path.expanduser().resolve()
    lock_path = manifest_file.with_name(".download_manifest.lock")

    with paper_parser._exclusive_file_lock(lock_path):
        if manifest_file.exists():
            loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict) or not isinstance(loaded.get("papers"), dict):
                raise OSError(f"Invalid download manifest schema: {manifest_file}")
        else:
            loaded = {
                "version": 2,
                "resolver_policy_version": paper_parser.RESOLVER_POLICY_VERSION,
                "papers": {},
            }

        old_papers: dict[str, dict[str, Any]] = loaded["papers"]
        doi_inventory, title_inventory, raw_stats = collect_raw_markdown_inventory(
            raw_dir, identity_manifest_path
        )

        now = int(time.time())
        new_papers: dict[str, dict[str, Any]] = {}
        counts = {
            "before_total": len(old_papers),
            "before_downloaded": sum(
                1 for v in old_papers.values() if isinstance(v, dict) and v.get("status") == "downloaded"
            ),
            "before_unavailable": sum(
                1 for v in old_papers.values() if isinstance(v, dict) and v.get("status") == "unavailable"
            ),
            "kept_existing_pdf": 0,
            "matched_existing_to_markdown": 0,
            "promoted_unavailable_to_markdown": 0,
            "added_from_markdown": 0,
            "removed_missing_downloaded": 0,
            "removed_missing_unavailable": 0,
            "removed_other": 0,
            "removed_legacy_top_level": 0,
        }

        # 1. Reconcile prior manifest records.
        for old_key, rec in old_papers.items():
            if not isinstance(rec, dict):
                counts["removed_other"] += 1
                continue

            status = rec.get("status")
            rec_doi = _record_doi(old_key, rec)
            canonical_key = (
                f"doi:{rec_doi}"
                if rec_doi
                else stable_paper_key({"title": rec.get("title") or (old_key[6:] if old_key.startswith("title:") else "")})
            )

            # Keep downloaded entries whose recorded PDF still exists on disk.
            raw_path = rec.get("path")
            if (
                status == "downloaded"
                and isinstance(raw_path, str)
                and raw_path.strip()
                and Path(raw_path).expanduser().is_file()
                and Path(raw_path).suffix.lower() == ".pdf"
            ):
                target_key = canonical_key or old_key
                new_papers[target_key] = dict(rec)
                counts["kept_existing_pdf"] += 1
                continue

            # Match against verified full-text Markdown in raw/papers.
            matched_md = None
            if rec_doi:
                matched_md = doi_inventory.get(f"doi:{rec_doi}")
            elif old_key.startswith("title:"):
                title_hits = title_inventory.get(old_key[6:], [])
                unique_paths = {item["path"] for item in title_hits}
                if len(unique_paths) == 1:
                    matched_md = title_hits[0]

            if matched_md is not None:
                target_key = (
                    f"doi:{matched_md['doi']}"
                    if matched_md.get("doi")
                    else (canonical_key or old_key)
                )
                md_path = Path(matched_md["path"])
                updated = {
                    "title": matched_md.get("title") or rec.get("title") or md_path.stem,
                    "doi": matched_md.get("doi") or rec_doi,
                    "resolved_doi": rec.get("resolved_doi") or matched_md.get("doi") or rec_doi,
                    "path": str(md_path),
                    "sha256": _sha256_file(md_path),
                    "status": "downloaded",
                    "source": "raw_markdown_sync",
                    "attempt_count": int(rec.get("attempt_count") or 0),
                    "updated_at": now,
                }
                new_papers[target_key] = updated
                if status == "unavailable":
                    counts["promoted_unavailable_to_markdown"] += 1
                else:
                    counts["matched_existing_to_markdown"] += 1
            else:
                if status == "downloaded":
                    counts["removed_missing_downloaded"] += 1
                elif status == "unavailable":
                    counts["removed_missing_unavailable"] += 1
                else:
                    counts["removed_other"] += 1

        # 2. Add full-text Markdown papers that were not yet listed in the manifest.
        for key, item in doi_inventory.items():
            if key in new_papers:
                continue
            md_path = Path(item["path"])
            new_papers[key] = {
                "title": item["title"],
                "doi": item["doi"],
                "resolved_doi": item["doi"],
                "path": str(md_path),
                "sha256": _sha256_file(md_path),
                "status": "downloaded",
                "source": "raw_markdown_sync",
                "attempt_count": 0,
                "updated_at": now,
            }
            counts["added_from_markdown"] += 1

        # Also add no-DOI full-text Markdown files that have a unique title key.
        for norm_title, items in title_inventory.items():
            no_doi_items = [it for it in items if not it.get("doi")]
            if len(no_doi_items) != 1 or len(items) != 1:
                continue
            key = f"title:{norm_title}"
            if key in new_papers:
                continue
            item = no_doi_items[0]
            md_path = Path(item["path"])
            new_papers[key] = {
                "title": item["title"],
                "doi": None,
                "resolved_doi": None,
                "path": str(md_path),
                "sha256": _sha256_file(md_path),
                "status": "downloaded",
                "source": "raw_markdown_sync",
                "attempt_count": 0,
                "updated_at": now,
            }
            counts["added_from_markdown"] += 1

        extra_top_keys = [
            k for k in loaded.keys() if k not in ("version", "resolver_policy_version", "papers")
        ]
        counts["removed_legacy_top_level"] = len(extra_top_keys)

        synced = {
            "version": 2,
            "resolver_policy_version": loaded.get(
                "resolver_policy_version", paper_parser.RESOLVER_POLICY_VERSION
            ),
            "papers": new_papers,
        }
        counts["after_total"] = len(new_papers)
        counts["after_downloaded"] = sum(
            1 for v in new_papers.values() if v.get("status") == "downloaded"
        )
        counts["after_unavailable"] = sum(
            1 for v in new_papers.values() if v.get("status") == "unavailable"
        )

        backup_path: Path | None = None
        if not dry_run:
            if manifest_file.exists():
                bdir = (
                    backup_dir.expanduser().resolve()
                    if backup_dir is not None
                    else WORKSPACE_ROOT / ".backup"
                )
                bdir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                backup_path = bdir / f"download_manifest.{stamp}.json"
                shutil.copy2(manifest_file, backup_path)
            _atomic_write_json(manifest_file, synced)

    return {
        "manifest": str(manifest_file),
        "raw_dir": str(raw_dir.expanduser().resolve()),
        "backup": str(backup_path) if backup_path else None,
        "dry_run": dry_run,
        "raw_stats": raw_stats,
        "counts": counts,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Path to central download_manifest.json",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Path to research-wiki/raw/papers",
    )
    parser.add_argument(
        "--identity-manifest",
        type=Path,
        default=DEFAULT_IDENTITY_MANIFEST,
        help="Path to corpus_identity_manifest.json",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report planned changes without modifying the manifest",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print summary as JSON",
    )
    args = parser.parse_args(argv)
    identity = args.identity_manifest if args.identity_manifest.exists() else None
    summary = sync_manifest_with_raw_markdown(
        manifest_path=args.manifest,
        raw_dir=args.raw_dir,
        identity_manifest_path=identity,
        dry_run=args.dry_run,
    )
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        c = summary["counts"]
        r = summary["raw_stats"]
        mode = "DRY RUN" if summary["dry_run"] else "SYNCED"
        print(f"[{mode}] {summary['manifest']}")
        if summary["backup"]:
            print(f"  backup: {summary['backup']}")
        print(
            f"  raw markdown scanned: {r['raw_markdown_files']} "
            f"(stubs skipped: {r['skipped_stub']}, unverified skipped: {r['skipped_unverified']})"
        )
        print(
            f"  before: {c['before_total']} total "
            f"({c['before_downloaded']} downloaded, {c['before_unavailable']} unavailable)"
        )
        print(
            f"  after:  {c['after_total']} total "
            f"({c['after_downloaded']} downloaded, {c['after_unavailable']} unavailable)"
        )
        print(
            f"  kept PDFs: {c['kept_existing_pdf']}, "
            f"matched to raw MD: {c['matched_existing_to_markdown']}, "
            f"promoted unavailable->MD: {c['promoted_unavailable_to_markdown']}, "
            f"added from raw MD: {c['added_from_markdown']}"
        )
        print(
            f"  removed missing downloaded: {c['removed_missing_downloaded']}, "
            f"removed missing unavailable: {c['removed_missing_unavailable']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
