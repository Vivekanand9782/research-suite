"""Synchronous handoff and local-match helpers bridging Paper Agent and Research Wiki."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Sequence

import config
from paper_utils import normalize_doi, stable_paper_key

_DOI_TOKEN_RE = re.compile(r"(?:https?://(?:dx\.)?doi\.org/|doi:\s*)?(10\.\d{4,9}/[^\s,;\"'<>\]\)]+)", re.IGNORECASE)


def parse_doi_list(raw_text: str) -> list[str]:
    """Extract normalized, unique DOIs in input order from text or DOI list lines."""
    dois: list[str] = []
    seen: set[str] = set()
    for line in str(raw_text or "").splitlines():
        clean_line = line.split("#", 1)[0].strip()
        if not clean_line:
            continue
        for match in _DOI_TOKEN_RE.finditer(clean_line):
            candidate = normalize_doi(match.group(1).rstrip(".,;)]}>"))
            if candidate and candidate not in seen:
                seen.add(candidate)
                dois.append(candidate)
    return dois


def write_doi_list_markdown(dois: Sequence[str], output_path: str | Path) -> str:
    """Serialize DOIs into enriched-ready Markdown paper blocks."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    blocks = ["# DOI List Input\n"]
    for idx, doi in enumerate(dois, 1):
        blocks.append(f"## DOI {idx}: {doi}\n\n**DOI**: https://doi.org/{doi}\n\n---\n")
    out_file.write_text("\n".join(blocks), encoding="utf-8")
    return str(out_file)


def downloaded_pdf_paths(
    entries: Iterable[dict], manifest_paths: Iterable[str | Path]
) -> list[Path]:
    """Return existing PDFs for these records, using download manifests."""
    keys = list(dict.fromkeys(
        key for entry in entries if (key := stable_paper_key(entry))
    ))
    records: dict[str, list[dict]] = {}
    for manifest_path in manifest_paths:
        if not manifest_path:
            continue
        path = Path(manifest_path).expanduser()
        if path.is_dir():
            path = path / "download_manifest.json"
        if not path.is_file():
            continue
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError) as exc:
            raise OSError(f"Unreadable download manifest: {path}") from exc
        papers = manifest.get("papers") if isinstance(manifest, dict) else None
        if not isinstance(papers, dict):
            raise OSError(f"Invalid download manifest: {path}")
        for key in keys:
            record = papers.get(key)
            if isinstance(record, dict):
                records.setdefault(key, []).append(record)

    paths = []
    seen = set()
    for key in keys:
        for record in records.get(key, []):
            raw_path = record.get("path")
            if record.get("status") != "downloaded" or not raw_path:
                continue
            path = Path(raw_path).expanduser().resolve()
            if path.is_file() and path.suffix.lower() == ".pdf" and path not in seen:
                seen.add(path)
                paths.append(path)
                break
    return paths


def match_local_pdfs(
    entries: Iterable[dict],
    manifest_paths: Iterable[str | Path] = (),
    pdf_folders: Iterable[str | Path] = (),
) -> tuple[list[Path], list[dict]]:
    """Match candidate entries against local PDFs by manifest, workbook, DOI, or title.

    Returns ``(matched_paths, missing_entries)`` preserving input order.
    """
    entry_list = [dict(entry) for entry in entries]
    resolved_folders: list[Path] = []
    seen_folders: set[Path] = set()
    for folder in (*pdf_folders, config.SHARED_PDF_DIR):
        if not folder:
            continue
        resolved = Path(folder).expanduser().resolve()
        if resolved not in seen_folders:
            seen_folders.add(resolved)
            resolved_folders.append(resolved)

    manifests = list(manifest_paths)
    for folder in resolved_folders:
        candidate_manifest = folder / "download_manifest.json"
        if candidate_manifest not in manifests:
            manifests.append(candidate_manifest)

    matched_paths: list[Path] = []
    seen_paths: set[Path] = set()
    missing_entries: list[dict] = []

    for entry in entry_list:
        hits = downloaded_pdf_paths([entry], manifests)
        hit_path = hits[0] if hits else None
        if hit_path is None:
            doi = normalize_doi(entry.get("doi"))
            title = entry.get("title") or entry.get("_heading") or ""
            authors = entry.get("authors") or ""
            year = entry.get("year") or ""
            for folder in resolved_folders:
                found = config.check_existing_pdf(
                    title, authors, year, pdf_dir=str(folder), doi=doi
                )
                if found:
                    candidate = Path(found).expanduser().resolve()
                    if candidate.is_file() and candidate.suffix.lower() == ".pdf":
                        hit_path = candidate
                        break
        if hit_path is not None:
            if hit_path not in seen_paths:
                seen_paths.add(hit_path)
                matched_paths.append(hit_path)
        else:
            missing_entries.append({
                "title": entry.get("title") or entry.get("_heading") or "Unknown",
                "doi": normalize_doi(entry.get("doi")) or "",
                "authors": entry.get("authors") or "",
                "year": str(entry.get("year") or ""),
            })
    return matched_paths, missing_entries


def write_missing_full_text_report(
    missing_entries: Sequence[dict],
    report_dir: str | Path,
    *,
    source_label: str = "",
) -> tuple[Path, Path] | None:
    """Write missing_full_text.json and missing_full_text.md for unmatched candidates."""
    if not missing_entries:
        return None
    target_dir = Path(report_dir).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    json_path = target_dir / "missing_full_text.json"
    md_path = target_dir / "missing_full_text.md"

    payload = {
        "source": source_label,
        "missing_count": len(missing_entries),
        "papers": list(missing_entries),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = ["# Missing Full-Text PDFs\n"]
    if source_label:
        lines.append(f"> Source: `{source_label}`\n")
    lines.append(f"Total missing local PDFs: {len(missing_entries)}\n")
    for idx, entry in enumerate(missing_entries, 1):
        doi_str = f" (`{entry['doi']}`)" if entry.get("doi") else ""
        lines.append(f"{idx}. {entry.get('title', 'Unknown')}{doi_str}")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path


def ingest_pdfs(
    pdf_paths: Iterable[str | Path] = (),
    *,
    pdf_folder: str | Path | None = None,
    workers: int | None = None,
    skip_summary: bool = False,
    skip_pageindex: bool = False,
    output_folder: str | Path | None = None,
    text_folder: str | Path | None = None,
    python_bin: str | Path | None = None,
) -> int:
    """Run Research Wiki ingestion now; never depend on a background watcher."""
    repo_root = Path(__file__).resolve().parents[1]
    wiki_root = repo_root / "research-wiki"
    script = wiki_root / "ingest_parallel.py"
    if not script.is_file():
        raise FileNotFoundError(f"Research Wiki ingest entry point not found: {script}")

    paths = []
    seen = set()
    for raw_path in pdf_paths:
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file() or path.suffix.lower() != ".pdf":
            raise ValueError(f"Not a PDF file: {path}")
        if path not in seen:
            seen.add(path)
            paths.append(path)

    if pdf_folder is None:
        if paths:
            pdf_folder = Path(os.path.commonpath([str(path.parent) for path in paths]))
        else:
            pdf_folder = repo_root / "data"

    interpreter = str(python_bin or sys.executable)
    command = [
        interpreter,
        str(script),
        "--pdf-folder",
        str(Path(pdf_folder).expanduser().resolve()),
    ]
    if output_folder is not None:
        command.extend(["--output-folder", str(Path(output_folder).expanduser().resolve())])
    if text_folder is not None:
        command.extend(["--text-folder", str(Path(text_folder).expanduser().resolve())])
    if workers is not None:
        command.extend(["--workers", str(max(1, int(workers)))])
    if skip_summary:
        command.append("--skip-summary")
    if skip_pageindex:
        command.append("--skip-pageindex")
    command.extend(str(path) for path in paths)

    return subprocess.run(command, cwd=str(wiki_root), check=False).returncode
