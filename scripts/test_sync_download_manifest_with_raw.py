"""Offline tests for syncing download_manifest.json with research-wiki/raw/papers Markdown."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = WORKSPACE_ROOT / "scripts"
PAPER_AGENT_SRC = (
    WORKSPACE_ROOT / "src"
    if (WORKSPACE_ROOT / "src").is_dir()
    else WORKSPACE_ROOT / "paper_agent" / "src"
)
for p in (SCRIPTS_DIR, PAPER_AGENT_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import parser as paper_parser  # noqa: E402
from sync_download_manifest_with_raw import (  # noqa: E402
    sync_manifest_with_raw_markdown,
)


def _write_md(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


def _entry_block(title: str, doi: str | None = None) -> str:
    lines = [f"## {title}", "", f"**Title**: {title}", "**Authors**: A Author", "**Year**: 2024"]
    if doi:
        lines.append(f"**DOI**: https://doi.org/{doi}")
    lines.extend(["", "---", ""])
    return "\n".join(lines)


def test_sync_matches_raw_markdown_skips_stubs_and_unblocks_missing_papers(tmp_path, monkeypatch):
    central_dir = tmp_path / "data"
    central_dir.mkdir()
    raw_dir = tmp_path / "research-wiki" / "raw" / "papers"
    raw_dir.mkdir(parents=True)
    backup_dir = tmp_path / "backup"

    # 1. Existing PDF in data/ that has no Markdown yet -> must be preserved.
    live_pdf = central_dir / "still_here.pdf"
    live_pdf.write_bytes(b"%PDF-1.4 still here")

    # 2. Full-text Markdown whose PDF was deleted (previously marked downloaded).
    present_md = _write_md(
        raw_dir / "present_2024_study.md",
        "# Present Study\n\n## Results\nFull experimental results across three seasons.\n" * 15,
    )

    # 3. Full-text Markdown that was previously marked unavailable -> promoted to downloaded.
    promoted_md = _write_md(
        raw_dir / "promoted_2024_study.md",
        "# Promoted Study\n\n## Methods\nFull text acquired via another channel.\n" * 15,
    )

    # 4. Brand-new full-text Markdown not previously in download_manifest.json (with frontmatter).
    fresh_md = _write_md(
        raw_dir / "fresh_2025_study.md",
        "---\ntitle: Fresh Frontmatter Paper\ndoi: 10.1000/fresh\n---\n\n# Fresh Frontmatter Paper\n\nBody text.\n" * 10,
    )

    # 5. Abstract-only stub -> must NOT be counted as downloaded.
    _write_md(
        raw_dir / "stub_2024_only.md",
        "# Stub Paper\n\n**DOI:** 10.1000/stub\n**Record type:** abstract + metadata (CrossRef)\n\n## Abstract\nShort.\n",
    )

    identity_manifest = tmp_path / "corpus_identity_manifest.json"
    identity_manifest.write_text(
        json.dumps(
            {
                "files": {
                    "present_2024_study.md": {
                        "identity": "verified",
                        "servable": True,
                        "crossref_doi": "10.1000/present",
                        "crossref_title": "Present Study",
                        "canonical_copy_of": None,
                    },
                    "promoted_2024_study.md": {
                        "identity": "verified",
                        "servable": True,
                        "crossref_doi": "10.1000/promoted",
                        "crossref_title": "Promoted Study",
                        "canonical_copy_of": None,
                    },
                    "stub_2024_only.md": {
                        "identity": "verified",
                        "servable": True,
                        "crossref_doi": "10.1000/stub",
                        "crossref_title": "Stub Paper",
                        "canonical_copy_of": None,
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    now = int(time.time())
    rpv = paper_parser.RESOLVER_POLICY_VERSION
    manifest_path = central_dir / "download_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "version": 2,
                "resolver_policy_version": rpv,
                "doi:10.1000/legacy_top": {"status": "downloaded"},
                "papers": {
                    "doi:10.1000/stillpdf": {
                        "status": "downloaded",
                        "doi": "10.1000/stillpdf",
                        "title": "Still Here PDF",
                        "path": str(live_pdf),
                        "updated_at": now,
                    },
                    "doi:10.1000/present": {
                        "status": "downloaded",
                        "doi": "10.1000/present",
                        "title": "Present Study",
                        "path": str(central_dir / "deleted_present.pdf"),
                        "updated_at": now,
                    },
                    "doi:10.1000/promoted": {
                        "status": "unavailable",
                        "doi": "10.1000/promoted",
                        "title": "Promoted Study",
                        "updated_at": now,
                        "resolver_policy_version": rpv,
                    },
                    "doi:10.1000/missing_dl": {
                        "status": "downloaded",
                        "doi": "10.1000/missing_dl",
                        "title": "Deleted Without Markdown",
                        "path": str(central_dir / "gone.pdf"),
                        "updated_at": now,
                    },
                    "doi:10.1000/missing_unavail": {
                        "status": "unavailable",
                        "doi": "10.1000/missing_unavail",
                        "title": "Missing Previously Unavailable",
                        "updated_at": now,
                        "resolver_policy_version": rpv,
                    },
                    "doi:10.1000/stub": {
                        "status": "downloaded",
                        "doi": "10.1000/stub",
                        "title": "Stub Paper",
                        "path": str(central_dir / "gone_stub.pdf"),
                        "updated_at": now,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    # Dry run must not touch manifest or create backup.
    before_bytes = manifest_path.read_bytes()
    dry = sync_manifest_with_raw_markdown(
        manifest_path=manifest_path,
        raw_dir=raw_dir,
        identity_manifest_path=identity_manifest,
        dry_run=True,
        backup_dir=backup_dir,
    )
    assert manifest_path.read_bytes() == before_bytes
    assert dry["backup"] is None
    assert not backup_dir.exists()

    # Real sync writes backup and updates manifest atomically.
    summary = sync_manifest_with_raw_markdown(
        manifest_path=manifest_path,
        raw_dir=raw_dir,
        identity_manifest_path=identity_manifest,
        dry_run=False,
        backup_dir=backup_dir,
    )
    assert summary["backup"] is not None
    assert Path(summary["backup"]).is_file()
    assert summary["raw_stats"]["skipped_stub"] == 1
    assert summary["counts"]["kept_existing_pdf"] == 1
    assert summary["counts"]["matched_existing_to_markdown"] == 1
    assert summary["counts"]["promoted_unavailable_to_markdown"] == 1
    assert summary["counts"]["added_from_markdown"] == 1
    assert summary["counts"]["removed_missing_downloaded"] == 2  # missing_dl + stub
    assert summary["counts"]["removed_missing_unavailable"] == 1
    assert summary["counts"]["removed_legacy_top_level"] == 1

    synced = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "doi:10.1000/legacy_top" not in synced
    papers = synced["papers"]
    assert set(papers) == {
        "doi:10.1000/stillpdf",
        "doi:10.1000/present",
        "doi:10.1000/promoted",
        "doi:10.1000/fresh",
    }
    assert papers["doi:10.1000/present"]["path"] == str(present_md.resolve())
    assert papers["doi:10.1000/promoted"]["path"] == str(promoted_md.resolve())
    assert papers["doi:10.1000/fresh"]["path"] == str(fresh_md.resolve())

    # Now verify end-to-end Paper Agent scheduling on a new query:
    # - present, promoted, fresh, stillpdf are skipped (already exist)
    # - missing_dl, missing_unavail, stub are NOT skipped (scheduled & fetched)
    monkeypatch.setattr(paper_parser.config, "SHARED_PDF_DIR", str(central_dir))
    monkeypatch.setattr(
        paper_parser.config, "SOURCE_TITLES_WORKBOOK", tmp_path / "source_titles.xlsx"
    )
    monkeypatch.setenv("PAPER_AGENT_CROSS_RUN_DEDUP", "true")
    monkeypatch.setenv("PAPER_AGENT_UNAVAILABLE_RETRY_DAYS", "30")
    monkeypatch.setenv("PAPER_AGENT_AUTO_INGEST", "false")

    query_md = tmp_path / "new_query.md"
    query_md.write_text(
        _entry_block("Present Study", "10.1000/present")
        + _entry_block("Promoted Study", "10.1000/promoted")
        + _entry_block("Fresh Frontmatter Paper", "10.1000/fresh")
        + _entry_block("Still Here PDF", "10.1000/stillpdf")
        + _entry_block("Deleted Without Markdown", "10.1000/missing_dl")
        + _entry_block("Missing Previously Unavailable", "10.1000/missing_unavail")
        + _entry_block("Stub Paper", "10.1000/stub"),
        encoding="utf-8",
    )

    fetched_dois = []

    def fake_download(entry, output_path):
        fetched_dois.append(entry.get("doi"))
        Path(output_path).write_bytes(b"%PDF-1.4 fetched")
        return True, "fixture"

    monkeypatch.setattr(paper_parser, "download_pdf", fake_download)
    run_dir = tmp_path / "new_run"
    result = paper_parser.run_download(str(query_md), str(run_dir), max_workers=1)

    assert result is not None
    assert result["errors"] == 0
    assert result["already"] == 4
    assert result["scheduled"] == 3
    assert result["downloaded"] == 3
    assert set(fetched_dois) == {
        "10.1000/missing_dl",
        "10.1000/missing_unavail",
        "10.1000/stub",
    }
