import json
from pathlib import Path

import pytest

import wiki_bridge


def test_downloaded_pdf_paths_falls_back_to_valid_later_manifest(tmp_path):
    run_dir = tmp_path / "run"
    shared_dir = tmp_path / "shared"
    run_dir.mkdir()
    shared_dir.mkdir()
    pdf = shared_dir / "paper.pdf"
    pdf.write_bytes(b"%PDF fixture")
    paper = {"doi": "10.1234/example", "title": "Fixture paper"}
    key = "doi:10.1234/example"
    stale = run_dir / "download_manifest.json"
    stale.write_text(
        json.dumps({"papers": {key: {"status": "downloaded", "path": str(run_dir / "moved.pdf")}}}),
        encoding="utf-8",
    )
    current = shared_dir / "download_manifest.json"
    current.write_text(
        json.dumps({"papers": {key: {"status": "downloaded", "path": str(pdf)}}}),
        encoding="utf-8",
    )

    assert wiki_bridge.downloaded_pdf_paths([paper], [stale, current]) == [pdf.resolve()]


def test_ingest_pdfs_runs_research_wiki_synchronously(tmp_path, monkeypatch):
    pdf = tmp_path / "fixture.pdf"
    pdf.write_bytes(b"%PDF fixture")
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured.update(kwargs)
        return type("Completed", (), {"returncode": 0})()

    monkeypatch.setattr(wiki_bridge.subprocess, "run", fake_run)

    assert wiki_bridge.ingest_pdfs(
        [pdf], pdf_folder=tmp_path, workers=2, skip_summary=True
    ) == 0
    assert captured["command"][1].endswith("research-wiki/ingest_parallel.py")
    assert captured["command"][-1] == str(pdf.resolve())
    assert "--skip-summary" in captured["command"]
    assert captured["cwd"].endswith("research-wiki")


def test_ingest_pdfs_rejects_missing_or_non_pdf_inputs(tmp_path, monkeypatch):
    called = False

    def fake_run(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(wiki_bridge.subprocess, "run", fake_run)

    with pytest.raises(ValueError, match="Not a PDF file"):
        wiki_bridge.ingest_pdfs([tmp_path / "missing.pdf"])
    assert not called


def test_parse_doi_list_handles_comments_urls_and_dedup():
    raw = """
    # Literature batch
    https://doi.org/10.1000/First
    doi: 10.1000/second, 10.1000/first.
    http://dx.doi.org/10.1000/third;
    """
    assert wiki_bridge.parse_doi_list(raw) == [
        "10.1000/first",
        "10.1000/second",
        "10.1000/third",
    ]


def test_match_local_pdfs_by_doi_and_title_and_write_missing_report(tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    shared.mkdir()
    monkeypatch.setattr(wiki_bridge.config, "SHARED_PDF_DIR", str(shared))
    monkeypatch.setattr(
        wiki_bridge.config, "SOURCE_TITLES_WORKBOOK", tmp_path / "missing.xlsx"
    )
    digest = "7f8b6f377e"  # arbitrary hashed fallback checked via title pdf below
    import hashlib
    doi_digest = hashlib.sha256(b"10.1000/byhash").hexdigest()[:10]
    pdf_by_doi = shared / f"Doe_2025_HashPaper_{doi_digest}.pdf"
    pdf_by_doi.write_bytes(b"%PDF hash")
    pdf_by_title = shared / "Smith_2024_Wheat_Preharvest_Sprouting.pdf"
    pdf_by_title.write_bytes(b"%PDF title")

    entries = [
        {"title": "Some Display Title", "doi": "10.1000/byhash", "authors": "Doe", "year": "2025"},
        {"title": "Wheat Preharvest Sprouting", "authors": "Smith", "year": "2024"},
        {"title": "Unavailable Study", "doi": "10.1000/absent", "authors": "Lee", "year": "2023"},
    ]
    matched, missing = wiki_bridge.match_local_pdfs(entries, pdf_folders=[shared])

    assert matched == [pdf_by_doi.resolve(), pdf_by_title.resolve()]
    assert [m["doi"] for m in missing] == ["10.1000/absent"]

    json_path, md_path = wiki_bridge.write_missing_full_text_report(
        missing, tmp_path / "out", source_label="dois.txt"
    )
    assert json.loads(json_path.read_text(encoding="utf-8"))["missing_count"] == 1
    assert "Unavailable Study" in md_path.read_text(encoding="utf-8")

