import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

import config as paper_config
import main as paper_main
import parser as paper_parser
from paper_utils import normalize_title


@pytest.fixture(autouse=True)
def _isolate_workbook(tmp_path, monkeypatch):
    workbook = tmp_path / "source_titles.xlsx"
    monkeypatch.setattr(paper_config, "SOURCE_TITLES_WORKBOOK", workbook)
    monkeypatch.setattr(paper_config, "_source_workbook_cache", None)
    return workbook


def _entry_block(title, doi=None):
    doi_line = f"**DOI**: {doi}\n" if doi else ""
    return (
        f"## {title}\n\n"
        f"**Title**: {title}\n"
        "**Authors**: Example Author\n"
        "**Year**: 2024\n"
        f"{doi_line}\n---\n\n"
    )


def test_workbook_lookup_is_doi_first_and_preserves_same_title_rows(tmp_path, monkeypatch):
    pandas = pytest.importorskip("pandas")
    workbook = paper_config.SOURCE_TITLES_WORKBOOK
    title = "Same Title Paper"
    doi_a = "10.1000/same-a"
    doi_b = "10.1000/same-b"
    doi_c = "10.1000/same-c"
    pdf_a = tmp_path / "a.pdf"
    pdf_b = tmp_path / "b.pdf"
    pdf_no_doi = tmp_path / "no-doi.pdf"
    for path, content in ((pdf_a, b"A"), (pdf_b, b"B"), (pdf_no_doi, b"N")):
        path.write_bytes(content)
    pandas.DataFrame([
        {"Title": title, "Authors": "Example Author", "DOI": doi_a, "Year": 2024, "Local PDF": str(pdf_a)},
        {"Title": title, "Authors": "Example Author", "DOI": doi_b, "Year": 2024, "Local PDF": str(pdf_b)},
        {"Title": title, "Authors": "Example Author", "DOI": "", "Year": 2024, "Local PDF": str(pdf_no_doi)},
        {"Title": "", "Authors": "Unknown legacy row", "DOI": "", "Year": "", "Local PDF": ""},
    ]).to_excel(workbook, index=False)

    source = tmp_path / "papers.md"
    source.write_text(
        _entry_block(title, doi_a)
        + _entry_block(title, doi_c)
        + _entry_block(title),
        encoding="utf-8",
    )
    output = tmp_path / "downloads"
    calls = []

    def fake_download(entry, output_path):
        calls.append(entry.get("doi"))
        Path(output_path).write_bytes(b"%PDF-c")
        return True, "fixture"

    monkeypatch.setattr(paper_parser, "download_pdf", fake_download)
    result = paper_parser.run_download(str(source), str(output), max_workers=1)

    assert result["errors"] == 0
    assert calls == [doi_c]
    assert result["already"] == 2
    assert result["downloaded"] == 1

    rows = pandas.read_excel(workbook).to_dict("records")
    keyed = [row for row in rows if str(row.get("Title") or "") == title]
    assert len(keyed) == 4  # A, B, C, and the no-DOI row are distinct identities.
    assert any(row.get("DOI") == doi_b and Path(str(row.get("Local PDF"))).is_file() for row in keyed)
    assert any((not isinstance(row.get("DOI"), str) or not row.get("DOI")) and Path(str(row.get("Local PDF"))).is_file() for row in keyed)
    assert any(str(row.get("Authors") or "") == "Unknown legacy row" for row in rows)


def test_check_existing_pdf_uses_real_keyed_paths_and_no_doi_title_only(tmp_path, monkeypatch):
    pandas = pytest.importorskip("pandas")
    workbook = paper_config.SOURCE_TITLES_WORKBOOK
    title = "A precise field trial"
    doi_a = "10.1000/exact-a"
    doi_b = "10.1000/exact-b"
    pdf_a = tmp_path / "actual-a.pdf"
    pdf_no_doi = tmp_path / "actual-no-doi.pdf"
    pdf_a.write_bytes(b"A")
    pdf_no_doi.write_bytes(b"N")
    pandas.DataFrame([
        {"Title": title, "DOI": doi_b, "Local PDF": str(tmp_path / "missing-b.pdf")},
        {"Title": title, "DOI": doi_a, "Local PDF": str(pdf_a)},
        {"Title": title, "DOI": "", "Local PDF": str(pdf_no_doi)},
    ]).to_excel(workbook, index=False)

    scan_dir = tmp_path / "scan"
    scan_dir.mkdir()
    (scan_dir / "Example_2024_A_precise_field trial_deadbeef00.pdf").write_bytes(b"wrong")

    assert paper_config.check_existing_pdf(title, "Example Author", "2024", str(scan_dir), doi=doi_a) == str(pdf_a)
    pdf_a.unlink()
    # The workbook read may remain cached; the returned hit must still be
    # revalidated as an actual file at lookup time.
    assert paper_config.check_existing_pdf(title, "Example Author", "2024", str(scan_dir), doi=doi_a) is None
    pdf_a.write_bytes(b"A")
    assert paper_config.check_existing_pdf(title, "Example Author", "2024", str(scan_dir), doi=doi_a) == str(pdf_a)
    assert paper_config.check_existing_pdf(title, "Example Author", "2024", str(scan_dir), doi="10.1000/not-in-workbook") is None
    assert paper_config.check_existing_pdf(title, "Example Author", "2024", str(scan_dir)) == str(pdf_no_doi)
    assert "placeholder" not in str(paper_config.check_existing_pdf(title, "Example Author", "2024", str(scan_dir), doi=doi_a))


def test_check_existing_pdf_recovers_exact_doi_hashed_filename(tmp_path):
    doi = "10.1000/hashme"
    digest = hashlib.sha256(doi.encode("utf-8")).hexdigest()[:10]
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    exact = pdf_dir / f"Example_2024_Title_{digest}.pdf"
    exact.write_bytes(b"%PDF")
    assert paper_config.check_existing_pdf(
        "Different display title", "Example Author", "2024", str(pdf_dir), doi=doi
    ) == str(exact)


def _consolidation_fixture(tmp_path):
    source = tmp_path / "source"
    destination = tmp_path / "central"
    source.mkdir()
    pdf = source / "paper.pdf"
    pdf.write_bytes(b"source-bytes")
    key = "doi:10.1000/consolidate"
    (source / "download_manifest.json").write_text(json.dumps({
        "version": 2,
        "papers": {key: {"status": "downloaded", "path": str(pdf)}},
    }), encoding="utf-8")
    return source, destination, pdf, key


def test_consolidation_manifest_fault_defers_unlink_and_rerun_is_idempotent(tmp_path, monkeypatch):
    pandas = pytest.importorskip("pandas")
    source, destination, pdf, key = _consolidation_fixture(tmp_path)
    workbook = paper_config.SOURCE_TITLES_WORKBOOK
    pandas.DataFrame([{"Title": "Paper", "DOI": "10.1000/consolidate", "Local PDF": str(pdf)}]).to_excel(workbook, index=False)
    monkeypatch.setattr(paper_main, "__file__", str(tmp_path / "main.py"))

    original_write = paper_parser._atomic_write_json
    def fail_first_write(path, payload):
        if Path(path) == destination / "download_manifest.json":
            raise OSError("injected manifest write failure")
        return original_write(path, payload)

    with patch.object(paper_parser, "_atomic_write_json", side_effect=fail_first_write):
        with pytest.raises(OSError, match="injected manifest write failure"):
            paper_main._consolidate_pdfs(source, destination)
    assert pdf.is_file(), "source must remain when either manifest is not durable"

    result = paper_main._consolidate_pdfs(source, destination)
    assert result["deduplicated"] == 1  # rerun reuses the verified bytes already at destination
    assert not pdf.exists()
    assert len(list(destination.glob("*.pdf"))) == 1
    assert not list(destination.glob("*.tmp"))
    for manifest_path in (source / "download_manifest.json", destination / "download_manifest.json"):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert Path(manifest["papers"][key]["path"]).is_file()
    row = pandas.read_excel(workbook).iloc[0]
    assert Path(row["Local PDF"]).is_file()


def test_consolidation_leaves_replaced_source_after_durable_publish(tmp_path, monkeypatch):
    source, destination, pdf, key = _consolidation_fixture(tmp_path)
    monkeypatch.setattr(paper_main, "__file__", str(tmp_path / "main.py"))
    original_write = paper_parser._atomic_write_json

    def replace_source_when_state_is_durable(path, payload):
        result = original_write(path, payload)
        if Path(path) == source / "download_manifest.json":
            pdf.write_bytes(b"replacement-bytes")
        return result

    with patch.object(paper_parser, "_atomic_write_json", side_effect=replace_source_when_state_is_durable):
        paper_main._consolidate_pdfs(source, destination)

    assert pdf.read_bytes() == b"replacement-bytes"
    assert any(path.read_bytes() == b"source-bytes" for path in destination.glob("*.pdf"))
    assert not list(destination.glob("*.tmp"))


def test_run_download_triggers_auto_ingest_and_respects_defer_flag(tmp_path, monkeypatch):
    source = tmp_path / "papers.md"
    source.write_text(_entry_block("Auto Ingest Study", "10.1000/auto-ingest-1"), encoding="utf-8")
    output = tmp_path / "downloads"
    ingest_calls = []

    def fake_download(entry, output_path):
        Path(output_path).write_bytes(b"%PDF-1.4 fixture")
        return True, "fixture"

    def fake_ingest(pdf_paths, **kwargs):
        ingest_calls.append((list(pdf_paths), kwargs))
        return {"status": "ok", "returncode": 0, "pdfs": len(pdf_paths)}

    monkeypatch.setenv("PAPER_AGENT_AUTO_INGEST", "true")
    monkeypatch.setattr(paper_parser, "download_pdf", fake_download)
    monkeypatch.setattr(paper_parser, "ingest_downloaded_pdfs", fake_ingest)

    # Deferred mode (used by scrape-hybrid / scrape-inciteful before consolidation)
    deferred = paper_parser.run_download(
        str(source), str(output), max_workers=1, auto_ingest=False
    )
    assert deferred["downloaded"] == 1
    assert len(deferred["downloaded_paths"]) == 1
    assert ingest_calls == []

    # Direct mode invokes auto-ingest with the newly downloaded PDF path
    source2 = tmp_path / "papers_direct.md"
    source2.write_text(_entry_block("Auto Ingest Study Two", "10.1000/auto-ingest-2"), encoding="utf-8")
    output2 = tmp_path / "downloads_direct"
    direct = paper_parser.run_download(str(source2), str(output2), max_workers=1)
    assert direct["downloaded"] == 1
    assert direct["ingest"]["status"] == "ok"
    assert len(ingest_calls) == 1
    assert ingest_calls[0][0] == direct["downloaded_paths"]
    assert Path(ingest_calls[0][1]["pdf_folder"]) == output2.resolve()


def test_auto_ingest_makes_downloaded_pdf_searchable_in_local_rag(tmp_path, monkeypatch):
    import subprocess

    fitz = pytest.importorskip("fitz")
    workspace_root = Path(paper_config.WORKSPACE_ROOT).resolve()
    venv_python = workspace_root / ".venv" / "bin" / "python"
    if not venv_python.is_file():
        venv_python = Path(sys.executable)

    pdf_dir = tmp_path / "data"
    pdf_dir.mkdir()
    pdf_path = pdf_dir / "Sirohi_2026_AutoIngestBridge_1234567890.pdf"
    doc = fitz.open()
    page = doc.new_page()
    unique_sentence = (
        "Zirconium calibration marker ZCM-9041 increased photosynthetic yield by 37.5% in wheat."
    )
    page.insert_text(
        (72, 72),
        "Auto Ingest Bridge Trial\n\nResults\n" + (unique_sentence + " ") * 4,
    )
    doc.save(str(pdf_path))
    doc.close()

    wiki_sources = tmp_path / "wiki" / "sources"
    raw_papers = tmp_path / "raw" / "papers"
    monkeypatch.setenv("PAPER_AGENT_AUTO_INGEST", "true")

    ingest_result = paper_parser.ingest_downloaded_pdfs(
        [pdf_path],
        pdf_folder=pdf_dir,
        output_folder=wiki_sources,
        text_folder=raw_papers,
        skip_summary=True,
        skip_pageindex=True,
    )
    assert ingest_result["status"] == "ok"
    assert ingest_result["pdfs"] == 1
    assert any(raw_papers.glob("*.md"))
    assert (tmp_path / "raw" / ".ingest-generation").is_file()

    # Query the isolated wiki via root .venv RAGEngine to prove end-to-end searchability
    probe = subprocess.run(
        [
            str(venv_python),
            "-B",
            "-c",
            (
                "import sys; sys.path.insert(0, sys.argv[1]); "
                "from rag_engine import RAGEngine; "
                "e = RAGEngine(wiki_folder=sys.argv[2]); "
                "hits, _, _ = e.retrieve('ZCM-9041 photosynthetic yield wheat', top_k=5); "
                "e.close(); "
                "assert any('ZCM-9041' in (h.get('full_context') or h.get('snippet') or '') for h in hits), hits; "
                "print('rag-hit-ok', hits[0]['path'])"
            ),
            str(workspace_root / "research-wiki"),
            str(tmp_path / "wiki"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stdout + probe.stderr
    assert "rag-hit-ok" in probe.stdout
