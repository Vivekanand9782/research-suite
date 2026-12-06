import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

import main as paper_main
import parser as paper_parser


SRC_DIR = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture(autouse=True)
def _isolate_source_titles_workbook(tmp_path, monkeypatch):
    workbook = tmp_path / "source_titles.xlsx"
    monkeypatch.setattr(paper_parser.config, "SOURCE_TITLES_WORKBOOK", workbook)
    monkeypatch.setattr(paper_main.config, "SOURCE_TITLES_WORKBOOK", workbook)


def _public_dns(host, port, *args, **kwargs):
    address = "93.184.216.34" if host != "private.example" else "127.0.0.1"
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))]


def test_import_does_not_mutate_process_wide_tls_dns_warnings_or_asyncio():
    script = f"""
import asyncio.base_events
import socket
import ssl
import sys
import warnings
sys.path.insert(0, {str(SRC_DIR)!r})
originals = (
    ssl._create_default_https_context,
    socket.getaddrinfo,
    warnings.showwarning,
    asyncio.base_events.BaseEventLoop.call_exception_handler,
)
import parser
current = (
    ssl._create_default_https_context,
    socket.getaddrinfo,
    warnings.showwarning,
    asyncio.base_events.BaseEventLoop.call_exception_handler,
)
assert all(before is after for before, after in zip(originals, current))
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_malicious_metadata_cannot_escape_destination(tmp_path):
    entry = {
        "title": "Safe/../../Title",
        "authors": "../../escape",
        "year": "../2024/../../",
        "doi": "10.1000/example",
    }

    filename = paper_parser._build_pdf_filename(entry)
    target = paper_parser._safe_child_path(tmp_path, filename)

    assert "/" not in filename and "\\" not in filename
    assert ".." not in filename
    assert target.parent == tmp_path.resolve()
    assert target.name.endswith(".pdf")
    assert "2024" in target.name


def test_missing_doi_parses_as_none_and_title_fallback_runs(tmp_path, monkeypatch):
    source = tmp_path / "papers.md"
    source.write_text(
        "## Title-only paper\n\n**Title**: Title-only paper\n\n---\n",
        encoding="utf-8",
    )
    entry = paper_parser.parse_md_entries(str(source))[0]
    assert entry["doi"] is None

    calls = []
    monkeypatch.setattr(
        paper_parser, "fetch_pdf_via_tinyfish_search",
        lambda title, output: (False, None),
    )
    monkeypatch.setattr(
        paper_parser,
        "fetch_pdf_from_google_scholar",
        lambda title, authors, output: (
            calls.append(title) or True,
            "Google Scholar",
        ),
    )
    monkeypatch.setattr(
        paper_parser,
        "unified_doi_lookup",
        lambda *args, **kwargs: (None, None),
    )

    success, source_name = paper_parser.download_pdf(
        entry, str(tmp_path / "unused.pdf")
    )

    assert success is True
    assert source_name == "Google Scholar"
    assert calls == ["Title-only paper"]


def test_private_credentialed_and_non_http_urls_are_rejected(monkeypatch):
    monkeypatch.setattr(paper_parser.socket, "getaddrinfo", _public_dns)

    assert paper_parser.is_safe_public_url("https://public.example/paper.pdf")
    assert not paper_parser.is_safe_public_url("http://private.example/paper.pdf")
    assert not paper_parser.is_safe_public_url("http://user:pass@public.example/x")
    assert not paper_parser.is_safe_public_url("file:///etc/passwd")


def test_private_redirect_is_rejected_before_second_request(monkeypatch):
    monkeypatch.setattr(paper_parser.socket, "getaddrinfo", _public_dns)

    class RedirectResponse:
        status_code = 302
        headers = {"Location": "http://private.example/secret"}
        url = "https://public.example/start"

        def close(self):
            pass

    class Session:
        def __init__(self):
            self.urls = []

        def get(self, url, **kwargs):
            self.urls.append(url)
            return RedirectResponse()

    session = Session()
    with pytest.raises(paper_parser.UnsafeURLError):
        paper_parser._safe_get(session, "https://public.example/start")
    assert session.urls == ["https://public.example/start"]


def test_stream_size_limit_rejects_oversized_response(tmp_path, monkeypatch):
    monkeypatch.setattr(paper_parser, "_MAX_PDF_BYTES", 1000)

    class Response:
        headers = {}

        def iter_content(self, chunk_size):
            yield b"%PDF" + b"x" * 700
            yield b"y" * 700

    output = tmp_path / "oversized.pdf"
    ok, error = paper_parser._save_pdf_from_response(
        Response(), str(output), "https://public.example/paper.pdf"
    )

    assert not ok
    assert "size limit" in error
    assert not output.exists()


def test_pdf_validator_rejects_html_and_accepts_real_pdf():
    ok, _ = paper_parser._validate_pdf_content(b"<html>not pdf</html>" * 100)
    assert not ok

    if paper_parser.fitz is None:
        pytest.skip("PyMuPDF not installed")
    document = paper_parser.fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "A valid research article introduction and references")
    content = document.tobytes()
    document.close()
    if len(content) < 1000:
        content += b"\n% padding " + b"x" * (1000 - len(content))

    ok, error = paper_parser._validate_pdf_content(content)
    assert ok, error


def test_run_download_persists_manifest_and_resumes_title_only(
    tmp_path, monkeypatch
):
    source = tmp_path / "papers.md"
    output_dir = tmp_path / "pdfs"
    source.write_text(
        "## Title-only paper\n\n"
        "**Title**: Title-only paper\n"
        "**Authors**: Example Author\n"
        "**Year**: 2024\n\n---\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(paper_parser, "__file__", str(tmp_path / "parser.py"))
    calls = []

    def fake_download(entry, output_path):
        calls.append(entry["title"])
        Path(output_path).write_bytes(b"%PDF" + b"x" * 1200)
        return True, "offline-fixture"

    monkeypatch.setattr(paper_parser, "download_pdf", fake_download)
    first = paper_parser.run_download(str(source), str(output_dir), max_workers=2)
    assert first["downloaded"] == 1
    assert calls == ["Title-only paper"]

    manifest = json.loads(
        (output_dir / "download_manifest.json").read_text(encoding="utf-8")
    )
    record = manifest["papers"]["title:titleonlypaper"]
    assert record["status"] == "downloaded"
    assert Path(record["path"]).is_file()
    assert record["sha256"]

    monkeypatch.setattr(
        paper_parser,
        "download_pdf",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("resumed paper was downloaded twice")
        ),
    )
    second = paper_parser.run_download(str(source), str(output_dir), max_workers=2)
    assert second["scheduled"] == 0
    assert second["already"] == 1


def test_consolidation_keeps_distinct_same_name_files(tmp_path, monkeypatch):
    monkeypatch.setattr(paper_main, "__file__", str(tmp_path / "main.py"))
    source_dir = tmp_path / "source"
    destination_dir = tmp_path / "destination"
    source_dir.mkdir()
    destination_dir.mkdir()
    (source_dir / "paper.pdf").write_bytes(b"source-version")
    (destination_dir / "paper.pdf").write_bytes(b"destination-version")

    paper_main._consolidate_pdfs(source_dir, destination_dir)

    pdfs = sorted(destination_dir.glob("paper*.pdf"))
    assert len(pdfs) == 2
    assert (destination_dir / "paper.pdf").read_bytes() == b"destination-version"
    assert any(path.read_bytes() == b"source-version" for path in pdfs)
    assert not (source_dir / "paper.pdf").exists()


def test_consolidation_deduplicates_identical_collision(tmp_path, monkeypatch):
    monkeypatch.setattr(paper_main, "__file__", str(tmp_path / "main.py"))
    source_dir = tmp_path / "source"
    destination_dir = tmp_path / "new-destination"
    source_dir.mkdir()
    destination_dir.mkdir()
    content = b"identical"
    (source_dir / "paper.pdf").write_bytes(content)
    (destination_dir / "paper.pdf").write_bytes(content)

    paper_main._consolidate_pdfs(source_dir, destination_dir)

    assert len(list(destination_dir.glob("*.pdf"))) == 1
    assert not (source_dir / "paper.pdf").exists()


def test_consolidation_includes_uppercase_pdf_extensions(tmp_path):
    source_dir = tmp_path / "source"
    destination_dir = tmp_path / "destination"
    source_dir.mkdir()
    (source_dir / "paper.PDF").write_bytes(b"synthetic PDF")

    result = paper_main._consolidate_pdfs(source_dir, destination_dir)

    assert result["moved"] == 1
    assert (destination_dir / "paper.PDF").read_bytes() == b"synthetic PDF"
    assert not (source_dir / "paper.PDF").exists()


def _write_single_paper_markdown(path, *, title="Example paper", doi=None):
    doi_line = f"**DOI**: {doi}\n" if doi else ""
    path.write_text(
        f"## {title}\n\n"
        f"**Title**: {title}\n"
        "**Authors**: Example Author\n"
        "**Year**: 2024\n"
        f"{doi_line}\n---\n",
        encoding="utf-8",
    )


def test_run_download_reuses_existing_uppercase_pdf(tmp_path, monkeypatch):
    source = tmp_path / "papers.md"
    output = tmp_path / "pdfs"
    output.mkdir()
    _write_single_paper_markdown(source, title="Uppercase existing paper")
    entry = paper_parser.parse_md_entries(str(source))[0]
    existing = output / (Path(paper_parser._build_pdf_filename(entry)).stem + ".PDF")
    existing.write_bytes(b"%PDF fixture")
    monkeypatch.setattr(paper_parser.config, "SHARED_PDF_DIR", str(output))
    monkeypatch.setattr(
        paper_parser, "download_pdf",
        lambda *args, **kwargs: pytest.fail("existing PDF was downloaded again"),
    )

    result = paper_parser.run_download(str(source), str(output), max_workers=1, auto_ingest=False)

    assert result["scheduled"] == 0
    assert result["already"] == 1
    assert result["downloaded_paths"] == []
    assert result["existing_paths"] == [str(existing.resolve())]


def test_trusted_opaque_pdf_candidate_is_attempted(tmp_path, monkeypatch):
    opaque = "https://journals.example/article/file?id=123&type=printable"
    calls = []
    monkeypatch.setattr(
        paper_parser,
        "_download_with_headers",
        lambda url, *args, **kwargs: (calls.append(url) or True, "ok"),
    )

    untrusted = paper_parser._download_from_url_candidates(
        [opaque], str(tmp_path / "untrusted.pdf"), "fixture"
    )
    trusted = paper_parser._download_from_url_candidates(
        [opaque],
        str(tmp_path / "trusted.pdf"),
        "fixture",
        trusted_pdf_candidates=True,
    )

    assert untrusted == (False, None)
    assert trusted == (True, "fixture")
    assert calls == [opaque]


def test_supplemental_issue_and_suppression_title_are_not_supplements():
    issue_url = (
        "https://academic.oup.com/plcell/article-pdf/14/suppl_1/S239/"
        "main-article.pdf"
    )
    assert not paper_parser._is_likely_supplementary_url(issue_url)
    assert paper_parser._is_likely_supplementary_url(
        "https://example.org/article/supplementary_table.pdf"
    )

    if paper_parser.fitz is None:
        pytest.skip("PyMuPDF not installed")
    document = paper_parser.fitz.open()
    document.set_metadata({"title": "Suppression of disease by genome editing"})
    page = document.new_page()
    page.insert_text((72, 72), "Study details and observations")
    content = document.tobytes()
    document.close()
    assert not paper_parser._looks_like_supplementary_pdf(content)


def test_main_article_structure_overrides_ambiguous_supplement_hint():
    if paper_parser.fitz is None:
        pytest.skip("PyMuPDF not installed")
    document = paper_parser.fitz.open()
    page = document.new_page()
    page.insert_text(
        (72, 72),
        "Abstract Introduction Results Discussion References",
    )
    content = document.tobytes()
    document.close()

    assert not paper_parser._looks_like_supplementary_pdf(
        content, "https://example.org/files/supplement.pdf"
    )


def test_openalex_tries_opaque_oa_candidate(tmp_path, monkeypatch):
    opaque = "https://journals.example/article/file?id=oa&type=printable"
    monkeypatch.setattr(
        paper_parser,
        "_get_openalex_work",
        lambda doi: {"best_oa_location": {"pdf_url": opaque}},
    )
    calls = []
    monkeypatch.setattr(
        paper_parser,
        "_download_with_headers",
        lambda url, *args, **kwargs: (calls.append(url) or True, "ok"),
    )

    result = paper_parser.fetch_pdf_from_openalex(
        "10.1000/opaque", str(tmp_path / "paper.pdf")
    )

    assert result == (True, "OpenAlex")
    assert calls == [opaque]


def test_openalex_official_content_fallback_is_budgeted(tmp_path, monkeypatch):
    content_url = "https://content.openalex.org/works/W123.pdf"
    monkeypatch.setattr(
        paper_parser,
        "_get_openalex_work",
        lambda doi: {
            "id": "https://openalex.org/W123",
            "has_content": {"pdf": True},
            "content_urls": {"pdf": content_url},
            "locations": [],
        },
    )
    monkeypatch.setattr(
        paper_parser, "_reserve_openalex_content_download", lambda: True
    )
    monkeypatch.setattr(
        paper_parser.openalex_key_manager, "get_key", lambda: "fixture-key"
    )
    calls = []
    monkeypatch.setattr(
        paper_parser,
        "_download_with_headers",
        lambda url, *args, **kwargs: (calls.append(url) or True, "ok"),
    )

    result = paper_parser.fetch_pdf_from_openalex(
        "10.1000/content", str(tmp_path / "paper.pdf")
    )

    assert result == (True, "OpenAlex Content")
    assert len(calls) == 1
    assert calls[0].startswith(content_url + "?")
    assert "api_key=" in calls[0]


def test_openalex_daily_budget_has_persistent_hard_cap(tmp_path, monkeypatch):
    budget = tmp_path / "openalex-budget.json"
    monkeypatch.setenv("PAPER_AGENT_OPENALEX_CONTENT_ENABLED", "true")
    monkeypatch.setenv("PAPER_AGENT_OPENALEX_CONTENT_DAILY_LIMIT", "2")
    monkeypatch.setenv("PAPER_AGENT_OPENALEX_CONTENT_BUDGET_PATH", str(budget))
    monkeypatch.setattr(
        paper_parser.openalex_key_manager, "keys", ["configured-fixture"]
    )

    assert paper_parser._reserve_openalex_content_download()
    assert paper_parser._reserve_openalex_content_download()
    assert not paper_parser._reserve_openalex_content_download()
    record = json.loads(budget.read_text(encoding="utf-8"))
    assert record["reserved"] == 2
    assert record["daily_limit"] == 2


def test_crossref_explicit_pdf_link_is_tried_directly(tmp_path, monkeypatch):
    opaque = "https://publisher.example/content/asset?id=123"

    class Response:
        status_code = 200

        @staticmethod
        def json():
            return {
                "message": {
                    "link": [
                        {"URL": opaque, "content-type": "application/pdf"}
                    ]
                }
            }

    class Session:
        @staticmethod
        def get(*args, **kwargs):
            return Response()

    monkeypatch.setattr(paper_parser, "_get_session", lambda: Session())
    calls = []
    monkeypatch.setattr(
        paper_parser,
        "_download_with_headers",
        lambda url, *args, **kwargs: (calls.append(url) or True, "ok"),
    )

    result = paper_parser.fetch_pdf_from_crossref(
        "10.1000/crossref", str(tmp_path / "paper.pdf")
    )

    assert result == (True, "Crossref")
    assert calls == [opaque]


def test_unpaywall_skips_cleanly_without_contact_email(tmp_path, monkeypatch):
    monkeypatch.setattr(paper_parser, "_configured_contact_email", lambda: None)
    monkeypatch.setattr(
        paper_parser,
        "_get_session",
        lambda: (_ for _ in ()).throw(AssertionError("session should not start")),
    )

    assert paper_parser.fetch_pdf_from_unpaywall_api(
        "10.1000/no-email", str(tmp_path / "paper.pdf")
    ) == (False, None)


def test_run_download_classifies_unavailable_and_honors_ttl(
    tmp_path, monkeypatch
):
    source = tmp_path / "papers.md"
    output_dir = tmp_path / "pdfs"
    _write_single_paper_markdown(source, title="Unavailable paper")
    monkeypatch.setattr(paper_parser, "__file__", str(tmp_path / "parser.py"))
    monkeypatch.setenv("PAPER_AGENT_UNAVAILABLE_RETRY_DAYS", "30")
    calls = []
    monkeypatch.setattr(
        paper_parser,
        "download_pdf",
        lambda *args: (calls.append(args[0]["title"]) or False,
                       "Not found in any source"),
    )

    first = paper_parser.run_download(str(source), str(output_dir), max_workers=1)
    assert first["status"] == "partial"
    assert first["unavailable"] == 1
    assert first["errors"] == 0
    assert calls == ["Unavailable paper"]

    manifest_path = output_dir / "download_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["version"] == 2
    record = manifest["papers"]["title:unavailablepaper"]
    assert record["status"] == "unavailable"
    assert record["attempt_count"] == 1

    monkeypatch.setattr(
        paper_parser,
        "download_pdf",
        lambda *args: (_ for _ in ()).throw(
            AssertionError("recent unavailable paper was retried")
        ),
    )
    second = paper_parser.run_download(
        str(source), str(output_dir), max_workers=1
    )
    assert second["scheduled"] == 0
    assert second["unavailable"] == 1
    assert second["status"] == "partial"
    report = json.loads(
        (tmp_path / "download_report.json").read_text(encoding="utf-8")
    )
    assert report["failure_reasons"] == {}
    assert report["manifest"] == str(manifest_path)


def test_legacy_failed_manifest_record_is_retried(tmp_path, monkeypatch):
    source = tmp_path / "papers.md"
    output_dir = tmp_path / "pdfs"
    output_dir.mkdir()
    _write_single_paper_markdown(source, title="Legacy failed paper")
    (output_dir / "download_manifest.json").write_text(
        json.dumps(
            {
                "version": 1,
                "papers": {
                    "title:legacyfailedpaper": {
                        "status": "failed",
                        "updated_at": 9999999999,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(paper_parser, "__file__", str(tmp_path / "parser.py"))
    calls = []

    def fake_download(entry, output_path):
        calls.append(entry["title"])
        Path(output_path).write_bytes(b"%PDF" + b"x" * 1200)
        return True, "fixture"

    monkeypatch.setattr(paper_parser, "download_pdf", fake_download)
    result = paper_parser.run_download(str(source), str(output_dir), max_workers=1)

    assert result["downloaded"] == 1
    assert calls == ["Legacy failed paper"]
    manifest = json.loads(
        (output_dir / "download_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["version"] == 2
    assert manifest["papers"]["title:legacyfailedpaper"]["status"] == "downloaded"


def test_run_download_classifies_worker_exception_as_software_error(
    tmp_path, monkeypatch
):
    source = tmp_path / "papers.md"
    output_dir = tmp_path / "pdfs"
    _write_single_paper_markdown(source, title="Worker error paper")
    monkeypatch.setattr(paper_parser, "__file__", str(tmp_path / "parser.py"))
    monkeypatch.setattr(
        paper_parser,
        "download_pdf",
        lambda *args: (_ for _ in ()).throw(RuntimeError("fixture")),
    )

    result = paper_parser.run_download(str(source), str(output_dir), max_workers=1)

    assert result["status"] == "error"
    assert result["errors"] == 1
    assert result["unavailable"] == 0
    manifest = json.loads(
        (output_dir / "download_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["papers"]["title:workererrorpaper"]["status"] == "error"


def test_run_download_classifies_install_failure_as_software_error(
    tmp_path, monkeypatch
):
    source = tmp_path / "papers.md"
    output_dir = tmp_path / "pdfs"
    _write_single_paper_markdown(source, title="Storage error paper")
    monkeypatch.setattr(paper_parser, "__file__", str(tmp_path / "parser.py"))

    def fake_download(entry, output_path):
        Path(output_path).write_bytes(b"%PDF" + b"x" * 1200)
        return True, "fixture"

    monkeypatch.setattr(paper_parser, "download_pdf", fake_download)
    monkeypatch.setattr(
        paper_parser,
        "_install_download_without_overwrite",
        lambda *args: (_ for _ in ()).throw(OSError("fixture")),
    )

    result = paper_parser.run_download(str(source), str(output_dir), max_workers=1)

    assert result["status"] == "error"
    assert result["errors"] == 1
    assert result["unavailable"] == 0


def test_download_cli_exit_codes_distinguish_partial_from_error(
    tmp_path, monkeypatch
):
    source = tmp_path / "papers.md"
    source.write_text("placeholder", encoding="utf-8")
    output = tmp_path / "pdfs"
    monkeypatch.setattr(
        sys, "argv", ["paper-agent", "download", str(source), "--output-dir", str(output)]
    )

    monkeypatch.setattr(
        paper_parser, "run_download", lambda *args, **kwargs: {"errors": 0}
    )
    assert paper_main.main() is None

    monkeypatch.setattr(
        paper_parser, "run_download", lambda *args, **kwargs: {"errors": 1}
    )
    with pytest.raises(SystemExit) as raised:
        paper_main.main()
    assert raised.value.code == 1

    monkeypatch.setattr(paper_parser, "run_download", lambda *args, **kwargs: None)
    with pytest.raises(SystemExit) as raised:
        paper_main.main()
    assert raised.value.code == 2


def test_corpus_runners_own_downloader_and_preserve_partial_marker():
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    for name in ("run_crispr_wheat_searches.sh", "run_vpc_searches.sh"):
        content = (scripts_dir / name).read_text(encoding="utf-8")
        assert 'ACTIVE_DOWNLOAD_PID=$!' in content
        assert 'kill -TERM "$pid"' in content
        assert 'trap stop_background_jobs INT TERM HUP' in content
        assert 'download_partial_marker="$output_dir/.download_partial"' in content
        assert "[download pass complete]" in content
