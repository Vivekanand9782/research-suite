import json
import multiprocessing
import os
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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


def _budget_worker(budget_path, limit, queue):
    import parser as worker_parser

    os.environ["PAPER_AGENT_OPENALEX_CONTENT_ENABLED"] = "true"
    os.environ["PAPER_AGENT_OPENALEX_CONTENT_DAILY_LIMIT"] = str(limit)
    os.environ["PAPER_AGENT_OPENALEX_CONTENT_BUDGET_PATH"] = budget_path
    worker_parser.openalex_key_manager.keys = ["configured-fixture"]
    try:
        queue.put((worker_parser._reserve_openalex_content_download(), None))
    except Exception as exc:  # pragma: no cover - reported to parent
        queue.put((False, type(exc).__name__))


def _manifest_worker(source_path, output_dir, parser_stub, queue):
    import time
    from pathlib import Path
    import parser as worker_parser

    worker_parser.__file__ = parser_stub
    worker_parser.config.SOURCE_TITLES_WORKBOOK = (
        Path(parser_stub).with_name("source_titles.xlsx")
    )

    def fake_download(entry, output_path):
        time.sleep(0.15)
        Path(output_path).write_bytes(b"%PDF" + b"x" * 1200)
        return True, "process-fixture"

    worker_parser.download_pdf = fake_download
    try:
        result = worker_parser.run_download(source_path, output_dir, max_workers=1)
        queue.put((result["status"], None))
    except Exception as exc:  # pragma: no cover - reported to parent
        queue.put((None, type(exc).__name__))


def _write_paper(path, title):
    path.write_text(
        f"## {title}\n\n"
        f"**Title**: {title}\n"
        "**Authors**: Example Author\n"
        "**Year**: 2024\n\n---\n",
        encoding="utf-8",
    )


def test_safe_get_rejects_rebound_private_connected_peer(monkeypatch):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            payload = b"private response"
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    real_getaddrinfo = socket.getaddrinfo
    calls = {"count": 0}

    def rebound_dns(host, port, *args, **kwargs):
        if host != "rebind.example":
            return real_getaddrinfo(host, port, *args, **kwargs)
        calls["count"] += 1
        address = "93.184.216.34" if calls["count"] == 1 else "127.0.0.1"
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))
        ]

    monkeypatch.setattr(paper_parser.socket, "getaddrinfo", rebound_dns)
    try:
        with pytest.raises(paper_parser.UnsafeURLError, match="Connected peer"):
            paper_parser._safe_get(
                paper_parser._get_session(),
                f"http://rebind.example:{server.server_port}/secret",
                timeout=5,
            )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_browser_security_rules_pin_public_host_and_block_others(monkeypatch):
    monkeypatch.setattr(
        paper_parser.socket,
        "getaddrinfo",
        lambda host, port, *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))
        ],
    )
    args = paper_parser._browser_security_args(
        ["https://publisher.example/article"]
    )
    assert len(args) == 1
    assert "MAP publisher.example 93.184.216.34" in args[0]
    assert "MAP * ~NOTFOUND" in args[0]


def test_openalex_budget_cannot_be_raised_above_90(tmp_path, monkeypatch):
    budget = tmp_path / "budget.json"
    monkeypatch.setenv("PAPER_AGENT_OPENALEX_CONTENT_ENABLED", "true")
    monkeypatch.setenv("PAPER_AGENT_OPENALEX_CONTENT_DAILY_LIMIT", "10000")
    monkeypatch.setenv("PAPER_AGENT_OPENALEX_CONTENT_BUDGET_PATH", str(budget))
    monkeypatch.setattr(
        paper_parser.openalex_key_manager, "keys", ["configured-fixture"]
    )

    reservations = [
        paper_parser._reserve_openalex_content_download() for _ in range(91)
    ]

    assert sum(reservations) == 90
    assert reservations[-1] is False
    record = json.loads(budget.read_text(encoding="utf-8"))
    assert record["reserved"] == 90
    assert record["daily_limit"] == 90


def test_openalex_budget_corruption_fails_closed(tmp_path, monkeypatch):
    budget = tmp_path / "budget.json"
    budget.write_text("not-json", encoding="utf-8")
    monkeypatch.setenv("PAPER_AGENT_OPENALEX_CONTENT_ENABLED", "true")
    monkeypatch.setenv("PAPER_AGENT_OPENALEX_CONTENT_DAILY_LIMIT", "90")
    monkeypatch.setenv("PAPER_AGENT_OPENALEX_CONTENT_BUDGET_PATH", str(budget))
    monkeypatch.setattr(
        paper_parser.openalex_key_manager, "keys", ["configured-fixture"]
    )

    with pytest.raises(OSError, match="ledger is unreadable"):
        paper_parser._reserve_openalex_content_download()


def test_openalex_budget_cap_holds_across_processes(tmp_path):
    budget = tmp_path / "budget.json"
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    processes = [
        context.Process(target=_budget_worker, args=(str(budget), 5, queue))
        for _ in range(10)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=15)
        assert process.exitcode == 0
    results = [queue.get(timeout=2) for _ in processes]

    assert all(error is None for _, error in results)
    assert sum(success for success, _ in results) == 5
    assert json.loads(budget.read_text(encoding="utf-8"))["reserved"] == 5


def test_manifest_transaction_is_merged_across_processes(tmp_path):
    source_a = tmp_path / "a.md"
    source_b = tmp_path / "b.md"
    output = tmp_path / "pdfs"
    parser_stub = str(tmp_path / "parser.py")
    _write_paper(source_a, "Concurrent paper A")
    _write_paper(source_b, "Concurrent paper B")
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    processes = [
        context.Process(
            target=_manifest_worker,
            args=(str(source), str(output), parser_stub, queue),
        )
        for source in (source_a, source_b)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=20)
        assert process.exitcode == 0
    results = [queue.get(timeout=2) for _ in processes]

    assert results == [("complete", None), ("complete", None)]
    manifest = json.loads(
        (output / "download_manifest.json").read_text(encoding="utf-8")
    )
    assert set(manifest["papers"]) == {
        "title:concurrentpapera",
        "title:concurrentpaperb",
    }
    assert len(list(output.glob("*.pdf"))) == 2


def test_unpaywall_download_oserror_becomes_software_error(
    tmp_path, monkeypatch
):
    source = tmp_path / "papers.md"
    output = tmp_path / "pdfs"
    _write_paper(source, "Unpaywall storage failure")
    monkeypatch.setattr(paper_parser, "__file__", str(tmp_path / "parser.py"))
    monkeypatch.setattr(paper_parser, "_configured_contact_email", lambda: "valid@institution.edu")

    class Response:
        status_code = 200

        @staticmethod
        def json():
            return {
                "is_oa": True,
                "best_oa_location": {
                    "url_for_pdf": "https://publisher.example/opaque"
                },
            }

    class Session:
        @staticmethod
        def get(*args, **kwargs):
            return Response()

    monkeypatch.setattr(paper_parser, "_get_session", lambda: Session())
    monkeypatch.setattr(
        paper_parser,
        "_download_from_url_candidates",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk full")),
    )
    monkeypatch.setattr(
        paper_parser,
        "download_pdf",
        lambda entry, output_path: paper_parser.fetch_pdf_from_unpaywall_api(
            "10.1000/storage", output_path
        ),
    )

    result = paper_parser.run_download(str(source), str(output), max_workers=1)

    assert result["status"] == "error"
    assert result["errors"] == 1
    assert result["unavailable"] == 0


def test_internal_workflows_reject_downloader_software_errors():
    assert paper_main._require_download_result({"errors": 0, "status": "partial"})[
        "status"
    ] == "partial"
    with pytest.raises(RuntimeError, match="software error"):
        paper_main._require_download_result({"errors": 1})
    with pytest.raises(RuntimeError, match="did not produce"):
        paper_main._require_download_result(None)


def test_explicit_unpaywall_email_survives_import_and_placeholder_is_not_bridged():
    script = f"""
import json
import os
import sys
sys.path.insert(0, {str(SRC_DIR)!r})
import config
import parser
print(json.dumps({{
    'email': os.environ.get('UNPAYWALL_EMAIL'),
    'configured': parser._configured_contact_email(),
    'bridged': os.environ.get('PAPER_SEARCH_MCP_UNPAYWALL_EMAIL') or None,
}}))
"""
    base_env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "DEFAULT_EMAIL": "",
    }
    # An explicit blank prevents local .env PII from entering this isolated test;
    # config treats blank as unset and bridges only the validated fixture.
    base_env["PAPER_SEARCH_MCP_UNPAYWALL_EMAIL"] = ""
    valid = subprocess.run(
        [sys.executable, "-c", script],
        env={**base_env, "UNPAYWALL_EMAIL": "valid.contact@institution.edu"},
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    valid_data = json.loads(valid.stdout.strip().splitlines()[-1])
    assert valid_data == {
        "email": "valid.contact@institution.edu",
        "configured": "valid.contact@institution.edu",
        "bridged": "valid.contact@institution.edu",
    }

    placeholder = subprocess.run(
        [sys.executable, "-c", script],
        env={**base_env, "UNPAYWALL_EMAIL": "your.email@example.com"},
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    placeholder_data = json.loads(placeholder.stdout.strip().splitlines()[-1])
    assert placeholder_data["configured"] is None
    assert placeholder_data["bridged"] is None


def test_semantic_scholar_opaque_pdf_field_is_trusted(tmp_path, monkeypatch):
    opaque = "https://publisher.example/content?id=semantic"

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        @staticmethod
        def read():
            return json.dumps({"openAccessPdf": {"url": opaque}}).encode()

    monkeypatch.setattr(
        paper_parser.urllib.request, "urlopen", lambda *args, **kwargs: Response()
    )
    seen = []

    def candidates(urls, *args, **kwargs):
        seen.extend(urls)
        assert kwargs["trusted_pdf_candidates"] is True
        return True, "Semantic Scholar"

    monkeypatch.setattr(paper_parser, "_download_from_url_candidates", candidates)
    assert paper_parser.fetch_pdf_from_semanticscholar(
        "10.1000/semantic", str(tmp_path / "paper.pdf")
    ) == (True, "Semantic Scholar")
    assert seen == [opaque]


def test_springer_opaque_pdf_field_is_trusted(tmp_path, monkeypatch):
    opaque = "https://publisher.example/content?id=springer"

    class Response:
        status_code = 200

        @staticmethod
        def json():
            return {
                "records": [
                    {
                        "openaccess": "true",
                        "url": [{"format": "pdf", "value": opaque}],
                    }
                ]
            }

    class Session:
        @staticmethod
        def get(*args, **kwargs):
            return Response()

    monkeypatch.setattr(paper_parser, "SPRINGER_API_KEY", "fixture")
    monkeypatch.setattr(paper_parser, "_get_session", lambda: Session())
    seen = []

    def candidates(urls, *args, **kwargs):
        seen.extend(urls)
        assert kwargs["trusted_pdf_candidates"] is True
        return True, "Springer Nature"

    monkeypatch.setattr(paper_parser, "_download_from_url_candidates", candidates)
    assert paper_parser.fetch_pdf_from_springer(
        "10.1000/springer", str(tmp_path / "paper.pdf")
    ) == (True, "Springer Nature")
    assert seen == [opaque]


def test_general_numeric_supplement_issue_is_not_attachment():
    assert not paper_parser._is_likely_supplementary_url(
        "https://journal.example/volume/12/supplement_1/article-id/primary.pdf"
    )
    assert paper_parser._is_likely_supplementary_url(
        "https://journal.example/article/supplement_1.pdf"
    )


def _make_text_pdf(body_text):
    pytest.importorskip("fitz")
    import fitz

    doc = fitz.open()
    words = body_text.split(" ")
    lines, line = [], ""
    for word in words:
        if len(line) + len(word) + 1 > 90:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    if line:
        lines.append(line)
    per_page = 40
    for start in range(0, len(lines), per_page):
        page = doc.new_page()
        for index, text in enumerate(lines[start:start + per_page]):
            page.insert_text((72, 72 + index * 16), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_letter_format_midtext_supp_citation_is_main_article():
    # Nature Letters carry no section headings yet cite
    # "(Supplementary Information)" mid-text: must not be rejected.
    body = (
        "LETTER doi:10.1038/nature12373\n"
        "Nanometre-scale thermometry in a living cell\n"
        "G. Kucsko et al.\n\n"
        + "Body paragraph without section headings. " * 40
        + "\nDetected by means of laser illumination (Supplementary Information). "
        + "Further findings elaboration here. " * 20
    )
    pdf_bytes = _make_text_pdf(body)
    assert not paper_parser._looks_like_supplementary_pdf(
        pdf_bytes, "https://sci.bban.top/pdf/10.1038/nature12373.pdf"
    )


def test_true_supplementary_header_is_rejected():
    body = (
        "Supplementary Information for: Nanometre-scale thermometry\n"
        "Supplemental Figure 1 shows the apparatus. " * 30
    )
    pdf_bytes = _make_text_pdf(body)
    assert paper_parser._looks_like_supplementary_pdf(
        pdf_bytes, "https://example.com/paper.pdf"
    )


def test_modern_playwright_full_browser_beats_newer_headless_shell(
    tmp_path, monkeypatch
):
    full_old = (
        tmp_path
        / "Library/Caches/ms-playwright/chromium-1208/chrome-mac-arm64"
        / "Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
    )
    full_new = (
        tmp_path
        / "Library/Caches/ms-playwright/chromium-1228/chrome-mac-arm64"
        / "Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
    )
    shell = (
        tmp_path
        / "Library/Caches/ms-playwright/chromium_headless_shell-9999"
        / "chrome-headless-shell-mac-arm64/chrome-headless-shell"
    )
    for candidate in (full_old, full_new, shell):
        candidate.parent.mkdir(parents=True, exist_ok=True)
        candidate.write_text("fixture", encoding="utf-8")
        candidate.chmod(0o755)

    monkeypatch.delenv("PAPER_AGENT_BROWSER_EXECUTABLE", raising=False)
    monkeypatch.delenv("BROWSER_EXECUTABLE_PATH", raising=False)
    monkeypatch.setattr(
        paper_parser.Path, "home", classmethod(lambda cls: tmp_path)
    )
    real_access = os.access
    monkeypatch.setattr(
        paper_parser.os,
        "access",
        lambda path, mode: (
            real_access(path, mode) if str(path).startswith(str(tmp_path)) else False
        ),
    )

    assert paper_parser._find_chromium_executable() == str(full_new)


def test_clean_firecrawl_landing_page_candidate_is_not_discarded(
    tmp_path, monkeypatch
):
    class CaptchaResponse:
        status_code = 200
        text = "Cloudflare verify you are human"
        url = "https://doi.org/10.1000/firecrawl"

    candidate = "https://publisher.example/article/file?id=main"
    clean_html = (
        '<html><head><meta name="citation_pdf_url" '
        f'content="{candidate}"></head></html>'
    )
    monkeypatch.setattr(paper_parser, "_FIRECRAWL_ENABLED", True)
    monkeypatch.setattr(paper_parser, "_validate_public_url", lambda url: url)
    monkeypatch.setattr(paper_parser, "_safe_get", lambda *args, **kwargs: CaptchaResponse())
    monkeypatch.setattr(
        paper_parser,
        "_fetch_landing_html_with_firecrawl",
        lambda *args, **kwargs: (clean_html, "https://publisher.example/article"),
    )
    monkeypatch.setattr(paper_parser, "NODRIVER_AVAILABLE", False)
    seen = []
    monkeypatch.setattr(
        paper_parser,
        "_download_with_headers",
        lambda url, *args, **kwargs: (seen.append(url) or True, "DOI Direct"),
    )

    assert paper_parser.fetch_pdf_from_doi_direct(
        "10.1000/firecrawl", str(tmp_path / "paper.pdf")
    ) == (True, "DOI Direct")
    assert seen == [candidate]


def test_runner_skip_logic_reenters_partial_passes():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    for name in ("run_crispr_wheat_searches.sh", "run_vpc_searches.sh"):
        content = (scripts / name).read_text(encoding="utf-8")
        assert content.count('! -f "$download_partial_marker"') == 2


def _consolidation_worker(source_dir, destination_dir, main_stub, queue):
    import main as worker_main

    worker_main.__file__ = main_stub
    worker_main.config.SOURCE_TITLES_WORKBOOK = (
        Path(main_stub).with_name("source_titles.xlsx")
    )
    try:
        result = worker_main._consolidate_pdfs(source_dir, destination_dir)
        queue.put((result, None))
    except Exception as exc:  # pragma: no cover - reported to parent
        queue.put((None, type(exc).__name__))


def test_no_playwright_api_request_bypass_remains():
    source = Path(paper_parser.__file__).read_text(encoding="utf-8")
    assert "context.request.get" not in source


def test_ncbi_dynamic_pdf_path_uses_hardened_dispatcher():
    import inspect

    source = inspect.getsource(paper_parser.fetch_pdf_from_ncbi)
    assert "urllib.request.urlopen" not in source
    assert "_download_from_url_candidates" in source
    assert "trusted_pdf_candidates=True" in source


def test_openalex_existing_ledger_requires_complete_valid_schema(
    tmp_path, monkeypatch
):
    budget = tmp_path / "budget.json"
    budget.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("PAPER_AGENT_OPENALEX_CONTENT_ENABLED", "true")
    monkeypatch.setenv("PAPER_AGENT_OPENALEX_CONTENT_DAILY_LIMIT", "90")
    monkeypatch.setenv("PAPER_AGENT_OPENALEX_CONTENT_BUDGET_PATH", str(budget))
    monkeypatch.setattr(
        paper_parser.openalex_key_manager, "keys", ["configured-fixture"]
    )

    with pytest.raises(OSError, match="ledger is unreadable"):
        paper_parser._reserve_openalex_content_download()
    assert budget.read_text(encoding="utf-8") == "{}"


def test_openalex_budget_lock_failure_is_fail_closed(tmp_path, monkeypatch):
    import fcntl

    budget = tmp_path / "budget.json"
    monkeypatch.setenv("PAPER_AGENT_OPENALEX_CONTENT_ENABLED", "true")
    monkeypatch.setenv("PAPER_AGENT_OPENALEX_CONTENT_DAILY_LIMIT", "90")
    monkeypatch.setenv("PAPER_AGENT_OPENALEX_CONTENT_BUDGET_PATH", str(budget))
    monkeypatch.setattr(
        paper_parser.openalex_key_manager, "keys", ["configured-fixture"]
    )
    monkeypatch.setattr(
        fcntl,
        "flock",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("fixture")),
    )

    with pytest.raises(OSError, match="budget lock"):
        paper_parser._reserve_openalex_content_download()
    assert not budget.exists()


def test_consolidation_merges_state_across_processes(tmp_path):
    pandas = pytest.importorskip("pandas")
    source_a = tmp_path / "source-a"
    source_b = tmp_path / "source-b"
    destination = tmp_path / "central"
    source_a.mkdir()
    source_b.mkdir()
    destination.mkdir()
    pdf_a = source_a / "a.pdf"
    pdf_b = source_b / "b.pdf"
    pdf_a.write_bytes(b"A" * 1200)
    pdf_b.write_bytes(b"B" * 1200)
    (source_a / "download_manifest.json").write_text(
        json.dumps(
            {
                "version": 2,
                "papers": {
                    "title:papera": {"status": "downloaded", "path": str(pdf_a)}
                },
            }
        ),
        encoding="utf-8",
    )
    (source_b / "download_manifest.json").write_text(
        json.dumps(
            {
                "version": 2,
                "papers": {
                    "title:paperb": {"status": "downloaded", "path": str(pdf_b)}
                },
            }
        ),
        encoding="utf-8",
    )
    workbook = tmp_path / "source_titles.xlsx"
    pandas.DataFrame(
        [
            {"Title": "Paper A", "Local PDF": str(pdf_a)},
            {"Title": "Paper B", "Local PDF": str(pdf_b)},
        ]
    ).to_excel(workbook, index=False)

    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    main_stub = str(tmp_path / "main.py")
    processes = [
        context.Process(
            target=_consolidation_worker,
            args=(str(source), str(destination), main_stub, queue),
        )
        for source in (source_a, source_b)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=30)
        assert process.exitcode == 0
    results = [queue.get(timeout=2) for _ in processes]

    assert all(error is None for _, error in results)
    assert len(list(destination.glob("*.pdf"))) == 2
    central_manifest = json.loads(
        (destination / "download_manifest.json").read_text(encoding="utf-8")
    )
    assert set(central_manifest["papers"]) == {
        "title:papera",
        "title:paperb",
    }
    for source in (source_a, source_b):
        manifest = json.loads(
            (source / "download_manifest.json").read_text(encoding="utf-8")
        )
        assert all(
            Path(record["path"]).is_file()
            for record in manifest["papers"].values()
        )
    updated_workbook = pandas.read_excel(workbook)
    assert all(Path(value).is_file() for value in updated_workbook["Local PDF"])


def test_consolidation_fails_before_move_on_corrupt_manifest(
    tmp_path, monkeypatch
):
    source = tmp_path / "source"
    destination = tmp_path / "central"
    source.mkdir()
    pdf = source / "paper.pdf"
    pdf.write_bytes(b"fixture")
    (source / "download_manifest.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(paper_main, "__file__", str(tmp_path / "main.py"))

    with pytest.raises(OSError, match="Invalid download manifest"):
        paper_main._consolidate_pdfs(source, destination)
    assert pdf.exists()
    assert not list(destination.glob("*.pdf"))


def test_mcp_downloader_oserror_propagates(monkeypatch, tmp_path):
    monkeypatch.setattr(paper_parser, "_MCP_DOWNLOAD_ENABLED", True)
    unpaywall_module = pytest.importorskip(
        "paper_search_mcp.academic_platforms.unpaywall"
    )
    monkeypatch.setattr(
        unpaywall_module.UnpaywallResolver,
        "resolve_best_pdf_url",
        lambda self, doi: "https://publisher.example/paper.pdf",
    )

    class Response:
        status_code = 200
        headers = {}
        url = "https://publisher.example/paper.pdf"

        @staticmethod
        def iter_content(chunk_size):
            yield b"%PDF" + b"x" * 1200

        @staticmethod
        def close():
            pass

    monkeypatch.setattr(paper_parser, "_validate_public_url", lambda url: url)
    monkeypatch.setattr(paper_parser, "_safe_get", lambda *args, **kwargs: Response())
    monkeypatch.setattr(
        paper_parser, "_validate_pdf_content", lambda *args, **kwargs: (True, None)
    )
    monkeypatch.setattr(
        paper_parser.tempfile,
        "NamedTemporaryFile",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            OSError("disk full fixture")
        ),
    )
    paper_parser._download_state.software_error = None

    with pytest.raises(OSError, match="disk full"):
        paper_parser.fetch_pdf_from_mcp(
            "10.1000/mcp", "MCP fixture", str(tmp_path / "paper.pdf")
        )
    assert "OSError" in paper_parser._current_download_software_error()


def test_run_download_fails_closed_on_corrupt_manifest(tmp_path, monkeypatch):
    source = tmp_path / "papers.md"
    output = tmp_path / "pdfs"
    output.mkdir()
    _write_paper(source, "Corrupt manifest paper")
    (output / "download_manifest.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(paper_parser, "__file__", str(tmp_path / "parser.py"))

    with pytest.raises(OSError, match="Invalid download manifest"):
        paper_parser.run_download(str(source), str(output), max_workers=1)


def _run_report_runner_case(
    tmp_path, mode, *, runner="crispr", stale_status=None
):
    root = tmp_path / f"{runner}-{mode}-{stale_status or 'fresh'}"
    (root / "paper_agent/src").mkdir(parents=True)
    (root / "paper_agent/scripts").mkdir(parents=True)
    (root / "paper_agent/scripts/check_provider_dns.py").write_text(
        "raise SystemExit(0)\n", encoding="utf-8"
    )
    (root / "paper_agent/src/main.py").write_text(
        """
import json
import os
import sys
from pathlib import Path
if sys.argv[1] == "scrape-hybrid":
    output = Path(sys.argv[sys.argv.index("--output-dir") + 1])
    output.mkdir(parents=True, exist_ok=True)
    (output / "hybrid_final_to_download.md").write_text("## Fixture\\n", encoding="utf-8")
    raise SystemExit(0)
if sys.argv[1] == "download":
    report = Path(sys.argv[2]).parent / "download_report.json"
    mode = os.environ["REPORT_MODE"]
    if mode in {"complete", "partial"}:
        report.write_text(json.dumps({"status": mode}), encoding="utf-8")
    elif mode == "corrupt":
        report.write_text("not-json", encoding="utf-8")
    raise SystemExit(0)
raise SystemExit(2)
""",
        encoding="utf-8",
    )
    output_root = root / "out"
    slug = "01_landscape" if runner == "crispr" else "01_landscape_definitions"
    theme = output_root / slug
    if stale_status:
        theme.mkdir(parents=True, exist_ok=True)
        (theme / "download_report.json").write_text(
            json.dumps({"status": stale_status}), encoding="utf-8"
        )
    environment = {
        **os.environ,
        "ANTIGRAVITY_ROOT": str(root),
        "PAPER_AGENT_PYTHON": sys.executable,
        "OUT_ROOT": str(output_root),
        "PDF_DIR": str(root / "pdfs"),
        "LOCK_DIR": str(root / "batch.lock"),
        "ONLY": slug,
        "KEY_CONCURRENCY": "1",
        "WORKERS_PER_PIPELINE": "1",
        "DOWNLOAD_WORKERS": "1",
        "GENERAL_COMPUTE_API_KEYS": "fixture-key",
        "DNS_READINESS_ENABLED": "0",
        "ALLOW_CONCURRENT": "1",
        "REPORT_MODE": mode,
    }
    result = subprocess.run(
        [
            "bash",
            str(
                Path(__file__).resolve().parents[1]
                / (
                    "scripts/run_crispr_wheat_searches.sh"
                    if runner == "crispr"
                    else "scripts/run_vpc_searches.sh"
                )
            ),
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    return (
        result.returncode,
        (theme / ".download_complete").exists(),
        (theme / ".download_partial").exists(),
    )


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("complete", (0, True, False)),
        ("partial", (0, True, True)),
        ("missing", (1, False, False)),
        ("corrupt", (1, False, False)),
    ],
)
def test_runner_report_markers_are_fail_closed(tmp_path, mode, expected):
    assert _run_report_runner_case(tmp_path, mode) == expected


def test_firecrawl_trusts_opaque_citation_metadata_end_to_end(
    tmp_path, monkeypatch
):
    opaque = "https://publisher.example/article/file?id=main"

    class Response:
        status_code = 200

        @staticmethod
        def json():
            return {
                "success": True,
                "data": {
                    "rawHtml": (
                        '<meta content="'
                        + opaque
                        + '" name="citation_pdf_url">'
                    ),
                    "links": [],
                    "metadata": {
                        "sourceURL": "https://publisher.example/article"
                    },
                },
            }

    monkeypatch.setattr(paper_parser, "_FIRECRAWL_ENABLED", True)
    monkeypatch.setattr(paper_parser, "_validate_public_url", lambda url: url)
    monkeypatch.setattr(paper_parser.firecrawl_manager, "keys", ["fixture"])
    monkeypatch.setattr(
        paper_parser.firecrawl_manager, "get_key", lambda: "fixture"
    )
    monkeypatch.setattr(paper_parser.req_lib, "post", lambda *args, **kwargs: Response())
    attempted = []
    monkeypatch.setattr(
        paper_parser,
        "_download_with_headers",
        lambda url, *args, **kwargs: (attempted.append(url) or True, "ok"),
    )

    result = paper_parser._download_with_firecrawl(
        "https://publisher.example/landing",
        str(tmp_path / "paper.pdf"),
        "fixture",
    )

    assert result == (True, "fixture (Firecrawl-resolved)")
    assert attempted == [opaque]


@pytest.mark.parametrize("runner", ["crispr", "vpc"])
@pytest.mark.parametrize("stale_status", ["complete", "partial"])
def test_runner_rejects_stale_report_when_current_pass_writes_none(
    tmp_path, runner, stale_status
):
    assert _run_report_runner_case(
        tmp_path,
        "missing",
        runner=runner,
        stale_status=stale_status,
    ) == (1, False, False)


def test_hybrid_uses_only_manifested_downloader_for_pdf_links():
    import inspect

    source = inspect.getsource(paper_main.main)
    assert "gs_papers_with_pdf" not in source
    assert source.count("paper_parser.run_download") >= 3


def test_pmcid_normalization_and_ncbi_europepmc_path(tmp_path, monkeypatch):
    assert paper_parser._extract_pmcid_from_any_id(["12345"]) == "PMC12345"
    assert paper_parser._extract_pmcid_from_any_id(["PMC67890"]) == "PMC67890"
    assert paper_parser._extract_pmcid_from_any_id(["invalid"]) is None

    class SearchResponse:
        status_code = 200

        @staticmethod
        def json():
            return {"esearchresult": {"idlist": ["12345"]}}

    class Session:
        @staticmethod
        def get(*args, **kwargs):
            return SearchResponse()

    monkeypatch.setattr(paper_parser, "_get_session", lambda: Session())
    seen = []
    monkeypatch.setattr(
        paper_parser,
        "_download_from_europepmc",
        lambda pmcid, output: (seen.append(pmcid) or True, "Europe PMC"),
    )

    assert paper_parser.fetch_pdf_from_ncbi(
        "10.1000/ncbi", str(tmp_path / "paper.pdf")
    ) == (True, "Europe PMC")
    assert seen == ["PMC12345"]


def test_europepmc_helper_marks_official_candidates_trusted(
    tmp_path, monkeypatch
):
    seen = []

    def dispatch(urls, *args, **kwargs):
        seen.extend(urls)
        assert kwargs["trusted_pdf_candidates"] is True
        return True, "Europe PMC"

    monkeypatch.setattr(paper_parser, "_download_from_url_candidates", dispatch)
    assert paper_parser._download_from_europepmc(
        "PMC12345", str(tmp_path / "paper.pdf")
    ) == (True, "Europe PMC")
    assert len(seen) == 2
    assert all("PMC12345" in url for url in seen)


def test_ncbi_expected_provider_failures_return_unavailable(tmp_path, monkeypatch):
    class NetworkSession:
        @staticmethod
        def get(*args, **kwargs):
            raise paper_parser.req_lib.RequestException("fixture")

    monkeypatch.setattr(paper_parser, "_get_session", lambda: NetworkSession())
    assert paper_parser.fetch_pdf_from_ncbi(
        "10.1000/network", str(tmp_path / "network.pdf")
    ) == (False, None)

    class MalformedResponse:
        status_code = 200

        @staticmethod
        def json():
            raise ValueError("fixture")

    class MalformedSession:
        @staticmethod
        def get(*args, **kwargs):
            return MalformedResponse()

    monkeypatch.setattr(paper_parser, "_get_session", lambda: MalformedSession())
    assert paper_parser.fetch_pdf_from_ncbi(
        "10.1000/malformed", str(tmp_path / "malformed.pdf")
    ) == (False, None)


def test_unpaywall_placeholder_falls_back_to_valid_default(monkeypatch):
    monkeypatch.setenv("UNPAYWALL_EMAIL", "your.email@example.com")
    monkeypatch.setattr(paper_parser.config, "DEFAULT_EMAIL", "valid@institution.edu")
    assert paper_parser._configured_contact_email() == "valid@institution.edu"


def test_unsafe_url_from_resolver_is_unavailable_not_software_error(
    tmp_path, monkeypatch
):
    source = tmp_path / "papers.md"
    output = tmp_path / "pdfs"
    _write_paper(source, "Unsafe URL paper")
    monkeypatch.setattr(paper_parser, "__file__", str(tmp_path / "parser.py"))

    # A resolver raising UnsafeURLError (e.g. transient DNS during validation)
    # must not crash the worker or be counted as a software error.
    def raising_doi_direct(doi, output_path):
        raise paper_parser.UnsafeURLError("URL hostname could not be resolved")

    monkeypatch.setattr(paper_parser, "fetch_pdf_from_doi_direct", raising_doi_direct)
    monkeypatch.setattr(
        paper_parser, "unified_doi_lookup", lambda *a, **k: (None, None)
    )
    # Force the pipeline to reach the DOI-direct stage: make all prior DOI
    # resolvers and title fallbacks report not-found.
    for name in (
        "fetch_pdf_from_unpaywall_api", "fetch_pdf_from_openalex",
        "fetch_pdf_from_crossref", "fetch_pdf_from_semanticscholar",
        "fetch_pdf_from_biorxiv", "_try_scinet", "_try_scihub",
        "fetch_pdf_from_ncbi", "fetch_pdf_from_core", "fetch_pdf_from_mcp",
        "_try_libgen", "_try_annas_archive", "fetch_pdf_via_tinyfish_search",
        "fetch_pdf_from_google_scholar",
        "fetch_pdf_from_researchgate", "fetch_pdf_via_google_pdf_search",
    ):
        monkeypatch.setattr(
            paper_parser, name, lambda *a, **k: (False, None), raising=False
        )

    result = paper_parser.run_download(str(source), str(output), max_workers=1)

    assert result["status"] == "partial"
    assert result["errors"] == 0
    assert result["unavailable"] == 1
    manifest = json.loads(
        (output / "download_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["papers"]["title:unsafeurlpaper"]["status"] == "unavailable"


def test_titles_match_rejects_generic_substring_collisions():
    # True near-identical titles match.
    assert paper_parser._titles_match(
        "Regulation and function of root exudates",
        "Regulation and function of root exudates.",
    )
    # A short/generic title must NOT match an unrelated longer paper by substring.
    assert not paper_parser._titles_match(
        "Root exudates",
        "Root exudates and rhizosphere engineering of nitrogen-fixing cereals",
    )
    # A specific long shared title still matches via the length-guarded substring.
    assert paper_parser._titles_match(
        "CRISPR-Cas9 mediated genome tailoring to improve nutritional quality",
        "CRISPR-Cas9 mediated genome tailoring to improve nutritional quality in bread wheat",
    )
    assert not paper_parser._titles_match("", "anything")


def test_firecrawl_disabled_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(paper_parser, "_FIRECRAWL_ENABLED", False)
    monkeypatch.setattr(paper_parser.firecrawl_manager, "keys", ["fixture"])
    called = {"n": 0}
    monkeypatch.setattr(
        paper_parser.req_lib, "post",
        lambda *a, **k: called.__setitem__("n", called["n"] + 1),
    )
    assert paper_parser._download_with_firecrawl(
        "https://publisher.example/x", str(tmp_path / "p.pdf"), "fixture"
    ) == (False, None)
    assert called["n"] == 0  # no network call when gated off


def test_circuit_breaker_opens_after_threshold():
    cb = paper_parser._CircuitBreaker(3)
    assert not cb.is_open()
    cb.record_failure()
    cb.record_failure()
    assert not cb.is_open()
    cb.record_failure()
    assert cb.is_open()
    cb.record_success()
    assert not cb.is_open()


def test_serpapi_breaker_skips_google_scholar_when_open(monkeypatch):
    # With SerpApi enabled, an open breaker must short-circuit before any call.
    monkeypatch.setattr(paper_parser, "_SERPAPI_ENABLED", True)
    monkeypatch.setattr(paper_parser._SERPAPI_BREAKER, "_open", True)
    monkeypatch.setenv("SERPAPI_KEY", "fixture-key")
    ok, msg = paper_parser.fetch_pdf_from_google_scholar(
        "Some title", None, "/tmp/none.pdf"
    )
    assert ok is False and "SerpApi" in msg
    monkeypatch.setattr(paper_parser._SERPAPI_BREAKER, "_open", False)


def test_google_scholar_disabled_by_default(monkeypatch):
    monkeypatch.setattr(paper_parser, "_SERPAPI_ENABLED", False)
    monkeypatch.setenv("SERPAPI_KEY", "fixture-key")
    ok, msg = paper_parser.fetch_pdf_from_google_scholar(
        "Some title", None, "/tmp/none.pdf"
    )
    assert ok is False and "disabled" in msg


def test_paid_resolvers_disabled_by_default():
    assert paper_parser._FIRECRAWL_ENABLED is False
    assert paper_parser._SERPAPI_ENABLED is False
    assert paper_parser._BRIGHTDATA_ENABLED is False


def test_tinyfish_free_search_resolver_downloads(tmp_path, monkeypatch):
    import types
    fake = types.ModuleType("tinyfish_adapter")
    fake.search_research_papers = lambda title, page=0: [
        {"title": title, "pdf_url": "https://repo.example/article?id=1&type=pdf"},
        {"title": title, "url": "https://repo.example/landing"},
    ]
    monkeypatch.setitem(sys.modules, "tinyfish_adapter", fake)
    seen = []

    def dispatch(urls, *a, **k):
        seen.extend(urls)
        assert k["trusted_pdf_candidates"] is True
        return True, "TinyFish Search"

    monkeypatch.setattr(paper_parser, "_download_from_url_candidates", dispatch)
    assert paper_parser.fetch_pdf_via_tinyfish_search(
        "Root exudates", str(tmp_path / "p.pdf")
    ) == (True, "TinyFish Search")
    assert "https://repo.example/article?id=1&type=pdf" in seen


def test_run_download_dedups_against_central_manifest(tmp_path, monkeypatch):
    """Cross-run dedup: a fresh per-run output dir still skips papers already
    downloaded (by DOI) or known-unavailable in the central data/ manifest,
    instead of re-downloading / re-attempting them."""
    import json
    import time as _time

    central_dir = tmp_path / "central"
    central_dir.mkdir()
    run_dir = tmp_path / "run"
    monkeypatch.setattr(paper_parser.config, "SHARED_PDF_DIR", str(central_dir))
    # Pin the retry window so the "unavailable" assertion is hermetic (another
    # test can leave PAPER_AGENT_UNAVAILABLE_RETRY_DAYS=0 in os.environ).
    monkeypatch.setenv("PAPER_AGENT_UNAVAILABLE_RETRY_DAYS", "30")
    have_pdf = central_dir / "have.pdf"
    have_pdf.write_bytes(b"%PDF-1.4 already have")

    def key(doi):
        return f"doi:{paper_parser.normalize_doi(doi)}"

    now = int(_time.time())
    rpv = paper_parser.RESOLVER_POLICY_VERSION
    central = {
        "version": 2,
        "resolver_policy_version": rpv,
        "papers": {
            key("10.1000/have"): {
                "status": "downloaded",
                "doi": "10.1000/have",
                "path": str(have_pdf),
                "updated_at": now,
                "resolver_policy_version": rpv,
            },
            key("10.1000/paywalled"): {
                "status": "unavailable",
                "doi": "10.1000/paywalled",
                "updated_at": now,
                "resolver_policy_version": rpv,
            },
        },
    }
    (central_dir / "download_manifest.json").write_text(
        json.dumps(central), encoding="utf-8"
    )

    md = tmp_path / "to_download.md"
    md.write_text(
        "## Already Have This\n\n**Title**: Already Have This\n"
        "**Authors**: A Author\n**Year**: 2024\n"
        "**DOI**: https://doi.org/10.1000/have\n\n---\n\n"
        "## Known Paywalled\n\n**Title**: Known Paywalled\n"
        "**Authors**: B Author\n**Year**: 2024\n"
        "**DOI**: https://doi.org/10.1000/paywalled\n\n---\n\n"
        "## Brand New Paper\n\n**Title**: Brand New Paper\n"
        "**Authors**: C Author\n**Year**: 2024\n"
        "**DOI**: https://doi.org/10.1000/new\n\n---\n",
        encoding="utf-8",
    )

    fetched = []

    def fake_download(entry, output_path):
        fetched.append(entry.get("title"))
        Path(output_path).write_bytes(b"%PDF-1.4 fetched")
        return True, "fixture"

    monkeypatch.setattr(paper_parser, "download_pdf", fake_download)

    result = paper_parser.run_download(str(md), str(run_dir), max_workers=1)

    assert result is not None
    assert result["errors"] == 0
    assert fetched == ["Brand New Paper"]      # only the new paper was fetched
    assert result["downloaded"] == 1
    assert result["scheduled"] == 1
    assert result["already"] >= 1              # central "downloaded" record honored
    assert result["unavailable"] >= 1          # central "unavailable" record honored


def test_run_download_cross_run_dedup_can_be_disabled(tmp_path, monkeypatch):
    """With PAPER_AGENT_CROSS_RUN_DEDUP=false the central manifest is ignored,
    so a paper already in data/ is scheduled/fetched again."""
    import json
    import time as _time

    central_dir = tmp_path / "central"
    central_dir.mkdir()
    run_dir = tmp_path / "run"
    monkeypatch.setattr(paper_parser.config, "SHARED_PDF_DIR", str(central_dir))
    monkeypatch.setenv("PAPER_AGENT_CROSS_RUN_DEDUP", "false")

    have_pdf = central_dir / "have.pdf"
    have_pdf.write_bytes(b"%PDF-1.4 already have")
    central = {
        "version": 2,
        "resolver_policy_version": paper_parser.RESOLVER_POLICY_VERSION,
        "papers": {
            f"doi:{paper_parser.normalize_doi('10.1000/have')}": {
                "status": "downloaded",
                "doi": "10.1000/have",
                "path": str(have_pdf),
                "updated_at": int(_time.time()),
                "resolver_policy_version": paper_parser.RESOLVER_POLICY_VERSION,
            }
        },
    }
    (central_dir / "download_manifest.json").write_text(
        json.dumps(central), encoding="utf-8"
    )

    md = tmp_path / "to_download.md"
    md.write_text(
        "## Already Have This\n\n**Title**: Already Have This\n"
        "**Authors**: A Author\n**Year**: 2024\n"
        "**DOI**: https://doi.org/10.1000/have\n\n---\n",
        encoding="utf-8",
    )

    fetched = []

    def fake_download(entry, output_path):
        fetched.append(entry.get("title"))
        Path(output_path).write_bytes(b"%PDF-1.4 fetched")
        return True, "fixture"

    monkeypatch.setattr(paper_parser, "download_pdf", fake_download)

    result = paper_parser.run_download(str(md), str(run_dir), max_workers=1)

    assert result is not None
    assert fetched == ["Already Have This"]   # dedup disabled → fetched again
    assert result["downloaded"] == 1
