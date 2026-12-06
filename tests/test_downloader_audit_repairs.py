import importlib.util
import inspect
import json
import os
import runpy
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import parser as paper_parser


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _isolate_downloader_state(tmp_path, monkeypatch):
    monkeypatch.setattr(
        paper_parser.config, "SOURCE_TITLES_WORKBOOK", tmp_path / "sources.xlsx"
    )
    paper_parser._download_state.attempted_urls = set()
    paper_parser._download_state.candidate_tracking_active = False
    paper_parser._download_state.cancel_event = None
    paper_parser._download_state.software_error = None


def _write_papers(path, titles):
    path.write_text(
        "\n---\n".join(
            f"## {title}\n\n**Title**: {title}\n"
            "**Authors**: Example Author\n**Year**: 2024\n"
            for title in titles
        ),
        encoding="utf-8",
    )


def _pdf_bytes():
    return b"%PDF-1.4\n" + b"x" * 1400


def test_active_cascade_is_open_only_and_shadow_shims_cannot_network(
    monkeypatch, tmp_path
):
    # The active downloader is legal/open-only: no shadow-library resolver is
    # wired into the cascade.
    impl = paper_parser._download_pdf_impl
    source = inspect.getsource(impl)
    assert "_try_scihub" not in source
    assert "_try_scinet" not in source
    assert "_try_libgen" not in source
    assert "_try_annas_archive" not in source

    def forbidden(*args, **kwargs):
        raise AssertionError("shadow compatibility helper attempted network/browser I/O")

    monkeypatch.setattr(paper_parser, "_get_session", forbidden)
    monkeypatch.setattr(paper_parser, "_safe_get", forbidden)
    monkeypatch.setattr(paper_parser, "_download_with_headers", forbidden)
    monkeypatch.setattr(paper_parser, "_download_with_playwright", forbidden)
    monkeypatch.setattr(paper_parser.urllib.request, "urlopen", forbidden)

    # _try_scihub survives only as an inert, fail-closed compatibility shim:
    # it must report not-found without touching the network.
    ok, reason = paper_parser._try_scihub(
        "10.1000/example", str(tmp_path / "paper.pdf")
    )
    assert ok is False
    assert reason is None or reason == ""

    ncbi_source = inspect.getsource(paper_parser.fetch_pdf_from_ncbi)
    assert "page.pdf" not in ncbi_source
    assert "HTML rendered" not in ncbi_source
    # Mirror tuples retained as inert historical data (not empty).
    assert len(paper_parser.SCIHUB_MIRRORS) > 0
    assert len(paper_parser.SCINET_MIRRORS) > 0
    assert len(paper_parser.ANNAS_ARCHIVE_MIRRORS) > 0


def test_scraperapi_and_brightdata_gates_fail_closed(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(paper_parser, "_SCRAPERAPI_ENABLED", False)
    monkeypatch.setattr(paper_parser, "_BRIGHTDATA_ENABLED", False)
    monkeypatch.setattr(paper_parser.scraper_api_manager, "keys", ["paid-key"])
    monkeypatch.setattr(paper_parser.bright_data_manager, "keys", ["paid-token"])
    monkeypatch.setattr(
        paper_parser.req_lib,
        "get",
        lambda *args, **kwargs: calls.append(args) or None,
    )
    assert paper_parser._download_with_scraperapi(
        "https://publisher.example/paper.pdf",
        str(tmp_path / "paper.pdf"),
        "fixture",
    )[0] is False
    assert calls == []

    class Challenge:
        status_code = 403
        text = "<title>Verify you are human</title>"
        url = "https://doi.org/10.1000/gated"

        @staticmethod
        def close():
            pass

    monkeypatch.setattr(paper_parser, "_validate_public_url", lambda value: value)
    monkeypatch.setattr(paper_parser, "_safe_get", lambda *a, **k: Challenge())
    monkeypatch.setattr(paper_parser, "_FIRECRAWL_ENABLED", False)
    monkeypatch.setattr(paper_parser, "NODRIVER_AVAILABLE", False)
    monkeypatch.setattr(paper_parser, "_BROWSER_EXECUTABLE", None)
    assert paper_parser.fetch_pdf_from_doi_direct(
        "10.1000/gated", str(tmp_path / "doi.pdf")
    )[0] is False
    assert calls == []
    assert paper_parser.config.PAPER_AGENT_SCRAPERAPI_ENABLED is False


def test_tinyfish_stealth_credit_gate_fails_closed(monkeypatch):
    import tinyfish_adapter

    monkeypatch.setenv("PAPER_AGENT_TINYFISH_STEALTH_ENABLED", "0")
    monkeypatch.setenv("TINYFISH_API_KEY", "fixture")
    monkeypatch.setattr(
        tinyfish_adapter.requests,
        "post",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("credit endpoint must remain gated")
        ),
    )
    assert tinyfish_adapter.scrape_pdf_url_via_stealth_agent(
        "https://publisher.example/article"
    ) is None


def test_specific_bot_detection_and_no_fake_retry_message(
    monkeypatch, capsys, tmp_path
):
    assert paper_parser._is_bot_challenge("Please verify you are human")
    assert paper_parser._is_bot_challenge('<script src="/cdn-cgi/challenge-platform/x">')
    assert not paper_parser._is_bot_challenge(
        "We verify robot-assisted phenotyping measurements in this study."
    )

    class Response:
        status = 200

        @staticmethod
        def header_value(name):
            return "text/html"

    class Page:
        url = "https://publisher.example/article"

        def set_default_timeout(self, timeout):
            pass

        def goto(self, *args, **kwargs):
            return Response()

        def wait_for_timeout(self, timeout):
            pass

        @staticmethod
        def content():
            return "<title>Verify you are human</title>"

    class Context:
        def new_page(self):
            return Page()

    class Browser:
        def new_context(self, **kwargs):
            return Context()

        def close(self):
            pass

    class Playwright:
        chromium = types.SimpleNamespace(launch=lambda **kwargs: Browser())

    class Manager:
        def __enter__(self):
            return Playwright()

        def __exit__(self, *args):
            pass

    fake_module = types.SimpleNamespace(sync_playwright=lambda: Manager())
    monkeypatch.setitem(sys.modules, "playwright.sync_api", fake_module)
    monkeypatch.setattr(paper_parser, "_BROWSER_EXECUTABLE", "/fixture/chrome")
    monkeypatch.setattr(paper_parser, "_BROWSER_SUPPORTS_HEADED", False)
    monkeypatch.setattr(paper_parser, "_validate_public_url", lambda value: value)
    monkeypatch.setattr(paper_parser, "_browser_security_args", lambda urls: [])
    monkeypatch.setattr(paper_parser, "_install_safe_playwright_route", lambda *a: None)
    monkeypatch.setattr(paper_parser, "_dismiss_cookie_banner_playwright", lambda p: None)
    monkeypatch.setattr(paper_parser, "_apply_stealth", None)
    monkeypatch.setattr(
        paper_parser, "_download_with_browser_cookies", lambda *a, **k: (False, None)
    )

    result = paper_parser._download_with_playwright(
        "https://publisher.example/article",
        str(tmp_path / "paper.pdf"),
        "fixture",
        headed_fallback=True,
    )
    assert result == (False, "detected")
    assert "Retrying" not in capsys.readouterr().out


@pytest.mark.parametrize("status_code", [404, 410, 429])
def test_permanent_and_rate_limit_responses_do_not_escalate(
    status_code, monkeypatch, tmp_path
):
    paper_parser._download_state.attempted_urls = set()
    escalations = []
    monkeypatch.setattr(
        paper_parser,
        "_download_with_headers",
        lambda *a, **k: (False, f"HTTP {status_code}"),
    )
    monkeypatch.setattr(
        paper_parser,
        "_download_with_playwright",
        lambda *a, **k: escalations.append("browser") or (False, None),
    )
    monkeypatch.setattr(
        paper_parser,
        "_download_with_scraperapi",
        lambda *a, **k: escalations.append("proxy") or (False, None),
    )
    monkeypatch.setattr(
        paper_parser,
        "_download_with_firecrawl",
        lambda *a, **k: escalations.append("firecrawl") or (False, None),
    )
    assert paper_parser._download_from_url_candidates(
        ["https://publisher.example/article"],
        str(tmp_path / "paper.pdf"),
        "fixture",
        trusted_pdf_candidates=True,
    ) == (False, None)
    assert escalations == []


def test_header_profiles_stop_after_404_or_429(monkeypatch, tmp_path):
    class Response:
        headers = {}
        url = "https://publisher.example/paper.pdf"

        def __init__(self, status):
            self.status_code = status

        def close(self):
            pass

    monkeypatch.setattr(paper_parser, "_validate_public_url", lambda value: value)
    for status in (404, 410, 429):
        calls = []
        monkeypatch.setattr(
            paper_parser,
            "_safe_get",
            lambda *a, _status=status, **k: calls.append(k.get("headers"))
            or Response(_status),
        )
        assert paper_parser._download_with_headers(
            "https://publisher.example/paper.pdf",
            str(tmp_path / f"{status}.pdf"),
            "fixture",
        ) == (False, f"HTTP {status}")
        assert len(calls) == 1


def test_browser_global_concurrency_and_navigation_bounds(monkeypatch, tmp_path):
    lock = threading.Lock()
    active = 0
    maximum = 0
    navigation = []

    class Response:
        status = 410

    class Page:
        url = "https://publisher.example/article"

        def set_default_timeout(self, timeout):
            navigation.append(("default", timeout))

        def goto(self, url, *, wait_until, timeout):
            navigation.append((wait_until, timeout))
            time.sleep(0.04)
            return Response()

    class Context:
        def new_page(self):
            return Page()

    class Browser:
        def __init__(self):
            nonlocal active, maximum
            with lock:
                active += 1
                maximum = max(maximum, active)

        def new_context(self, **kwargs):
            return Context()

        def close(self):
            nonlocal active
            with lock:
                active -= 1

    class Playwright:
        chromium = types.SimpleNamespace(launch=lambda **kwargs: Browser())

    class Manager:
        def __enter__(self):
            return Playwright()

        def __exit__(self, *args):
            pass

    monkeypatch.setitem(
        sys.modules,
        "playwright.sync_api",
        types.SimpleNamespace(sync_playwright=lambda: Manager()),
    )
    monkeypatch.setattr(paper_parser, "_BROWSER_EXECUTABLE", "/fixture/chrome")
    monkeypatch.setattr(paper_parser, "_BROWSER_SEMAPHORE", threading.BoundedSemaphore(2))
    monkeypatch.setattr(paper_parser, "_BROWSER_TIMEOUT_MS", 1234)
    monkeypatch.setattr(paper_parser, "_validate_public_url", lambda value: value)
    monkeypatch.setattr(paper_parser, "_browser_security_args", lambda urls: [])
    monkeypatch.setattr(paper_parser, "_install_safe_playwright_route", lambda *a: None)
    monkeypatch.setattr(paper_parser, "_apply_stealth", None)

    def invoke(index):
        paper_parser._download_state.cancel_event = None
        return paper_parser._download_with_playwright(
            f"https://publisher.example/article?item={index}",
            str(tmp_path / f"{index}.pdf"),
            "fixture",
            timeout=999999,
            headed_fallback=False,
        )

    with ThreadPoolExecutor(max_workers=6) as executor:
        results = list(executor.map(invoke, range(6)))
    assert all(result == (False, "HTTP 410") for result in results)
    assert maximum == 2
    assert all(
        wait_until == "domcontentloaded" and timeout <= 1234
        for wait_until, timeout in navigation
        if wait_until != "default"
    )


def test_tinyfish_requires_matching_clean_title(monkeypatch, tmp_path):
    query_seen = []
    fake = types.ModuleType("tinyfish_adapter")

    def search(query):
        query_seen.append(query)
        return [
            {
                "title": "Completely unrelated soil microbiome survey",
                "pdf_url": "https://repo.example/wrong.pdf",
            },
            {
                "title": "CRISPR editing in wheat for drought tolerance",
                "pdf_url": "https://repo.example/right.pdf",
            },
        ]

    fake.search_research_papers = search
    monkeypatch.setitem(sys.modules, "tinyfish_adapter", fake)
    seen = []
    monkeypatch.setattr(
        paper_parser,
        "_download_from_url_candidates",
        lambda urls, *a, **k: (seen.extend(urls) or True, "TinyFish Search"),
    )
    assert paper_parser.fetch_pdf_via_tinyfish_search(
        "**CRISPR editing** in <i>wheat</i> for drought tolerance",
        str(tmp_path / "paper.pdf"),
    ) == (True, "TinyFish Search")
    assert query_seen == ["CRISPR editing in wheat for drought tolerance"]
    assert seen == ["https://repo.example/right.pdf"]


def test_title_cleaning_applies_to_parsing_queries_and_filenames(tmp_path):
    source = tmp_path / "papers.md"
    source.write_text(
        "## **Genome [editing](https://example.test) in <i>wheat</i>**\n\n"
        "**Title**: <b>Genome editing</b> in _wheat_\n"
        "**Authors**: Example Author\n**Year**: 2024\n",
        encoding="utf-8",
    )
    entry = paper_parser.parse_md_entries(str(source))[0]
    assert entry["title"] == "Genome editing in wheat"
    assert paper_parser._clean_title(
        "### **Genome [editing](https://example.test) in <i>wheat</i>**"
    ) == "Genome editing in wheat"
    filename = paper_parser._build_pdf_filename(entry)
    assert "Genome_editing_in_wheat" in filename
    assert "https" not in filename and "b_" not in filename


def test_title_resolved_doi_persists_and_reuses_without_rekeying(
    tmp_path, monkeypatch
):
    source = tmp_path / "papers.md"
    output = tmp_path / "pdfs"
    _write_papers(source, ["Title resolved paper"])
    monkeypatch.setenv("PAPER_AGENT_UNAVAILABLE_RETRY_DAYS", "0")

    def first_attempt(entry, output_path):
        entry["_resolved_doi"] = "10.1000/resolved"
        return False, "No legal/open-access PDF found"

    monkeypatch.setattr(paper_parser, "download_pdf", first_attempt)
    first = paper_parser.run_download(str(source), str(output), max_workers=1)
    assert first["status"] == "partial"
    manifest_path = output / "download_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert set(manifest["papers"]) == {"title:titleresolvedpaper"}
    assert manifest["papers"]["title:titleresolvedpaper"]["resolved_doi"] == (
        "10.1000/resolved"
    )

    reused = []

    def second_attempt(entry, output_path):
        reused.append((entry.get("doi"), entry.get("_resolved_doi")))
        Path(output_path).write_bytes(_pdf_bytes())
        return True, "fixture"

    monkeypatch.setattr(paper_parser, "download_pdf", second_attempt)
    second = paper_parser.run_download(str(source), str(output), max_workers=1)
    assert second["downloaded"] == 1
    assert reused == [(None, "10.1000/resolved")]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert set(manifest["papers"]) == {"title:titleresolvedpaper"}


def test_current_policy_ttl_and_future_timestamp_handling(tmp_path, monkeypatch):
    source = tmp_path / "papers.md"
    output = tmp_path / "pdfs"
    output.mkdir()
    _write_papers(source, ["Future timestamp paper"])
    manifest_path = output / "download_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "version": 2,
                "papers": {
                    "title:futuretimestamppaper": {
                        "status": "unavailable",
                        "resolver_policy_version": paper_parser.RESOLVER_POLICY_VERSION,
                        "updated_at": int(time.time()) + 86400,
                        "attempt_count": 1,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("PAPER_AGENT_UNAVAILABLE_RETRY_DAYS", "30")
    calls = []

    def retry(entry, output_path):
        calls.append(entry["title"])
        return False, "No legal/open-access PDF found"

    monkeypatch.setattr(paper_parser, "download_pdf", retry)
    result = paper_parser.run_download(str(source), str(output), max_workers=1)
    assert result["scheduled"] == 1
    assert calls == ["Future timestamp paper"]
    record = json.loads(manifest_path.read_text(encoding="utf-8"))["papers"][
        "title:futuretimestamppaper"
    ]
    assert record["resolver_policy_version"] == paper_parser.RESOLVER_POLICY_VERSION
    assert record["attempt_count"] == 2


def test_running_incremental_interrupted_report_cancels_queue_and_resumes(
    tmp_path, monkeypatch
):
    source = tmp_path / "papers.md"
    output = tmp_path / "pdfs"
    _write_papers(source, ["Paper one", "Paper two", "Paper three"])
    monkeypatch.setattr(paper_parser, "_CANCEL_GRACE_SECONDS", 2)
    report_statuses = []
    real_atomic_write = paper_parser._atomic_write_json

    def tracked_write(path, payload):
        if Path(path).name == "download_report.json":
            report_statuses.append((payload["status"], payload["completed"]))
        return real_atomic_write(path, payload)

    monkeypatch.setattr(paper_parser, "_atomic_write_json", tracked_write)

    def cancellable_download(entry, output_path):
        if entry["title"] == "Paper one":
            Path(output_path).write_bytes(_pdf_bytes())
            return True, "first-fixture"
        while True:
            paper_parser._raise_if_cancelled()
            time.sleep(0.005)

    monkeypatch.setattr(paper_parser, "download_pdf", cancellable_download)
    real_wait = paper_parser.concurrent.futures.wait
    wait_calls = 0

    def interrupt_after_first(futures, *args, **kwargs):
        nonlocal wait_calls
        wait_calls += 1
        if wait_calls == 2:
            raise KeyboardInterrupt()
        return real_wait(futures, *args, **kwargs)

    monkeypatch.setattr(
        paper_parser.concurrent.futures, "wait", interrupt_after_first
    )
    with pytest.raises(paper_parser.DownloadInterrupted) as raised:
        paper_parser.run_download(str(source), str(output), max_workers=1)

    report = raised.value.report
    assert report["status"] == "interrupted"
    assert report["completed"] == 1
    assert report["downloaded"] == 1
    assert report["cancelled"] >= 1
    assert report["pending"] == 0
    assert report_statuses[0] == ("running", 0)
    assert ("running", 1) in report_statuses
    assert report_statuses[-1] == ("interrupted", 1)
    on_disk_report = json.loads(
        (tmp_path / "download_report.json").read_text(encoding="utf-8")
    )
    assert on_disk_report["status"] == "interrupted"
    manifest = json.loads(
        (output / "download_manifest.json").read_text(encoding="utf-8")
    )
    assert set(manifest["papers"]) == {"title:paperone"}
    assert Path(paper_parser.config.SOURCE_TITLES_WORKBOOK).is_file()

    monkeypatch.setattr(paper_parser.concurrent.futures, "wait", real_wait)

    def resume_download(entry, output_path):
        Path(output_path).write_bytes(_pdf_bytes() + entry["title"].encode())
        return True, "resume-fixture"

    monkeypatch.setattr(paper_parser, "download_pdf", resume_download)
    resumed = paper_parser.run_download(str(source), str(output), max_workers=1)
    assert resumed["downloaded"] == 2
    assert resumed["already"] == 1
    manifest = json.loads(
        (output / "download_manifest.json").read_text(encoding="utf-8")
    )
    assert set(manifest["papers"]) == {
        "title:paperone",
        "title:papertwo",
        "title:paperthree",
    }


def test_stale_transaction_parts_are_cleaned_before_workers(tmp_path, monkeypatch):
    source = tmp_path / "papers.md"
    output = tmp_path / "pdfs"
    stale_dir = output / ".paper_agent_tmp"
    stale_dir.mkdir(parents=True)
    stale = stale_dir / "abandoned.part"
    stale.write_bytes(b"stale")
    _write_papers(source, ["Cleanup paper"])
    observed = []

    def download(entry, output_path):
        observed.append(stale.exists())
        Path(output_path).write_bytes(_pdf_bytes())
        return True, "fixture"

    monkeypatch.setattr(paper_parser, "download_pdf", download)
    result = paper_parser.run_download(str(source), str(output), max_workers=1)
    assert result["downloaded"] == 1
    assert observed == [False]
    assert not stale.exists()


def test_download_remaining_defaults_main_guard_and_heartbeat(monkeypatch, tmp_path):
    wrapper_path = ROOT / "download_remaining.py"
    namespace = runpy.run_path(str(wrapper_path))
    assert namespace["ROOT"] == ROOT
    assert callable(namespace["main"])

    for name in namespace["_FREE_ONLY_FLAGS"]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("RETRY_UNAVAILABLE", raising=False)
    monkeypatch.delenv("PAPER_AGENT_UNAVAILABLE_RETRY_DAYS", raising=False)
    monkeypatch.delenv("DOWNLOAD_WORKERS", raising=False)
    assert namespace["_configure_free_only"]() is False
    assert namespace["_worker_count"]() == 4
    assert os.environ["PAPER_AGENT_UNAVAILABLE_RETRY_DAYS"] == "30"
    assert all(os.environ[name] == "0" for name in namespace["_FREE_ONLY_FLAGS"])

    monkeypatch.setenv("RETRY_UNAVAILABLE", "1")
    assert namespace["_configure_free_only"]() is True
    assert os.environ["PAPER_AGENT_UNAVAILABLE_RETRY_DAYS"] == "0"

    messages = []
    stop, thread = namespace["_start_heartbeat"](
        "fixture", tmp_path, messages.append, interval_seconds=0.01
    )
    time.sleep(0.025)
    stop.set()
    thread.join(timeout=1)
    assert not thread.is_alive()
    assert messages

    source = wrapper_path.read_text(encoding="utf-8")
    assert 'if __name__ == "__main__"' in source
    assert "raise SystemExit(main())" in source
    assert "if interrupted:" in source
    assert "return 1 if failed else 0" in source
    assert "heartbeat.join" in source

    vpc_source = (ROOT / "run_vpc.py").read_text(encoding="utf-8")
    for flag in (
        "PAPER_AGENT_SCRAPERAPI_ENABLED",
        "PAPER_AGENT_BRIGHTDATA_ENABLED",
        "PAPER_AGENT_OPENALEX_CONTENT_ENABLED",
    ):
        assert flag in vpc_source
    assert 'os.environ.get("RETRY_UNAVAILABLE", "0") == "1"' in vpc_source
    assert 'os.environ.get("DOWNLOAD_WORKERS", "4")' in vpc_source


def test_doi_direct_honors_brightdata_breaker_and_429_is_terminal(
    monkeypatch, tmp_path
):
    class Response:
        text = ""
        url = "https://doi.org/10.1000/terminal"

        def __init__(self, status):
            self.status_code = status

        def close(self):
            pass

    paid_calls = []
    monkeypatch.setattr(paper_parser, "_validate_public_url", lambda value: value)
    monkeypatch.setattr(paper_parser, "_safe_get", lambda *a, **k: Response(429))
    monkeypatch.setattr(paper_parser, "_FIRECRAWL_ENABLED", True)
    monkeypatch.setattr(
        paper_parser,
        "_fetch_landing_html_with_firecrawl",
        lambda *a, **k: paid_calls.append("firecrawl") or (None, None),
    )
    monkeypatch.setattr(paper_parser, "_SCRAPERAPI_ENABLED", True)
    monkeypatch.setattr(paper_parser, "_BRIGHTDATA_ENABLED", True)
    monkeypatch.setattr(paper_parser._BRIGHTDATA_BREAKER, "_open", True)
    monkeypatch.setattr(
        paper_parser.req_lib,
        "get",
        lambda *a, **k: paid_calls.append("proxy") or Response(200),
    )
    monkeypatch.setattr(
        paper_parser,
        "_download_with_playwright",
        lambda *a, **k: paid_calls.append("browser") or (False, None),
    )
    assert paper_parser.fetch_pdf_from_doi_direct(
        "10.1000/terminal", str(tmp_path / "paper.pdf")
    ) == (False, "DOI landing page HTTP 429")
    assert paid_calls == []

    monkeypatch.setattr(paper_parser, "_safe_get", lambda *a, **k: Response(403))
    monkeypatch.setattr(paper_parser, "_FIRECRAWL_ENABLED", False)
    monkeypatch.setattr(paper_parser, "_SCRAPERAPI_ENABLED", False)
    monkeypatch.setattr(paper_parser, "_BROWSER_EXECUTABLE", None)
    assert paper_parser.fetch_pdf_from_doi_direct(
        "10.1000/terminal", str(tmp_path / "breaker.pdf")
    )[0] is False
    assert paid_calls == []
    monkeypatch.setattr(paper_parser._BRIGHTDATA_BREAKER, "_open", False)


def test_candidate_cap_and_cross_provider_dedup(monkeypatch, tmp_path):
    monkeypatch.setattr(paper_parser, "_MAX_URL_CANDIDATES", 2)
    paper_parser._download_state.candidate_tracking_active = True
    paper_parser._download_state.attempted_urls = set()
    direct_calls = []
    monkeypatch.setattr(
        paper_parser,
        "_download_with_headers",
        lambda url, *a, **k: direct_calls.append(url) or (False, "HTTP 403"),
    )
    monkeypatch.setattr(
        paper_parser, "_download_with_playwright", lambda *a, **k: (False, None)
    )
    monkeypatch.setattr(
        paper_parser, "_download_with_scraperapi", lambda *a, **k: (False, None)
    )
    monkeypatch.setattr(
        paper_parser, "_download_with_firecrawl", lambda *a, **k: (False, None)
    )
    candidates = [
        "https://repo.example/a.pdf#fragment",
        "https://repo.example/a.pdf",
        "https://repo.example/b.pdf",
        "https://repo.example/c.pdf",
    ]
    paper_parser._download_from_url_candidates(
        candidates,
        str(tmp_path / "first.pdf"),
        "provider-one",
        trusted_pdf_candidates=True,
    )
    paper_parser._download_from_url_candidates(
        ["https://repo.example/a.pdf", "https://repo.example/b.pdf"],
        str(tmp_path / "second.pdf"),
        "provider-two",
        trusted_pdf_candidates=True,
    )
    assert direct_calls == [
        "https://repo.example/a.pdf#fragment",
        "https://repo.example/b.pdf",
    ]


def test_old_resolver_policy_unavailable_retries_once_then_honors_ttl(
    tmp_path, monkeypatch
):
    source = tmp_path / "papers.md"
    output = tmp_path / "pdfs"
    output.mkdir()
    _write_papers(source, ["Policy migration paper"])
    manifest_path = output / "download_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "version": 2,
                "papers": {
                    "title:policymigrationpaper": {
                        "status": "unavailable",
                        "resolver_policy_version": paper_parser.RESOLVER_POLICY_VERSION - 1,
                        "updated_at": int(time.time()),
                        "attempt_count": 4,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("PAPER_AGENT_UNAVAILABLE_RETRY_DAYS", "30")
    calls = []
    monkeypatch.setattr(
        paper_parser,
        "download_pdf",
        lambda entry, output_path: (
            calls.append(entry["title"]) or False,
            "No legal/open-access PDF found",
        ),
    )
    first = paper_parser.run_download(str(source), str(output), max_workers=1)
    assert first["scheduled"] == 1
    assert calls == ["Policy migration paper"]
    current = json.loads(manifest_path.read_text(encoding="utf-8"))["papers"][
        "title:policymigrationpaper"
    ]
    assert current["resolver_policy_version"] == paper_parser.RESOLVER_POLICY_VERSION
    assert current["attempt_count"] == 5

    monkeypatch.setattr(
        paper_parser,
        "download_pdf",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("current-policy unavailable record retried inside TTL")
        ),
    )
    second = paper_parser.run_download(str(source), str(output), max_workers=1)
    assert second["scheduled"] == 0
    assert second["unavailable"] == 1
