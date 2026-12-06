import importlib.util
import os
import shutil
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest

import parser as paper_parser


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _reset_parser_thread_state():
    previous_active = getattr(
        paper_parser._download_state, "candidate_tracking_active", False
    )
    previous_attempted = getattr(paper_parser._download_state, "attempted_urls", None)
    previous_cancel = getattr(paper_parser._download_state, "cancel_event", None)
    paper_parser._download_state.candidate_tracking_active = False
    paper_parser._download_state.attempted_urls = set()
    paper_parser._download_state.cancel_event = None
    yield
    paper_parser._download_state.candidate_tracking_active = previous_active
    paper_parser._download_state.attempted_urls = (
        previous_attempted if previous_attempted is not None else set()
    )
    paper_parser._download_state.cancel_event = previous_cancel


def _load_script_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _set_serpapi_ready(monkeypatch):
    monkeypatch.setattr(paper_parser, "_SERPAPI_ENABLED", True)
    monkeypatch.setattr(paper_parser._SERPAPI_BREAKER, "_open", False)
    monkeypatch.setattr(paper_parser._SERPAPI_BREAKER, "_fails", 0)
    monkeypatch.setattr(paper_parser, "_serpapi_keys", lambda: ["fixture-key"])


def test_biorxiv_uses_shared_claims_and_global_candidate_cap(monkeypatch, tmp_path):
    metadata_url = (
        "https://www.biorxiv.org/content/10.1101/2024.01.02.123456v5.full.pdf"
    )
    opaque_pdf = "https://files.example/preprint?id=main"
    api_timeouts = []

    class Response:
        status_code = 200

        @staticmethod
        def json():
            return {
                "collection": [
                    {
                        "server": "biorxiv",
                        "version": "5",
                        "pdf": opaque_pdf,
                    }
                ]
            }

        @staticmethod
        def close():
            pass

    monkeypatch.setattr(
        paper_parser.req_lib,
        "get",
        lambda *args, **kwargs: (
            api_timeouts.append(kwargs["timeout"]) or Response()
        ),
    )
    monkeypatch.setattr(paper_parser, "_MAX_URL_CANDIDATES", 2)
    paper_parser._download_state.candidate_tracking_active = True
    paper_parser._download_state.attempted_urls = {
        paper_parser._candidate_url_identity(metadata_url)
    }
    direct_calls = []
    monkeypatch.setattr(
        paper_parser,
        "_download_with_headers",
        lambda url, *args, **kwargs: (
            direct_calls.append(url) or False,
            "HTTP 404",
        ),
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("terminal/direct candidate unexpectedly escalated")

    monkeypatch.setattr(paper_parser, "_download_with_playwright", forbidden)
    monkeypatch.setattr(paper_parser, "_download_with_scraperapi", forbidden)
    monkeypatch.setattr(paper_parser, "_download_with_firecrawl", forbidden)

    result = paper_parser.fetch_pdf_from_biorxiv(
        "10.1101/2024.01.02.123456", str(tmp_path / "paper.pdf")
    )

    assert result == (False, None)
    assert direct_calls == [opaque_pdf]
    assert len(paper_parser._download_state.attempted_urls) == 2
    assert api_timeouts and api_timeouts[0] <= 10


class _SerpResponse:
    status_code = 200

    def __init__(self, results):
        self._results = results

    def json(self):
        return {"organic_results": self._results}

    @staticmethod
    def close():
        pass


def test_google_pdf_search_skips_unrelated_then_dispatches_matching_result(
    monkeypatch, tmp_path
):
    requested = "CRISPR editing in wheat for durable drought tolerance"
    wrong = "https://repo.example/wrong.pdf"
    right = "https://repo.example/right.pdf"
    organic = [
        {"title": "Unrelated soil metagenome survey", "link": wrong},
        {"title": f"[PDF] <b>{requested}</b>", "link": right},
    ]
    _set_serpapi_ready(monkeypatch)
    monkeypatch.setattr(
        paper_parser.req_lib, "get", lambda *args, **kwargs: _SerpResponse(organic)
    )
    dispatched = []

    def dispatch(urls, *args, **kwargs):
        dispatched.extend(urls)
        return True, "Google PDF Search"

    monkeypatch.setattr(paper_parser, "_download_from_url_candidates", dispatch)

    assert paper_parser.fetch_pdf_via_google_pdf_search(
        requested, str(tmp_path / "paper.pdf")
    ) == (True, "Google PDF Search")
    assert dispatched == [right]
    assert wrong not in dispatched


def test_google_pdf_search_never_dispatches_unrelated_results(monkeypatch, tmp_path):
    _set_serpapi_ready(monkeypatch)
    monkeypatch.setattr(
        paper_parser.req_lib,
        "get",
        lambda *args, **kwargs: _SerpResponse(
            [
                {
                    "title": "Unrelated soil metagenome survey",
                    "link": "https://repo.example/wrong.pdf",
                }
            ]
        ),
    )
    monkeypatch.setattr(
        paper_parser,
        "_download_from_url_candidates",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("unverified result reached downloader")
        ),
    )

    assert paper_parser.fetch_pdf_from_researchgate(
        "CRISPR editing in wheat for durable drought tolerance",
        str(tmp_path / "paper.pdf"),
    ) == (False, None)


def _install_fake_scholar(monkeypatch, organic_results):
    class GoogleSearch:
        def __init__(self, params):
            self.params = params

        def get_dict(self):
            return {"organic_results": organic_results}

    module = types.ModuleType("serpapi")
    module.GoogleSearch = GoogleSearch
    monkeypatch.setitem(sys.modules, "serpapi", module)


def test_google_scholar_iterates_to_matching_result_and_dispatches_only_it(
    monkeypatch, tmp_path
):
    requested = "CRISPR editing in wheat for durable drought tolerance"
    wrong = "https://repo.example/wrong.pdf"
    right = "https://repo.example/right.pdf"
    _set_serpapi_ready(monkeypatch)
    _install_fake_scholar(
        monkeypatch,
        [
            {
                "title": "Unrelated soil metagenome survey",
                "resources": [{"title": "PDF", "link": wrong}],
                "link": wrong,
            },
            {
                "title": f"[PDF] <i>{requested}</i>",
                "resources": [{"title": "PDF", "link": right}],
                "link": "https://scholar.google.com/internal",
            },
        ],
    )
    dispatched = []

    def dispatch(urls, *args, **kwargs):
        dispatched.extend(urls)
        return True, "Google Scholar"

    monkeypatch.setattr(paper_parser, "_download_from_url_candidates", dispatch)

    assert paper_parser.fetch_pdf_from_google_scholar(
        requested, "Example, Author", str(tmp_path / "paper.pdf")
    ) == (True, "Google Scholar")
    assert dispatched == [right]
    assert wrong not in dispatched


def test_google_scholar_never_dispatches_unrelated_results(monkeypatch, tmp_path):
    _set_serpapi_ready(monkeypatch)
    _install_fake_scholar(
        monkeypatch,
        [
            {
                "title": "Unrelated soil metagenome survey",
                "resources": [
                    {"title": "PDF", "link": "https://repo.example/wrong.pdf"}
                ],
            }
        ],
    )
    monkeypatch.setattr(
        paper_parser,
        "_download_from_url_candidates",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("unverified Scholar result reached downloader")
        ),
    )

    ok, reason = paper_parser.fetch_pdf_from_google_scholar(
        "CRISPR editing in wheat for durable drought tolerance",
        output_path=str(tmp_path / "paper.pdf"),
    )
    assert ok is False
    assert "title-verified" in reason


@pytest.mark.parametrize("status_code", [404, 410, 429])
def test_doi_direct_initial_terminal_status_never_escalates(
    status_code, monkeypatch, tmp_path
):
    class Response:
        text = ""
        url = "https://doi.org/10.1000/terminal"

        def __init__(self, status):
            self.status_code = status

        @staticmethod
        def close():
            pass

    escalations = []
    monkeypatch.setattr(paper_parser, "_validate_public_url", lambda value: value)
    monkeypatch.setattr(
        paper_parser, "_safe_get", lambda *args, **kwargs: Response(status_code)
    )
    monkeypatch.setattr(paper_parser, "_FIRECRAWL_ENABLED", True)
    monkeypatch.setattr(paper_parser, "_SCRAPERAPI_ENABLED", True)
    monkeypatch.setattr(paper_parser, "_BRIGHTDATA_ENABLED", True)
    monkeypatch.setattr(paper_parser, "NODRIVER_AVAILABLE", True)
    monkeypatch.setattr(paper_parser, "_BROWSER_EXECUTABLE", "/fixture/chrome")
    monkeypatch.setattr(
        paper_parser,
        "_fetch_landing_html_with_firecrawl",
        lambda *args, **kwargs: escalations.append("firecrawl") or (None, None),
    )
    monkeypatch.setattr(
        paper_parser,
        "_get_cookies_with_nodriver",
        lambda *args, **kwargs: escalations.append("browser") or [],
    )
    monkeypatch.setattr(
        paper_parser.req_lib,
        "get",
        lambda *args, **kwargs: escalations.append("paid-proxy") or Response(200),
    )

    assert paper_parser.fetch_pdf_from_doi_direct(
        "10.1000/terminal", str(tmp_path / "paper.pdf")
    ) == (False, f"DOI landing page HTTP {status_code}")
    assert escalations == []


def _prepare_download_remaining(tmp_path, monkeypatch, behavior):
    module = _load_script_module(
        ROOT / "download_remaining.py", f"download_remaining_test_{id(behavior)}"
    )
    module.ROOT = tmp_path
    module.THEMES = ["01_fixture"]
    monkeypatch.setattr(
        module,
        "_load_curated_queries",
        lambda: {"01_fixture": "Curated fixture query"},
    )
    ranked = (
        tmp_path
        / "pipeline_output"
        / "crispr_wheat"
        / "01_fixture"
        / "hybrid_final_to_download.md"
    )
    ranked.parent.mkdir(parents=True)
    ranked.write_text("## Fixture paper\n", encoding="utf-8")
    messages = []

    def run_download(*args, **kwargs):
        if isinstance(behavior, BaseException):
            raise behavior
        if isinstance(behavior, type) and issubclass(behavior, Exception):
            raise behavior("fixture failure")
        return behavior

    fake_parser = types.SimpleNamespace(
        _safe_print=lambda *args, **kwargs: messages.append(" ".join(map(str, args))),
        run_download=run_download,
        write_papers_to_markdown=lambda papers, path: Path(path).write_text(
            "## Validated fixture\n", encoding="utf-8"
        ),
    )
    fake_precision = types.SimpleNamespace(
        load_approved_hybrid_decisions=lambda path, **kwargs: (
            [{"title": "Fixture paper"}], None, 80
        )
    )
    fake_config = types.SimpleNamespace(
        SHARED_PDF_DIR=str(tmp_path / "pdfs"),
        FILTERING_MODEL="fixture-model",
    )
    fake_wiki_bridge = types.SimpleNamespace(
        downloaded_pdf_paths=lambda entries, manifests: [],
        ingest_pdfs=lambda *args, **kwargs: 0,
    )
    module._fake_wiki_bridge = fake_wiki_bridge
    monkeypatch.setitem(sys.modules, "parser", fake_parser)
    monkeypatch.setitem(sys.modules, "config", fake_config)
    monkeypatch.setitem(sys.modules, "hybrid_precision", fake_precision)
    monkeypatch.setitem(sys.modules, "wiki_bridge", fake_wiki_bridge)
    for flag in module._FREE_ONLY_FLAGS:
        monkeypatch.setenv(flag, "fixture")
    monkeypatch.setenv("PAPER_AGENT_UNAVAILABLE_RETRY_DAYS", "30")
    monkeypatch.delenv("DOWNLOAD_ONLY", raising=False)
    monkeypatch.delenv("FINAL_THRESHOLD", raising=False)
    monkeypatch.delenv("RETRY_UNAVAILABLE", raising=False)
    return module, messages


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (
            {
                "status": "partial",
                "downloaded": 1,
                "unavailable": 2,
                "errors": 0,
            },
            0,
        ),
        (
            {
                "status": "error",
                "downloaded": 0,
                "unavailable": 0,
                "errors": 1,
            },
            1,
        ),
        (None, 1),
        ({"status": "partial"}, 1),
        (RuntimeError, 1),
    ],
)
def test_download_remaining_main_exit_contract(
    result, expected, tmp_path, monkeypatch
):
    module, messages = _prepare_download_remaining(
        tmp_path, monkeypatch, result
    )
    assert module.main() == expected
    assert any("SUMMARY" in message for message in messages)


def test_download_remaining_main_captures_interrupted_report(
    tmp_path, monkeypatch
):
    interrupted = KeyboardInterrupt()
    interrupted.report = {
        "status": "interrupted",
        "downloaded": 2,
        "unavailable": 1,
        "errors": 0,
        "pending": 3,
        "cancelled": 4,
    }
    module, messages = _prepare_download_remaining(
        tmp_path, monkeypatch, interrupted
    )
    assert module.main() == 130
    output = "\n".join(messages)
    assert "pending=3" in output
    assert "Total newly downloaded: 2" in output
    assert "SUMMARY" in output


def test_download_remaining_ingests_by_default_and_allows_download_only(
    tmp_path, monkeypatch
):
    result = {
        "status": "complete", "downloaded": 1, "unavailable": 0, "errors": 0,
        "manifest": str(tmp_path / "manifest.json"),
    }
    module, messages = _prepare_download_remaining(tmp_path, monkeypatch, result)
    calls = []
    module._fake_wiki_bridge.downloaded_pdf_paths = (
        lambda entries, manifests: [tmp_path / "fixture.pdf"]
    )
    module._fake_wiki_bridge.ingest_pdfs = (
        lambda *args, **kwargs: calls.append((args, kwargs)) or 0
    )

    assert module.main() == 0
    assert len(calls) == 1
    assert any("Ingesting 1 downloaded PDF" in message for message in messages)

    calls.clear()
    module, messages = _prepare_download_remaining(
        tmp_path / "download-only", monkeypatch, result
    )
    module._fake_wiki_bridge.downloaded_pdf_paths = (
        lambda entries, manifests: [tmp_path / "fixture.pdf"]
    )
    module._fake_wiki_bridge.ingest_pdfs = (
        lambda *args, **kwargs: calls.append((args, kwargs)) or 0
    )
    monkeypatch.setenv("DOWNLOAD_ONLY", "1")

    assert module.main() == 0
    assert calls == []
    assert any("Download-only selected" in message for message in messages)

    module, messages = _prepare_download_remaining(
        tmp_path / "ingest-failure", monkeypatch, result
    )
    module._fake_wiki_bridge.downloaded_pdf_paths = (
        lambda entries, manifests: [tmp_path / "fixture.pdf"]
    )
    module._fake_wiki_bridge.ingest_pdfs = lambda *args, **kwargs: 7
    assert module.main() == 1
    assert any("Research Wiki ingestion failed" in message for message in messages)


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("partial", 0),
        ("errors", 1),
        ("none", 1),
        ("exception", 1),
        ("interrupt", 130),
    ],
)
def test_download_remaining_executable_exit_codes(mode, expected, tmp_path):
    script = tmp_path / "download_remaining.py"
    shutil.copy2(ROOT / "download_remaining.py", script)
    src = tmp_path / "src"
    src.mkdir()
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy2(
        ROOT / "scripts" / "run_crispr_wheat_searches.sh",
        scripts / "run_crispr_wheat_searches.sh",
    )
    (src / "config.py").write_text(
        f"SHARED_PDF_DIR = {str(tmp_path / 'pdfs')!r}\n"
        "FILTERING_MODEL = 'fixture-model'\n", encoding="utf-8"
    )
    (src / "parser.py").write_text(
        """import os

def _safe_print(*args, **kwargs):
    print(*args, **kwargs)

def write_papers_to_markdown(papers, path):
    open(path, 'w', encoding='utf-8').write('## Validated fixture\\n')

def run_download(*args, **kwargs):
    mode = os.environ.get('FIXTURE_MODE')
    if mode == 'none':
        return None
    if mode == 'exception':
        raise RuntimeError('fixture')
    if mode == 'interrupt':
        exc = KeyboardInterrupt()
        exc.report = {'status': 'interrupted', 'downloaded': 1,
                      'unavailable': 0, 'errors': 0,
                      'pending': 2, 'cancelled': 1}
        raise exc
    if mode == 'errors':
        return {'status': 'error', 'downloaded': 0,
                'unavailable': 0, 'errors': 1}
    return {'status': 'partial', 'downloaded': 1,
            'unavailable': 2, 'errors': 0}
""",
        encoding="utf-8",
    )
    (src / "hybrid_precision.py").write_text(
        "def load_approved_hybrid_decisions(path, **kwargs):\n"
        "    return ([{'title': 'Fixture paper'}], None, 80)\n",
        encoding="utf-8",
    )
    (src / "wiki_bridge.py").write_text(
        "def downloaded_pdf_paths(entries, manifests):\n"
        "    return []\n"
        "def ingest_pdfs(*args, **kwargs):\n"
        "    return 0\n",
        encoding="utf-8",
    )
    ranked = (
        tmp_path
        / "pipeline_output"
        / "crispr_wheat"
        / "01_landscape"
        / "hybrid_final_to_download.md"
    )
    ranked.parent.mkdir(parents=True)
    ranked.write_text("## Fixture\n", encoding="utf-8")

    completed = subprocess.run(
        [sys.executable, str(script)],
        env={
            **os.environ,
            "FIXTURE_MODE": mode,
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == expected, completed.stderr
    assert "SUMMARY" in completed.stdout


def _prepare_vpc_module(tmp_path, monkeypatch, run_download):
    tmp_path.mkdir(parents=True, exist_ok=True)
    module = _load_script_module(ROOT / "run_vpc.py", f"run_vpc_test_{id(run_download)}")
    runner = tmp_path / "run_vpc_searches.sh"
    runner.write_text('  "01_fixture|Curated fixture prompt"\n', encoding="utf-8")
    module.ROOT = tmp_path
    module.RUNNER = runner
    module.OUT_ROOT = tmp_path / "out"
    monkeypatch.setattr(module, "_another_paper_agent_job_running", lambda: False)

    class ForbiddenDiscovery:
        def __init__(self, *args, **kwargs):
            raise AssertionError("existing ranked list unexpectedly rediscovered")

    fake_hybrid = types.SimpleNamespace(
        HybridDiscovery=ForbiddenDiscovery,
        config=types.SimpleNamespace(FILTERING_MODEL="fixture-model"),
        load_approved_hybrid_decisions=lambda path, **kwargs: (
            [{"title": "Validated fixture"}], None, 80
        ),
    )
    fake_parser = types.SimpleNamespace(
        run_download=run_download,
        write_papers_to_markdown=lambda papers, path: Path(path).write_text(
            "## Generated\n", encoding="utf-8"
        ),
    )
    fake_wiki_bridge = types.SimpleNamespace(
        downloaded_pdf_paths=lambda entries, manifests: [],
        ingest_pdfs=lambda *args, **kwargs: 0,
    )
    module._fake_wiki_bridge = fake_wiki_bridge
    monkeypatch.setattr(
        module,
        "_load_runtime_modules",
        lambda: (fake_hybrid, fake_parser, fake_wiki_bridge),
    )
    ranked = module.OUT_ROOT / "01_fixture" / "hybrid_final_to_download.md"
    ranked.parent.mkdir(parents=True)
    ranked.write_text("## Existing\n", encoding="utf-8")

    for flag in module._FREE_ONLY_FLAGS:
        monkeypatch.setenv(flag, "fixture")
    monkeypatch.setenv("PAPER_AGENT_UNAVAILABLE_RETRY_DAYS", "30")
    monkeypatch.setenv("SHARED_PDF_DIR", str(tmp_path / "pdfs"))
    monkeypatch.setenv("ONLY", "")
    monkeypatch.setenv("START_AT", "")
    monkeypatch.setenv("SKIP_DOWNLOAD", "0")
    monkeypatch.delenv("DOWNLOAD_ONLY", raising=False)
    monkeypatch.delenv("RETRY_UNAVAILABLE", raising=False)
    return module


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (
            {
                "status": "complete",
                "downloaded": 1,
                "unavailable": 0,
                "errors": 0,
            },
            0,
        ),
        (
            {
                "status": "partial",
                "downloaded": 0,
                "unavailable": 2,
                "errors": 0,
            },
            0,
        ),
        (
            {
                "status": "error",
                "downloaded": 0,
                "unavailable": 0,
                "errors": 1,
            },
            1,
        ),
        (None, 1),
        ({"status": "partial"}, 1),
    ],
)
def test_run_vpc_main_download_result_exit_contract(
    result, expected, tmp_path, monkeypatch, capsys
):
    module = _prepare_vpc_module(
        tmp_path, monkeypatch, lambda *args, **kwargs: result
    )
    assert module.main() == expected
    assert "VPC SUMMARY" in capsys.readouterr().out


def test_run_vpc_ingests_by_default_and_allows_download_only(
    tmp_path, monkeypatch, capsys
):
    result = {
        "status": "complete", "downloaded": 1, "unavailable": 0, "errors": 0,
        "manifest": str(tmp_path / "manifest.json"),
    }
    module = _prepare_vpc_module(
        tmp_path, monkeypatch, lambda *args, **kwargs: result
    )
    calls = []
    module._fake_wiki_bridge.downloaded_pdf_paths = (
        lambda entries, manifests: [tmp_path / "fixture.pdf"]
    )
    module._fake_wiki_bridge.ingest_pdfs = (
        lambda *args, **kwargs: calls.append((args, kwargs)) or 0
    )

    assert module.main() == 0
    assert len(calls) == 1
    assert "Ingesting 1 downloaded PDF" in capsys.readouterr().out

    calls.clear()
    module = _prepare_vpc_module(
        tmp_path / "download-only", monkeypatch, lambda *args, **kwargs: result
    )
    module._fake_wiki_bridge.downloaded_pdf_paths = (
        lambda entries, manifests: [tmp_path / "fixture.pdf"]
    )
    module._fake_wiki_bridge.ingest_pdfs = (
        lambda *args, **kwargs: calls.append((args, kwargs)) or 0
    )
    monkeypatch.setenv("DOWNLOAD_ONLY", "1")

    assert module.main() == 0
    assert calls == []
    assert "Download-only selected" in capsys.readouterr().out

    module = _prepare_vpc_module(
        tmp_path / "ingest-failure", monkeypatch, lambda *args, **kwargs: result
    )
    module._fake_wiki_bridge.downloaded_pdf_paths = (
        lambda entries, manifests: [tmp_path / "fixture.pdf"]
    )
    module._fake_wiki_bridge.ingest_pdfs = lambda *args, **kwargs: 7
    assert module.main() == 1
    output = capsys.readouterr().out
    assert "Research Wiki ingestion failed" in output
    assert "VPC SUMMARY" in output


def test_run_vpc_download_exception_returns_one(tmp_path, monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise RuntimeError("fixture")

    module = _prepare_vpc_module(tmp_path, monkeypatch, fail)
    assert module.main() == 1
    output = capsys.readouterr().out
    assert "download failed: RuntimeError" in output
    assert "VPC SUMMARY" in output


def test_run_vpc_captures_download_interrupted_report(
    tmp_path, monkeypatch, capsys
):
    class DownloadInterrupted(KeyboardInterrupt):
        def __init__(self):
            self.report = {
                "status": "interrupted",
                "downloaded": 2,
                "unavailable": 1,
                "errors": 0,
                "pending": 3,
                "cancelled": 4,
            }

    def interrupt(*args, **kwargs):
        raise DownloadInterrupted()

    module = _prepare_vpc_module(tmp_path, monkeypatch, interrupt)
    assert module.main() == 130
    output = capsys.readouterr().out
    assert "pending=3 cancelled=4" in output
    assert "Total newly downloaded: 2" in output
    assert "VPC SUMMARY" in output


@pytest.mark.parametrize(
    ("discovery_outcome", "expected", "expected_status"),
    [
        (RuntimeError, 1, "discovery-failed"),
        (KeyboardInterrupt, 130, "discovery-interrupted"),
        ("missing-list", 1, "no-list"),
    ],
)
def test_run_vpc_discovery_failures_are_nonzero_and_summarized(
    discovery_outcome, expected, expected_status, tmp_path, monkeypatch, capsys
):
    module = _prepare_vpc_module(
        tmp_path,
        monkeypatch,
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("failed discovery unexpectedly downloaded")
        ),
    )
    ranked = module.OUT_ROOT / "01_fixture" / "hybrid_final_to_download.md"
    ranked.unlink()

    class Discovery:
        def __init__(self, *args, **kwargs):
            pass

        def run_discovery(self, *args, **kwargs):
            if discovery_outcome is RuntimeError:
                raise RuntimeError("fixture")
            if discovery_outcome is KeyboardInterrupt:
                raise KeyboardInterrupt()
            return ([{
                "title": "Paper",
                "title_relevance_score": 99,
                "precision_decision": "auto-download",
            }], {
                "research_scope": {"mandatory_facets": [{"name": "topic", "terms": ["fixture"]}]},
                "effective_download_threshold": 70,
            })

    fake_hybrid = types.SimpleNamespace(
        HybridDiscovery=Discovery,
        ResearchScopeContract=types.SimpleNamespace(from_dict=lambda value: value),
        assert_download_invariant=lambda papers, scope, threshold: None,
    )
    fake_parser = types.SimpleNamespace(
        run_download=lambda *args, **kwargs: None,
        write_papers_to_markdown=lambda papers, path: None,
    )
    fake_wiki_bridge = types.SimpleNamespace(
        downloaded_pdf_paths=lambda entries, manifests: [],
        ingest_pdfs=lambda *args, **kwargs: 0,
    )
    monkeypatch.setattr(
        module,
        "_load_runtime_modules",
        lambda: (fake_hybrid, fake_parser, fake_wiki_bridge),
    )

    assert module.main() == expected
    output = capsys.readouterr().out
    assert expected_status in output
    assert "VPC SUMMARY" in output


def test_run_vpc_import_is_side_effect_free_and_has_main_guard():
    module = _load_script_module(ROOT / "run_vpc.py", "run_vpc_import_guard_test")
    assert callable(module.main)
    source = (ROOT / "run_vpc.py").read_text(encoding="utf-8")
    assert 'if __name__ == "__main__"' in source
    assert "raise SystemExit(main())" in source


def test_production_docs_and_defaults_match_guarded_policy():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "author_year_title_hash.pdf" in readme
    assert "does not invoke `pdf_renamer.py`" in readme
    assert "lastname_year_title_slug.pdf" not in readme

    manual = (ROOT / "MANUAL_RUN_COMMANDS.md").read_text(encoding="utf-8")
    assert "run_crispr_then_vpc.sh" in manual
    assert "run_crispr_wheat_searches.sh" in manual
    assert "run_vpc_searches.sh" in manual
    assert "DOWNLOAD_ONLY=1" in manual
    for runner in (
        ROOT / "scripts" / "run_crispr_wheat_searches.sh",
        ROOT / "scripts" / "run_vpc_searches.sh",
    ):
        runner_text = runner.read_text(encoding="utf-8")
        assert "DOWNLOAD_ONLY_ARGS+=(--download-only)" in runner_text
        assert '"${DOWNLOAD_ONLY_ARGS[@]}"' in runner_text
    assert "max_workers=10" not in manual
    assert "--workers 10" not in manual
    for flag in (
        "PAPER_AGENT_FIRECRAWL_ENABLED",
        "PAPER_AGENT_SERPAPI_ENABLED",
        "PAPER_AGENT_SCRAPERAPI_ENABLED",
        "PAPER_AGENT_BRIGHTDATA_ENABLED",
        "PAPER_AGENT_OPENALEX_CONTENT_ENABLED",
        "PAPER_AGENT_TINYFISH_STEALTH_ENABLED",
        "PAPER_AGENT_MCP_DOWNLOAD_ENABLED",
    ):
        assert flag in manual
    assert "PAPER_AGENT_UNAVAILABLE_RETRY_DAYS" in manual
    assert "RETRY_UNAVAILABLE=1" in manual

    for script_name in (
        "run_crispr_wheat_searches.sh",
        "run_vpc_searches.sh",
    ):
        script = (ROOT / "scripts" / script_name).read_text(encoding="utf-8")
        assert 'DOWNLOAD_WORKERS="${DOWNLOAD_WORKERS:-4}"' in script

    parser_source = (ROOT / "src" / "parser.py").read_text(encoding="utf-8")
    assert '_int_env("PAPER_AGENT_MAX_URL_CANDIDATES", 4)' in parser_source

    changelog = (ROOT / "src" / "CHANGELOG.md").read_text(encoding="utf-8")
    current_policy = changelog.index("Shadow-library download cascade")
    historical_policy = changelog.index("shadow library mirror refresh")
    assert current_policy < historical_policy
    assert "supersedes the historical entries retained below" in changelog


def test_download_remaining_malformed_interruption_report_preserves_130(
    tmp_path, monkeypatch
):
    interrupted = KeyboardInterrupt()
    interrupted.report = {
        "status": "interrupted",
        "downloaded": 1,
        "unavailable": 0,
        "errors": 0,
        "pending": "bad",
        "cancelled": 0,
    }
    module, messages = _prepare_download_remaining(
        tmp_path, monkeypatch, interrupted
    )

    assert module._result_summary(interrupted.report) is None
    assert module.main() == 130
    assert any("SUMMARY" in message for message in messages)


def test_run_vpc_shared_lock_refuses_live_owner_and_recovers_stale(
    tmp_path, monkeypatch
):
    module = _load_script_module(ROOT / "run_vpc.py", "run_vpc_lock_test")
    module.ROOT = tmp_path
    monkeypatch.delenv("LOCK_DIR", raising=False)
    lock_dir = module._batch_lock_dir()

    acquired = module._acquire_batch_lock()
    assert acquired == lock_dir
    assert int((lock_dir / "pid").read_text(encoding="utf-8")) == os.getpid()
    with pytest.raises(module._BatchLockError, match="owns"):
        module._acquire_batch_lock()
    module._release_batch_lock(acquired)
    assert not lock_dir.exists()

    lock_dir.mkdir(parents=True)
    (lock_dir / "pid").write_text("99999999\n", encoding="utf-8")
    monkeypatch.setattr(module, "_pid_is_alive", lambda pid: False)
    recovered = module._acquire_batch_lock()
    assert int((recovered / "pid").read_text(encoding="utf-8")) == os.getpid()
    module._release_batch_lock(recovered)
    assert not recovered.exists()


@pytest.mark.parametrize(
    ("script_name", "corpus"),
    [
        ("run_crispr_wheat_searches.sh", "CRISPR"),
        ("run_vpc_searches.sh", "VPC"),
    ],
)
def test_corpus_runner_rejects_unknown_only_slug(
    script_name, corpus, tmp_path
):
    completed = subprocess.run(
        ["bash", str(ROOT / "scripts" / script_name)],
        env={
            **os.environ,
            "ANTIGRAVITY_ROOT": str(ROOT),
            "PAPER_AGENT_PYTHON": sys.executable,
            "GENERAL_COMPUTE_API_KEYS": ",".join(
                f"fixture-key-{index}" for index in range(6)
            ),
            "DNS_READINESS_ENABLED": "0",
            "LOCK_DIR": str(tmp_path / f"{corpus.lower()}.lock"),
            "ONLY": "99_not_a_curated_theme",
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert completed.returncode == 2
    assert f"No curated {corpus} theme matches ONLY=" in completed.stderr


def test_source_readme_matches_openalex_budgeted_default():
    source_readme = (ROOT / "src" / "README.md").read_text(encoding="utf-8")
    assert "enabled by default" in source_readme
    assert "hard cap of 90 requests/day" in source_readme
    assert "PAPER_AGENT_OPENALEX_CONTENT_ENABLED=false" in source_readme


def test_run_vpc_lock_publication_window_allows_only_one_contender(
    tmp_path, monkeypatch
):
    module = _load_script_module(
        ROOT / "run_vpc.py", "run_vpc_lock_publication_race_test"
    )
    module.ROOT = tmp_path
    monkeypatch.delenv("LOCK_DIR", raising=False)
    lock_dir = module._batch_lock_dir()
    owner_ready = threading.Event()
    publish_owner = threading.Event()
    real_write_text = Path.write_text

    def delayed_write_text(path, *args, **kwargs):
        if path == lock_dir / "pid" and threading.current_thread().name == "lock-owner":
            owner_ready.set()
            assert publish_owner.wait(timeout=5)
        return real_write_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", delayed_write_text)
    acquired = []
    owner_errors = []

    def acquire_owner():
        try:
            acquired.append(module._acquire_batch_lock())
        except Exception as exc:  # pragma: no cover - asserted below
            owner_errors.append(exc)

    owner = threading.Thread(target=acquire_owner, name="lock-owner")
    owner.start()
    assert owner_ready.wait(timeout=5)
    assert lock_dir.is_dir() and not (lock_dir / "pid").exists()

    with pytest.raises(module._BatchLockError):
        module._acquire_batch_lock()

    publish_owner.set()
    owner.join(timeout=5)
    assert not owner.is_alive()
    assert owner_errors == []
    assert acquired == [lock_dir]
    module._release_batch_lock(lock_dir)
    assert not lock_dir.exists()


def test_run_vpc_stale_recovery_guard_allows_only_one_contender(
    tmp_path, monkeypatch
):
    module = _load_script_module(
        ROOT / "run_vpc.py", "run_vpc_stale_recovery_race_test"
    )
    module.ROOT = tmp_path
    monkeypatch.delenv("LOCK_DIR", raising=False)
    lock_dir = module._batch_lock_dir()
    lock_dir.mkdir(parents=True)
    (lock_dir / "pid").write_text("99999999\n", encoding="utf-8")
    monkeypatch.setattr(module, "_pid_is_alive", lambda pid: False)

    recovery_ready = threading.Event()
    continue_recovery = threading.Event()
    real_rmtree = module.shutil.rmtree

    def delayed_rmtree(path, *args, **kwargs):
        if (
            Path(path) == lock_dir
            and threading.current_thread().name == "stale-owner"
        ):
            recovery_ready.set()
            assert continue_recovery.wait(timeout=5)
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(module.shutil, "rmtree", delayed_rmtree)
    acquired = []
    owner_errors = []

    def recover_owner():
        try:
            acquired.append(module._acquire_batch_lock())
        except Exception as exc:  # pragma: no cover - asserted below
            owner_errors.append(exc)

    owner = threading.Thread(target=recover_owner, name="stale-owner")
    owner.start()
    assert recovery_ready.wait(timeout=5)

    with pytest.raises(module._BatchLockError, match="already in progress"):
        module._acquire_batch_lock()

    continue_recovery.set()
    owner.join(timeout=5)
    assert not owner.is_alive()
    assert owner_errors == []
    assert acquired == [lock_dir]
    assert int((lock_dir / "pid").read_text(encoding="utf-8")) == os.getpid()
    module._release_batch_lock(lock_dir)
    assert not lock_dir.exists()


def test_run_vpc_lock_rejects_nonpositive_owner_pid(tmp_path, monkeypatch):
    module = _load_script_module(
        ROOT / "run_vpc.py", "run_vpc_invalid_owner_pid_test"
    )
    module.ROOT = tmp_path
    monkeypatch.delenv("LOCK_DIR", raising=False)
    lock_dir = module._batch_lock_dir()

    for invalid_pid in ("0", "-99999999", "+12", "not-a-pid"):
        lock_dir.mkdir(parents=True)
        (lock_dir / "pid").write_text(f"{invalid_pid}\n", encoding="utf-8")
        with pytest.raises(module._BatchLockError, match="no valid owner PID"):
            module._acquire_batch_lock()
        assert (lock_dir / "pid").read_text(encoding="utf-8").strip() == invalid_pid
        shutil.rmtree(lock_dir)


def test_download_remaining_binds_sidecars_to_curated_query_threshold_and_model(
    tmp_path, monkeypatch
):
    module, _messages = _prepare_download_remaining(
        tmp_path,
        monkeypatch,
        {"status": "partial", "downloaded": 0, "unavailable": 1, "errors": 0},
    )
    calls = []

    def validate(path, **kwargs):
        calls.append(kwargs)
        return ([{"title": "Fixture paper"}], None, 80)

    sys.modules["hybrid_precision"].load_approved_hybrid_decisions = validate

    assert module.main() == 0
    assert calls == [{
        "expected_initial_keywords": "Curated fixture query",
        "minimum_threshold": 70,
        "expected_ranking_model": "fixture-model",
    }]
