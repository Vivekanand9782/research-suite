import json
import os
import socket
import subprocess
import sys
import types
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import requests

import genai_client
import hybrid_discovery
import main as paper_main
import s2_api
import tinyfish_adapter
from hybrid_precision import (
    ResearchScopeContract,
    ScopeFacet,
    apply_final_decisions,
)


def _precision_result(*, pdf_link=None):
    scope = ResearchScopeContract(
        research_question="Which topic paper is relevant?",
        mandatory_facets=(ScopeFacet("topic", ("topic",)),),
        source="test",
    )
    paper = {
        "title": "Topic ranked paper",
        "doi": "10.1000/example",
        "title_relevance_score": 95,
        "ranking_status": "ok",
        "ranking_model_version": paper_main.config.FILTERING_MODEL,
        "matched_query_ids": ["q01"],
        "matched_queries": ["topic"],
        "provider_ranks": [
            {"provider": "fixture", "query_id": "q01", "rank": 1}
        ],
    }
    if pdf_link:
        paper["pdf_link"] = pdf_link
    decided = apply_final_decisions([paper], scope, auto_download_threshold=80)
    return decided, {
        "initial_keywords": "topic",
        "user_answers": "",
        "effective_download_threshold": 80,
        "precision_contract_versions": {"decision": "test"},
        "research_scope": scope.to_dict(),
    }


MAIN_PATH = Path(__file__).resolve().parents[1] / "src" / "main.py"


@pytest.fixture
def offline_dns(monkeypatch):
    hosts = []

    def getaddrinfo(host, *args, **kwargs):
        hosts.append(host)
        raise socket.gaierror(socket.EAI_AGAIN, "mocked offline DNS")

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setattr(tinyfish_adapter, "_get_tinyfish_api_key", lambda: "")
    monkeypatch.setenv("SEMANTIC_SCHOLAR_ENABLED", "true")
    monkeypatch.setattr(s2_api, "s2_manager", s2_api.SemanticScholarKeyManager())
    return hosts


@pytest.mark.parametrize(("command", "service"), [
    ("scrape-hybrid", "General Compute"),
    ("asta", "General Compute"),
])
def test_offline_research_commands_fail_without_backoff(
    command, service, offline_dns, tmp_path, monkeypatch, capsys
):
    def unexpected_sleep(seconds):
        pytest.fail(f"Offline connection failure backed off for {seconds}s")

    monkeypatch.setattr(genai_client.time, "sleep", unexpected_sleep)
    monkeypatch.setattr(
        genai_client, "openai_rotating_client", genai_client.RotatingOpenAIClient(["offline"])
    )
    monkeypatch.setattr(genai_client, "_provider_circuit_until", 0)
    monkeypatch.setattr(genai_client, "_reserve_request_slot", lambda: None)
    monkeypatch.setattr(genai_client, "_http_local", types.SimpleNamespace())
    monkeypatch.setattr(s2_api, "_s2_session_local", types.SimpleNamespace())
    output = tmp_path / "result"
    options = ["--yes", "--rank-only", "--output-dir"] if command == "scrape-hybrid" else ["--output"]
    monkeypatch.setattr(sys, "argv", [str(MAIN_PATH), command, "soil carbon", *options, str(output)])

    with pytest.raises(SystemExit, match=rf"{command}: Could not connect to {service}"):
        paper_main.main()

    assert offline_dns
    assert "RESULT" not in capsys.readouterr().out
    if command != "scrape-hybrid":
        assert not output.exists()


@pytest.mark.parametrize("command", ["asta"])
def test_synthesis_provider_error_is_not_exported_as_a_result(command, tmp_path, monkeypatch):
    def generate(**kwargs):
        if kwargs["contents"].startswith("You are an ASTA-v0"):
            return types.SimpleNamespace(text='{"task_class": "scholar_qa"}')
        raise genai_client.GeneralComputeError("General Compute request rejected with HTTP 400.")

    monkeypatch.setattr(genai_client.ModelsService, "generate_content", lambda self, **kw: generate(**kw))
    monkeypatch.setattr(s2_api, "search_papers", lambda *a, **kw: [])
    output = tmp_path / "result.md"
    monkeypatch.setattr(sys, "argv", [str(MAIN_PATH), command, "soil carbon", "--output", str(output)])

    with pytest.raises(SystemExit, match=rf"{command}: General Compute request rejected"):
        paper_main.main()
    assert not output.exists()


@pytest.mark.parametrize("resolver_status", [None, 404, 429, 503, "timeouts"])
def test_download_distinguishes_offline_from_unavailable(
    resolver_status, offline_dns, tmp_path, monkeypatch
):
    source = tmp_path / "papers.md"
    source.write_text("# Example\n\nDOI: https://doi.org/10.1234/example\n", encoding="utf-8")
    output = tmp_path / "pdfs"
    monkeypatch.setattr(paper_main.config, "SHARED_PDF_DIR", str(output))
    monkeypatch.setattr(paper_main.config, "SOURCE_TITLES_WORKBOOK", str(tmp_path / "titles.xlsx"))
    monkeypatch.setenv("SEMANTIC_SCHOLAR_ENABLED", "false")
    monkeypatch.setattr(
        sys, "argv", [str(MAIN_PATH), "download", str(source), "--download-only", "--output-dir", str(output)]
    )
    resolver_calls = []
    if resolver_status == "timeouts":
        def timeout_lookup(*args, **kwargs):
            raise TimeoutError("title resolver timed out")

        monkeypatch.setattr(urllib.request, "urlopen", timeout_lookup)
    if resolver_status is not None:
        original_send = requests.Session.send

        def send(session, request, **kwargs):
            resolver_calls.append(request.url)
            if resolver_status == "timeouts":
                if request.url.startswith("https://api.crossref.org/"):
                    raise requests.exceptions.ReadTimeout()
                raise requests.exceptions.ConnectTimeout()
            if request.url.startswith("https://api.crossref.org/"):
                response = requests.Response()
                response.status_code = resolver_status
                return response
            return original_send(session, request, **kwargs)

        monkeypatch.setattr(requests.Session, "send", send)
        paper_main.main()
    else:
        with pytest.raises(SystemExit, match="download: Network error: could not reach multiple PDF resolvers"):
            paper_main.main()

    report = json.loads((tmp_path / "download_report.json").read_text())
    manifest = json.loads((output / "download_manifest.json").read_text())
    record, = manifest["papers"].values()
    if resolver_status == "timeouts":
        assert any(url.startswith("https://api.openalex.org/") for url in resolver_calls)
    else:
        assert "api.openalex.org" in offline_dns
    if resolver_status is not None:
        assert any(url.startswith("https://api.crossref.org/") for url in resolver_calls)
    is_offline = resolver_status is None
    assert report["status"] == ("error" if is_offline else "partial")
    assert record["status"] == ("error" if is_offline else "unavailable")
    assert (paper_main.paper_parser.DOWNLOAD_NETWORK_ERROR in report["failure_reasons"]) == is_offline


def test_title_only_offline_download_is_not_cached_as_unavailable(
    offline_dns, tmp_path, monkeypatch
):
    source = tmp_path / "papers.md"
    source.write_text("## Example paper about soil carbon\n", encoding="utf-8")
    output = tmp_path / "pdfs"
    monkeypatch.setattr(paper_main.config, "SHARED_PDF_DIR", str(output))
    monkeypatch.setattr(paper_main.config, "SOURCE_TITLES_WORKBOOK", str(tmp_path / "titles.xlsx"))
    monkeypatch.setattr(sys, "argv", [
        str(MAIN_PATH), "download", str(source), "--download-only", "--output-dir", str(output),
    ])
    monkeypatch.setenv("PAPER_AGENT_UNAVAILABLE_RETRY_DAYS", "30")
    monkeypatch.setattr(paper_main.paper_parser, "fetch_pdf_from_google_scholar", lambda *a: (False, None))

    with pytest.raises(SystemExit, match="download: Network error"):
        paper_main.main()

    manifest_path = output / "download_manifest.json"
    record, = json.loads(manifest_path.read_text())["papers"].values()
    assert record["status"] == "error"
    assert "resolver_policy_version" not in record
    assert {"api.crossref.org", "api.semanticscholar.org", "api.openalex.org"} <= set(offline_dns)

    original_urlopen = urllib.request.urlopen

    def urlopen(request, **kwargs):
        if request.host == "api.crossref.org":
            raise urllib.error.HTTPError(request.full_url, 404, "Not found", {}, None)
        return original_urlopen(request, **kwargs)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    paper_main.main()
    report = json.loads((tmp_path / "download_report.json").read_text())
    record, = json.loads(manifest_path.read_text())["papers"].values()
    assert report["scheduled"] == 1
    assert report["status"] == "partial"
    assert record["status"] == "unavailable"
    assert record["attempt_count"] == 2


@pytest.mark.parametrize("tinyfish_status", [None, 200, 401])
def test_title_only_download_counts_tinyfish_reachability(
    tinyfish_status, offline_dns, tmp_path, monkeypatch
):
    source = tmp_path / "papers.md"
    source.write_text("## Example paper about soil carbon\n", encoding="utf-8")
    output = tmp_path / "pdfs"
    monkeypatch.setattr(paper_main.config, "SHARED_PDF_DIR", str(output))
    monkeypatch.setattr(paper_main.config, "SOURCE_TITLES_WORKBOOK", str(tmp_path / "titles.xlsx"))
    monkeypatch.setattr(paper_main.paper_parser, "fetch_pdf_from_google_scholar", lambda *a: (False, None))
    monkeypatch.setattr(sys, "argv", [
        str(MAIN_PATH), "download", str(source), "--download-only", "--output-dir", str(output),
    ])
    monkeypatch.setattr(tinyfish_adapter, "_get_tinyfish_api_key", lambda: "test-key")
    tinyfish_calls = []

    def tinyfish_get(url, **kwargs):
        tinyfish_calls.append(url)
        if tinyfish_status is None:
            raise requests.ConnectionError(socket.gaierror(socket.EAI_AGAIN, "DNS unavailable"))
        return types.SimpleNamespace(
            status_code=tinyfish_status, json=lambda: {"results": []}, text="Unauthorized",
        )

    monkeypatch.setattr(tinyfish_adapter.requests, "get", tinyfish_get)
    if tinyfish_status is None:
        # Only one DOI resolver has a hard failure, so TinyFish must count as the second.
        original_urlopen = urllib.request.urlopen

        def urlopen(request, **kwargs):
            if request.host == "api.crossref.org":
                return original_urlopen(request, **kwargs)
            raise TimeoutError("title resolver timed out")

        monkeypatch.setattr(urllib.request, "urlopen", urlopen)

    tinyfish_succeeded = tinyfish_status == 200
    if tinyfish_succeeded:
        paper_main.main()
    else:
        with pytest.raises(SystemExit, match="download: Network error"):
            paper_main.main()

    report = json.loads((tmp_path / "download_report.json").read_text())
    assert tinyfish_calls == ["https://api.search.tinyfish.ai"]
    assert "api.crossref.org" in offline_dns
    if tinyfish_status == 401:
        assert {"api.crossref.org", "api.semanticscholar.org", "api.openalex.org"} <= set(offline_dns)
    assert report["status"] == ("partial" if tinyfish_succeeded else "error")
    assert (paper_main.paper_parser.DOWNLOAD_NETWORK_ERROR in report["failure_reasons"]) != tinyfish_succeeded
    record, = json.loads((output / "download_manifest.json").read_text())["papers"].values()
    assert record["status"] == ("unavailable" if tinyfish_succeeded else "error")
    if not tinyfish_succeeded:
        assert "resolver_policy_version" not in record


def test_enrich_forwards_documented_options(monkeypatch):
    calls = []
    monkeypatch.setattr(
        paper_main.enricher, "run_enrichment",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    monkeypatch.setattr(sys, "argv", [
        str(MAIN_PATH), "enrich", "input.bib", "-o", "enriched.md",
        "--workers", "2", "--email", "test@example.org", "--overwrite", "--skip-abstract",
    ])

    paper_main.main()

    assert calls == [
        (("input.bib", "enriched.md", "test@example.org"),
         {"max_workers": 2, "overwrite": True, "skip_abstract": True})
    ]


def test_enrich_doi_lists_use_distinct_default_output_names(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(paper_main.config, "PAPER_AGENT_ROOT", tmp_path)
    monkeypatch.setenv("PAPER_AGENT_OPENALEX_BATCH_ENRICH", "false")
    monkeypatch.setattr(paper_main.enricher, "enrich_entry", lambda entry, *a, **kw: entry)

    for name, doi in (("first.txt", "10.1000/first"), ("second.csv", "10.1000/second")):
        Path(name).write_text(doi + "\n", encoding="utf-8")
        monkeypatch.setattr(sys, "argv", [str(MAIN_PATH), "enrich", name])
        paper_main.main()

    assert "10.1000/first" in Path("first_enriched.md").read_text(encoding="utf-8")
    assert "10.1000/second" in Path("second_enriched.md").read_text(encoding="utf-8")
    assert not Path("doi_input_enriched.md").exists()


@pytest.mark.parametrize(
    ("command", "args", "message"),
    [
        ("enrich", ["missing.bib"], "Input file not found: missing.bib"),
        ("enrich", ["folder"], "Expected an input file, not a directory: folder"),
        ("enrich", ["bad.txt"], "No valid DOIs found in DOI list file: bad.txt"),
        ("enrich", ["empty.md"], "No paper entries found in the input file"),
        ("enrich", ["malformed.bib"], "No paper entries found in the input file"),
        ("enrich", ["corrupt.md"], "invalid start byte"),
        ("enrich", ["~no-such-research-suite-user/paper.md"], "Could not determine home directory"),
        ("enrich", ["paper.md", "-o", "folder"], "Expected an output file, not a directory"),
        ("enrich", ["paper.md", "-o", "bad.txt/out.md"], "File exists: 'bad.txt'"),
        ("enrich", ["paper.md", "--workers", "0"], "--workers must be greater than 0"),
        ("enrich", ["paper.md", "--workers", "wrong"], "invalid int value: 'wrong'"),
        ("ingest", ["missing.bib"], "Input not found or not a DOI"),
        ("ingest", ["~no-such-research-suite-user/paper.md"], "Could not determine home directory"),
        ("ingest", ["missing.pdf"], "Not a PDF file:"),
        ("ingest", ["directory.pdf", "missing.pdf"], "Not a PDF file:"),
        ("ingest", ["paper.md", "missing.pdf"], "Use one DOI/DOI-list/BibTeX/Markdown source"),
        ("ingest", ["unsupported.zip"], "must be DOI(s), a DOI list"),
        ("ingest", ["bad.txt"], "No valid DOIs found in DOI list file: bad.txt"),
        ("ingest", ["malformed.bib"], "No paper entries found in the input file"),
        ("ingest", ["empty.md"], "No paper entries found in the input file"),
        ("ingest", ["corrupt.md"], "invalid start byte"),
        ("ingest", ["paper.md", "--pdf-folder", "folder"], "Unreadable download manifest:"),
        ("ingest", ["--pdf-folder", "missing-folder"], "PDF folder does not exist"),
        ("ingest", ["--pdf-folder", "bad.txt"], "PDF folder does not exist or is not a directory"),
        ("ingest", ["--workers", "wrong"], "invalid int value: 'wrong'"),
    ],
)
def test_enrich_and_ingest_report_bad_input(command, args, message, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(paper_main.config, "SHARED_PDF_DIR", str(tmp_path / "shared-pdfs"))
    monkeypatch.setattr(paper_main.config, "PAPER_AGENT_ROOT", tmp_path)
    monkeypatch.setenv("PAPER_AGENT_OPENALEX_BATCH_ENRICH", "false")
    Path("bad.txt").write_text("not a DOI\n", encoding="utf-8")
    Path("empty.md").touch()
    Path("malformed.bib").write_text("@article{unfinished,", encoding="utf-8")
    Path("corrupt.md").write_bytes(b"\xff")
    Path("paper.md").write_text(
        "## Fixture paper\nTitle: Fixture paper\nDOI: 10.1000/fixture\n"
        "Authors: Fixture Author\nYear: 2024\nJournal: Fixture Journal\n"
        "Abstract: Fixture abstract.\n",
        encoding="utf-8",
    )
    Path("unsupported.zip").touch()
    Path("directory.pdf").mkdir()
    Path("folder").mkdir()
    Path("folder/download_manifest.json").write_text("{invalid json", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["paper-agent", command, *args])

    with pytest.raises(SystemExit) as exc_info:
        paper_main.main()

    output = capsys.readouterr()
    assert exc_info.value.code != 0
    assert f"paper-agent {command}: error:" in output.err
    assert message in output.err
    assert "Traceback" not in output.out + output.err


def test_asta_help_includes_output_option():
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, str(MAIN_PATH), "asta", "--help"],
        text=True,
        capture_output=True,
        env=env,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--output" in result.stdout


def test_scrape_hybrid_help_includes_paper_search_controls():
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, str(MAIN_PATH), "scrape-hybrid", "--help"],
        text=True,
        capture_output=True,
        env=env,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--no-paper-search-mcp" in result.stdout
    assert "--paper-search-sources" in result.stdout


@pytest.mark.parametrize("command", ["download", "scrape-hybrid"])
def test_download_flows_expose_download_only_option(command):
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, str(MAIN_PATH), command, "--help"],
        text=True,
        capture_output=True,
        env=env,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--download-only" in result.stdout


def test_prepare_download_markdown_accepts_doi_and_bibtex(tmp_path, monkeypatch):
    monkeypatch.setattr(paper_main.config, "PAPER_AGENT_ROOT", str(tmp_path))
    calls = []

    def fake_enrichment(source, output, **kwargs):
        calls.append((source, output, kwargs))
        Path(output).write_text("## Fixture paper\n", encoding="utf-8")
        return output

    monkeypatch.setattr(paper_main.enricher, "run_enrichment", fake_enrichment)
    doi_path = paper_main._prepare_download_markdown(
        "https://doi.org/10.1234/Example", "user@example.org", 2
    )
    bib_path = tmp_path / "references.bib"
    bib_path.write_text("@article{fixture, doi={10.1234/example}}\n", encoding="utf-8")
    enriched_bib = paper_main._prepare_download_markdown(
        str(bib_path), "user@example.org", 2
    )

    assert Path(doi_path).is_file()
    assert "10.1234/example" in Path(calls[0][0]).read_text(encoding="utf-8")
    assert Path(enriched_bib).is_file()
    assert Path(calls[1][0]) == bib_path.resolve()
    assert all(call[2]["skip_abstract"] for call in calls)


@pytest.mark.parametrize("source_kind", ["doi", "bib"])
def test_ingest_accepts_doi_or_bib_for_already_downloaded_pdf(
    tmp_path, monkeypatch, source_kind
):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    pdf = pdf_dir / "fixture.pdf"
    pdf.write_bytes(b"%PDF fixture")
    monkeypatch.setattr(paper_main.config, "PAPER_AGENT_ROOT", str(tmp_path))
    monkeypatch.setattr(paper_main.config, "SHARED_PDF_DIR", str(pdf_dir))
    enriched = tmp_path / "matched.md"
    enriched.write_text("## Fixture paper\n", encoding="utf-8")
    monkeypatch.setattr(
        paper_main.enricher,
        "run_enrichment",
        lambda *args, **kwargs: str(enriched),
    )
    monkeypatch.setattr(
        paper_main.paper_parser,
        "parse_md_entries",
        lambda path: [{"doi": "10.1234/example", "title": "Fixture paper"}],
    )
    monkeypatch.setattr(
        paper_main.wiki_bridge,
        "downloaded_pdf_paths",
        lambda entries, manifests: [pdf.resolve()],
    )
    calls = []
    monkeypatch.setattr(
        paper_main.wiki_bridge,
        "ingest_pdfs",
        lambda *args, **kwargs: calls.append((args, kwargs)) or 0,
    )
    source = "10.1234/example"
    if source_kind == "bib":
        bib = tmp_path / "references.bib"
        bib.write_text("@article{fixture, doi={10.1234/example}}\n", encoding="utf-8")
        source = str(bib)

    monkeypatch.setattr(
        sys,
        "argv",
        [str(MAIN_PATH), "ingest", source, "--workers", "2"],
    )
    paper_main.main()
    assert len(calls) == 1


@pytest.mark.parametrize("source_kind", ["pdf", "folder", "shared"])
def test_ingest_accepts_independent_pdf_entry_points(
    tmp_path, monkeypatch, source_kind
):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    pdf = pdf_dir / "fixture.pdf"
    pdf.write_bytes(b"%PDF fixture")
    monkeypatch.setattr(paper_main.config, "SHARED_PDF_DIR", str(pdf_dir))
    calls = []
    monkeypatch.setattr(
        paper_main.wiki_bridge,
        "ingest_pdfs",
        lambda *args, **kwargs: calls.append((args, kwargs)) or 0,
    )
    source = {
        "pdf": [str(pdf)],
        "folder": [str(pdf_dir)],
        "shared": [],
    }[source_kind]

    monkeypatch.setattr(
        sys,
        "argv",
        [str(MAIN_PATH), "ingest", *source, "--workers", "2", "--skip-summary", "--skip-pageindex"],
    )
    paper_main.main()
    assert len(calls) == 1
    if source_kind == "pdf":
        assert calls[0][0][0] == [str(pdf)]
    elif source_kind == "folder":
        assert calls[0][1]["pdf_folder"] == pdf_dir.resolve()
    else:
        assert calls[0][1]["pdf_folder"] == pdf_dir.resolve()
    assert calls[0][1]["workers"] == 2
    assert calls[0][1]["skip_summary"] is True
    assert calls[0][1]["skip_pageindex"] is True


def test_ingest_command_propagates_research_wiki_failure(tmp_path, monkeypatch):
    pdf = tmp_path / "fixture.pdf"
    pdf.write_bytes(b"%PDF fixture")
    monkeypatch.setattr(
        paper_main.wiki_bridge,
        "ingest_pdfs",
        lambda *args, **kwargs: 7,
    )
    monkeypatch.setattr(sys, "argv", [str(MAIN_PATH), "ingest", str(pdf)])

    with pytest.raises(SystemExit) as exc_info:
        paper_main.main()

    assert exc_info.value.code == 7


def test_ingest_doi_without_local_pdf_returns_not_found(tmp_path, monkeypatch):
    enriched = tmp_path / "matched.md"
    enriched.write_text("## Fixture paper\n", encoding="utf-8")
    monkeypatch.setattr(
        paper_main, "_prepare_download_markdown", lambda *args, **kwargs: str(enriched)
    )
    monkeypatch.setattr(
        paper_main.paper_parser,
        "parse_md_entries",
        lambda path: [{"doi": "10.1234/example", "title": "Fixture paper"}],
    )
    monkeypatch.setattr(paper_main.wiki_bridge, "downloaded_pdf_paths", lambda *a: [])
    monkeypatch.setattr(sys, "argv", [str(MAIN_PATH), "ingest", "10.1234/example"])

    with pytest.raises(SystemExit) as exc_info:
        paper_main.main()

    assert exc_info.value.code == 2


@pytest.mark.parametrize(("download_only", "should_ingest"), [(False, True), (True, False)])
@pytest.mark.parametrize("source_kind", ["doi", "bib"])
def test_download_command_ingests_doi_or_bib_by_default(
    tmp_path, monkeypatch, source_kind, download_only, should_ingest
):
    bib = tmp_path / "references.bib"
    bib.write_text("@article{fixture, doi={10.1234/example}}\n", encoding="utf-8")
    enriched = tmp_path / "enriched.md"
    enriched.write_text("## Fixture paper\n", encoding="utf-8")
    pdf = tmp_path / "fixture.pdf"
    pdf.write_bytes(b"%PDF fixture")
    calls = []
    monkeypatch.setattr(
        paper_main,
        "_prepare_download_markdown",
        lambda *args, **kwargs: str(enriched),
    )
    monkeypatch.setattr(
        paper_main.paper_parser,
        "run_download",
        lambda *args, **kwargs: {
            "status": "complete", "downloaded": 1, "unavailable": 0,
            "errors": 0, "manifest": str(tmp_path / "download_manifest.json"),
        },
    )
    monkeypatch.setattr(
        paper_main.paper_parser,
        "parse_md_entries",
        lambda path: [{"doi": "10.1234/example", "title": "Fixture paper"}],
    )
    monkeypatch.setattr(
        paper_main.wiki_bridge,
        "downloaded_pdf_paths",
        lambda entries, manifests: [pdf.resolve()],
    )
    monkeypatch.setattr(
        paper_main.wiki_bridge,
        "ingest_pdfs",
        lambda *args, **kwargs: calls.append((args, kwargs)) or 0,
    )
    source = str(bib) if source_kind == "bib" else "10.1234/example"
    argv = [str(MAIN_PATH), "download", source, "--output-dir", str(tmp_path)]
    if download_only:
        argv.append("--download-only")
    monkeypatch.setattr(sys, "argv", argv)

    paper_main.main()

    assert bool(calls) is should_ingest


def test_download_command_propagates_research_wiki_failure(tmp_path, monkeypatch):
    enriched = tmp_path / "enriched.md"
    enriched.write_text("## Fixture paper\n", encoding="utf-8")
    pdf = tmp_path / "fixture.pdf"
    pdf.write_bytes(b"%PDF fixture")
    monkeypatch.setattr(
        paper_main, "_prepare_download_markdown", lambda *args, **kwargs: str(enriched)
    )
    monkeypatch.setattr(
        paper_main.paper_parser,
        "run_download",
        lambda *args, **kwargs: {
            "status": "complete", "downloaded": 1, "unavailable": 0,
            "errors": 0, "manifest": str(tmp_path / "download_manifest.json"),
        },
    )
    monkeypatch.setattr(
        paper_main.paper_parser,
        "parse_md_entries",
        lambda path: [{"doi": "10.1234/example", "title": "Fixture paper"}],
    )
    monkeypatch.setattr(
        paper_main.wiki_bridge, "downloaded_pdf_paths", lambda *args: [pdf.resolve()]
    )
    monkeypatch.setattr(paper_main.wiki_bridge, "ingest_pdfs", lambda *a, **k: 7)
    monkeypatch.setattr(
        sys,
        "argv",
        [str(MAIN_PATH), "download", "10.1234/example", "--output-dir", str(tmp_path)],
    )

    with pytest.raises(SystemExit) as exc_info:
        paper_main.main()

    assert exc_info.value.code == 7


@pytest.mark.parametrize(("download_only", "should_ingest"), [(False, True), (True, False)])
def test_standalone_downloader_cli_ingests_by_default(
    tmp_path, monkeypatch, download_only, should_ingest
):
    pdf = tmp_path / "fixture.pdf"
    pdf.write_bytes(b"%PDF fixture")
    calls = []
    monkeypatch.setattr(
        paper_main.paper_parser,
        "run_download",
        lambda *args, **kwargs: {
            "status": "complete", "downloaded": 1, "unavailable": 0,
            "errors": 0, "manifest": str(tmp_path / "download_manifest.json"),
        },
    )
    monkeypatch.setattr(
        paper_main.paper_parser,
        "parse_md_entries",
        lambda path: [{"doi": "10.1234/example", "title": "Fixture paper"}],
    )
    monkeypatch.setitem(
        sys.modules,
        "wiki_bridge",
        types.SimpleNamespace(
            downloaded_pdf_paths=lambda entries, manifests: [pdf.resolve()],
            ingest_pdfs=lambda *args, **kwargs: calls.append((args, kwargs)) or 0,
        ),
    )
    argv = ["fixture.md", "--output", str(tmp_path)]
    if download_only:
        argv.append("--download-only")

    paper_main.paper_parser._run_download_cli(argv)

    assert bool(calls) is should_ingest


@pytest.mark.parametrize(("download_only", "should_ingest"), [(False, True), (True, False)])
def test_hybrid_query_ingests_by_default_with_download_only_opt_out(
    tmp_path, monkeypatch, download_only, should_ingest
):
    calls = []
    pdf = tmp_path / "fixture.pdf"
    pdf.write_bytes(b"%PDF fixture")

    class FakeDiscovery:
        def __init__(self, max_workers):
            pass

        def run_discovery(self, keywords, **kwargs):
            return _precision_result(pdf_link="https://example.org/paper.pdf")

    monkeypatch.setattr(hybrid_discovery, "HybridDiscovery", FakeDiscovery)
    monkeypatch.setattr(
        paper_main.paper_parser,
        "run_download",
        lambda *args, **kwargs: {
            "status": "complete",
            "downloaded": 1,
            "unavailable": 0,
            "errors": 0,
            "manifest": str(tmp_path / "download_manifest.json"),
        },
    )
    monkeypatch.setattr(paper_main, "_consolidate_pdfs", lambda *args: None)
    monkeypatch.setattr(
        paper_main.wiki_bridge,
        "downloaded_pdf_paths",
        lambda entries, manifests: [pdf.resolve()],
    )
    monkeypatch.setattr(
        paper_main.wiki_bridge,
        "ingest_pdfs",
        lambda *args, **kwargs: calls.append((args, kwargs)) or 0,
    )
    argv = [
        str(MAIN_PATH), "scrape-hybrid", "topic", "--output-dir", str(tmp_path),
        "--yes", "--no-paper-search-mcp",
    ]
    if download_only:
        argv.append("--download-only")
    monkeypatch.setattr(sys, "argv", argv)

    paper_main.main()

    assert bool(calls) is should_ingest


def test_hybrid_query_propagates_research_wiki_failure(tmp_path, monkeypatch):
    pdf = tmp_path / "fixture.pdf"
    pdf.write_bytes(b"%PDF fixture")

    class FakeDiscovery:
        def __init__(self, max_workers):
            pass

        def run_discovery(self, keywords, **kwargs):
            return _precision_result(pdf_link="https://example.org/paper.pdf")

    monkeypatch.setattr(hybrid_discovery, "HybridDiscovery", FakeDiscovery)
    monkeypatch.setattr(
        paper_main.paper_parser,
        "run_download",
        lambda *args, **kwargs: {
            "status": "complete", "downloaded": 1, "unavailable": 0,
            "errors": 0, "manifest": str(tmp_path / "download_manifest.json"),
        },
    )
    monkeypatch.setattr(paper_main, "_consolidate_pdfs", lambda *args: None)
    monkeypatch.setattr(
        paper_main.wiki_bridge,
        "downloaded_pdf_paths",
        lambda entries, manifests: [pdf.resolve()],
    )
    monkeypatch.setattr(paper_main.wiki_bridge, "ingest_pdfs", lambda *a, **k: 7)
    monkeypatch.setattr(
        sys,
        "argv",
        [str(MAIN_PATH), "scrape-hybrid", "topic", "--output-dir", str(tmp_path),
         "--yes", "--no-paper-search-mcp"],
    )

    with pytest.raises(SystemExit) as exc_info:
        paper_main.main()

    assert exc_info.value.code == 7


def test_hybrid_rank_only_skips_synthesis_and_direct_pdf_download(
    tmp_path, monkeypatch
):
    calls = {}

    class FakeDiscovery:
        def __init__(self, max_workers):
            calls["workers"] = max_workers

        def run_discovery(self, keywords, **kwargs):
            calls["run_synthesis"] = kwargs["run_synthesis"]
            calls["mcp_enabled"] = kwargs["paper_search_mcp_enabled"]
            return _precision_result(
                pdf_link="https://example.org/paper.pdf"
            )

    monkeypatch.setattr(hybrid_discovery, "HybridDiscovery", FakeDiscovery)
    monkeypatch.setattr(
        paper_main.paper_parser,
        "write_papers_to_markdown",
        lambda papers, output: calls.update(
            {"written": list(papers), "output": output}
        ),
    )
    monkeypatch.setattr(
        paper_main.paper_parser,
        "run_download",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("rank-only attempted bulk download")
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(MAIN_PATH),
            "scrape-hybrid",
            "topic",
            "--output-dir",
            str(tmp_path),
            "--rank-only",
            "--yes",
            "--no-paper-search-mcp",
        ],
    )

    paper_main.main()

    assert calls["run_synthesis"] is False
    assert calls["mcp_enabled"] is False
    assert calls["written"][0]["title"] == "Topic ranked paper"
    assert calls["output"].endswith("hybrid_final_to_download.md")


def test_hybrid_synthesize_flag_enables_synthesis(tmp_path, monkeypatch):
    """--synthesize opts back into the ASTA agents; without it (see
    test_hybrid_rank_only_skips_synthesis) synthesis stays off by default."""
    calls = {}

    class FakeDiscovery:
        def __init__(self, max_workers):
            calls["workers"] = max_workers

        def run_discovery(self, keywords, **kwargs):
            calls["run_synthesis"] = kwargs["run_synthesis"]
            return _precision_result()

    monkeypatch.setattr(hybrid_discovery, "HybridDiscovery", FakeDiscovery)
    monkeypatch.setattr(
        paper_main.paper_parser,
        "write_papers_to_markdown",
        lambda papers, output: None,
    )
    # --rank-only keeps the test off the download path; synthesis is decided
    # by --synthesize independently and captured inside run_discovery.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(MAIN_PATH),
            "scrape-hybrid",
            "topic",
            "--output-dir",
            str(tmp_path),
            "--rank-only",
            "--synthesize",
            "--yes",
            "--no-paper-search-mcp",
        ],
    )

    paper_main.main()

    assert calls["run_synthesis"] is True


def test_hybrid_cli_rejects_metadata_less_threshold_only_results(
    tmp_path, monkeypatch
):
    class LegacyDiscovery:
        def __init__(self, max_workers):
            pass

        def run_discovery(self, keywords, **kwargs):
            return ([{
                "title": "Legacy high-score paper",
                "title_relevance_score": 99,
            }], {})

    monkeypatch.setattr(hybrid_discovery, "HybridDiscovery", LegacyDiscovery)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(MAIN_PATH),
            "scrape-hybrid",
            "topic",
            "--output-dir",
            str(tmp_path),
            "--rank-only",
            "--yes",
            "--no-paper-search-mcp",
        ],
    )

    with pytest.raises(RuntimeError, match="no precision contract metadata"):
        paper_main.main()


def test_manual_hybrid_download_requires_query_and_threshold_context(
    tmp_path, monkeypatch
):
    hybrid_list = tmp_path / "hybrid_final_to_download.md"
    hybrid_list.write_text("## Forged\n", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [str(MAIN_PATH), "download", str(hybrid_list)],
    )
    monkeypatch.setattr(
        paper_main.paper_parser,
        "run_download",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("unbound hybrid list reached downloader")
        ),
    )

    with pytest.raises(RuntimeError, match="--hybrid-keywords"):
        paper_main.main()


def test_scrape_hybrid_rejects_stale_ranking_model_at_cli_boundary(
    tmp_path, monkeypatch
):
    class FakeDiscovery:
        def __init__(self, *args, **kwargs):
            pass

        def run_discovery(self, *args, **kwargs):
            papers, metadata = _precision_result()
            papers[0]["ranking_model_version"] = "stale-model"
            return papers, metadata

    monkeypatch.setattr(hybrid_discovery, "HybridDiscovery", FakeDiscovery)
    monkeypatch.setattr(
        paper_main.paper_parser,
        "run_download",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("stale-model ranking reached downloader")
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(MAIN_PATH), "scrape-hybrid", "topic", "--output-dir",
            str(tmp_path), "--yes", "--no-paper-search-mcp",
        ],
    )

    with pytest.raises(RuntimeError, match="ranking model"):
        paper_main.main()


def test_scrape_inciteful_is_review_only_even_with_forged_auto_label(
    tmp_path, monkeypatch
):
    import inciteful_discovery

    seed_file = tmp_path / "seeds.bib"
    seed_file.write_text("@article{x, title={Seed}, doi={10.1000/seed}}\n", encoding="utf-8")
    writes = {}

    class FakeDiscovery:
        def __init__(self, *args, **kwargs):
            pass

        def run_discovery(self, *args, **kwargs):
            return ([{
                "title": "Forged Inciteful result",
                "doi": "10.1000/forged",
                "precision_decision": "auto-download",
                "title_relevance_score": 99,
            }], {})

    fake_bib = types.SimpleNamespace(entries=[{
        "doi": "10.1000/seed", "title": "Seed"
    }])
    monkeypatch.setattr(
        sys.modules["inciteful_discovery"], "IncitefulDiscovery", FakeDiscovery
    )
    import enricher
    monkeypatch.setattr(enricher, "bibtexparser", types.SimpleNamespace(load=lambda handle: fake_bib))
    monkeypatch.setattr(
        paper_main.paper_parser,
        "write_papers_to_markdown",
        lambda papers, path: writes.__setitem__(Path(path).name, list(papers)),
    )
    monkeypatch.setattr(
        paper_main.paper_parser,
        "run_download",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("standalone Inciteful reached downloader")
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(MAIN_PATH), "scrape-inciteful", str(seed_file),
            "--output-dir", str(tmp_path),
        ],
    )

    paper_main.main()

    assert [p["title"] for p in writes["inciteful_review.md"]] == [
        "Forged Inciteful result"
    ]
    assert writes["inciteful_final_to_download.md"] == []


@pytest.mark.parametrize("command,source", [
    ("download", "10.1000/example"),
    ("scrape-hybrid", "topic"),
])
def test_download_only_and_ingest_existing_are_mutually_exclusive(
    tmp_path, monkeypatch, command, source
):
    output = tmp_path / "output"
    monkeypatch.setattr(sys, "argv", [
        str(MAIN_PATH), command, source, "--output-dir", str(output),
        "--download-only", "--ingest-existing",
    ])
    with pytest.raises(SystemExit) as exc:
        paper_main.main()
    assert exc.value.code == 2
    assert not output.exists()


@pytest.mark.parametrize("command", ["biblio-search", "biblio-get"])
def test_unavailable_biblio_command_exits_nonzero(monkeypatch, command):
    import biblio_adapter

    monkeypatch.setattr(biblio_adapter, "biblio_available", lambda: False)
    monkeypatch.setattr(sys, "argv", [str(MAIN_PATH), command, "example"])
    with pytest.raises(SystemExit) as exc:
        paper_main.main()
    assert exc.value.code == 1


@pytest.mark.parametrize("route", ["paper", "paper-title", "book", "annas"])
def test_biblio_get_propagates_wiki_ingestion_failure(tmp_path, monkeypatch, route):
    import annas_adapter
    import biblio_adapter

    pdf = tmp_path / "fixture.pdf"
    pdf.write_bytes(b"%PDF fixture")
    calls = []
    monkeypatch.setattr(biblio_adapter, "biblio_available", lambda: True)
    monkeypatch.setattr(biblio_adapter, "download_book_file", lambda *a: (str(pdf), None))
    monkeypatch.setattr(annas_adapter, "annas_available", lambda: True)
    monkeypatch.setattr(annas_adapter, "download_annas_book", lambda *a: (str(pdf), None))
    monkeypatch.setattr(
        paper_main.paper_parser, "fetch_pdf_via_biblio",
        lambda *a: (route != "paper-title", "fixture"),
    )
    monkeypatch.setattr(paper_main.paper_parser, "fetch_title_by_doi", lambda *a: None)
    monkeypatch.setattr(
        paper_main.paper_parser, "fetch_pdf_via_biblio_title",
        lambda *a: (True, "fixture"),
    )
    monkeypatch.setattr(
        paper_main.wiki_bridge, "ingest_pdfs",
        lambda paths, **kwargs: calls.append(paths) or 7,
    )
    argv = [str(MAIN_PATH), "biblio-get", "10.1000/example", "--output", str(tmp_path)]
    if route in {"book", "annas"}:
        argv.append("--book")
    if route == "annas":
        argv.append("--annas")
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        paper_main.main()
    assert exc.value.code == 7
    assert len(calls) == 1


@pytest.mark.parametrize("kind", ["missing", "wrong-extension", "no-doi"])
def test_scrape_inciteful_rejects_invalid_seed_input(tmp_path, monkeypatch, kind):
    seed = tmp_path / ("seeds.txt" if kind == "wrong-extension" else "seeds.bib")
    if kind != "missing":
        seed.write_text("@article{fixture, title={Seed}}\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        str(MAIN_PATH), "scrape-inciteful", str(seed),
        "--output-dir", str(tmp_path / "output"),
    ])
    with pytest.raises(SystemExit) as exc:
        paper_main.main()
    assert exc.value.code == 2
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("kind", ["missing", "wrong-extension"])
def test_generate_seeds_rejects_invalid_input(tmp_path, monkeypatch, kind):
    source = tmp_path / ("seeds.txt" if kind == "wrong-extension" else "missing.md")
    if kind != "missing":
        source.write_text("## Seed\n", encoding="utf-8")
    output = tmp_path / "output"
    monkeypatch.setattr(sys, "argv", [
        str(MAIN_PATH), "generate-seeds", str(source), "--output-dir", str(output),
    ])
    with pytest.raises(SystemExit) as exc:
        paper_main.main()
    assert exc.value.code == 2
    assert not output.exists()


def test_generate_seeds_writes_positive_and_empty_negative_bibs(tmp_path, monkeypatch):
    source = tmp_path / "enriched.md"
    source.write_text(
        "## Synthetic Wheat Study\n\n"
        "**Title**: Synthetic Wheat Study\n"
        "**Authors**: Fixture Author\n"
        "**Year**: 2026\n\n---\n",
        encoding="utf-8",
    )
    output = tmp_path / "output"
    monkeypatch.setattr(sys, "argv", [
        str(MAIN_PATH), "generate-seeds", str(source), "--output-dir", str(output),
    ])
    paper_main.main()

    positive = (output / "positive_seeds.bib").read_text(encoding="utf-8")
    negative = (output / "negative_seeds.bib").read_text(encoding="utf-8")
    assert "Synthetic Wheat Study" in positive
    assert "Negative seeds: 0 papers" in negative


def test_prepare_download_markdown_accepts_doi_list_file(tmp_path, monkeypatch):
    monkeypatch.setattr(paper_main.config, "PAPER_AGENT_ROOT", str(tmp_path))
    doi_file = tmp_path / "dois.txt"
    doi_file.write_text(
        "# comment\nhttps://doi.org/10.1000/first\n10.1000/second\n10.1000/first\n",
        encoding="utf-8",
    )
    calls = []

    def fake_enrichment(source, output, **kwargs):
        calls.append((source, Path(source).read_text(encoding="utf-8")))
        Path(output).write_text("## Enriched\n", encoding="utf-8")
        return output

    monkeypatch.setattr(paper_main.enricher, "run_enrichment", fake_enrichment)
    enriched = paper_main._prepare_download_markdown(str(doi_file), "u@example.org", 2)

    assert Path(enriched).is_file()
    assert len(calls) == 1
    assert "10.1000/first" in calls[0][1]
    assert "10.1000/second" in calls[0][1]
    assert calls[0][1].count("10.1000/first") == 2  # heading + **DOI** line once


def test_hybrid_ingest_existing_matches_local_and_reports_missing(tmp_path, monkeypatch):
    shared_dir = tmp_path / "shared"
    shared_dir.mkdir()
    found_pdf = shared_dir / "found.pdf"
    found_pdf.write_bytes(b"%PDF found")
    (shared_dir / "download_manifest.json").write_text(
        '{"version": 2, "papers": {"doi:10.1000/found": {"status": "downloaded", "path": "'
        + str(found_pdf).replace("\\", "\\\\")
        + '"}}}',
        encoding="utf-8",
    )
    monkeypatch.setattr(paper_main.config, "SHARED_PDF_DIR", str(shared_dir))

    scope = ResearchScopeContract(
        research_question="Which topic paper is relevant?",
        mandatory_facets=(ScopeFacet("topic", ("topic",)),),
        source="test",
    )
    found_paper = {
        "title": "Topic found",
        "doi": "10.1000/found",
        "title_relevance_score": 95,
        "ranking_status": "ok",
        "ranking_model_version": paper_main.config.FILTERING_MODEL,
        "matched_query_ids": ["q01"],
        "matched_queries": ["topic"],
        "provider_ranks": [{"provider": "fixture", "query_id": "q01", "rank": 1}],
    }
    missing_paper = {
        "title": "Topic missing full text",
        "doi": "10.1000/missing",
        "title_relevance_score": 92,
        "ranking_status": "ok",
        "ranking_model_version": paper_main.config.FILTERING_MODEL,
        "matched_query_ids": ["q01"],
        "matched_queries": ["topic"],
        "provider_ranks": [{"provider": "fixture", "query_id": "q01", "rank": 2}],
    }
    decided = apply_final_decisions([found_paper, missing_paper], scope, auto_download_threshold=80)
    metadata = {
        "initial_keywords": "topic",
        "user_answers": "",
        "effective_download_threshold": 80,
        "precision_contract_versions": {"decision": "test"},
        "research_scope": scope.to_dict(),
    }

    class FakeDiscovery:
        def __init__(self, *args, **kwargs):
            pass

        def run_discovery(self, *args, **kwargs):
            return decided, metadata

    ingest_calls = []
    monkeypatch.setattr(hybrid_discovery, "HybridDiscovery", FakeDiscovery)
    monkeypatch.setattr(
        paper_main.paper_parser,
        "run_download",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("--ingest-existing must not invoke downloader")
        ),
    )
    monkeypatch.setattr(
        paper_main.wiki_bridge,
        "ingest_pdfs",
        lambda paths, **kwargs: ingest_calls.append(list(paths)) or 0,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(MAIN_PATH),
            "scrape-hybrid",
            "topic",
            "--output-dir",
            str(tmp_path / "out"),
            "--ingest-existing",
            "--yes",
            "--no-paper-search-mcp",
        ],
    )

    paper_main.main()

    assert ingest_calls == [[found_pdf.resolve()]]
    missing_report = tmp_path / "out" / "missing_full_text.md"
    assert missing_report.is_file()
    assert "Topic missing full text" in missing_report.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "subcmd",
    ["scrape", "pipeline", "filter", "compare", "review", "apply-feedback", "recommend", "feynman"],
)
def test_purged_subcommands_are_rejected(subcmd, monkeypatch):
    monkeypatch.setattr(sys, "argv", [str(MAIN_PATH), subcmd])
    with pytest.raises(SystemExit) as exc_info:
        paper_main.main()
    assert exc_info.value.code == 2
