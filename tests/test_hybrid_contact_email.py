import asyncio
import json
import sys
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest
import requests

import enricher
import hybrid_discovery
import main
import paper_search_mcp_adapter
import parser
import scholarly_search
import ssrf_policy
from test_cli import _precision_result


CONTACT = "paper+cli@institution.edu"
DEFAULT = "default@institution.edu"
UNPAYWALL = "unpaywall@institution.edu"


@pytest.mark.parametrize("email", [None, CONTACT])
def test_hybrid_cli_passes_contact_to_discovery_and_download(tmp_path, monkeypatch, email):
    captured = {}

    class Discovery:
        def __init__(self, **kwargs):
            captured["discovery"] = kwargs.get("contact_email")

        def run_discovery(self, *args, **kwargs):
            return _precision_result()

    def download(*args, **kwargs):
        captured["download"] = kwargs.get("contact_email")
        return {"errors": 0}

    monkeypatch.setattr(hybrid_discovery, "HybridDiscovery", Discovery)
    monkeypatch.setattr(main.paper_parser, "run_download", download)
    monkeypatch.setattr(main, "_consolidate_pdfs", lambda *args: None)
    args = ["paper-agent", "scrape-hybrid", "topic", "--download-only", "--output-dir", str(tmp_path)]
    if email:
        args.extend(("--email", email))
    monkeypatch.setattr(sys, "argv", args)
    main.main()

    assert captured == {"discovery": email, "download": email}


@pytest.mark.parametrize("email", [None, CONTACT])
def test_hybrid_search_sends_contact_in_openalex_and_crossref_requests(monkeypatch, email):
    calls = []

    def get(url, *, params, headers, timeout):
        calls.append((urlsplit(url).hostname, params["mailto"], headers["User-Agent"]))
        return SimpleNamespace(status_code=200, json=lambda: {})

    monkeypatch.setenv("DEFAULT_EMAIL", DEFAULT)
    monkeypatch.setattr(scholarly_search, "_session", lambda: SimpleNamespace(get=get))
    monkeypatch.setattr(scholarly_search, "_throttle_openalex", lambda *args: None)
    discovery = hybrid_discovery.HybridDiscovery(network_workers=1, contact_email=email)
    discovery._search_open_scholarly(["topic"])

    assert {host for host, _, _ in calls} == {"api.openalex.org", "api.crossref.org"}
    assert all(contact == (email or DEFAULT) and contact in agent for _, contact, agent in calls)
    assert scholarly_search.os.environ["DEFAULT_EMAIL"] == DEFAULT


@pytest.mark.parametrize("email", [None, CONTACT])
def test_enrichment_sends_contact_in_requests(tmp_path, monkeypatch, email):
    source = tmp_path / "papers.md"
    source.write_text("## Paper\n\n**Title**: Paper\n**DOI**: 10.1000/test\n**ISBN**: 123\n")
    calls = []

    def get(url, *, headers, params=None, **kwargs):
        parts = urlsplit(url)
        query = {key: values[0] for key, values in parse_qs(parts.query).items()}
        calls.append((parts.hostname, parts.path, (params or query).get("mailto"), headers["User-Agent"]))
        payload = {}
        if parts.hostname == "api.crossref.org":
            payload = {"status": "ok", "message": {"DOI": "10.1000/test", "title": ["Paper"]}}
        return SimpleNamespace(status_code=200, json=lambda: payload)

    monkeypatch.setattr(enricher.config, "DEFAULT_EMAIL", DEFAULT)
    monkeypatch.setenv("PAPER_AGENT_OPENALEX_BATCH_ENRICH", "true")
    monkeypatch.setattr(enricher, "_get_enricher_session", lambda: SimpleNamespace(get=get))
    monkeypatch.setattr(enricher, "TINYFISH_AVAILABLE", False, raising=False)
    monkeypatch.setattr("tinyfish_adapter.fetch_page_markdown", lambda *args, **kw: "")
    enricher.run_enrichment(str(source), str(source), contact_email=email)

    assert {host for host, _, _, _ in calls} == {"api.openalex.org", "api.crossref.org", "openlibrary.org"}
    assert {path for host, path, _, _ in calls if host == "api.openalex.org"} == {
        "/works", "/works/https://doi.org/10.1000/test",
    }
    for host, _, contact, agent in calls:
        if host == "openlibrary.org":
            assert contact is None
            assert ("mailto:" in agent) == bool(email)
            if email:
                assert email in agent
        else:
            assert contact == (email or DEFAULT)
            assert contact in agent


@pytest.mark.parametrize("email", [None, CONTACT])
def test_download_worker_contact_and_provider_fallbacks(tmp_path, monkeypatch, email):
    source = tmp_path / "papers.md"
    source.write_text("## Paper\n\n**Title**: Paper\n**DOI**: 10.1000/test\n")
    calls = {}

    def record(url, *, headers=None, **kwargs):
        parts = urlsplit(url)
        calls[(parts.hostname, parts.path)] = (
            parse_qs(parts.query, keep_blank_values=True),
            requests.structures.CaseInsensitiveDict(headers or {}).get("User-Agent"),
        )
        return SimpleNamespace(status_code=404)

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return json.dumps({}).encode()

    def urlopen(request, **kwargs):
        record(request.full_url, headers=request.headers)
        return Response()

    def resolvers(entry, output_path):
        doi = entry["doi"]
        for call in (
            parser.fetch_pdf_from_unpaywall_api, parser.fetch_pdf_from_openalex,
            parser.fetch_pdf_from_crossref, parser.fetch_pdf_from_ncbi, parser.fetch_pdf_from_core,
        ):
            call(doi, output_path)
        parser.fetch_doi_from_crossref("Paper")
        parser.fetch_doi_from_openalex("Paper")
        return False, None

    monkeypatch.setenv("UNPAYWALL_EMAIL", UNPAYWALL)
    monkeypatch.setattr(parser.config, "DEFAULT_EMAIL", DEFAULT)
    monkeypatch.setattr(parser.config, "SOURCE_TITLES_WORKBOOK", tmp_path / "titles.xlsx")
    session = SimpleNamespace(get=record, post=record)
    monkeypatch.setattr(parser, "_get_session", lambda: session)
    monkeypatch.setattr(ssrf_policy, "_get_session", lambda: session)
    monkeypatch.setattr(parser.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(parser, "download_pdf", resolvers)
    result = parser.run_download(str(source), str(tmp_path / "pdfs"), max_workers=1, contact_email=email)

    assert result["errors"] == 0
    assert calls[("api.unpaywall.org", "/v2/10.1000/test")][0]["email"] == [email or UNPAYWALL]
    assert calls[("api.openalex.org", "/works/https://doi.org/10.1000%2Ftest")][0]["mailto"] == [email or DEFAULT]
    assert calls[("api.openalex.org", "/works")][0]["mailto"] == [email or DEFAULT]
    assert (email or UNPAYWALL) in calls[("api.crossref.org", "/works/10.1000%2Ftest")][1]
    assert (email or DEFAULT) in calls[("api.crossref.org", "/works")][1]
    assert calls[("eutils.ncbi.nlm.nih.gov", "/entrez/eutils/esearch.fcgi")][0].get("email") == ([email] if email else None)
    core_agent = calls[("api.core.ac.uk", "/v3/discover")][1]
    assert core_agent == (f"PaperAgent/1.0 (mailto:{email})" if email else None)
    assert parser._configured_contact_email() == UNPAYWALL


@pytest.mark.parametrize("email", [None, CONTACT])
def test_mcp_unpaywall_resolver_preserves_explicit_and_provider_contacts(monkeypatch, email):
    pytest.importorskip("paper_search_mcp")
    captured = []

    def get(session, url, *, params, **kwargs):
        captured.append(params["email"])
        return SimpleNamespace(
            status_code=200,
            raise_for_status=lambda: None,
            json=lambda: {"best_oa_location": {"url_for_pdf": "https://publisher.invalid/open.pdf"}},
        )

    monkeypatch.setenv("PAPER_SEARCH_MCP_UNPAYWALL_EMAIL", UNPAYWALL)
    monkeypatch.setattr(parser, "_MCP_DOWNLOAD_ENABLED", True)
    monkeypatch.setattr(parser, "_download_contact_email", lambda: email)
    monkeypatch.setattr(parser, "_download_from_url_candidates", lambda *args, **kwargs: (True, "fixture"))
    monkeypatch.setattr(requests.Session, "get", get)
    loop = asyncio.new_event_loop()
    monkeypatch.setattr(parser.asyncio, "get_event_loop", lambda: loop)
    try:
        assert parser.fetch_pdf_from_mcp("10.1000/test", "Paper", "unused.pdf") == (True, "fixture")
    finally:
        loop.close()
    assert captured == [email or UNPAYWALL]


@pytest.mark.parametrize("email", [None, CONTACT])
def test_mcp_connectors_use_per_instance_contact(monkeypatch, email):
    pytest.importorskip("paper_search_mcp")
    from paper_search_mcp.academic_platforms import pubmed

    calls = []

    class Response:
        status_code = 200
        content = b"<result><Id>1</Id></result>"
        text = content.decode()

        def json(self):
            return {}

        def raise_for_status(self):
            pass

    def get(session, url, params=None, **kwargs):
        calls.append((url, params or {}, session.headers.get("User-Agent")))
        return Response()

    monkeypatch.setattr(requests.Session, "get", get)
    monkeypatch.setattr(pubmed, "requests", SimpleNamespace(get=lambda url, **kw: get(SimpleNamespace(headers={}), url, **kw)))
    discovery = hybrid_discovery.HybridDiscovery(network_workers=1, contact_email=email)
    discovery._search_paper_search_mcp(["topic"], sources=("crossref", "openalex", "pubmed", "pmc", "arxiv", "europepmc", "core"))

    by_url = {url: (params, agent) for url, params, agent in calls}
    assert by_url["https://api.crossref.org/works"][0]["mailto"] == (email or "paper-search@example.org")
    assert by_url["https://api.openalex.org/works"][0].get("mailto") == email
    for url in ("esearch.fcgi", "efetch.fcgi", "esummary.fcgi"):
        requests_to_endpoint = [(key, params) for key, params, _ in calls if url in key]
        assert requests_to_endpoint
        for key, params in requests_to_endpoint:
            if params["db"] == "pubmed":
                assert parse_qs(urlsplit(key).query).get("email") == ([email] if email else None)
            else:
                assert params["email"] == (email or "openags@example.com")
    for url in (
        ("https" if email else "http") + "://export.arxiv.org/api/query",
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search", "https://api.core.ac.uk/v3/search/works",
    ):
        assert (email or "openags@example.com") in by_url[url][1]
    unconfigured = paper_search_mcp_adapter.PaperSearchMCPAdapter(sources="openalex")
    assert CONTACT not in unconfigured._create_searcher("openalex").session.headers["User-Agent"]


def test_mcp_subprocess_entrypoint_passes_contact_to_upstream_search(monkeypatch, capsys):
    cli = pytest.importorskip("paper_search_mcp.cli")
    captured = []

    def get(session, url, *, params, **kwargs):
        captured.append(params["mailto"])
        return SimpleNamespace(status_code=200, json=lambda: {"results": []})

    def run(cmd, *, env, **kwargs):
        with monkeypatch.context() as child:
            child.setattr(sys, "argv", [cmd[1], *cmd[3:]])
            child.setenv("PAPER_AGENT_MCP_CONTACT_EMAIL", env["PAPER_AGENT_MCP_CONTACT_EMAIL"])
            child.setattr(cli, "SEARCHERS", {})
            with pytest.raises(SystemExit) as exit_info:
                exec(cmd[2], {})
        output = capsys.readouterr()
        return SimpleNamespace(returncode=exit_info.value.code, stdout=output.out, stderr=output.err)

    monkeypatch.setattr(requests.Session, "get", get)
    monkeypatch.setattr(paper_search_mcp_adapter.subprocess, "run", run)
    monkeypatch.setattr(paper_search_mcp_adapter, "_find_subprocess_python", lambda: sys.executable)
    adapter = paper_search_mcp_adapter.PaperSearchMCPAdapter(sources="openalex", contact_email=CONTACT)
    adapter._search_queries_subprocess(["topic"])
    assert captured == [CONTACT]
    assert adapter.last_report["mode"] == "subprocess"
