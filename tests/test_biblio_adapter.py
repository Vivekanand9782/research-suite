"""Offline tests for the biblio-mcp adapter (no network, no node spawn)."""

import biblio_adapter as adapter


def test_disabled_channel_reports_unavailable(monkeypatch):
    monkeypatch.setenv("BIBLIO_ENABLED", "false")
    assert adapter.biblio_enabled() is False
    assert adapter.biblio_available() is False


def test_missing_node_reports_unavailable(monkeypatch):
    monkeypatch.setenv("BIBLIO_ENABLED", "true")
    monkeypatch.setattr(adapter.shutil, "which", lambda _cmd: None)
    assert adapter.biblio_available() is False


def test_missing_server_file_reports_unavailable(monkeypatch, tmp_path):
    monkeypatch.setenv("BIBLIO_ENABLED", "true")
    monkeypatch.setenv("BIBLIO_NODE_BIN", "node")
    monkeypatch.setattr(adapter.shutil, "which", lambda _cmd: "/usr/bin/node")
    monkeypatch.setenv("BIBLIO_SERVER_PATH", str(tmp_path / "nope.js"))
    assert adapter.biblio_available() is False


def test_tool_call_raises_when_unavailable(monkeypatch):
    monkeypatch.setenv("BIBLIO_ENABLED", "false")
    try:
        adapter.call_biblio_tool("get_paper", {"identifier": "10.1/x"})
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError when channel is disabled")


def test_search_helpers_fail_soft_without_network(monkeypatch):
    monkeypatch.setenv("BIBLIO_ENABLED", "false")
    assert adapter.search_biblio_papers("crispr wheat") == []
    assert adapter.search_biblio_books("dune") == []


def test_resolve_rejects_empty_identifier():
    pdf_url, mirrors, title, error = adapter.resolve_paper_pdf("  ")
    assert pdf_url is None and mirrors == [] and error


def test_resolve_fails_soft_when_disabled(monkeypatch):
    monkeypatch.setenv("BIBLIO_ENABLED", "false")
    pdf_url, mirrors, _title, error = adapter.resolve_paper_pdf("10.1/x")
    assert pdf_url is None and mirrors == [] and error


def test_book_helpers_reject_empty_md5():
    links, error = adapter.get_book_download_links("")
    assert links == [] and error
    path, error = adapter.download_book_file("  ", "/tmp")
    assert path is None and error


def test_bban_direct_url_shapes():
    assert adapter.bban_direct_url("10.1038/nature12373") == (
        "https://sci.bban.top/pdf/10.1038/nature12373.pdf"
    )
    assert adapter.bban_direct_url("") is None
    assert adapter.bban_direct_url(None) is None
    assert adapter._extract_doi("see https://doi.org/10.1234/abc. (2020)") == "10.1234/abc"
    assert adapter._extract_doi("no doi here") is None


def test_resolve_returns_bban_candidate_when_server_fails(monkeypatch):
    monkeypatch.setenv("BIBLIO_ENABLED", "true")
    monkeypatch.setattr(
        adapter,
        "call_biblio_tool",
        lambda *a, **k: {"ok": False, "error": "All mirrors failed"},
    )
    pdf_url, _mirrors, _title, error = adapter.resolve_paper_pdf(
        "10.1038/nature12373"
    )
    assert pdf_url == "https://sci.bban.top/pdf/10.1038/nature12373.pdf"
    assert error is None


def test_resolve_prefers_verified_url_over_bban_guess(monkeypatch):
    monkeypatch.setenv("BIBLIO_ENABLED", "true")
    monkeypatch.setattr(
        adapter,
        "call_biblio_tool",
        lambda *a, **k: {
            "ok": True,
            "data": {
                "pdfUrl": "https://elsewhere.example/p.pdf",
                "mirrors": ["https://sci-hub.ren/10.1%2Fx"],
                "title": "T",
            },
        },
    )
    pdf_url, mirrors, _title, error = adapter.resolve_paper_pdf("10.1234/x")
    assert pdf_url == "https://elsewhere.example/p.pdf"
    assert mirrors[0] == "https://sci.bban.top/pdf/10.1234/x.pdf"
    assert error is None


def test_resolve_title_without_doi_still_errors(monkeypatch):
    monkeypatch.setenv("BIBLIO_ENABLED", "true")
    monkeypatch.setattr(
        adapter,
        "call_biblio_tool",
        lambda *a, **k: {"ok": False, "error": "All mirrors failed"},
    )
    pdf_url, mirrors, _title, error = adapter.resolve_paper_pdf("some title")
    assert pdf_url is None and mirrors == [] and error


def test_parser_biblio_fetchers_skip_cleanly_when_disabled(monkeypatch):
    import parser as paper_parser

    monkeypatch.setenv("BIBLIO_ENABLED", "false")
    ok, reason = paper_parser.fetch_pdf_via_biblio("10.1/x", "/tmp/x.pdf")
    assert ok is False and reason
    ok, reason = paper_parser.fetch_pdf_via_biblio_title("some title", "/tmp/x.pdf")
    assert ok is False and reason


def test_parser_biblio_fetchers_reject_empty_input():
    import parser as paper_parser

    ok, _reason = paper_parser.fetch_pdf_via_biblio("", "/tmp/x.pdf")
    assert ok is False
    ok, _reason = paper_parser.fetch_pdf_via_biblio_title("N/A", "/tmp/x.pdf")
    assert ok is False
