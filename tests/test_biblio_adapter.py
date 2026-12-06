"""Offline tests for the biblio-mcp adapter (no network, no node spawn)."""

import sys
from textwrap import dedent

import biblio_adapter as adapter
import pytest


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


@pytest.fixture
def fake_biblio_server(monkeypatch, tmp_path):
    script = tmp_path / "biblio_server.py"
    script.write_text(dedent("""\
        import json
        import os
        import sys
        import time
        from pathlib import Path

        stall_at = os.environ.get("FAKE_BIBLIO_STALL_AT")

        def maybe_stall(method):
            if stall_at == method:
                time.sleep(2)
                Path(__file__).with_suffix(".resumed").touch()

        request = json.loads(sys.stdin.readline())
        assert request["method"] == "initialize"
        maybe_stall("initialize")
        print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": {}}), flush=True)

        notification = json.loads(sys.stdin.readline())
        assert notification["method"] == "notifications/initialized"
        request = json.loads(sys.stdin.readline())
        assert request["method"] == "tools/call"
        assert request["params"] == {"name": "test_tool", "arguments": {"query": "a paper"}}
        maybe_stall("tools/call")
        print(json.dumps({
            "jsonrpc": "2.0",
            "id": request["id"],
            "result": {"content": [{"type": "text", "text": '{"answer": 42}'}]},
        }), flush=True)
        """), encoding="utf-8")
    monkeypatch.setenv("BIBLIO_ENABLED", "true")
    monkeypatch.setenv("BIBLIO_NODE_BIN", sys.executable)
    monkeypatch.setenv("BIBLIO_SERVER_PATH", str(script))
    monkeypatch.delenv("FAKE_BIBLIO_STALL_AT", raising=False)
    return script.with_suffix(".resumed")


@pytest.mark.parametrize(("stall_at", "configured", "timeout"), [
    ("initialize", "1", None),
    ("tools/call", "10", 1),
])
def test_tool_call_times_out(
    fake_biblio_server, monkeypatch, stall_at, configured, timeout
):
    monkeypatch.setenv("FAKE_BIBLIO_STALL_AT", stall_at)
    monkeypatch.setenv("BIBLIO_TIMEOUT_SECONDS", configured)

    result = adapter.call_biblio_tool("test_tool", {"query": "a paper"}, timeout=timeout)

    assert result == {"ok": False, "error": "biblio RPC failed: timed out after 1 seconds"}
    assert not fake_biblio_server.exists()


def test_tool_call_returns_response_within_timeout(fake_biblio_server):
    result = adapter.call_biblio_tool("test_tool", {"query": "a paper"}, timeout=5)

    assert result == {"ok": True, "data": {"answer": 42}}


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


BIBLIO_CLI_COMMANDS = [
    ["biblio-search", "crispr wheat"],
    ["biblio-search", "dune", "--kind", "books"],
    ["biblio-get", "10.1038/nature12373"],
    ["biblio-get", "d41d8cd98f00b204e9800998ecf8427e", "--book"],
]


def _fail_if_called(*_args, **_kwargs):
    raise AssertionError("biblio work attempted while the channel is unavailable")


@pytest.mark.parametrize("argv", BIBLIO_CLI_COMMANDS)
def test_biblio_cli_exits_nonzero_when_channel_unavailable(argv, monkeypatch, capsys):
    import main as paper_main

    monkeypatch.setattr(adapter, "biblio_available", lambda: False)
    for name in ("search_biblio_papers", "search_biblio_books", "download_book_file"):
        monkeypatch.setattr(adapter, name, _fail_if_called)
    monkeypatch.setattr(paper_main.paper_parser, "fetch_pdf_via_biblio", _fail_if_called)
    monkeypatch.setattr(sys, "argv", ["paper-agent", *argv])

    with pytest.raises(SystemExit) as exc_info:
        paper_main.main()

    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert "Biblio channel unavailable" in captured.err
    assert captured.out == ""


def test_biblio_search_annas_exits_nonzero_when_annas_unavailable(monkeypatch, capsys):
    import annas_adapter
    import main as paper_main

    monkeypatch.setattr(adapter, "biblio_available", lambda: True)
    monkeypatch.setattr(annas_adapter, "annas_available", lambda: False)
    monkeypatch.setattr(annas_adapter, "search_annas_books", _fail_if_called)
    monkeypatch.setattr(adapter, "search_biblio_books", _fail_if_called)
    monkeypatch.setattr(
        sys, "argv", ["paper-agent", "biblio-search", "dune", "--kind", "books", "--annas"]
    )

    with pytest.raises(SystemExit) as exc_info:
        paper_main.main()

    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert "Anna's channel unavailable" in captured.err
    assert captured.out == ""


@pytest.mark.parametrize("argv", BIBLIO_CLI_COMMANDS)
def test_biblio_cli_process_exit_code_when_disabled(argv, tmp_path):
    import os
    import subprocess
    from pathlib import Path

    main_path = Path(__file__).resolve().parents[1] / "src" / "main.py"
    env = dict(os.environ)
    env.update({
        "BIBLIO_ENABLED": "false",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PAPER_AGENT_AUTO_INGEST": "false",
    })
    result = subprocess.run(
        [sys.executable, str(main_path), *argv],
        text=True,
        capture_output=True,
        env=env,
        cwd=tmp_path,
        timeout=60,
        check=False,
    )

    assert result.returncode == 1, (result.stdout, result.stderr)
    assert "Biblio channel unavailable" in result.stderr
