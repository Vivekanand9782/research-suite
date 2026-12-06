"""Offline regressions for the 2026-10-29 local-rag audit."""

import json
import runpy
import sqlite3
from unittest.mock import patch

import pytest

from research_agent import agent, verifier, wiki_tools
from research_agent import citation_ingest_hook as hook
from research_retrieval import FullTextSearch
from sentence_verifier import verify_summary_against_source


EVIDENCE = "TaPHS1 controls seed dormancy in wheat."
UNSUPPORTED = "Quantum zebras manufacture lunar cheese using invisible turbines."


@pytest.fixture
def agent_env(tmp_path, monkeypatch):
    wiki = tmp_path / "wiki"
    (wiki / "sources").mkdir(parents=True)
    (wiki / "sources" / "sample.md").write_text(EVIDENCE)
    monkeypatch.setattr(agent, "HERE", tmp_path)
    monkeypatch.setattr(wiki_tools, "WIKI_DIR", wiki)
    monkeypatch.setattr(wiki_tools, "wiki_stats", lambda: {"pages": {}})
    hits = [{"path": "sources/sample.md", "title": "Sample", "snippet": EVIDENCE}]
    monkeypatch.setattr(wiki_tools, "wiki_search", lambda *a, **kw: hits)
    monkeypatch.setitem(wiki_tools.TOOLS["wiki_search"], "fn", lambda *a, **kw: hits)
    return tmp_path


@pytest.mark.parametrize(("claim", "source"), [
    ("TaPHS1 does not control seed dormancy in wheat.", EVIDENCE),
    (EVIDENCE, "TaPHS1 does not control seed dormancy in wheat."),
    ("Editing efficiency reached 5% in wheat embryos.", "Editing efficiency reached 15% in wheat embryos."),
    ("Editing efficiency reached 15% in wheat embryos.", "Editing efficiency reached 15 in wheat embryos."),
    ("The QTL had LOD = 12.4 in wheat.", "The QTL had LOD = 112.4 in wheat."),
    ("Editing efficiency reached 5% in wheat embryos.", "Editing efficiency reached 15% in wheat embryos. The control contained 5% sucrose."),
])
def test_contradictions_and_numeric_substrings_fail(claim, source):
    assert verify_summary_against_source([claim], source).confidence == 0


def test_faithful_claim_survives_unrelated_negative_sentence():
    source = EVIDENCE + " No yield improvement was observed."
    assert verify_summary_against_source([EVIDENCE], source).confidence == 1
    negative = "TaPHS1 does not control seed dormancy in wheat."
    assert verify_summary_against_source([negative], negative).confidence == 1
    wrapped = "TaPHS1 controls seed\ndormancy in wheat."
    assert verify_summary_against_source([EVIDENCE], wrapped).confidence == 1
    assert verify_summary_against_source(
        ["Editing efficiency reached 15% in wheat."],
        "Editing efficiency reached 15 % in wheat.",
    ).confidence == 1


def test_one_unsupported_sentence_cannot_hide_in_supported_majority():
    answer = " ".join([EVIDENCE] * 3 + [UNSUPPORTED])
    report = verifier.verify_answer(answer, [EVIDENCE], set(), threshold=0.75)
    assert report.confidence == 0.75
    assert not report.ok


def test_raw_citations_require_existence_and_retrieval():
    answer = EVIDENCE + "\n\nReferences:\nraw/papers/sample.md"
    for paths, exists in [(set(), True), ({"raw/papers/sample.md"}, False)]:
        report = verifier.verify_answer(answer, [EVIDENCE], paths, path_exists=lambda p: exists)
        assert not report.ok
        assert report.invalid_citations == ["raw/papers/sample.md"]
    assert verifier.verify_answer(answer, [EVIDENCE], {"raw/papers/sample.md"}, path_exists=lambda p: True).ok


def test_empty_retrieved_set_differs_from_untracked():
    answer = EVIDENCE + "\n\nReferences:\nsources/sample.md"
    assert not verifier.verify_answer(answer, [EVIDENCE], set(), path_exists=lambda p: True).ok
    assert verifier.verify_answer(answer, [EVIDENCE], None, path_exists=lambda p: True).ok


@pytest.mark.usefixtures("requires_passage_sqlite")
def test_readers_accept_search_paths_and_reject_escapes(tmp_path, monkeypatch):
    wiki = tmp_path / "wiki"
    (wiki / "sources").mkdir(parents=True)
    page = wiki / "sources" / "sample.md"
    page.write_text("# Wheat\n\n## Results\n" + EVIDENCE * 40)
    raw = tmp_path / "raw" / "papers" / "sample.md"
    raw.parent.mkdir(parents=True)
    raw.write_text(EVIDENCE)
    monkeypatch.setattr(wiki_tools, "WIKI_DIR", wiki)
    engine = FullTextSearch(str(wiki))
    monkeypatch.setattr(wiki_tools, "_SEARCH", engine)
    hits = wiki_tools.wiki_search("TaPHS1 wheat dormancy", mode="summary")
    assert hits
    assert EVIDENCE in wiki_tools.read_page(hits[0]["path"])
    assert wiki_tools.read_lines("raw/papers/sample.md", 1, 1) == EVIDENCE
    assert wiki_tools.read_page("wiki/sources/sample.md") == page.read_text()
    assert agent._path_exists("raw/papers/sample.md")
    outside = tmp_path.parent / "outside.md"
    with pytest.raises(ValueError):
        wiki_tools._safe_path(str(outside))
    with pytest.raises(ValueError):
        wiki_tools._safe_path("sources/../../../outside.md")
    (wiki / "sources" / "escape.md").symlink_to(outside)
    with pytest.raises(ValueError):
        wiki_tools._safe_path("sources/escape.md")


def test_sessions_do_not_overwrite(agent_env):
    with patch.object(agent.time, "time", return_value=1000):
        first = agent._save_session("same", [{"run": 1}], "first")
        second = agent._save_session("same", [{"run": 2}], "second")
    assert first != second
    assert (first / "answer.md").read_text() == "first"
    assert (second / "answer.md").read_text() == "second"


@pytest.mark.usefixtures("requires_passage_sqlite")
def test_warm_summary_search_refreshes(tmp_path, monkeypatch):
    monkeypatch.setenv("WIKI_SEARCH_VALIDATION_INTERVAL", "0")
    wiki = tmp_path / "wiki"
    (wiki / "sources").mkdir(parents=True)
    page = wiki / "sources" / "sample.md"
    page.write_text("# Wheat\n\n## Results\n" + EVIDENCE * 40)
    search = FullTextSearch(str(wiki))
    assert search.search("TaPHS1", mode="summary")
    assert not search.search("Zqxnovelallele", mode="summary")
    page.write_text(page.read_text() + "\nZqxnovelallele controls dormancy.\n")
    assert search.search("Zqxnovelallele", mode="summary")
    page.unlink()
    assert not search.search("TaPHS1", mode="summary")


def test_requested_search_settings_are_enforced(agent_env, monkeypatch):
    calls = []
    def search(query, **kwargs):
        calls.append((query, kwargs))
        return []
    monkeypatch.setattr(wiki_tools, "wiki_search", search)
    agent.run("wheat", mode="evidence", top_k=2, quiet=True)
    assert calls == [("wheat", {"mode": "evidence", "top_k": 2})]


@pytest.mark.usefixtures("requires_passage_sqlite")
def test_quiet_cli_prints_answer(agent_env, monkeypatch, capsys):
    assert agent.main(["wheat", "--no-llm", "--quiet"]) == 0
    output = capsys.readouterr().out
    assert "# Results for: wheat" in output
    assert "Wiki:" not in output


def test_citation_hook_uses_metadata_db_and_is_idempotent(tmp_path, monkeypatch):
    wiki = tmp_path / "wiki"
    (wiki / "sources").mkdir(parents=True)
    (wiki / "sources" / "new.md").write_text("# New\n\n## Key References\nSmith et al. (2020). A wheat study.\n")
    db = tmp_path / "metadata.sqlite3"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE paper_metadata (slug TEXT, title TEXT, first_author TEXT, year INTEGER, doi TEXT)")
        conn.execute("INSERT INTO paper_metadata VALUES ('smith_2020', 'A wheat study', 'Smith', 2020, '')")
    graph_path = wiki / "citation_network.json"
    monkeypatch.setattr(hook, "WIKI_DIR", wiki)
    monkeypatch.setattr(hook, "GRAPH_PATH", graph_path)
    monkeypatch.setattr(hook, "INDEX_PATH", db)
    assert hook.hook_new_paper("new")["outgoing"] == 1
    assert hook.hook_new_paper("new")["outgoing"] == 0
    graph = json.loads(graph_path.read_text())
    assert graph["papers"]["smith_2020"]["cited_by"][0]["source"] == "new"
    original = graph_path.read_bytes()
    monkeypatch.setattr(hook, "INDEX_PATH", tmp_path / "missing.sqlite3")
    result = hook.hook_new_paper("new")
    assert result["errors"]
    assert graph_path.read_bytes() == original


def test_citation_hook_respects_root_override(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTIGRAVITY_ROOT", str(tmp_path))
    namespace = runpy.run_path(hook.__file__)
    assert namespace["WIKI_DIR"] == tmp_path / "research-wiki" / "wiki"
    assert namespace["INDEX_PATH"] == tmp_path / "research-wiki" / "raw" / "raw_passage_index.sqlite3"


def test_graph_replace_failure_preserves_previous_graph(tmp_path, monkeypatch):
    graph_path = tmp_path / "citation_network.json"
    graph_path.write_text('{"papers": {"existing": {}}}')
    original = graph_path.read_bytes()
    monkeypatch.setattr(hook, "GRAPH_PATH", graph_path)
    with patch.object(hook.os, "replace", side_effect=OSError("replace failed")):
        with pytest.raises(OSError, match="replace failed"):
            hook._save_graph({"papers": {}})
    assert graph_path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [graph_path]
