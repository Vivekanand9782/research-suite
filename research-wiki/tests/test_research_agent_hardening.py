"""Tests for deterministic research-wiki retrieval and citation graph queries."""

import json

import pytest

from research_agent import agent, wiki_tools


@pytest.fixture(autouse=True)
def isolated_corpus(tmp_path, monkeypatch):
    from research_retrieval import FullTextSearch

    wiki = tmp_path / "wiki"
    (wiki / "sources").mkdir(parents=True)
    (wiki / "sources" / "sample.md").write_text(
        "# Wheat seed dormancy\n\n## Results\n"
        + "TaPHS1 controls seed dormancy and preharvest sprouting in wheat. " * 40
    )
    monkeypatch.setattr(agent, "HERE", tmp_path)
    monkeypatch.setattr(wiki_tools, "WIKI_DIR", wiki)
    monkeypatch.setattr(wiki_tools, "_SEARCH", FullTextSearch(str(wiki)))


def test_refresh_raw_citation_graph_matches_only_unambiguous_edges(tmp_path, monkeypatch):
    from research_agent import citation_ingest_hook as hook

    raw = tmp_path / "raw" / "papers"
    raw.mkdir(parents=True)
    (raw / "source.md").write_text(
        '---\ndoi: "10.1234/self"\n---\n'
        "Own DOI 10.1234/self. Other DOI https://doi.org/10.1234/TARGET. "
        "Smith et al. (2020) and (Lee & Wong, 2019) and Doe and Brown (2022). "
        "Jones et al. (2021); ambiguous DOI 10.1234/duplicate.",
        encoding="utf-8",
    )
    (raw / "ignored.pre-agent.md").write_text("Smith et al. (2020)", encoding="utf-8")
    (raw / ".attic").mkdir()
    (raw / ".attic" / "ignored.md").write_text("Smith et al. (2020)", encoding="utf-8")
    (raw / ".pre-agent").mkdir()
    (raw / ".pre-agent" / "ignored.md").write_text("Smith et al. (2020)", encoding="utf-8")
    entries = {
        "source": {"doi": "10.1234/self", "first_author": "Self", "year": 2018},
        "doi_target": {"doi": "https://dx.doi.org/10.1234/target", "first_author": "Other", "year": 2017},
        "smith": {"doi": "", "first_author": "Smith", "year": 2020},
        "lee": {"doi": "", "first_author": "Lee", "year": 2019},
        "doe": {"doi": "", "first_author": "Doe", "year": 2022},
        "jones_a": {"doi": "10.1234/duplicate", "first_author": "Jones", "year": 2021},
        "jones_b": {"doi": "10.1234/duplicate", "first_author": "Jones", "year": 2021},
    }
    graph_path = tmp_path / "wiki" / "citation_network.json"
    previous = {
        "source": {"cites": [{"target": "legacy", "confidence": 0.11, "tier": 9}], "cited_by": []},
        "legacy": {"cites": [], "cited_by": [{"source": "source", "confidence": 0.11, "tier": 9}]},
    }
    graph_path.write_text(json.dumps({"papers": previous}), encoding="utf-8")
    monkeypatch.setattr(hook, "GRAPH_PATH", graph_path)
    monkeypatch.setattr(hook, "_load_index", lambda: {"index": entries})
    result = hook.refresh_from_raw_corpus(raw)
    assert result == {"papers_scanned": 1, "total_papers": 6, "new_papers": 4, "new_edges": 4, "total_edges": 5}
    graph = json.loads(graph_path.read_text())
    papers = graph["papers"]
    edges = {edge["target"]: edge for edge in papers["source"]["cites"]}
    assert edges["doi_target"] == {"target": "doi_target", "confidence": 0.95, "tier": 1}
    assert set(edges) == {"doi_target", "smith", "lee", "doe", "legacy"}
    assert edges["legacy"] == previous["source"]["cites"][0]
    assert graph["statistics"] == {"total_papers": 6, "papers_with_citations": 1,
                                    "papers_cited": 5, "total_edges": 5, "avg_citations_per_paper": 5.0}
    assert all(edges[target]["tier"] == 2 for target in ("smith", "lee", "doe"))
    assert all(papers[target]["cited_by"][0]["source"] == "source" for target in edges)
    again = hook.refresh_from_raw_corpus(raw)
    assert again["new_edges"] == again["new_papers"] == 0
    assert json.loads(graph_path.read_text())["papers"] == papers


@pytest.fixture
def citation_graph(tmp_path, monkeypatch):
    graph = {
        "papers": {
            "a": {"cites": [{"target": "b", "confidence": 0.9},
                            {"target": "c", "confidence": 0.8}]},
            "b": {"cited_by": [{"source": "a", "confidence": 0.9},
                               {"source": "e", "confidence": 0.7}],
                  "cites": [{"target": "d", "confidence": 0.6}]},
            "c": {"cited_by": [{"source": "a", "confidence": 0.8},
                               {"source": "e", "confidence": 0.5}]},
            "d": {"cited_by": [{"source": "b", "confidence": 0.6}]},
            "e": {"cites": [{"target": "b", "confidence": 0.7},
                            {"target": "c", "confidence": 0.5}]},
        }
    }
    (tmp_path / "wiki" / "citation_network.json").write_text(json.dumps(graph), encoding="utf-8")
    monkeypatch.setattr(wiki_tools, "_CITATION_GRAPH", None)
    return graph


@pytest.mark.parametrize(
    ("args", "action", "targets", "expected"),
    [
        (["--cites", "a"], "cites", ["a"], [{"target": "b", "confidence": 0.9},
                                                {"target": "c", "confidence": 0.8}]),
        (["--cited-by", "b"], "cited_by", ["b"], [{"source": "a", "confidence": 0.9},
                                                     {"source": "e", "confidence": 0.7}]),
        (["--related", "a", "--top-k", "1"], "related", ["a"],
         [{"paper": "e", "shared_citations": 2, "jaccard": 1.0}]),
        (["--chain", "a", "d", "--max-depth", "2"], "chain", ["a", "d"],
         {"path": ["a", "b", "d"], "length": 2}),
    ],
)
def test_citation_cli_json_and_markdown(citation_graph, capsys, args, action, targets, expected):
    assert agent.main(args + ["--json", "--no-llm", "--turns", "2", "--quiet"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "action": action, "targets": targets, "results": expected,
    }
    assert agent.main(args) == 0
    output = capsys.readouterr().out
    assert f"# Citation graph: {action}" in output
    assert f"Targets: {', '.join(targets)}" in output
    if action == "chain":
        assert "Count: 3" in output
        assert "Path: a -> b -> d" in output
    else:
        assert f"Count: {len(expected)}" in output
        for entry in expected:
            assert all(f"{key}: {value}" in output for key, value in entry.items())


def test_citation_chain_depth_and_errors(citation_graph, capsys):
    assert agent.main(["--chain", "a", "d", "--max-depth", "1", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["results"] == {
        "path": None, "error": "No path within depth 1",
    }
    assert agent.main(["--chain", "a", "missing"]) == 0
    output = capsys.readouterr().out
    assert "Count: 0" in output
    assert "Error: One or both papers not in graph" in output


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ([], "query is required unless a citation-graph flag"),
        (["query", "--cites", "a"], "cannot combine positional query with citation-graph flags"),
        (["", "--cites", "a"], "cannot combine positional query with citation-graph flags"),
        (["--cites", "a", "--cited-by", "b"], "not allowed with argument"),
        (["--cites", "a", "--max-depth", "0"], "--max-depth must be greater than zero"),
    ],
)
def test_citation_cli_validation(capsys, args, message):
    with pytest.raises(SystemExit) as exc:
        agent.main(args)
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_agent_local_deterministic_listing_and_session(tmp_path, monkeypatch):
    monkeypatch.setattr("socket.socket.connect", lambda *args, **kwargs: pytest.fail("network access"))
    result = agent.run("seed dormancy", top_k=3, quiet=True)
    assert "# Results for: seed dormancy" in result
    assert "deterministic local retrieval" in result
    assert "TaPHS1" in result
    session = next((tmp_path / "output").iterdir())
    assert (session / "answer.md").read_text() == result
    assert json.loads((session / "transcript.json").read_text()) == [
        {"query": "seed dormancy", "mode": "hybrid", "top_k": 3}
    ]


def test_agent_rejects_remote_llm():
    with pytest.raises(ValueError, match="local-only"):
        agent.run("seed dormancy", use_llm=True)


@pytest.mark.parametrize("kwargs", [{"top_k": 0}, {"max_turns": 0}])
def test_agent_rejects_nonpositive_limits(kwargs):
    with pytest.raises(ValueError, match="greater than zero"):
        agent.run("seed dormancy", **kwargs)
