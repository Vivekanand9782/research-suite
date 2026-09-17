import pytest

import hybrid_discovery
from hybrid_discovery import HybridDiscovery
from hybrid_precision import literal_scope_contract


class _Boom(RuntimeError):
    """Simulates an interruption during Stage 2 expansion."""


def _count(calls, name):
    calls[name] = calls.get(name, 0) + 1


def _install_fakes(monkeypatch, discovery, calls):
    def fake_question(*args, **kwargs):
        _count(calls, "question")
        return "RQ"

    def fake_queries(*args, **kwargs):
        _count(calls, "queries")
        discovery._last_query_report = {
            "contract_version": "test",
            "valid": True,
            "mode": "fixture",
            "attempts": 1,
            "errors": [],
            "query_count": 1,
        }
        return ["topic research"], ""

    def fake_search(queries):
        _count(calls, "search")
        return [{
            "title": "Topic research paper A",
            "doi": "10.1000/a",
            "matched_query_ids": ["q01"],
            "matched_queries": ["topic research"],
            "provider_ranks": [
                {"provider": "fixture", "query_id": "q01", "rank": 1}
            ],
        }]

    def fake_rank1(papers, question):
        _count(calls, "rank1")
        return [{
            **papers[0],
            "title_relevance_score": 95,
            "ranking_status": "ok",
            "ranking_model_version": "test-model",
        }]

    monkeypatch.setattr(discovery, "_generate_research_question", fake_question)
    monkeypatch.setattr(
        discovery,
        "_generate_scope_contract",
        lambda *args, **kwargs: literal_scope_contract("topic", "RQ"),
    )
    monkeypatch.setattr(discovery, "_generate_queries", fake_queries)
    monkeypatch.setattr(discovery, "_search_semantic_scholar", fake_search)
    monkeypatch.setattr(discovery, "_search_google_scholar", lambda queries: [])
    monkeypatch.setattr(discovery, "_rank_stage1_papers", fake_rank1)
    monkeypatch.setattr(
        hybrid_discovery.paper_parser,
        "write_papers_to_markdown",
        lambda papers, output: None,
    )


def _run_until_expansion_fails(tmp_path, monkeypatch, calls):
    discovery = HybridDiscovery(max_workers=1, network_workers=2)
    _install_fakes(monkeypatch, discovery, calls)
    monkeypatch.setattr(
        discovery,
        "_expand_via_inciteful",
        lambda *args, **kwargs: (_ for _ in ()).throw(_Boom("interrupted")),
    )
    with pytest.raises(_Boom):
        discovery.run_discovery(
            "topic",
            output_dir=str(tmp_path),
            non_interactive=True,
            run_synthesis=False,
            paper_search_mcp_enabled=False,
        )


def test_interrupted_run_resumes_from_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setenv("HYBRID_RESUME_ENABLED", "true")
    calls = {}

    _run_until_expansion_fails(tmp_path, monkeypatch, calls)

    assert calls == {"question": 1, "queries": 1, "search": 1, "rank1": 1}

    second = HybridDiscovery(max_workers=1, network_workers=2)
    _install_fakes(monkeypatch, second, calls)
    monkeypatch.setattr(
        second,
        "_expand_via_inciteful",
        lambda *args, **kwargs: [
            {"title": "Paper A", "doi": "10.1000/a", "title_relevance_score": 95},
            {"title": "Paper B", "doi": "10.1000/b", "source_seed_doi": "10.1000/a"},
        ],
    )
    monkeypatch.setattr(
        hybrid_discovery.enricher, "run_enrichment", lambda *a, **k: None
    )
    monkeypatch.setattr(
        hybrid_discovery.paper_parser,
        "parse_md_entries",
        lambda path: [
            {"title": "Paper A", "doi": "10.1000/a"},
            {"title": "Paper B", "doi": "10.1000/b"},
        ],
    )
    monkeypatch.setattr(
        second,
        "_rank_stage2_papers",
        lambda papers, question: [
            {**paper, "title_relevance_score": 90} for paper in papers
        ],
    )

    ranked, metadata = second.run_discovery(
        "topic",
        output_dir=str(tmp_path),
        non_interactive=True,
        run_synthesis=False,
        paper_search_mcp_enabled=False,
    )

    # Stages completed before the interruption must not run again.
    assert calls == {"question": 1, "queries": 1, "search": 1, "rank1": 1}
    assert len(ranked) == 2
    assert metadata["stage1_papers_found"] == 1


def test_resume_disabled_repeats_stages(tmp_path, monkeypatch):
    monkeypatch.setenv("HYBRID_RESUME_ENABLED", "false")
    calls = {}

    _run_until_expansion_fails(tmp_path, monkeypatch, calls)
    _run_until_expansion_fails(tmp_path, monkeypatch, calls)

    assert calls["search"] == 2
    assert calls["rank1"] == 2
    assert not (tmp_path / ".checkpoints" / "stage1_search.json").exists()
