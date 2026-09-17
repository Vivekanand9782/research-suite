import json

from hybrid_discovery import HybridDiscovery


def test_network_workers_are_independent_from_llm_workers(monkeypatch):
    monkeypatch.setenv("HYBRID_NETWORK_WORKERS", "4")

    discovery = HybridDiscovery(max_workers=1)

    assert discovery.max_workers == 1
    assert discovery.network_workers == 4


def test_generated_queries_repair_oversized_response_to_configured_cap(monkeypatch):
    monkeypatch.setenv("HYBRID_MAX_GENERATED_QUERIES", "5")
    discovery = HybridDiscovery(max_workers=1)
    oversized = {
        "count": 10,
        "queries": [
            {"id": f"q{index:02d}", "query": f"topic aspect {index}"}
            for index in range(1, 11)
        ],
    }
    repaired = {
        "count": 5,
        "queries": [
            {"id": f"q{index:02d}", "query": f"topic aspect {index}"}
            for index in range(1, 6)
        ],
        "explanation": "bounded coverage",
    }
    responses = iter([json.dumps(oversized), json.dumps(repaired)])
    monkeypatch.setattr(discovery, "_ai", lambda _prompt: next(responses))

    queries, explanation = discovery._generate_queries("topic")

    assert queries == [f"topic aspect {index}" for index in range(1, 6)]
    assert explanation == "bounded coverage"
    assert discovery._last_query_report["mode"] == "repaired"


def test_stage1_seed_limit_keeps_highest_ranked(monkeypatch):
    monkeypatch.setenv("HYBRID_STAGE1_SEED_LIMIT", "3")
    discovery = HybridDiscovery(max_workers=1)
    papers = [
        {
            "paper_id": index,
            "doi": f"10.1000/seed{index}",
            "title_relevance_score": score,
            "ranking_status": "ok",
            "ranking_model_version": "test-model",
            "matched_query_ids": ["q01"],
            "matched_queries": ["topic query"],
            "provider_ranks": [
                {"provider": "fixture", "query_id": "q01", "rank": 1}
            ],
            "scope_gate_status": "pass",
            "exclusion_hit": False,
            "exclusion_evidence": [],
            "missing_mandatory_facets": [],
            "mandatory_facets": {
                "fixture": {
                    "required": True,
                    "matched": True,
                    "evidence_terms": ["topic"],
                }
            },
        }
        for index, score in enumerate([99, 95, 90, 85, 80, 70])
    ]

    seeds = discovery._select_stage1_seeds(papers, threshold=75)

    assert [paper["paper_id"] for paper in seeds] == [0, 1, 2]


def test_query_sanitization_strips_trailing_punctuation():
    raw_query = "1. **wheat preharvest sprouting dormancy?**"
    sanitized = HybridDiscovery._sanitize_query(raw_query)
    assert sanitized == "wheat preharvest sprouting dormancy"


def test_inciteful_discovery_parallelizes_seeds(monkeypatch):
    import inciteful_discovery

    calls = []

    def fake_fetch_recs(dois, limit_per_channel=50):
        calls.append(dois[0])
        return [{"doi": f"rec-{dois[0]}", "title": f"Rec for {dois[0]}", "year": "2022"}]

    def fake_fetch_citations(doi):
        return [{"doi": f"ref-{doi}", "title": f"Ref for {doi}", "year": "2021"}]

    monkeypatch.setattr(inciteful_discovery, "fetch_recommendations", fake_fetch_recs)
    monkeypatch.setattr(inciteful_discovery, "fetch_direct_citations", fake_fetch_citations)

    discovery = inciteful_discovery.IncitefulDiscovery(num_related=10, max_workers=4, include_citations=True)
    seeds = [
        {"doi": f"10.1000/seed{i}", "title": f"Seed {i}"}
        for i in range(5)
    ]
    # Mock parser write, research question gen, and enricher in run_discovery
    monkeypatch.setattr(inciteful_discovery.paper_parser, "write_papers_to_markdown", lambda *args, **kwargs: None)
    monkeypatch.setattr(inciteful_discovery.enricher, "run_enrichment", lambda *args, **kwargs: None)
    monkeypatch.setattr(inciteful_discovery.paper_parser, "parse_md_entries", lambda *args, **kwargs: [])
    monkeypatch.setattr(inciteful_discovery.title_ranker.TitleRanker, "rank_papers", lambda *args, **kwargs: [])
    monkeypatch.setattr(discovery, "_generate_research_question", lambda *args, **kwargs: "test question")

    ranked, metadata = discovery.run_discovery(seeds, output_dir="/tmp/test_inciteful_disc")
    assert metadata["num_seeds"] == 5
    assert metadata["total_similar"] == 5
    assert metadata["total_references"] == 5
    assert set(calls) == {f"10.1000/seed{i}" for i in range(5)}


def test_inciteful_multiseed_batches_into_one_combined_query(monkeypatch):
    """With HYBRID_INCITEFUL_MULTISEED on, recommendations are fetched in a
    single combined citation-graph query carrying every seed DOI."""
    import inciteful_api

    monkeypatch.setenv("HYBRID_INCITEFUL_MULTISEED", "true")
    calls = []

    def fake_recs(dois, limit_per_channel=50, channels=None):
        calls.append(list(dois))
        return [{"doi": "10.9999/rec", "title": "Combined Rec", "year": "2024"}]

    monkeypatch.setattr(inciteful_api, "fetch_recommendations", fake_recs)
    monkeypatch.setattr(inciteful_api, "fetch_direct_citations", lambda doi: [])

    discovery = HybridDiscovery(max_workers=1, network_workers=2)
    seeds = [
        {"doi": "10.1000/s1", "title": "Seed 1"},
        {"doi": "10.1000/s2", "title": "Seed 2"},
    ]
    discovery._expand_via_inciteful(seeds, num_related=10, include_citations=False)

    assert len(calls) == 1  # one combined query, not one per seed
    assert set(calls[0]) == {"10.1000/s1", "10.1000/s2"}


def test_inciteful_default_is_multiseed(monkeypatch):
    """Default (flag unset) performs multi-seed combined citation-graph query."""
    import inciteful_api

    monkeypatch.delenv("HYBRID_INCITEFUL_MULTISEED", raising=False)
    calls = []

    def fake_recs(dois, limit_per_channel=50, channels=None):
        calls.append(list(dois))
        return [{"doi": "10.9999/rec", "title": "Combined Rec", "year": "2024"}]

    monkeypatch.setattr(inciteful_api, "fetch_recommendations", fake_recs)
    monkeypatch.setattr(inciteful_api, "fetch_direct_citations", lambda doi: [])

    discovery = HybridDiscovery(max_workers=1, network_workers=2)
    seeds = [
        {"doi": "10.1000/s1", "title": "Seed 1"},
        {"doi": "10.1000/s2", "title": "Seed 2"},
    ]
    discovery._expand_via_inciteful(seeds, num_related=10, include_citations=False)

    assert len(calls) == 1  # default is combined multi-seed
    assert set(calls[0]) == {"10.1000/s1", "10.1000/s2"}


def test_inciteful_per_seed_opt_out(monkeypatch):
    """Setting HYBRID_INCITEFUL_MULTISEED=false preserves per-seed recommendations."""
    import inciteful_api

    monkeypatch.setenv("HYBRID_INCITEFUL_MULTISEED", "false")
    calls = []

    def fake_recs(dois, limit_per_channel=50, channels=None):
        calls.append(list(dois))
        return []

    monkeypatch.setattr(inciteful_api, "fetch_recommendations", fake_recs)
    monkeypatch.setattr(inciteful_api, "fetch_direct_citations", lambda doi: [])

    discovery = HybridDiscovery(max_workers=1, network_workers=2)
    seeds = [
        {"doi": "10.1000/s1", "title": "Seed 1"},
        {"doi": "10.1000/s2", "title": "Seed 2"},
    ]
    discovery._expand_via_inciteful(seeds, num_related=10, include_citations=False)

    assert sorted(calls) == [["10.1000/s1"], ["10.1000/s2"]]  # one call per seed

