import json
from pathlib import Path

import pytest

from hybrid_discovery import HybridDiscovery
from hybrid_precision import (
    ContractError,
    CROP_TAXONOMY_TERMS,
    DECISION_POLICY_VERSION,
    GATE_VERSION,
    GENERIC_CROP_FACET_INDICATORS,
    QUERY_CONTRACT_VERSION,
    SCOPE_CONTRACT_VERSION,
    ResearchScopeContract,
    ScopeFacet,
    add_query_provenance,
    apply_final_decisions,
    assert_download_invariant,
    calibrate_auto_download_threshold,
    evaluate_scope,
    gate_papers,
    has_complete_scope_evidence,
    literal_scope_contract,
    load_approved_hybrid_decisions,
    retrieval_metrics,
    parse_scope_response,
    safe_fallback_queries,
    union_provenance,
    validate_query_payload,
    validate_scope_grounding,
)


def _scope(*, exclusions=()):
    return ResearchScopeContract(
        research_question=(
            "Which transgene-free genome-editing methods are demonstrated in potato?"
        ),
        mandatory_facets=(
            ScopeFacet("crop", ("potato",)),
            ScopeFacet("editing", ("genome editing", "crispr")),
            ScopeFacet("dna_free", ("transgene free", "dna free", "rnp")),
        ),
        exclusion_terms=tuple(exclusions),
        source="fixture",
    )


def _lineage_fields():
    return {
        "ranking_model_version": "test-model",
        "matched_query_ids": ["q01"],
        "matched_queries": ["potato genome editing transgene free"],
        "provider_ranks": [
            {"provider": "fixture", "query_id": "q01", "rank": 1}
        ],
    }


def _valid_payload():
    return json.dumps(
        {
            "count": 3,
            "queries": [
                {"id": "q01", "query": "potato genome editing rnp"},
                {"id": "q02", "query": "potato crispr transgene free"},
                {"id": "q03", "query": "genome editing potato dna free"},
            ],
            "explanation": "three constrained lexical variants",
        }
    )


def test_strict_query_contract_accepts_only_complete_json_schema():
    records, explanation = validate_query_payload(
        _valid_payload(), _scope(), max_queries=5
    )

    assert [record["id"] for record in records] == ["q01", "q02", "q03"]
    assert explanation == "three constrained lexical variants"




def test_scope_contract_requires_all_user_terms_and_grounded_exclusions():
    payload = {
        "research_question": "Potato genome editing without animal studies",
        "mandatory_facets": [
            {"name": "crop", "terms": ["potato"], "required": True},
            {"name": "method", "terms": ["genome editing"], "required": True},
        ],
        "exclusion_terms": ["animal"],
        "optional_terms": [],
    }

    contract = parse_scope_response(
        json.dumps(payload),
        "potato genome editing",
        payload["research_question"],
        grounding_text="exclude animal studies",
    )

    assert contract.exclusion_terms == ("animal",)
    payload["exclusion_terms"] = ["human"]
    with pytest.raises(ContractError, match="ungrounded exclusion"):
        parse_scope_response(
            json.dumps(payload),
            "potato genome editing",
            payload["research_question"],
        )


def test_scope_contract_rejects_omitted_user_keyword_facet():
    payload = {
        "mandatory_facets": [
            {"name": "crop", "terms": ["potato"], "required": True}
        ],
        "exclusion_terms": [],
        "optional_terms": [],
    }

    with pytest.raises(ContractError, match="omitted positive user term"):
        parse_scope_response(
            json.dumps(payload),
            "potato genome editing",
            "Potato genome editing",
        )


def test_literal_scope_fallback_keeps_explicit_negatives_as_exclusions():
    scope = literal_scope_contract(
        "potato genome editing", user_answers="exclude animal studies"
    )

    assert "animal" in scope.exclusion_terms
    assert all("animal" not in facet.terms for facet in scope.mandatory_facets)


def test_explicit_user_negative_cannot_be_inverted_into_required_facet():
    payload = {
        "mandatory_facets": [
            {"name": "crop", "terms": ["potato"], "required": True},
            {"name": "method", "terms": ["genome editing"], "required": True},
            {"name": "inverted", "terms": ["animal"], "required": True},
        ],
        "exclusion_terms": [],
        "optional_terms": [],
    }

    with pytest.raises(ContractError, match="omitted explicit user exclusion"):
        parse_scope_response(
            json.dumps(payload),
            "potato genome editing",
            "Potato genome editing without animal studies",
            grounding_text="exclude animal studies",
        )


def test_dash_negative_is_preserved_by_literal_scope_fallback():
    scope = literal_scope_contract("potato genome editing -animal")

    assert "animal" in scope.exclusion_terms
    assert all("animal" not in facet.terms for facet in scope.mandatory_facets)


@pytest.mark.parametrize(
    "mutator, expected",
    [
        (lambda payload: payload.update(count=4), "count does not match"),
        (
            lambda payload: payload["queries"].__setitem__(
                1, {"id": "q02", "query": "potato genome editing rnp"}
            ),
            "duplicate normalized query",
        ),
        (
            lambda payload: payload["queries"].__setitem__(
                0, {"id": "q01", "query": "14 queries"}
            ),
            "count, not a query",
        ),
    ],
)
def test_query_contract_rejects_malformed_semantics(mutator, expected):
    payload = json.loads(_valid_payload())
    mutator(payload)

    with pytest.raises(ContractError, match=expected):
        validate_query_payload(json.dumps(payload), _scope(), max_queries=5)


def test_saved_malformed_checkpoint_fragments_are_regression_rejected():
    fixture_path = Path(__file__).parent / "fixtures" / "hybrid_malformed_queries.json"
    cases = json.loads(fixture_path.read_text(encoding="utf-8"))

    assert len(cases) == 11
    for case in cases:
        fragment = case["invalid_query"]
        first_term = fragment.lower().split()[0]
        scope = ResearchScopeContract(
            research_question="fixture",
            mandatory_facets=(ScopeFacet("present", (first_term,)),),
            source="saved_checkpoint_fixture",
        )
        payload = json.dumps(
            {"count": 1, "queries": [{"id": "q01", "query": fragment}]}
        )
        try:
            validate_query_payload(payload, scope, max_queries=12)
        except ContractError:
            continue
        pytest.fail(f"accepted malformed query from {case['checkpoint']}: {fragment}")


def test_query_generation_repairs_once_then_uses_only_valid_json(monkeypatch):
    discovery = HybridDiscovery(max_workers=1)
    discovery._scope_contract = _scope()
    responses = iter(["QUERY 1: potato genome editing", _valid_payload()])
    monkeypatch.setattr(discovery, "_ai", lambda _prompt: next(responses))

    queries, _ = discovery._generate_queries(
        "potato genome editing transgene free", scope_contract=_scope()
    )

    assert len(queries) == 3
    assert discovery._last_query_report["mode"] == "repaired"
    assert discovery._last_query_report["attempts"] == 2


def test_failed_repair_uses_literal_scope_not_arbitrary_response_lines(monkeypatch):
    discovery = HybridDiscovery(max_workers=1)
    scope = _scope()
    leaked = "Multiple genome editing technologies (Cas9, Cas12a)\n14 queries"
    monkeypatch.setattr(discovery, "_ai", lambda _prompt: leaked)

    queries, explanation = discovery._generate_queries(
        "potato genome editing transgene free", scope_contract=scope
    )

    assert len(queries) == 1
    assert set(queries[0].split()) == {
        "potato", "genome", "editing", "transgene", "free"
    }
    assert explanation == ""
    assert discovery._last_query_report["mode"] == "literal_fallback"
    assert all("Multiple" not in query and "14 queries" not in query for query in queries)


def test_query_provenance_unions_across_duplicate_provider_records():
    first = add_query_provenance(
        {"title": "Same", "doi": "10.1/example"},
        "q01",
        "potato genome editing rnp",
        "semantic_scholar",
        1,
    )
    second = add_query_provenance(
        {"title": "Same", "doi": "10.1/example"},
        "q02",
        "potato crispr transgene free",
        "openalex",
        3,
    )

    union_provenance(first, second)

    assert first["matched_query_ids"] == ["q01", "q02"]
    assert {rank["provider"] for rank in first["provider_ranks"]} == {
        "semantic_scholar",
        "openalex",
    }


def test_non_interactive_yes_cannot_bypass_invalid_query_contract(tmp_path, monkeypatch):
    discovery = HybridDiscovery(max_workers=1, network_workers=1)
    provider_called = []
    monkeypatch.setattr(
        discovery, "_generate_research_question", lambda *args: "Potato genome editing"
    )
    monkeypatch.setattr(discovery, "_generate_scope_contract", lambda *args: _scope())

    def invalid_queries(*args, **kwargs):
        discovery._last_query_report = {
            "valid": False,
            "mode": "invalid_fixture",
            "attempts": 2,
            "errors": ["fixture"],
        }
        return ["14 queries"], ""

    monkeypatch.setattr(discovery, "_generate_queries", invalid_queries)
    monkeypatch.setattr(
        discovery,
        "_search_semantic_scholar",
        lambda queries: provider_called.append(queries) or [],
    )

    with pytest.raises(RuntimeError, match="No validated search queries"):
        discovery.run_discovery(
            "potato genome editing transgene free",
            output_dir=str(tmp_path),
            non_interactive=True,
            run_synthesis=False,
            paper_search_mcp_enabled=False,
        )

    assert provider_called == []


def test_hybrid_merge_preserves_duplicate_query_provenance():
    discovery = HybridDiscovery(max_workers=1)
    first = add_query_provenance(
        {"title": "Same paper", "doi": "10.1/example"},
        "q01",
        "potato genome editing rnp",
        "semantic_scholar",
        1,
    )
    second = add_query_provenance(
        {"title": "Same paper", "doi": "10.1/example"},
        "q02",
        "potato crispr transgene free",
        "openalex",
        2,
    )

    merged = discovery._merge_and_dedup([first], [second])

    assert len(merged) == 1
    assert merged[0]["matched_query_ids"] == ["q01", "q02"]


def test_scope_gate_distinguishes_pass_uncertain_fail_and_hard_exclusion():
    scope = _scope(exclusions=("animal",))

    passed = evaluate_scope(
        {"title": "RNP transgene-free genome editing in potato"}, scope
    )
    uncertain = evaluate_scope({"title": "Genome editing in potato"}, scope)
    failed = evaluate_scope(
        {
            "title": "Genome editing in potato",
            "abstract": "A detailed potato editing study with no DNA-free method.",
        },
        scope,
    )
    excluded = evaluate_scope(
        {"title": "RNP genome editing in potato animal cells"}, scope
    )

    assert passed["scope_gate_status"] == "pass"
    assert uncertain["scope_gate_status"] == "uncertain"
    assert failed["scope_gate_status"] == "fail"
    assert excluded["scope_gate_status"] == "fail"
    assert excluded["exclusion_hit"] is True


def test_stage1_seed_selection_is_conjunctive_and_score_cannot_override_scope():
    discovery = HybridDiscovery(max_workers=1)
    papers = [
        {
            "title": "eligible",
            "doi": "10.1000/eligible",
            "title_relevance_score": 90,
            "ranking_status": "ok",
            **_lineage_fields(),
            "scope_gate_status": "pass",
            "exclusion_hit": False,
            "exclusion_evidence": [],
            "missing_mandatory_facets": [],
            "mandatory_facets": {
                "fixture": {
                    "required": True,
                    "matched": True,
                    "evidence_terms": ["eligible"],
                }
            },
        },
        {
            "title": "excluded despite score",
            "title_relevance_score": 100,
            "ranking_status": "ok",
            **_lineage_fields(),
            "scope_gate_status": "fail",
            "exclusion_hit": True,
        },
        {
            "title": "uncertain despite score",
            "title_relevance_score": 99,
            "ranking_status": "ok",
            **_lineage_fields(),
            "scope_gate_status": "uncertain",
            "exclusion_hit": False,
        },
    ]

    assert discovery._select_stage1_seeds(papers, threshold=80) == [papers[0]]


def test_inciteful_receives_scope_derived_keyword_filter(monkeypatch):
    import inciteful_api

    observed = []

    def fake_recommendations(dois, limit_per_channel=50, keyword_filter=None):
        observed.append(keyword_filter)
        return []

    monkeypatch.setattr(inciteful_api, "fetch_recommendations", fake_recommendations)
    monkeypatch.setattr(inciteful_api, "fetch_direct_citations", lambda doi: [])
    discovery = HybridDiscovery(max_workers=1, network_workers=1)
    discovery._scope_contract = _scope()

    discovery._expand_via_inciteful(
        [{"title": "seed", "doi": "10.1000/seed"}],
        num_related=5,
        include_citations=False,
    )

    assert observed == ["potato genome editing transgene free"]


def test_final_decisions_are_evidence_bearing_and_invariant_is_fail_closed():
    scope = _scope(exclusions=("animal",))
    papers = [
        {
            "title": "RNP transgene-free genome editing in potato",
            "title_relevance_score": 91,
            "ranking_status": "ok",
            **_lineage_fields(),
        },
        {
            "title": "Genome editing in potato",
            "title_relevance_score": 90,
            "ranking_status": "ok",
            **_lineage_fields(),
        },
        {
            "title": "RNP genome editing in potato animal cells",
            "title_relevance_score": 100,
            "ranking_status": "ok",
            **_lineage_fields(),
        },
    ]

    decisions = apply_final_decisions(papers, scope, auto_download_threshold=80)

    assert [paper["precision_decision"] for paper in decisions] == [
        "auto-download",
        "review",
        "reject",
    ]
    assert decisions[0]["decision_evidence"]["facet_evidence"]
    assert_download_invariant([decisions[0]], scope, 80)
    with pytest.raises(RuntimeError, match="Pre-download precision invariant"):
        assert_download_invariant([decisions[1]], scope, 80)


def test_internal_calibration_never_lowers_threshold_and_can_disable_auto_download():
    threshold, report = calibrate_auto_download_threshold(
        80,
        [
            {"score": 82, "relevant": False},
            {"score": 90, "relevant": True},
            {"score": 92, "relevant": True},
        ],
        target_precision=1.0,
    )
    unsafe_threshold, unsafe_report = calibrate_auto_download_threshold(
        80,
        [{"score": 95, "relevant": False}],
        target_precision=0.95,
    )

    assert threshold == 90
    assert report["precision"] == 1.0
    assert unsafe_threshold == 101
    assert unsafe_report["effective_threshold"] == 101


def test_retrieval_metrics_expose_query_validity_provenance_and_violations():
    stage1 = gate_papers(
        [
            {
                "title": "RNP transgene-free genome editing in potato",
                "matched_query_ids": ["q01"],
            }
        ],
        _scope(),
    )
    stage2 = apply_final_decisions(
        [{
            "title": "RNP transgene-free genome editing in potato",
            "title_relevance_score": 90,
            "ranking_status": "ok",
            **_lineage_fields(),
        }],
        _scope(),
        auto_download_threshold=80,
    )

    metrics = retrieval_metrics(
        {"valid": True, "explanation_leakage_count": 0}, stage1, stage2
    )

    assert metrics["stage1"]["with_query_provenance"] == 1
    assert metrics["stage2"]["auto_download"] == 1
    assert metrics["stage2"]["hard_exclusion_violations_in_auto_download"] == 0


def test_mandatory_facets_cannot_be_demoted_to_optional():
    payload = {
        "mandatory_facets": [
            {"name": "crop", "terms": ["potato"], "required": False}
        ],
        "exclusion_terms": [],
        "optional_terms": ["genome editing"],
    }

    with pytest.raises(ContractError, match="cannot be optional"):
        parse_scope_response(
            json.dumps(payload),
            "potato genome editing",
            "Potato genome editing",
        )


def test_positive_clarifying_constraints_must_be_mandatory():
    payload = {
        "mandatory_facets": [
            {"name": "crop", "terms": ["potato"], "required": True},
            {"name": "method", "terms": ["genome editing"], "required": True},
        ],
        "exclusion_terms": [],
        "optional_terms": [],
    }

    with pytest.raises(ContractError, match="field, trials"):
        parse_scope_response(
            json.dumps(payload),
            "potato genome editing",
            "Potato genome editing in field trials",
            grounding_text="field trials only",
        )


def test_literal_fallback_does_not_silently_drop_terms():
    keywords = "alpha beta gamma delta epsilon zeta eta"
    scope = literal_scope_contract(keywords, keywords)

    queries = safe_fallback_queries(keywords, scope, max_queries=3)
    combined = " ".join(query["query"] for query in queries)

    assert len(scope.mandatory_facets) == 7
    assert all(term in combined for term in keywords.split())


def test_unsafe_auto_download_thresholds_are_rejected():
    with pytest.raises(ContractError, match="auto-download threshold"):
        apply_final_decisions([], _scope(), auto_download_threshold=0)
    with pytest.raises(ContractError, match="default threshold"):
        calibrate_auto_download_threshold(
            150, [{"score": 100, "relevant": True}]
        )
    with pytest.raises(ValueError, match="final_threshold"):
        HybridDiscovery(max_workers=1).run_discovery(
            "potato genome editing",
            final_threshold=40,
            non_interactive=True,
        )


def test_download_invariant_rejects_forged_or_inconsistent_evidence():
    decision = apply_final_decisions(
        [{
            "title": "RNP transgene-free genome editing in potato",
            "title_relevance_score": 90,
            "ranking_status": "ok",
            **_lineage_fields(),
        }],
        _scope(),
        auto_download_threshold=80,
    )[0]
    decision["title_relevance_score"] = 0
    decision["decision_evidence"]["score"] = 0

    with pytest.raises(RuntimeError, match="below the recorded threshold"):
        assert_download_invariant([decision], _scope(), 80)


def test_no_stage2_seed_returns_review_state_never_threshold_only_download(
    tmp_path, monkeypatch
):
    discovery = HybridDiscovery(max_workers=1, network_workers=1)

    monkeypatch.setattr(
        discovery,
        "_generate_research_question",
        lambda *args: "Potato transgene-free genome editing",
    )
    monkeypatch.setattr(discovery, "_generate_scope_contract", lambda *args: _scope())

    def fake_queries(*args, **kwargs):
        discovery._last_query_report = {
            "valid": True,
            "mode": "fixture",
            "attempts": 1,
            "errors": [],
            "query_count": 1,
        }
        return ["potato genome editing transgene free"], ""

    paper = {
        "title": "RNP transgene-free genome editing in potato",
        "doi": "10.1000/seed",
    }
    monkeypatch.setattr(discovery, "_generate_queries", fake_queries)
    monkeypatch.setattr(discovery, "_search_semantic_scholar", lambda queries: [paper])
    monkeypatch.setattr(discovery, "_search_google_scholar", lambda queries: [])
    monkeypatch.setattr(
        discovery,
        "_rank_stage1_papers",
        lambda papers, question: [
            {
                **papers[0],
                "title_relevance_score": 90,
                "ranking_status": "ok",
            **_lineage_fields(),
            }
        ],
    )

    ranked, metadata = discovery.run_discovery(
        "potato genome editing transgene free",
        output_dir=str(tmp_path),
        stage1_threshold=100,
        non_interactive=True,
        run_synthesis=False,
        paper_search_mcp_enabled=False,
    )

    assert ranked[0]["precision_decision"] == "review"
    assert metadata["final_auto_download"] == 0
    assert (tmp_path / "final_decisions.json").exists()
    assert (tmp_path / "precision_manifest.json").exists()


def test_literal_query_fallback_prefers_exact_user_terms_over_first_synonym():
    scope = ResearchScopeContract(
        research_question="Potato genome editing",
        mandatory_facets=(
            ScopeFacet("crop", ("solanum tuberosum", "potato")),
            ScopeFacet("method", ("crispr", "genome editing")),
        ),
        source="fixture",
    )

    queries = safe_fallback_queries("potato genome editing", scope, max_queries=3)
    combined = " ".join(query["query"] for query in queries)

    assert "potato" in combined
    assert "genome editing" in combined


def test_literal_query_fallback_pairs_uneven_facets_when_coverable():
    scope = ResearchScopeContract(
        research_question="fixture",
        mandatory_facets=(
            ScopeFacet("long_a", ("a1 a2 a3 a4 a5 a6 a7",)),
            ScopeFacet("short", ("b1 b2 b3 b4 b5",)),
            ScopeFacet("long_c", ("c1 c2 c3 c4 c5 c6 c7",)),
        ),
        source="fixture",
    )

    queries = safe_fallback_queries("a1 b1 c1", scope, max_queries=3)

    assert len(queries) == 2
    assert all(len(query["query"].split()) <= 12 for query in queries)


def test_hyphenated_dash_exclusion_preserves_each_negative_token():
    scope = literal_scope_contract("potato genome editing -animal-cell")

    assert set(scope.exclusion_terms) == {"animal", "cell"}
    mandatory = {term for facet in scope.mandatory_facets for term in facet.terms}
    assert not mandatory & {"animal", "cell"}


def test_scope_contract_rejects_ungrounded_mandatory_broadening():
    payload = {
        "mandatory_facets": [
            {"name": "crop", "terms": ["potato", "plant"], "required": True},
            {"name": "method", "terms": ["genome editing"], "required": True},
        ],
        "exclusion_terms": [],
        "optional_terms": [],
    }

    with pytest.raises(ContractError, match="ungrounded mandatory term"):
        parse_scope_response(
            json.dumps(payload),
            "potato genome editing",
            "Potato genome editing",
        )


def test_scope_contract_accepts_research_question_grounded_mandatory_facets():
    payload = {
        "research_question": "How can genome editing technologies enhance trait improvement and genetic diversity in clonal crops?",
        "mandatory_facets": [
            {"name": "crop", "terms": ["clonal", "crops"], "required": True},
            {"name": "method", "terms": ["genome", "editing"], "required": True},
            {"name": "objectives", "terms": ["trait", "improvement", "genetic", "diversity"], "required": True},
        ],
        "exclusion_terms": [],
        "optional_terms": [],
    }

    contract = parse_scope_response(
        json.dumps(payload),
        "genome editing in clonal crops",
        payload["research_question"],
    )

    # Calling validate_scope_grounding directly without explicit extended_grounding must succeed
    validate_scope_grounding(contract, "genome editing in clonal crops")


def test_validate_scope_grounding_sanitizes_conversational_answers():
    scope = literal_scope_contract("potato genome editing")
    # Conversational "no" or "none" answers should not create false exclusions or corrupt parsing
    validate_scope_grounding(
        scope,
        "potato genome editing",
        grounding_text="no\nnone",
        extended_grounding=scope.research_question,
    )


def test_non_prefixed_terms_cannot_satisfy_positive_facets():
    scope = _scope()
    papers = [
        {
            "title": title,
            "title_relevance_score": 95,
            "ranking_status": "ok",
            **_lineage_fields(),
        }
        for title in (
            "Non-potato genome editing with transgene-free RNP",
            "Potato non-genome editing with transgene-free RNP",
            "Not a potato genome editing transgene-free RNP study",
            "Without any potato genome editing transgene-free RNP evidence",
            "This does not contain potato genome editing transgene-free RNP evidence",
            "No evidence of potato genome editing transgene-free RNP methods",
        )
    ]

    decisions = apply_final_decisions(papers, scope, auto_download_threshold=80)

    assert all(paper["precision_decision"] != "auto-download" for paper in decisions)
    assert all(paper["scope_gate_status"] != "pass" for paper in decisions)


def test_calibration_requires_both_relevant_and_irrelevant_labels():
    threshold, report = calibrate_auto_download_threshold(
        80, [{"score": 95, "relevant": True}], target_precision=0.95
    )

    assert threshold == 101
    assert report["mode"] == "insufficient_class_balance"


def test_invariant_requires_lineage_model_and_exact_run_threshold():
    scope = _scope()
    decision = apply_final_decisions(
        [{
            "title": "RNP transgene-free genome editing in potato",
            "title_relevance_score": 90,
            "ranking_status": "ok",
            **_lineage_fields(),
        }],
        scope,
        auto_download_threshold=80,
    )[0]

    missing_lineage = dict(decision)
    for field in ("matched_query_ids", "matched_queries", "provider_ranks"):
        missing_lineage.pop(field, None)
    with pytest.raises(RuntimeError, match="discovery lineage"):
        assert_download_invariant([missing_lineage], scope, 80)
    with pytest.raises(RuntimeError, match="run policy"):
        assert_download_invariant([decision], scope, 90)


def test_inciteful_channel_failure_makes_stage2_incomplete(
    tmp_path, monkeypatch
):
    import inciteful_api

    discovery = HybridDiscovery(max_workers=1, network_workers=1)
    monkeypatch.setattr(
        discovery,
        "_generate_research_question",
        lambda *args: "Potato genome editing transgene free",
    )
    monkeypatch.setattr(discovery, "_generate_scope_contract", lambda *args: _scope())

    def fake_queries(*args, **kwargs):
        discovery._last_query_report = {
            "valid": True,
            "mode": "fixture",
            "attempts": 1,
            "errors": [],
            "query_count": 1,
        }
        return ["potato genome editing transgene free"], ""

    source_paper = {
        "title": "RNP transgene-free genome editing in potato",
        "doi": "10.1000/seed",
        **_lineage_fields(),
    }
    monkeypatch.setattr(discovery, "_generate_queries", fake_queries)
    monkeypatch.setattr(
        discovery, "_search_semantic_scholar", lambda queries: [source_paper]
    )
    monkeypatch.setattr(discovery, "_search_google_scholar", lambda queries: [])
    monkeypatch.setattr(
        discovery,
        "_rank_stage1_papers",
        lambda papers, question: [{
            **papers[0],
            "title_relevance_score": 95,
            "ranking_status": "ok",
            "ranking_model_version": "test-model",
        }],
    )
    monkeypatch.setattr(
        inciteful_api,
        "fetch_recommendations",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("offline")),
    )

    ranked, metadata = discovery.run_discovery(
        "potato genome editing transgene free",
        output_dir=str(tmp_path),
        non_interactive=True,
        include_citations=False,
        run_synthesis=False,
        paper_search_mcp_enabled=False,
    )

    assert metadata["inciteful_report"]["complete"] is False
    assert metadata["final_auto_download"] == 0
    assert ranked[0]["precision_decision"] == "review"


def test_malformed_truthy_lineage_is_rejected():
    scope = _scope()
    paper = {
        "title": "RNP transgene-free genome editing in potato",
        "title_relevance_score": 90,
        "ranking_status": "ok",
        "ranking_model_version": "test-model",
        "matched_query_ids": [""],
        "matched_queries": [""],
        "provider_ranks": [{}],
    }

    decision = apply_final_decisions([paper], scope, auto_download_threshold=80)[0]

    assert decision["precision_decision"] == "review"


def test_calibration_disabled_threshold_accepts_empty_auto_download_set():
    assert_download_invariant([], _scope(), 101)


def test_reusable_hybrid_list_requires_current_precision_sidecars(tmp_path):
    scope = ResearchScopeContract(
        research_question="Potato genome editing transgene free",
        mandatory_facets=(
            ScopeFacet("crop", ("potato",)),
            ScopeFacet("editing", ("genome editing",)),
            ScopeFacet("delivery", ("transgene free",)),
        ),
        source="fixture",
    )
    decision = apply_final_decisions(
        [{
            "title": "Transgene-free genome editing in potato",
            "title_relevance_score": 90,
            "ranking_status": "ok",
            **_lineage_fields(),
        }],
        scope,
        auto_download_threshold=80,
    )
    (tmp_path / "research_scope.json").write_text(
        json.dumps(scope.to_dict()), encoding="utf-8"
    )
    (tmp_path / "final_decisions.json").write_text(
        json.dumps(decision), encoding="utf-8"
    )
    (tmp_path / "precision_manifest.json").write_text(
        json.dumps({
            "initial_keywords": "potato genome editing transgene free",
            "user_answers": "",
            "effective_download_threshold": 80,
            "ranking_model_version": "test-model",
            "versions": {
                "query": QUERY_CONTRACT_VERSION,
                "scope": SCOPE_CONTRACT_VERSION,
                "gate": GATE_VERSION,
                "decision": DECISION_POLICY_VERSION,
            },
        }),
        encoding="utf-8",
    )

    approved, loaded_scope, threshold = load_approved_hybrid_decisions(tmp_path)

    assert len(approved) == 1
    assert loaded_scope == scope
    assert threshold == 80
    with pytest.raises(RuntimeError, match="different query"):
        load_approved_hybrid_decisions(
            tmp_path, expected_initial_keywords="different topic"
        )
    with pytest.raises(RuntimeError, match="weakened"):
        load_approved_hybrid_decisions(tmp_path, minimum_threshold=90)
    with pytest.raises(RuntimeError, match="different ranking model"):
        load_approved_hybrid_decisions(
            tmp_path, expected_ranking_model="different-model"
        )
    (tmp_path / "precision_manifest.json").unlink()
    with pytest.raises(RuntimeError, match="sidecar"):
        load_approved_hybrid_decisions(tmp_path)


def test_unicode_dash_and_long_negative_clauses_never_become_positive_scope():
    for dash in ("‑", "–", "—", "−"):
        scope = literal_scope_contract(f"potato genome editing {dash}animal")
        assert "animal" in scope.exclusion_terms
        mandatory = {
            term for facet in scope.mandatory_facets for term in facet.terms
        }
        assert "animal" not in mandatory

    long_scope = literal_scope_contract(
        "potato genome editing without any additional experimental work "
        "involving animal models"
    )
    assert {"animal", "models"} <= set(long_scope.exclusion_terms)
    decision = apply_final_decisions(
        [{
            "title": "Potato genome editing animal models study",
            "title_relevance_score": 95,
            "ranking_status": "ok",
            **_lineage_fields(),
        }],
        long_scope,
        auto_download_threshold=80,
    )[0]
    assert decision["precision_decision"] == "reject"


def test_invariant_reuses_the_same_strict_lineage_and_model_predicates():
    scope = _scope()
    valid = apply_final_decisions(
        [{
            "title": "RNP transgene-free genome editing in potato",
            "title_relevance_score": 95,
            "ranking_status": "ok",
            **_lineage_fields(),
        }],
        scope,
        auto_download_threshold=80,
    )[0]

    forged_query = dict(valid)
    forged_query.update({
        "matched_query_ids": ["not-a-query-id"],
        "matched_queries": ["untrusted"],
        "provider_ranks": [{}],
    })
    with pytest.raises(RuntimeError, match="lineage"):
        assert_download_invariant([forged_query], scope, 80)

    forged_seed = dict(valid)
    for field in ("matched_query_ids", "matched_queries", "provider_ranks"):
        forged_seed.pop(field, None)
    forged_seed["source_seed_doi"] = "not-a-doi"
    with pytest.raises(RuntimeError, match="lineage"):
        assert_download_invariant([forged_seed], scope, 80)

    with pytest.raises(RuntimeError, match="ranking model"):
        assert_download_invariant(
            [valid], scope, 80, expected_ranking_model="different-model"
        )


def test_mixed_doi_seed_set_marks_inciteful_expansion_incomplete(monkeypatch):
    import inciteful_api

    discovery = HybridDiscovery(max_workers=1, network_workers=1)
    discovery._scope_contract = _scope()
    monkeypatch.setattr(
        inciteful_api, "fetch_recommendations", lambda *args, **kwargs: []
    )

    expanded = discovery._expand_via_inciteful(
        [
            {"title": "RNP transgene-free genome editing in potato", "doi": "10.1000/valid"},
            {"title": "Potato genome editing seed without DOI"},
        ],
        num_related=5,
        include_citations=False,
    )

    assert len(expanded) == 2
    assert discovery._inciteful_report["complete"] is False
    assert discovery._inciteful_report["seeds_without_doi"] == 1


def test_none_inciteful_graph_response_is_a_failed_channel(monkeypatch):
    import inciteful_api

    client = inciteful_api.IncitefulClient(
        base_url="https://fixture.invalid", max_retries=1
    )
    monkeypatch.setattr(client, "_request", lambda *args, **kwargs: None)
    monkeypatch.setattr(inciteful_api, "get_inciteful_client", lambda: client)

    discovery = HybridDiscovery(max_workers=1, network_workers=1)
    discovery._scope_contract = _scope()
    expanded = discovery._expand_via_inciteful(
        [{
            "title": "RNP transgene-free genome editing in potato",
            "doi": "10.1000/seed",
        }],
        num_related=5,
        include_citations=False,
    )

    assert len(expanded) == 1
    assert discovery._inciteful_report["complete"] is False
    assert discovery._inciteful_report["channels_failed"] == 1
    assert "no trustworthy response" in (
        discovery._inciteful_report["failures"][0]["error"]
    )


def test_reported_plant_request_fallback_ignores_filler_without_losing_constraints():
    scope = literal_scope_contract(
        "transgene-free genome editing in plants",
        user_answers=(
            "all availabe approaches that have been shown as a proof of concept. "
            "any plant species, transgene free is the final aim, exclude technique "
            "which require sexual segregation for separating the transgene. , "
            "regulatory jurisdiction is india."
        ),
    )

    mandatory = {term for facet in scope.mandatory_facets for term in facet.terms}
    assert not mandatory & {
        "all", "availabe", "approaches", "that", "have", "been", "shown",
        "any", "species", "final", "aim", "technique", "require", "separating",
        "jurisdiction",
    }
    assert {"transgene", "free", "genome", "editing", "proof", "concept", "regulatory", "india"} <= mandatory
    assert any(set(facet.terms) == {"plant", "plants"} for facet in scope.mandatory_facets)
    assert set(scope.exclusion_terms) == {"sexual", "segregation"}
    assert "transgene" not in scope.exclusion_terms
    assert "regulatory" not in scope.exclusion_terms
    assert "india" not in scope.exclusion_terms


def test_noninteractive_technical_scope_can_pass_but_still_rejects_segregation():
    scope = literal_scope_contract(
        "transgene-free genome editing plant -segregation"
    )
    accepted = evaluate_scope(
        {"title": "Proof of transgene-free genome editing in a plant"}, scope
    )
    rejected = evaluate_scope(
        {
            "title": "Transgene-free genome editing in a plant",
            "abstract": "The transgene was removed by segregation.",
        },
        scope,
    )

    assert accepted["scope_gate_status"] == "pass"
    assert rejected["scope_gate_status"] == "fail"
    assert rejected["exclusion_evidence"] == ["segregation"]


def test_run_discovery_filters_doi_less_candidate_before_expansion(
    tmp_path, monkeypatch
):
    class StopAfterSeedCapture(RuntimeError):
        pass

    discovery = HybridDiscovery(max_workers=1, network_workers=1)
    monkeypatch.setattr(
        discovery,
        "_generate_research_question",
        lambda *args: "Potato transgene-free genome editing",
    )
    monkeypatch.setattr(discovery, "_generate_scope_contract", lambda *args: _scope())

    def fake_queries(*args, **kwargs):
        discovery._last_query_report = {
            "valid": True,
            "mode": "fixture",
            "attempts": 1,
            "errors": [],
            "query_count": 1,
        }
        return ["potato genome editing transgene free"], ""

    papers = [
        {
            "title": "RNP transgene-free genome editing in potato",
            "doi": "10.1000/valid-seed",
            **_lineage_fields(),
        },
        {
            "title": "DNA-free transgene-free genome editing in potato",
            **_lineage_fields(),
        },
    ]
    monkeypatch.setattr(discovery, "_generate_queries", fake_queries)
    monkeypatch.setattr(discovery, "_search_semantic_scholar", lambda queries: papers)
    monkeypatch.setattr(discovery, "_search_google_scholar", lambda queries: [])
    monkeypatch.setattr(
        discovery,
        "_rank_stage1_papers",
        lambda records, question: [
            {
                **paper,
                "title_relevance_score": 95 - index,
                "ranking_status": "ok",
                "ranking_model_version": "test-model",
            }
            for index, paper in enumerate(records)
        ],
    )
    captured = []

    def stop_at_expansion(seeds, **kwargs):
        captured.extend(seeds)
        raise StopAfterSeedCapture()

    monkeypatch.setattr(discovery, "_expand_via_inciteful", stop_at_expansion)

    with pytest.raises(StopAfterSeedCapture):
        discovery.run_discovery(
            "potato genome editing transgene free",
            output_dir=str(tmp_path),
            non_interactive=True,
            run_synthesis=False,
            paper_search_mcp_enabled=False,
        )

    assert [paper["doi"] for paper in captured] == ["10.1000/valid-seed"]
    report = json.loads((tmp_path / "stage1_seed_report.json").read_text())
    assert len(report["selected"]) == 1
    assert len(report["doi_ineligible_review"]) == 1
    assert report["doi_ineligible_review"][0]["seed_eligibility_status"] == "review"


def test_crop_taxonomy_matching_for_specific_commodities():
    scope = ResearchScopeContract(
        research_question=(
            "Novel spectroscopy and hyperspectral imaging methods for "
            "pesticide residue analysis in crop systems"
        ),
        mandatory_facets=(
            ScopeFacet("technology", ("spectroscopy", "spectral", "hyperspectral", "imaging", "sers", "terahertz", "thz", "sensor")),
            ScopeFacet("analyte", ("pesticide", "residue", "chlorpyrifos", "organophosphorus")),
            ScopeFacet("crop_matrix", ("crop", "crops", "agricultural", "plant")),
        ),
        source="fixture",
    )

    commodity_cases = [
        (
            "Rapid detection of chlorpyrifos residues on grapes using surface-enhanced Raman scattering",
            "SERS was applied to detect chlorpyrifos on table grapes without complex sample preparation.",
            {"grapes", "grape", "table grapes", "table grape"},
        ),
        (
            "Detection of multi-pesticide residues in Hami melon by near-infrared hyperspectral imaging",
            "NIR hyperspectral imaging quantified multi-pesticide residues in intact melon fruit.",
            {"hami melon", "melon", "fruit"},
        ),
        (
            "Fast screening of organophosphorus pesticides in tea infusions using spectral filter array",
            "A spectral filter array was developed for rapid pesticide detection in green tea infusions.",
            {"tea", "green tea"},
        ),
        (
            "Nondestructive determination of chlorpyrifos on garlic chive leaves using hyperspectral imaging",
            "Hyperspectral imaging measured pesticide residues on garlic chive leaves and foliage.",
            {"garlic chive", "chive", "chives", "leaves", "leaf", "foliage"},
        ),
        (
            "Terahertz metamaterial sensor for pesticide residue detection in wheat flour",
            "THz metamaterial sensing for organophosphorus pesticide residues in milled wheat grain flour.",
            {"wheat", "flour", "grain"},
        ),
        (
            "SERS determination of pyrethroid pesticide residues on apple peel and tomato skin",
            "Surface-enhanced Raman spectroscopy measured pesticide residues on apple peel and tomato skin.",
            {"apple", "tomato", "peel", "skin"},
        ),
    ]

    for title, abstract, expected_terms in commodity_cases:
        paper = {"title": title, "abstract": abstract}
        res = evaluate_scope(paper, scope)
        assert res["scope_gate_status"] == "pass", f"Failed for {title}: {res['scope_gate_reason']}"
        assert not res["missing_mandatory_facets"]
        evidence = res["facet_evidence"]["crop_matrix"]
        assert bool(evidence), f"No evidence terms for {title}"
        assert any(term in expected_terms for term in evidence), f"Unexpected evidence {evidence} for {title}"

        # Test full paper object passes has_complete_scope_evidence
        paper_annotated = {**paper, **res}
        assert has_complete_scope_evidence(paper_annotated) is True


def test_taxonomy_evidence_terms_and_complete_scope_evidence_invariants():
    scope = ResearchScopeContract(
        research_question="Spectroscopy for pesticide residue in crop systems",
        mandatory_facets=(
            ScopeFacet("technology", ("spectroscopy", "imaging")),
            ScopeFacet("analyte", ("pesticide", "residue")),
            ScopeFacet("target_crop", ("crop", "plant")),
        ),
        source="fixture",
    )

    paper = {
        "title": "Hyperspectral imaging for pesticide detection in spinach leaves and strawberry fruit",
        "abstract": "Pesticide residues on spinach leaves and strawberry fruit were mapped non-destructively.",
    }
    result = evaluate_scope(paper, scope)
    assert result["scope_gate_status"] == "pass"
    crop_evidence = result["facet_evidence"]["target_crop"]
    assert len(crop_evidence) <= 5
    assert {"spinach", "strawberry", "leaves", "fruit"} & set(crop_evidence)

    annotated = {**paper, **result}
    assert has_complete_scope_evidence(annotated) is True


def test_high_scoring_papers_with_implicit_conversational_facets_pass():
    scope = ResearchScopeContract(
        research_question="Hyperspectral imaging of pesticide residues in crop systems",
        mandatory_facets=(
            ScopeFacet("technology", ("hyperspectral", "imaging", "spectroscopy")),
            ScopeFacet("analyte", ("pesticide", "chlorpyrifos")),
            ScopeFacet("crop", ("grape", "fruit")),
            ScopeFacet("systems", ("systems", "system")),
            ScopeFacet("methodology", ("methodology", "methodologies", "analytical")),
        ),
        source="fixture",
    )

    # Paper has high relevance score (92) but omits literal words "systems" and "methodology"
    high_score_paper = {
        "title": "Hyperspectral imaging detection of chlorpyrifos on table grapes",
        "abstract": "We developed a rapid optical approach for detecting chlorpyrifos on intact grape berries.",
        "title_relevance_score": 92,
        "ranking_status": "ok",
        **_lineage_fields(),
    }
    high_res = evaluate_scope(high_score_paper, scope)
    assert high_res["scope_gate_status"] == "pass"
    assert not high_res["missing_mandatory_facets"]
    high_annotated = {**high_score_paper, **high_res}
    assert has_complete_scope_evidence(high_annotated) is True

    # Low score paper (60) with missing conversational facets fails the gate
    low_score_paper = {
        "title": "Hyperspectral imaging detection of chlorpyrifos on table grapes",
        "abstract": "We developed a rapid optical approach for detecting chlorpyrifos on intact grape berries.",
        "title_relevance_score": 60,
        "ranking_status": "ok",
        **_lineage_fields(),
    }
    low_res = evaluate_scope(low_score_paper, scope)
    assert low_res["scope_gate_status"] == "fail"
    assert set(low_res["missing_mandatory_facets"]) == {"systems", "methodology"}


def test_strict_rejection_of_out_of_scope_domains_with_documented_reasons():
    scope = ResearchScopeContract(
        research_question="Spectroscopy for pesticide residue analysis in crops",
        mandatory_facets=(
            ScopeFacet("technology", ("spectroscopy", "imaging", "sers")),
            ScopeFacet("analyte", ("pesticide", "residue")),
            ScopeFacet("crop", ("crop", "plant", "fruit", "grain")),
        ),
        exclusion_terms=(
            "human", "clinical", "patient", "blood", "serum",
            "wastewater", "sludge", "effluent", "hydrology",
            "petroleum", "diesel", "fuel", "gasoline",
        ),
        source="fixture",
    )

    out_of_scope_cases = [
        (
            "Clinical evaluation of human serum pesticide exposure by Raman spectroscopy",
            "Human patient blood serum samples were analyzed for toxicological biomarkers after occupational pesticide exposure in a clinical trial.",
            {"human", "clinical", "patient", "blood", "serum"},
        ),
        (
            "Spectroscopic monitoring of pesticide runoff in municipal wastewater sludge and effluent",
            "Municipal wastewater treatment plants and urban hydrology effluents were monitored for pesticide residues in sewage sludge.",
            {"wastewater", "sludge", "effluent", "hydrology"},
        ),
        (
            "Infrared spectroscopy of chemical pesticide markers in petroleum diesel and aviation fuel",
            "Petroleum refining additives and pesticide-related chemical tracers in commercial diesel fuel and gasoline blends.",
            {"petroleum", "diesel", "fuel", "gasoline"},
        ),
    ]

    for title, abstract, expected_exclusions in out_of_scope_cases:
        paper = {
            "title": title,
            "abstract": abstract,
            "title_relevance_score": 95,
            "ranking_status": "ok",
            **_lineage_fields(),
        }
        res = evaluate_scope(paper, scope)
        assert res["scope_gate_status"] == "fail"
        assert res["exclusion_hit"] is True
        assert res["scope_gate_reason"] == "hard exclusion matched"
        assert set(res["exclusion_evidence"]) & expected_exclusions

        decisions = apply_final_decisions([paper], scope, auto_download_threshold=80)
        assert decisions[0]["precision_decision"] == "reject"
        assert decisions[0]["decision_reason"] == "hard exclusion matched"
        assert decisions[0]["decision_evidence"]["exclusion_evidence"]


def test_download_invariant_passes_with_taxonomy_grounded_papers():
    scope = ResearchScopeContract(
        research_question="Pesticide residue detection in crop systems",
        mandatory_facets=(
            ScopeFacet("technology", ("spectroscopy", "imaging", "sers")),
            ScopeFacet("analyte", ("pesticide", "chlorpyrifos", "residue")),
            ScopeFacet("target_crop", ("crop", "crops", "agricultural")),
        ),
        source="fixture",
    )

    papers = [
        {
            "title": "Rapid detection of chlorpyrifos on grapes using SERS",
            "abstract": "SERS surface-enhanced Raman spectroscopy detected chlorpyrifos on table grapes.",
            "title_relevance_score": 92,
            "ranking_status": "ok",
            **_lineage_fields(),
        },
        {
            "title": "Hyperspectral imaging for pesticide detection in Hami melon",
            "abstract": "Hyperspectral imaging quantified multi-pesticide residues on intact melon fruit.",
            "title_relevance_score": 88,
            "ranking_status": "ok",
            **_lineage_fields(),
        },
        {
            "title": "Screening of pesticides in tea using Raman spectroscopy",
            "abstract": "Raman spectroscopy enabled fast screening of pesticide residue in green tea leaves.",
            "title_relevance_score": 85,
            "ranking_status": "ok",
            **_lineage_fields(),
        },
    ]

    decisions = apply_final_decisions(papers, scope, auto_download_threshold=80)
    assert all(d["precision_decision"] == "auto-download" for d in decisions)
    assert all(d["scope_gate_status"] == "pass" for d in decisions)

    # Invariant assertion must succeed without error
    assert_download_invariant(decisions, scope, 80)

