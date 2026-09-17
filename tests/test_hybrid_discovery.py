"""Unit and integration tests for calibrated Stage 1 seed selection, downloader gating, and connector telemetry in HybridDiscovery."""

import json
from pathlib import Path
from typing import Any, Dict, List
import pytest

from hybrid_discovery import HybridDiscovery
from hybrid_precision import (
    DECISION_POLICY_VERSION,
    ResearchScopeContract,
    apply_final_decisions,
    assert_download_invariant,
    evaluate_scope,
    gate_papers,
    has_complete_scope_evidence,
    has_discovery_lineage,
    retrieval_metrics,
)


def _crop_scope() -> ResearchScopeContract:
    """Return a standard crop pesticide spectroscopy research scope contract."""
    return ResearchScopeContract.from_dict({
        "mandatory_facets": [
            {
                "name": "technology",
                "terms": ["spectroscopy", "spectral", "hyperspectral", "imaging", "raman", "sers", "nir"],
                "required": True,
            },
            {
                "name": "analyte",
                "terms": ["pesticide", "residue", "chlorpyrifos", "organophosphorus", "pyrethroid"],
                "required": True,
            },
            {
                "name": "target_matrix",
                "terms": ["crop", "plants", "agriculture"],
                "required": True,
            },
        ],
        "exclusion_terms": ["clinical trial", "human cancer", "wastewater sludge", "petroleum fuel"],
        "optional_terms": ["nondestructive", "rapid detection"],
    })


def _lineage_fields() -> Dict[str, Any]:
    return {
        "matched_query_ids": ["q01", "q02"],
        "matched_queries": ["pesticide residue spectroscopy crops", "hyperspectral imaging fruit"],
        "provider_ranks": [
            {"provider": "openalex", "query_id": "q01", "rank": 1},
            {"provider": "pubmed", "query_id": "q02", "rank": 2},
        ],
    }


def _make_candidate(
    doi: str,
    title: str,
    abstract: str,
    score: int = 90,
    scope: ResearchScopeContract | None = None,
    ranking_status: str = "ok",
    ranking_model: str = "models/gemini-2.5-flash",
) -> Dict[str, Any]:
    """Construct a fully grounded candidate paper with scope evaluation and discovery lineage."""
    scope = scope or _crop_scope()
    paper = {
        "doi": doi,
        "title": title,
        "abstract": abstract,
        "title_relevance_score": score,
        "ai_relevance_score": score,
        "ranking_status": ranking_status,
        "ranking_model_version": ranking_model,
        "ranking_reason": "Highly aligned with measurement of pesticide residues in crop matrices.",
        **_lineage_fields(),
    }
    paper.update(evaluate_scope(paper, scope))
    return paper


def test_stage1_seeds_selects_8_to_15_taxonomy_matched_seeds():
    """Verify Stage 1 seed selection identifies 8–15+ strong crop taxonomy seeds with complete evidence."""
    scope = _crop_scope()
    hd = HybridDiscovery()

    # 12 diverse agricultural commodity landmark candidates
    landmarks = [
        ("10.3390/foods11193001", "Rapid SERS detection of chlorpyrifos on table grapes", "Surface-enhanced Raman spectroscopy for multi-pesticide residue analysis on table grape skin.", 96),
        ("10.1016/j.saa.2023.122890", "Detection of pesticide residues in Hami melon by NIR hyperspectral imaging", "Near-infrared hyperspectral imaging quantified chlorpyrifos residues in intact melon fruit.", 95),
        ("10.3389/fpls.2021.734567", "Nondestructive determination of chlorpyrifos on garlic chive leaves using hyperspectral imaging", "Hyperspectral imaging measured pesticide residues on fresh garlic chive leaves.", 92),
        ("10.1016/j.microc.2025.110123", "Fast screening of organophosphorus pesticides in green tea using spectral filter array", "Spectral filter array for rapid organophosphorus pesticide detection in green tea leaves.", 90),
        ("10.1364/OE.2024.512345", "Terahertz metamaterial sensor for pesticide residue detection in wheat flour", "THz spectroscopy for organophosphorus pesticide residues in milled wheat grain.", 88),
        ("10.1016/j.foodres.2023.112899", "SERS determination of pyrethroid residues in apple peel and tomato skin", "Surface-enhanced Raman spectroscopy for pesticide residue quantification in fresh apple and tomato.", 94),
        ("10.1016/j.postharvbio.2022.112001", "Hyperspectral imaging for pesticide residues in strawberry and blueberry", "NIR hyperspectral imaging for nondestructive detection of pesticide residues on fresh berries.", 91),
        ("10.1016/j.compag.2023.107890", "Raman spectroscopy for chlorpyrifos detection in citrus orange peel", "Micro-Raman spectroscopy accurately mapped pesticide residues across citrus orange rinds.", 89),
        ("10.1016/j.talanta.2024.125678", "Fluorescence spectroscopy for pesticide monitoring in spinach and lettuce foliage", "Fluorescence spectral sensor detected organophosphorus residues on leafy vegetable foliage.", 87),
        ("10.1016/j.foodchem.2023.136789", "SERS sensing of multi-pesticides on cabbage leaves and cucumber skin", "SERS determination of pyrethroid and chlorpyrifos residues in fresh cabbage and cucumber.", 93),
        ("10.1016/j.vibspec.2022.103456", "Infrared spectroscopy for pesticide residue analysis in rice kernels", "FTIR spectroscopy for nondestructive screening of pesticide residues in harvested rice grains.", 86),
        ("10.1016/j.chemolab.2023.104567", "Hyperspectral classification of pesticide contaminated potato tubers", "Vis-NIR hyperspectral imaging for detecting organophosphorus residues on potato tubers.", 88),
    ]

    candidates = [
        _make_candidate(doi, title, abstract, score=score, scope=scope)
        for doi, title, abstract, score in landmarks
    ]

    # Verify each landmark candidate has taxonomy-grounded complete scope evidence
    for c in candidates:
        assert c["scope_gate_status"] == "pass"
        assert has_complete_scope_evidence(c) is True
        assert has_discovery_lineage(c) is True

    seeds = hd._select_stage1_seeds(candidates, threshold=80)

    # Must select 12 seeds (in 8-15+ range)
    assert len(seeds) == 12
    assert all(has_complete_scope_evidence(s) for s in seeds)
    assert all(s.get("doi") for s in seeds)
    assert len(hd._stage1_doi_review) == 0


def test_stage1_seeds_routes_missing_doi_to_review():
    """Verify high-scoring candidates lacking a valid DOI are cleanly routed to doi review."""
    scope = _crop_scope()
    hd = HybridDiscovery()

    cand1 = _make_candidate("10.3390/foods11193001", "Valid DOI Paper on Grape SERS", "Raman spectroscopy of pesticide on grapes.", score=92, scope=scope)
    cand2 = _make_candidate("", "Missing DOI Paper on Apple Spectroscopy", "NIR spectroscopy of pesticide residues on apple.", score=95, scope=scope)

    seeds = hd._select_stage1_seeds([cand1, cand2], threshold=80)

    assert len(seeds) == 1
    assert seeds[0]["doi"] == "10.3390/foods11193001"
    assert len(hd._stage1_doi_review) == 1
    assert hd._stage1_doi_review[0]["title"] == "Missing DOI Paper on Apple Spectroscopy"
    assert hd._stage1_doi_review[0]["seed_eligibility_status"] == "review"


def test_stage1_seeds_filters_low_score_or_incomplete_scope():
    """Verify papers with low relevance score or missing scope evidence are excluded from seeds."""
    scope = _crop_scope()
    hd = HybridDiscovery()

    valid = _make_candidate("10.1001/v1", "Spectroscopy of pesticide on wheat grain", "NIR spectroscopy for pesticide residues in wheat grain.", score=85, scope=scope)
    low_score = _make_candidate("10.1001/v2", "Spectroscopy of pesticide on barley grain", "NIR spectroscopy for pesticide residues in barley grain.", score=72, scope=scope)
    
    # Incomplete scope candidate (missing matrix facet entirely)
    no_matrix = {
        "doi": "10.1001/v3",
        "title": "Spectroscopy of pesticide residues in aqueous solution",
        "abstract": "Raman spectroscopy of chlorpyrifos in pure distilled water.",
        "title_relevance_score": 90,
        "ranking_status": "ok",
        "ranking_model_version": "models/gemini-2.5-flash",
        "ranking_reason": "Measurement of pesticide.",
        **_lineage_fields(),
    }
    no_matrix.update(evaluate_scope(no_matrix, scope))

    seeds = hd._select_stage1_seeds([valid, low_score, no_matrix], threshold=80)

    assert len(seeds) == 1
    assert seeds[0]["doi"] == "10.1001/v1"


def test_stage2_final_decisions_routes_score_75_plus_to_auto_download():
    """Verify Stage 2 final decisions route score >= 75 taxonomy-matched papers to auto-download."""
    scope = _crop_scope()

    papers = [
        _make_candidate("10.1016/j.saa.2023.122890", "Detection of pesticide residues in Hami melon by NIR hyperspectral imaging", "NIR hyperspectral imaging of chlorpyrifos in intact melon fruit.", score=95, scope=scope),
        _make_candidate("10.3390/foods11193001", "Rapid SERS detection of chlorpyrifos on table grapes", "SERS spectroscopy for multi-pesticide residue analysis on table grape skin.", score=88, scope=scope),
        _make_candidate("10.1016/j.foodres.2023.112899", "SERS determination of pyrethroid residues in apple peel and tomato skin", "SERS determination of pyrethroid in fresh apple and tomato.", score=76, scope=scope),
        _make_candidate("10.1016/j.talanta.2024.125678", "Fluorescence spectroscopy for pesticide monitoring in spinach foliage", "Fluorescence spectral sensor detected organophosphorus residues on vegetable foliage.", score=68, scope=scope),
        _make_candidate("10.1016/j.petrol.2023.100001", "Petroleum fuel spectroscopy and chemical analysis", "Spectroscopy of petroleum fuel and industrial hydrocarbon additives.", score=90, scope=scope),
    ]

    decisions = apply_final_decisions(papers, scope, auto_download_threshold=75, review_floor=65)

    auto_download = [p for p in decisions if p.get("precision_decision") == "auto-download"]
    review = [p for p in decisions if p.get("precision_decision") == "review"]
    reject = [p for p in decisions if p.get("precision_decision") == "reject"]

    assert len(auto_download) == 3
    assert {p["doi"] for p in auto_download} == {
        "10.1016/j.saa.2023.122890",
        "10.3390/foods11193001",
        "10.1016/j.foodres.2023.112899",
    }

    assert len(review) == 1
    assert review[0]["doi"] == "10.1016/j.talanta.2024.125678"
    assert review[0]["title_relevance_score"] == 68

    assert len(reject) == 1
    assert reject[0]["doi"] == "10.1016/j.petrol.2023.100001"

    # Assert invariant passes cleanly on auto_download papers
    assert_download_invariant(auto_download, scope, expected_threshold=75, expected_ranking_model="models/gemini-2.5-flash")


def test_retrieval_metrics_preserves_connectors_telemetry():
    """Verify retrieval_metrics includes the connectors diagnostic block when MCP is active."""
    scope = _crop_scope()
    cand = _make_candidate("10.1016/j.saa.2023.122890", "Detection of pesticide in melon", "NIR hyperspectral imaging of chlorpyrifos in melon fruit.", score=90, scope=scope)

    stage1 = gate_papers([cand], scope)
    stage2 = apply_final_decisions([cand], scope, auto_download_threshold=80)

    mcp_report = {
        "available": True,
        "mode": "in_process",
        "sources_requested": ["pubmed", "europepmc", "openalex", "crossref"],
        "sources_active": ["pubmed", "europepmc", "openalex", "crossref"],
        "sources_used": ["pubmed", "europepmc"],
        "source_results": {"pubmed": 18, "europepmc": 14, "openalex": 0, "crossref": 0},
        "source_metrics": {
            "pubmed": {"queries_attempted": 3, "queries_dispatched": 3, "raw_found": 18, "normalized": 18, "status": "ok", "errors": []},
            "europepmc": {"queries_attempted": 3, "queries_dispatched": 3, "raw_found": 14, "normalized": 14, "status": "ok", "errors": []},
        },
        "errors": {},
        "raw_total": 32,
        "total": 30,
    }

    metrics = retrieval_metrics(
        query_report={"valid": True, "attempts": 1},
        stage1=stage1,
        stage2=stage2,
        calibration={"mode": "configured_threshold", "effective_threshold": 80},
        connectors=mcp_report,
    )

    assert "connectors" in metrics
    assert metrics["connectors"]["available"] is True
    assert metrics["connectors"]["mode"] == "in_process"
    assert metrics["connectors"]["source_results"]["pubmed"] == 18
    assert metrics["connectors"]["source_results"]["europepmc"] == 14
    assert metrics["connectors"]["total"] == 30
    assert metrics["stage1"]["total"] == 1
    assert metrics["stage2"]["auto_download"] == 1


def test_stage1_scope_filtering_preserves_pass_and_uncertain():
    """Verify Stage 1 scope gate retains pass and uncertain candidates while rejecting explicit failures."""
    scope = _crop_scope()

    pass_paper = {
        "title": "Hyperspectral imaging for pesticide residues on grape leaves",
        "abstract": "NIR hyperspectral imaging for chlorpyrifos on table grapes.",
    }
    uncertain_paper = {
        "title": "Novel spectroscopy for pesticide analysis",  # Missing crop matrix in title and no abstract -> uncertain
        "abstract": "",
    }
    fail_paper = {
        "title": "Clinical trial on human cancer immunotherapy",
        "abstract": "Phase III clinical trial for human lung cancer therapy.",
    }

    gated = gate_papers([pass_paper, uncertain_paper, fail_paper], scope)

    assert gated[0]["scope_gate_status"] == "pass"
    assert gated[1]["scope_gate_status"] == "uncertain"
    assert gated[2]["scope_gate_status"] == "fail"

    survivors = [p for p in gated if p.get("scope_gate_status") in {"pass", "uncertain"}]
    rejected = [p for p in gated if p.get("scope_gate_status") == "fail"]

    assert len(survivors) == 2
    assert len(rejected) == 1
    assert rejected[0]["title"] == "Clinical trial on human cancer immunotherapy"


def test_stage1_seeds_respects_seed_limit_env(monkeypatch):
    """Verify HYBRID_STAGE1_SEED_LIMIT caps the number of selected seeds."""
    scope = _crop_scope()
    hd = HybridDiscovery()

    candidates = [
        _make_candidate(f"10.1000/doi_{i}", f"Paper {i} on Grape Spectroscopy", f"NIR spectroscopy of pesticide residues on table grapes {i}.", score=90 - i, scope=scope)
        for i in range(20)
    ]

    monkeypatch.setenv("HYBRID_STAGE1_SEED_LIMIT", "10")
    seeds = hd._select_stage1_seeds(candidates, threshold=70)
    assert len(seeds) == 10

    monkeypatch.setenv("HYBRID_STAGE1_SEED_LIMIT", "15")
    seeds_15 = hd._select_stage1_seeds(candidates, threshold=70)
    assert len(seeds_15) == 15


def test_stage1_seeds_handles_ai_relevance_score_and_relevance_score():
    """Verify alternative relevance score field names are correctly read."""
    scope = _crop_scope()
    hd = HybridDiscovery()

    p1 = _make_candidate("10.1000/p1", "Paper 1", "SERS spectroscopy for pesticide residues on table grapes.", score=90, scope=scope)
    del p1["title_relevance_score"]
    p1["ai_relevance_score"] = 92

    p2 = _make_candidate("10.1000/p2", "Paper 2", "NIR spectroscopy for pesticide residues on Hami melon fruit.", score=90, scope=scope)
    del p2["title_relevance_score"]
    del p2["ai_relevance_score"]
    p2["relevance_score"] = 85

    seeds = hd._select_stage1_seeds([p1, p2], threshold=80)
    assert len(seeds) == 2


def test_retrieval_metrics_json_serialization(tmp_path):
    """Verify retrieval_metrics output is fully serializable and write_json persists it."""
    from hybrid_precision import write_json
    scope = _crop_scope()
    cand = _make_candidate("10.1016/j.saa.2023.122890", "Detection in melon", "NIR hyperspectral imaging of chlorpyrifos in melon.", score=90, scope=scope)

    stage1 = gate_papers([cand], scope)
    stage2 = apply_final_decisions([cand], scope, auto_download_threshold=80)

    mcp_report = {
        "available": True,
        "mode": "in_process",
        "sources_requested": ["pubmed"],
        "sources_active": ["pubmed"],
        "sources_used": ["pubmed"],
        "source_results": {"pubmed": 10},
        "source_metrics": {"pubmed": {"status": "ok"}},
        "errors": {},
        "raw_total": 10,
        "total": 10,
    }

    metrics = retrieval_metrics(
        query_report={"valid": True, "attempts": 1},
        stage1=stage1,
        stage2=stage2,
        calibration={"mode": "configured_threshold", "effective_threshold": 80},
        connectors=mcp_report,
    )

    metrics_file = tmp_path / "retrieval_metrics.json"
    write_json(metrics_file, metrics)

    loaded = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert loaded["connectors"]["available"] is True
    assert loaded["stage2"]["auto_download"] == 1
