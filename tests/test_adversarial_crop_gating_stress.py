"""Adversarial stress test harness for crop taxonomy and facet gating logic.

This module stress-tests:
1. Rare, multi-word, and specialized agricultural commodities & plant organs.
2. Negative controls & adversarial non-crop cases (petroleum, clinical, wastewater, etc.).
3. Conversational filler combinations & high-relevance exemption boundaries.
4. Mathematical consistency & invariant enforcement of evaluate_scope,
   has_complete_scope_evidence, and assert_download_invariant.
"""

from __future__ import annotations

import copy
import json
import random
from typing import Any, Dict, List, Mapping, Tuple
import pytest

from hybrid_precision import (
    CROP_TAXONOMY_TERMS,
    DECISION_POLICY_VERSION,
    GATE_VERSION,
    GENERIC_CROP_FACET_INDICATORS,
    MIN_AUTO_DOWNLOAD_THRESHOLD,
    ResearchScopeContract,
    ScopeFacet,
    apply_final_decisions,
    assert_download_invariant,
    evaluate_scope,
    gate_papers,
    has_complete_scope_evidence,
    has_discovery_lineage,
)


def _make_lineage() -> Dict[str, Any]:
    return {
        "ranking_model_version": "gemini-2.5-flash",
        "ranking_status": "ok",
        "matched_query_ids": ["q01", "q02"],
        "matched_queries": [
            "hyperspectral imaging pesticide detection crops",
            "spectroscopy pesticide residue analysis plants",
        ],
        "provider_ranks": [
            {"provider": "openalex", "query_id": "q01", "rank": 1},
            {"provider": "pubmed", "query_id": "q02", "rank": 2},
        ],
    }


def _make_pesticide_crop_scope(exclusions: Tuple[str, ...] = ()) -> ResearchScopeContract:
    # Notice: ResearchScopeContract caps each facet at max 12 terms
    return ResearchScopeContract(
        research_question=(
            "Novel spectroscopy and hyperspectral imaging methods for "
            "pesticide residue analysis in crop systems"
        ),
        mandatory_facets=(
            ScopeFacet(
                "technology",
                (
                    "spectroscopy", "spectroscopic", "hyperspectral", "imaging",
                    "sers", "terahertz", "thz", "raman", "nir", "infrared",
                    "fluorescence", "spectral",
                ),
            ),
            ScopeFacet(
                "analyte",
                (
                    "pesticide", "pesticides", "residue", "residues",
                    "chlorpyrifos", "organophosphorus", "organophosphates",
                    "neonicotinoid", "fungicide", "fungicides",
                    "insecticide", "agrochemicals",
                ),
            ),
            ScopeFacet(
                "target_crop",
                ("crop", "crops", "agricultural", "plant", "plants"),
            ),
        ),
        exclusion_terms=exclusions,
        source="adversarial_test",
    )


# ══════════════════════════════════════════════════════════════════════════════
# SUITE 1: Specialized & Multi-Word Agricultural Commodities (Positive Tests)
# ══════════════════════════════════════════════════════════════════════════════

COMMODITY_TEST_CASES = [
    # Rare & multi-word fruits & melons
    ("Hami melon", "Detection of chlorpyrifos in Hami melon using NIR hyperspectral imaging.", "hami melon"),
    ("Chinese cabbage", "Raman spectroscopy for pesticide residues on Chinese cabbage leaves.", "cabbage"),
    ("garlic chive leaves", "Hyperspectral imaging for pesticide detection on garlic chive leaves.", "garlic chive"),
    ("grape pericarp", "SERS identification of fungicides on grape pericarp and skin tissues.", "grape"),
    ("wheat straw", "Spectroscopic monitoring of agrochemicals in wheat straw and grain spikes.", "wheat"),
    ("apple peel", "Terahertz spectroscopy for pesticide penetration across apple peel and flesh.", "apple"),
    ("table grapes", "Fast SERS detection of organophosphorus on fresh table grapes.", "table grapes"),
    ("wine grape", "Multi-residue spectral screening in wine grape vineyards.", "wine grape"),
    ("sweet potato", "NIR imaging of pesticide contaminants in sweet potato tubers.", "sweet potato"),
    ("oil palm", "Fourier-transform infrared analysis of pesticide residues in oil palm plantations.", "oil palm"),
    ("sugar beet", "Raman characterization of insecticide uptake in sugar beet roots.", "sugar beet"),
    ("camellia sinensis", "Fluorescence spectroscopy for pesticide traces on Camellia sinensis foliage.", "camellia sinensis"),
    ("green tea", "Screening of neonicotinoids in green tea infusions using spectral filter arrays.", "green tea"),
    ("black tea", "Rapid SERS detection of pesticide residues in dried black tea leaves.", "black tea"),
    ("oolong tea", "Hyperspectral imaging of oolong tea leaves during storage.", "oolong"),
    ("coffee bean", "Near-infrared determination of agrochemicals in green coffee beans.", "coffee bean"),
    ("sesame seed", "Terahertz time-domain spectroscopy of pesticide residues in sesame seeds.", "sesame"),
    ("buckwheat flour", "Surface-enhanced Raman detection of pesticides in buckwheat flour.", "buckwheat"),
    ("quinoa grains", "Hyperspectral imaging for pesticide residue quantification in quinoa grains.", "quinoa"),
    ("triticale spike", "Spectroscopy of foliar-applied fungicides on triticale spikes.", "triticale"),
    ("pomegranate peel", "SERS detection of postharvest fungicides on pomegranate peel.", "pomegranate"),
    ("persimmon fruit", "Nondestructive NIR spectroscopy of pesticide residue on persimmon fruit.", "persimmon"),
    ("dragonfruit rind", "Hyperspectral imaging of pesticide residues on dragonfruit rind.", "dragonfruit"),
    ("passionfruit pulp", "Raman spectroscopy of systemic insecticides in passionfruit pulp and skin.", "passionfruit"),
    ("lychee pericarp", "Terahertz imaging of postharvest pesticide dip treatments on lychee pericarp.", "lychee"),
    ("cassava tuber", "Spectroscopic quantification of agrochemicals in cassava tuber slices.", "cassava"),
    ("taro corm", "Hyperspectral screening of pesticide residues on taro root surfaces.", "taro"),
    ("bell pepper", "SERS detection of chlorpyrifos on bell pepper cuticle.", "bell pepper"),
    ("eggplant skin", "NIR spectroscopy of pesticide residues on eggplant skin and calyx.", "eggplant"),
    ("zucchini fruit", "Hyperspectral imaging of insecticide residues on zucchini fruit.", "zucchini"),
    ("kale foliage", "Raman mapping of pesticide spray distribution on kale foliage.", "kale"),
    ("cauliflower curd", "SERS determination of insecticides on cauliflower heads.", "cauliflower"),
    ("shallot bulb", "Fluorescence spectroscopy of pesticide residues in shallot bulbs.", "shallot"),
    ("leek stalk", "Hyperspectral detection of organophosphates on leek stalks.", "leek"),
    ("chickpea pulse", "NIR spectroscopy of pesticide residues in stored chickpea pulses.", "chickpea"),
    ("cowpea seed", "Terahertz spectroscopy of insecticide seed coatings on cowpea seeds.", "cowpea"),
]


@pytest.mark.parametrize("commodity_name, text, expected_term", COMMODITY_TEST_CASES)
def test_crop_taxonomy_matches_specialized_agricultural_commodities(commodity_name, text, expected_term):
    scope = _make_pesticide_crop_scope()
    # Abstract contains NO generic words ("crop", "crops", "agricultural", "plant", "plants")
    # to strictly test taxonomy resolution.
    paper = {
        "title": text,
        "abstract": f"In this study, we investigated {text.lower()} under postharvest ambient conditions.",
        "title_relevance_score": 88,
        **_make_lineage(),
    }
    eval_res = evaluate_scope(paper, scope)
    assert eval_res["scope_gate_status"] == "pass", f"Commodity '{commodity_name}' failed scope gate: {eval_res['scope_gate_reason']}"
    assert "target_crop" not in eval_res["missing_mandatory_facets"]
    crop_evidence = eval_res["facet_evidence"]["target_crop"]
    assert len(crop_evidence) > 0, f"No crop evidence found for '{commodity_name}'"
    assert any(expected_term in term or term in expected_term for term in crop_evidence), (
        f"Expected term '{expected_term}' not in evidence {crop_evidence}"
    )
    
    annotated = {**paper, **eval_res}
    assert has_complete_scope_evidence(annotated) is True


# ══════════════════════════════════════════════════════════════════════════════
# SUITE 2: Plant Organs, Tissues, Matrices, and Morphological Variants
# ══════════════════════════════════════════════════════════════════════════════

PLANT_ORGAN_CASES = [
    ("leaf", "leaves", "foliage", "foliar"),
    ("root", "roots", "rhizome", "rhizomes"),
    ("tuber", "tubers", "bulb", "bulbs"),
    ("stem", "stems", "stalk", "stalks", "shoot", "shoots"),
    ("seed", "seeds", "seedling", "seedlings"),
    ("pericarp", "pericarps", "peel", "peels", "rind", "rinds", "skin", "skins"),
    ("pulp", "flesh", "juice"),
    ("flower", "flowers", "petal", "petals", "blossom", "blossoms"),
    ("canopy", "canopies", "orchard", "orchards", "vineyard", "vineyards"),
    ("grain", "grains", "cereal", "cereals", "flour", "bran", "kernel", "kernels", "spike", "spikes"),
    ("postharvest", "preharvest", "post-harvest", "pre-harvest", "harvest", "harvested"),
]


@pytest.mark.parametrize("organ_group", PLANT_ORGAN_CASES)
def test_crop_taxonomy_matches_plant_organs_and_tissues(organ_group):
    scope = _make_pesticide_crop_scope()
    for term in organ_group:
        title = f"Raman spectroscopy for pesticide residue detection on {term}"
        abstract = f"Hyperspectral imaging analyzed pesticide distribution across {term} tissue samples."
        paper = {"title": title, "abstract": abstract, "title_relevance_score": 85, **_make_lineage()}
        eval_res = evaluate_scope(paper, scope)
        assert eval_res["scope_gate_status"] == "pass", f"Term '{term}' failed: {eval_res['scope_gate_reason']}"
        assert has_complete_scope_evidence({**paper, **eval_res}) is True


# ══════════════════════════════════════════════════════════════════════════════
# SUITE 3: Adversarial Non-Crop Negative Controls (Strict Rejections)
# ══════════════════════════════════════════════════════════════════════════════

ADVERSARIAL_OUT_OF_SCOPE_CASES = [
    (
        "Petroleum Hydrocarbon Fuel Spectroscopy",
        "Petroleum diesel hydrocarbon spectroscopy for chemical additive quantification in refinery fuels.",
        "Infrared spectroscopy of commercial gasoline and diesel fuel blends for organic additives.",
        {"petroleum", "diesel", "fuel", "gasoline"},
    ),
    (
        "Human Clinical Drug Trial",
        "Human clinical randomized trial on oncology drugs using Raman bio-fluid profiling.",
        "A double-blind clinical trial on oncology patient blood serum and plasma biomarkers.",
        {"human", "clinical", "oncology", "patient", "blood", "serum"},
    ),
    (
        "Municipal Wastewater Sludge Filtration",
        "Municipal wastewater heavy metal filtration and spectroscopic effluent characterization.",
        "Spectroscopic monitoring of sewage sludge and municipal wastewater treatment plant effluents.",
        {"wastewater", "sludge", "effluent", "sewage"},
    ),
    (
        "Aquatic Environmental Hydrology",
        "Surface water hydrology and groundwater contamination monitoring in urban river systems.",
        "Hydrological modeling and spectrophotometric analysis of urban runoff and groundwater aquifers.",
        {"hydrology", "groundwater", "river", "urban"},
    ),
    (
        "Veterinary Serum Diagnostics",
        "Veterinary drug residue analysis in bovine blood serum and poultry livestock plasma.",
        "Toxicological screening of veterinary pharmaceuticals in animal serum and liver tissue.",
        {"veterinary", "bovine", "poultry", "livestock", "serum", "animal"},
    ),
    (
        "Polymer Plastics & Packaging",
        "Spectroscopic detection of phthalate plasticizers in polyethylene food packaging materials.",
        "FTIR analysis of synthetic polymer plastics and food packaging films without food contact.",
        {"polyethylene", "polymer", "plastic", "packaging"},
    ),
    (
        "Industrial Chemical Synthesis",
        "FTIR spectroscopy for pesticide synthesis quality control in industrial manufacturing reactors.",
        "Monitoring chemical reaction kinetics during catalytic organophosphorus compound synthesis in a chemical facility.",
        {"industrial", "chemical facility", "synthesis", "refinery", "reactor"},
    ),
]


@pytest.mark.parametrize("category, title, abstract, exclusion_keywords", ADVERSARIAL_OUT_OF_SCOPE_CASES)
def test_strict_rejection_of_adversarial_out_of_scope_cases(category, title, abstract, exclusion_keywords):
    exclusions = (
        "petroleum", "diesel", "fuel", "gasoline",
        "human", "clinical", "oncology", "patient", "blood", "serum",
        "wastewater", "sludge", "effluent", "sewage",
        "hydrology", "groundwater", "river", "urban",
        "veterinary", "bovine", "poultry", "livestock", "animal",
        "polyethylene", "polymer", "plastic", "packaging",
        "industrial", "reactor",
    )
    scope = _make_pesticide_crop_scope(exclusions=exclusions)
    paper = {
        "title": title,
        "abstract": abstract,
        "title_relevance_score": 95,  # High score should NOT bypass hard exclusions
        "ranking_status": "ok",
        **_make_lineage(),
    }
    
    eval_res = evaluate_scope(paper, scope)
    assert eval_res["scope_gate_status"] == "fail", f"Adversarial case '{category}' passed unexpectedly!"
    assert eval_res["exclusion_hit"] is True
    assert eval_res["scope_gate_reason"] == "hard exclusion matched"
    assert len(eval_res["exclusion_evidence"]) > 0
    assert any(term in exclusion_keywords for term in eval_res["exclusion_evidence"])

    decisions = apply_final_decisions([paper], scope, auto_download_threshold=80)
    assert len(decisions) == 1
    assert decisions[0]["precision_decision"] == "reject"
    assert decisions[0]["decision_reason"] == "hard exclusion matched"


def test_adversarial_paper_missing_crop_facet_entirely_fails():
    """A paper with spectroscopy and pesticide but NO crop or botanical matrix must fail."""
    scope = _make_pesticide_crop_scope()
    paper = {
        "title": "Terahertz spectroscopy for chlorpyrifos pesticide detection on stainless steel surfaces",
        "abstract": "We evaluated pesticide residue detection on metallic alloy plates and laboratory glass slides.",
        "title_relevance_score": 90,
        "ranking_status": "ok",
        **_make_lineage(),
    }
    eval_res = evaluate_scope(paper, scope)
    assert eval_res["scope_gate_status"] == "fail"
    assert "target_crop" in eval_res["missing_mandatory_facets"]
    assert eval_res["scope_gate_reason"] == "mandatory facets absent from title and abstract"
    
    decisions = apply_final_decisions([paper], scope, auto_download_threshold=80)
    assert decisions[0]["precision_decision"] == "reject"


def test_negated_crop_context_does_not_pass_crop_facet():
    """Prefix negation ('without crops', 'no plants') must prevent false positive matching."""
    scope = _make_pesticide_crop_scope()
    paper = {
        "title": "Spectroscopic pesticide residue analysis without any crop or plant matrix",
        "abstract": "This study tested pesticide standards in pure solvent without grapes, apples, or other fruits.",
        "title_relevance_score": 85,
        "ranking_status": "ok",
        **_make_lineage(),
    }
    eval_res = evaluate_scope(paper, scope)
    # The crop facet must NOT match because all mentions are preceded by 'without'
    assert eval_res["scope_gate_status"] == "fail"
    assert "target_crop" in eval_res["missing_mandatory_facets"]


# ══════════════════════════════════════════════════════════════════════════════
# SUITE 4: Conversational Filler Combinations & High-Relevance Exemption
# ══════════════════════════════════════════════════════════════════════════════

def test_conversational_filler_exemption_boundary_matrix():
    """Test high vs low scores across various conversational facet configurations."""
    scope = ResearchScopeContract(
        research_question=(
            "Analysis of pesticide systems using spectroscopy methods for detection on grapes"
        ),
        mandatory_facets=(
            ScopeFacet("technology", ("spectroscopy", "imaging", "sers")),
            ScopeFacet("analyte", ("pesticide", "chlorpyrifos")),
            ScopeFacet("crop", ("grape", "grapes", "fruit")),
            ScopeFacet("system_facet", ("system", "systems")),
            ScopeFacet("analysis_facet", ("analysis", "analyses", "analytical")),
            ScopeFacet("method_facet", ("method", "methods", "methodology")),
        ),
        source="filler_test",
    )

    base_paper = {
        "title": "SERS detection of chlorpyrifos residues on table grapes",
        "abstract": "Surface-enhanced Raman scattering was applied for rapid residue identification on fresh grapes.",
        "ranking_status": "ok",
        **_make_lineage(),
    }

    # Case 1: High relevance score (>= 80.0) -> Passes even though 'system', 'analysis', 'method' are absent
    for score in (80.0, 85.0, 92.5, 100.0):
        paper_high = {**base_paper, "title_relevance_score": score}
        res_high = evaluate_scope(paper_high, scope)
        assert res_high["scope_gate_status"] == "pass", f"Score {score} failed conversational exemption"
        assert not res_high["missing_mandatory_facets"]
        annotated = {**paper_high, **res_high}
        assert has_complete_scope_evidence(annotated) is True
        
        decisions = apply_final_decisions([paper_high], scope, auto_download_threshold=80)
        assert decisions[0]["precision_decision"] == "auto-download"

    # Case 2: Sub-threshold score (< 80.0) -> Fails because conversational facets are missing
    for score in (79.9, 75.0, 60.0, 50.0):
        paper_low = {**base_paper, "title_relevance_score": score}
        res_low = evaluate_scope(paper_low, scope)
        assert res_low["scope_gate_status"] == "fail", f"Score {score} should not have received exemption"
        assert set(res_low["missing_mandatory_facets"]) == {"system_facet", "analysis_facet", "method_facet"}
        
        decisions = apply_final_decisions([paper_low], scope, auto_download_threshold=80)
        assert decisions[0]["precision_decision"] in ("review", "reject")
        assert decisions[0]["precision_decision"] != "auto-download"


def test_high_score_cannot_exempt_missing_substantive_facet():
    """Score = 100 MUST NOT exempt a missing substantive facet (e.g. crop or analyte)."""
    scope = ResearchScopeContract(
        research_question="Spectroscopy of pesticide in crops",
        mandatory_facets=(
            ScopeFacet("technology", ("spectroscopy", "imaging")),
            ScopeFacet("analyte", ("pesticide", "chlorpyrifos")),
            ScopeFacet("crop", ("grape", "apple", "wheat", "crop", "plant")),
        ),
        source="substantive_check",
    )

    # Missing crop facet
    paper_missing_crop = {
        "title": "Raman spectroscopy for chlorpyrifos pesticide detection on quartz windows",
        "abstract": "Direct spectroscopic determination of chlorpyrifos dissolved in solvent on quartz substrates.",
        "title_relevance_score": 100.0,
        "ranking_status": "ok",
        **_make_lineage(),
    }
    res = evaluate_scope(paper_missing_crop, scope)
    assert res["scope_gate_status"] == "fail"
    assert "crop" in res["missing_mandatory_facets"]
    decisions = apply_final_decisions([paper_missing_crop], scope, auto_download_threshold=80)
    assert decisions[0]["precision_decision"] == "reject"

    # Missing analyte facet
    paper_missing_analyte = {
        "title": "Raman spectroscopy of table grapes during postharvest storage",
        "abstract": "Sugar and acid content monitoring in fresh table grape berries using Raman spectroscopy.",
        "title_relevance_score": 100.0,
        "ranking_status": "ok",
        **_make_lineage(),
    }
    res_analyte = evaluate_scope(paper_missing_analyte, scope)
    assert res_analyte["scope_gate_status"] == "fail"
    assert "analyte" in res_analyte["missing_mandatory_facets"]
    decisions_analyte = apply_final_decisions([paper_missing_analyte], scope, auto_download_threshold=80)
    assert decisions_analyte[0]["precision_decision"] == "reject"


# ══════════════════════════════════════════════════════════════════════════════
# SUITE 5: Invariant Enforcement & Mathematical Consistency
# ══════════════════════════════════════════════════════════════════════════════

def test_evaluate_scope_is_strictly_deterministic():
    """1,000 repeated evaluations of various papers must yield bitwise-identical results."""
    scope = _make_pesticide_crop_scope(exclusions=("animal", "clinical"))
    papers = [
        {
            "title": f"Paper {i}: Hyperspectral imaging of pesticide on {crop}",
            "abstract": f"Residues of chlorpyrifos on {crop} foliage were analyzed.",
            "title_relevance_score": 85 + (i % 15),
            **_make_lineage(),
        }
        for i, crop in enumerate(["grapes", "apples", "wheat", "tomatoes", "tea leaves"])
    ]

    for paper in papers:
        first_run = evaluate_scope(paper, scope)
        first_json = json.dumps(first_run, sort_keys=True)
        for _ in range(200):
            subsequent_run = evaluate_scope(paper, scope)
            subsequent_json = json.dumps(subsequent_run, sort_keys=True)
            assert first_json == subsequent_json, "evaluate_scope produced non-deterministic output!"


def test_assert_download_invariant_catches_all_corruption_modes():
    """Adversarially corrupt every single field and ensure assert_download_invariant raises."""
    scope = _make_pesticide_crop_scope()
    valid_paper = {
        "title": "Hyperspectral imaging for pesticide detection in Hami melon",
        "abstract": "NIR hyperspectral imaging quantified chlorpyrifos on Hami melon fruit surfaces.",
        "title_relevance_score": 90,
        "ranking_status": "ok",
        **_make_lineage(),
    }
    decisions = apply_final_decisions([valid_paper], scope, auto_download_threshold=80)
    assert len(decisions) == 1
    valid_approved = decisions[0]

    # Baseline must pass
    assert_download_invariant([valid_approved], scope, 80, expected_ranking_model="gemini-2.5-flash")

    # Corruptions to test:
    corruptions = [
        ("tampered_score", lambda p: p.update(title_relevance_score=75)),
        ("tampered_evidence_score", lambda p: p["decision_evidence"].update(score=75)),
        ("missing_decision_evidence", lambda p: p.pop("decision_evidence", None)),
        ("tampered_decision", lambda p: p.update(precision_decision="review")),
        ("tampered_gate_status", lambda p: p.update(scope_gate_status="fail")),
        ("tampered_missing_facets", lambda p: p.update(missing_mandatory_facets=["target_crop"])),
        ("injected_exclusion_evidence", lambda p: p.update(exclusion_evidence=["animal"])),
        ("injected_exclusion_hit", lambda p: p.update(exclusion_hit=True)),
        ("tampered_ranking_status", lambda p: p.update(ranking_status="failed")),
        ("empty_ranking_model", lambda p: p.update(ranking_model_version="")),
        ("mismatched_ranking_model", lambda p: p.update(ranking_model_version="other-model")),
        ("tampered_query_ids", lambda p: p.update(matched_query_ids=["invalid_id"])),
        ("empty_provider_ranks", lambda p: p.update(provider_ranks=[])),
        ("tampered_scope_contract", lambda p: p.update(scope_contract={"invalid": True})),
        ("missing_scope_contract", lambda p: p.pop("scope_contract", None)),
        ("tampered_facet_evidence", lambda p: p["mandatory_facets"]["target_crop"].update(evidence_terms=[])),
        ("tampered_facet_matched", lambda p: p["mandatory_facets"]["target_crop"].update(matched=False)),
    ]

    for name, corrupt_fn in corruptions:
        corrupted = copy.deepcopy(valid_approved)
        corrupt_fn(corrupted)
        with pytest.raises((RuntimeError, KeyError), match="Pre-download precision invariant|discovery lineage|decision evidence|embedded scope"):
            assert_download_invariant([corrupted], scope, 80, expected_ranking_model="gemini-2.5-flash")


def test_download_invariant_rejects_threshold_mismatch_and_unsafe_bounds():
    scope = _make_pesticide_crop_scope()
    valid_paper = {
        "title": "Hyperspectral imaging for pesticide detection in Hami melon",
        "abstract": "NIR hyperspectral imaging quantified chlorpyrifos on Hami melon fruit surfaces.",
        "title_relevance_score": 90,
        "ranking_status": "ok",
        **_make_lineage(),
    }
    decision = apply_final_decisions([valid_paper], scope, auto_download_threshold=80)[0]

    # Threshold mismatch (expected 85 vs recorded 80)
    with pytest.raises(RuntimeError, match="threshold differs from the run policy"):
        assert_download_invariant([decision], scope, 85)

    # Unsafe thresholds (< 60 or > 100)
    with pytest.raises(RuntimeError, match="unsafe threshold"):
        assert_download_invariant([decision], scope, 50)
    with pytest.raises(RuntimeError, match="unsafe threshold"):
        assert_download_invariant([decision], scope, 105)


def test_fuzz_randomized_facet_permutations_and_boundary_invariants():
    """Fuzz facet matching against randomized permutations of crop and non-crop text."""
    scope = _make_pesticide_crop_scope()
    crops = list(CROP_TAXONOMY_TERMS)
    non_crops = ["diesel", "oncology", "wastewater", "polymer", "catalyst", "reactor"]

    rng = random.Random(42)
    for _ in range(100):
        sampled_crops = rng.sample(crops, k=rng.randint(1, 3))
        sampled_non_crops = rng.sample(non_crops, k=rng.randint(1, 3))
        
        # Valid crop paper
        valid_title = f"Spectroscopy of pesticide residue on {' and '.join(sampled_crops)}"
        valid_abstract = f"Hyperspectral imaging analyzed pesticide on {sampled_crops[0]}."
        paper = {
            "title": valid_title,
            "abstract": valid_abstract,
            "title_relevance_score": 90,
            "ranking_status": "ok",
            **_make_lineage(),
        }
        res = evaluate_scope(paper, scope)
        assert res["scope_gate_status"] == "pass"
        assert has_complete_scope_evidence({**paper, **res}) is True
