"""Regression tests for the literal scope fallback (2026-10-25 zero-result run)."""

import pytest

from hybrid_precision import (
    ContractError,
    ResearchScopeContract,
    ScopeFacet,
    literal_scope_contract,
    safe_fallback_queries,
)

PROSE_QUESTION = (
    "Find primary papers matching these specific references: Liu et al. (2024), "
    "'Benzoic acid facilitates ANF in monocot crops by recruiting nitrogen-fixing "
    "Paraburkholderia' (DOI 10.1093/ismejo/wrae210), especially the study reporting "
    "the fraction of detected metabolites represented by benzoic acid in sugarcane "
    "root mucilage; Zhan et al., the primary study behind a proposed specific "
    "iron-plaque mechanism involving Clostridium and diazotrophs in waterlogged "
    "rice; Woodward et al. (2024), 'Soil inoculation with nitrogen-fixing bacteria "
    "to supplement maize fertilizer need' (DOI 10.1002/agj2.21729), including the "
    "source of the fertilizer-N-equivalent calculation relative to observed yield "
    "by year; and the primary wheat-root study supporting a caveat about "
    "surface-attached versus endophytic diazotrophs and its root-sample description."
)


def test_prose_input_is_refused_instead_of_producing_an_unsatisfiable_contract():
    with pytest.raises(ContractError, match="reads as prose"):
        literal_scope_contract(PROSE_QUESTION, PROSE_QUESTION)


def test_keyword_input_still_builds_a_literal_contract():
    scope = literal_scope_contract("potato genome editing")

    assert {term for facet in scope.mandatory_facets for term in facet.terms} == {
        "potato", "genome", "editing"
    }


def test_years_and_dois_never_become_required_facets():
    scope = literal_scope_contract("Liu 2024 benzoic acid 10 1093")

    mandatory = {term for facet in scope.mandatory_facets for term in facet.terms}
    assert "2024" not in mandatory
    assert "1093" not in mandatory
    assert {"liu", "benzoic", "acid"} <= mandatory


def test_fallback_queries_keep_the_user_term_order():
    scope = ResearchScopeContract(
        research_question="fixture",
        mandatory_facets=(
            ScopeFacet("a", ("zinc",)),
            ScopeFacet("b", ("alpha",)),
            ScopeFacet("c", ("mu",)),
        ),
        source="fixture",
    )

    queries = safe_fallback_queries("zinc alpha mu", scope, max_queries=3)
    combined = " ".join(query["query"] for query in queries)

    # Alphabetical packing produced "alpha mu zinc"; source order must survive.
    assert combined.split() == ["zinc", "alpha", "mu"]


def test_seven_term_keyword_list_keeps_every_term():
    keywords = "alpha beta gamma delta epsilon zeta eta"
    scope = literal_scope_contract(keywords, keywords)

    assert len(scope.mandatory_facets) == 7
