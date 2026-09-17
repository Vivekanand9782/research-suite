from copy import deepcopy

from hybrid_discovery import HybridDiscovery


def test_stage2_prefilter_preserves_seeds_relevance_and_source_diversity():
    papers = [
        {
            "paper_id": "seed-one",
            "title": "Broad cereal microbiology overview",
            "title_relevance_score": 82,
        },
        {
            "paper_id": "seed-two",
            "title": "Plant biotechnology methods",
            "title_relevance_score": 79,
        },
        {
            "paper_id": "a-relevant",
            "title": "Wheat associative nitrogen fixation by diazotrophs",
            "abstract": "Biological nitrogen fixation improves cereal nutrition.",
            "source_seed_doi": "10.1000/a",
        },
        {
            "paper_id": "a-noise",
            "title": "Unrelated marine animal behavior",
            "source_seed_doi": "10.1000/a",
        },
        {
            "paper_id": "b-relevant",
            "title": "CRISPR engineering of wheat root microbiomes",
            "abstract": "Engineered diazotroph recruitment supports nitrogen fixation.",
            "source_seed_doi": "10.1000/b",
        },
        {
            "paper_id": "b-noise",
            "title": "Unrelated clinical imaging study",
            "source_seed_doi": "10.1000/b",
        },
        {
            "paper_id": "c-relevant",
            "title": "Nitrogenase activity in cereal roots",
            "abstract": "Wheat-associated bacteria fix atmospheric nitrogen.",
            "source_seed_doi": "10.1000/c",
        },
        {
            "paper_id": "c-noise",
            "title": "Unrelated telescope calibration",
            "source_seed_doi": "10.1000/c",
        },
    ]
    original = deepcopy(papers)
    question = "CRISPR engineering for biological nitrogen fixation in wheat"

    result = HybridDiscovery._prefilter_stage2_candidates(papers, question, 5)
    second_result = HybridDiscovery._prefilter_stage2_candidates(papers, question, 5)
    selected = {paper["paper_id"] for paper in result}

    assert len(result) == 5
    assert selected == {
        "seed-one",
        "seed-two",
        "a-relevant",
        "b-relevant",
        "c-relevant",
    }
    assert [paper["paper_id"] for paper in result] == [
        paper["paper_id"] for paper in second_result
    ]
    assert papers == original


def test_stage2_prefilter_is_disabled_for_nonpositive_or_small_inputs():
    papers = [{"title": "One"}, {"title": "Two"}]

    assert HybridDiscovery._prefilter_stage2_candidates(papers, "query", 0) == papers
    assert HybridDiscovery._prefilter_stage2_candidates(papers, "query", 2) == papers


def test_stage1_prefilter_selects_top_n_by_query_overlap():
    """Stage-1 reuse: with no title scores or source_seed_doi present, the
    prefilter reduces to top-N by weighted query-term overlap, keeping the
    on-topic papers and dropping the noise."""
    relevant = [
        {"title": f"CRISPR wheat genome editing advance {i}"} for i in range(3)
    ]
    noise = [
        {"title": f"unrelated marine mammal migration study {i}"} for i in range(6)
    ]
    result = HybridDiscovery._prefilter_stage2_candidates(
        relevant + noise, "CRISPR wheat genome editing", 3
    )

    assert len(result) == 3
    assert all("CRISPR" in paper["title"] for paper in result)
