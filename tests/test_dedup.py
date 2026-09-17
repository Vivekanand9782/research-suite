from hybrid_discovery import HybridDiscovery
from inciteful_discovery import IncitefulDiscovery
from paper_utils import normalize_doi, normalize_title, stable_paper_key


def test_normalize_doi_rejects_placeholders_and_accepts_resolver_variants():
    assert normalize_doi("UnknownDOI") is None
    assert normalize_doi("NO_DOI_abc") is None
    assert normalize_doi("N/A") is None
    assert normalize_doi("https://doi.org/10.1000/ABC.1") == "10.1000/abc.1"
    assert normalize_doi("[paper](http://dx.doi.org/10.1000/ABC.1)") == "10.1000/abc.1"
    assert normalize_doi("not a doi") is None


def test_normalized_title_and_stable_key_fallback():
    assert normalize_title("  Café-based: Study! ") == "cafebasedstudy"
    assert stable_paper_key({"doi": "UnknownDOI", "title": "A Study"}) == (
        "title:astudy"
    )


def test_hybrid_merges_same_doi_even_when_titles_differ():
    discovery = HybridDiscovery.__new__(HybridDiscovery)
    s2 = [{
        "title": "Short title",
        "doi": "10.1000/ABC",
        "authors": "A",
        "abstract": "short",
    }]
    gs = [{
        "title": "A substantially different display title",
        "doi": "https://doi.org/10.1000/abc",
        "authors": "A; B; C",
        "abstract": "a much richer abstract",
        "pdf_link": "https://example.org/paper.pdf",
    }]

    merged = discovery._merge_and_dedup(s2, gs)

    assert len(merged) == 1
    assert merged[0]["doi"] == "10.1000/abc"
    assert merged[0]["abstract"] == "a much richer abstract"
    assert merged[0]["authors"] == "A; B; C"
    assert merged[0]["pdf_link"] == "https://example.org/paper.pdf"
    assert merged[0]["source"] == "both"


def test_hybrid_title_fallback_merges_doi_less_variants():
    discovery = HybridDiscovery.__new__(HybridDiscovery)
    merged = discovery._merge_and_dedup(
        [{"title": "The Same: Paper", "doi": "NO_DOI_1"}],
        [{"title": "The same paper", "doi": "UnknownDOI", "pdf_url": "https://x.invalid/p.pdf"}],
    )

    assert len(merged) == 1
    assert "doi" not in merged[0]
    assert merged[0]["pdf_url"] == "https://x.invalid/p.pdf"


def test_inciteful_dedup_merges_doi_case_and_url_variants():
    discovery = IncitefulDiscovery.__new__(IncitefulDiscovery)
    papers = [
        {"title": "One", "doi": "10.5555/ABC", "abstract": "short"},
        {
            "title": "Different title",
            "doi": "https://doi.org/10.5555/abc",
            "abstract": "a longer abstract value",
            "pdf_link": "https://example.org/p.pdf",
        },
    ]

    result = discovery.deduplicate_papers(papers)

    assert len(result) == 1
    assert result[0]["doi"] == "10.5555/abc"
    assert result[0]["abstract"] == "a longer abstract value"
    assert result[0]["pdf_link"] == "https://example.org/p.pdf"


def test_hybrid_does_not_merge_conflicting_valid_dois_by_title():
    discovery = HybridDiscovery.__new__(HybridDiscovery)
    merged = discovery._merge_and_dedup(
        [{"title": "Shared Display Title", "doi": "10.1000/alpha", "abstract": "alpha"}],
        [
            {"title": "Shared Display Title", "doi": "10.1000/beta", "abstract": "beta"},
            {
                "title": "Shared Display Title",
                "doi": "https://doi.org/10.1000/ALPHA",
                "abstract": "a substantially richer alpha abstract",
                "source": "paper_search_mcp:pubmed",
            },
        ],
    )

    assert len(merged) == 2
    by_doi = {paper["doi"]: paper for paper in merged}
    assert set(by_doi) == {"10.1000/alpha", "10.1000/beta"}
    assert by_doi["10.1000/alpha"]["abstract"] == "a substantially richer alpha abstract"
    assert by_doi["10.1000/beta"]["abstract"] == "beta"
