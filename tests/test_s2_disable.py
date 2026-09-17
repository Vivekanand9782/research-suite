import enricher
import s2_api


def test_semantic_disable_blocks_all_direct_helpers(monkeypatch):
    monkeypatch.setenv("SEMANTIC_SCHOLAR_ENABLED", "false")
    monkeypatch.setattr(
        s2_api.s2_manager,
        "make_request",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("disabled Semantic Scholar must not be called")
        ),
    )

    assert s2_api.get_recommendations("10.1000/example") == []
    assert s2_api.fetch_details_by_doi("10.1000/example") is None
    assert s2_api.search_paper_by_title("Example paper") is None


def test_semantic_disable_bypasses_mcp_backend(monkeypatch):
    monkeypatch.setenv("SEMANTIC_SCHOLAR_ENABLED", "false")

    assert enricher.try_mcp_enrichment(
        {"doi": "10.1000/example", "title": "Example paper"}
    ) is None


def test_disabled_s2_enrichment_falls_through_to_crossref(monkeypatch):
    monkeypatch.setenv("SEMANTIC_SCHOLAR_ENABLED", "false")
    monkeypatch.setattr(enricher, "try_mcp_enrichment", lambda entry: None)
    monkeypatch.setattr(
        enricher,
        "fetch_by_doi",
        lambda doi, email="": {
            "DOI": doi,
            "title": ["Example paper"],
            "author": [{"given": "Ada", "family": "Author"}],
            "container-title": ["Example Journal"],
            "published": {"date-parts": [[2025]]},
        },
    )

    result = enricher.enrich_entry(
        {"doi": "10.1000/example", "title": "Example paper"},
        skip_abstract=True,
    )

    assert result["authors"] == "Ada Author"
    assert result["journal"] == "Example Journal"
    assert result["year"] == "2025"
