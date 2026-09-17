import json
import pytest
from unittest.mock import MagicMock, patch

import inciteful_api
from inciteful_api import (
    IncitefulClient,
    IncitefulRequestError,
    IncitefulSeedNotIndexed,
    _paper_to_rec,
    _row_to_rec,
    fetch_direct_citations,
    fetch_recommendations,
    get_sql_template,
)
from hybrid_discovery import HybridDiscovery
import config


# ---------------------------------------------------------------------------
# 1. Query Graph URL Limit Parameter & Clamp Override
# ---------------------------------------------------------------------------

def test_query_graph_passes_limit_parameter_to_override_50_row_clamp():
    client = IncitefulClient(default_limit=500)
    mock_request = MagicMock(return_value=[{"title": "Paper 1"}])
    client._request = mock_request

    # Single-seed with explicit limit
    client.query_graph(["10.1000/test1"], "SELECT 1", limit=250)
    mock_request.assert_called_once()
    args, kwargs = mock_request.call_args
    assert args[0] == "POST"
    assert "/query/10.1000%2Ftest1" in args[1]
    params = kwargs["params"]
    assert ("limit", "250") in params
    assert ("prune", "10000") in params

    # Multi-seed with default limit fallback
    mock_request.reset_mock()
    client.query_graph(["10.1000/test1", "10.1000/test2"], "SELECT 1")
    args, kwargs = mock_request.call_args
    assert args[0] == "POST"
    assert args[1] == "/query"
    params = kwargs["params"]
    assert ("limit", "500") in params
    assert ("ids[]", "10.1000/test1") in params
    assert ("ids[]", "10.1000/test2") in params


def test_fetch_recommendations_passes_limit_per_channel_down_to_query_graph(monkeypatch):
    client = inciteful_api.get_inciteful_client()
    mock_query = MagicMock(return_value=[])
    monkeypatch.setattr(client, "query_graph", mock_query)

    fetch_recommendations(["10.1000/s1"], channels=("similar",), limit_per_channel=350)
    assert mock_query.called
    args, kwargs = mock_query.call_args
    assert kwargs.get("limit") == 350


# ---------------------------------------------------------------------------
# 2. HTTP 500 "No IDs provided" and 404 raise IncitefulSeedNotIndexed
# ---------------------------------------------------------------------------

def test_request_catches_500_no_ids_provided_and_raises_seed_not_indexed():
    client = IncitefulClient()

    # Mock response object for requests session
    mock_resp = MagicMock()
    mock_resp.status_code = 500
    mock_resp.text = "Error: No IDs provided in graph database"

    mock_session = MagicMock()
    mock_session.post.return_value = mock_resp
    client._session = mock_session

    with pytest.raises(IncitefulSeedNotIndexed) as excinfo:
        client._request("POST", "/query/10.1000%2Funindexed_doi", body="SELECT 1")
    assert "not indexed" in str(excinfo.value)


def test_request_catches_404_and_raises_seed_not_indexed():
    client = IncitefulClient()
    mock_resp = MagicMock()
    mock_resp.status_code = 404
    mock_resp.text = "Not Found"
    mock_session = MagicMock()
    mock_session.get.return_value = mock_resp
    client._session = mock_session

    with pytest.raises(IncitefulSeedNotIndexed):
        client._request("GET", "/paper/10.1000%2Fmissing")


def test_request_other_http_error_raises_inciteful_request_error():
    client = IncitefulClient()
    mock_resp = MagicMock()
    mock_resp.status_code = 400
    mock_resp.text = "Bad Request Syntax"
    mock_session = MagicMock()
    mock_session.post.return_value = mock_resp
    client._session = mock_session

    with pytest.raises(IncitefulRequestError) as excinfo:
        client._request("POST", "/query/10.1000%2Fbad", body="INVALID SQL")
    assert "HTTP 400" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 3. _row_to_rec formats p.authors JSON array and preserves metrics
# ---------------------------------------------------------------------------

def test_row_to_rec_extracts_and_formats_authors_json_array():
    # JSON string array
    row1 = {
        "title": "Author Test 1",
        "authors": json.dumps(["Alice Smith", "Bob Jones", "Carol White"]),
        "doi": "10.1000/a1",
        "published_year": 2023,
        "journal": "Plant Cell",
        "adamic_adar": 2.4,
        "cocite": 1.1,
        "page_rank": 0.04,
        "num_cited_by": 15,
        "num_citing": 45,
        "similarity": 3.5,
    }
    rec1 = _row_to_rec(row1, "similar")
    assert rec1 is not None
    assert rec1["authors"] == "Alice Smith, Bob Jones, Carol White"
    assert rec1["doi"] == "10.1000/a1"
    assert rec1["_inciteful_adamic_adar"] == 2.4
    assert rec1["_inciteful_cocite"] == 1.1
    assert rec1["_inciteful_page_rank"] == 0.04
    assert rec1["_inciteful_num_cited_by"] == 15
    assert rec1["_inciteful_num_citing"] == 45
    assert rec1["_inciteful_similarity"] == 3.5

    # JSON list of dicts with name
    row2 = {
        "title": "Author Test 2",
        "authors": json.dumps([{"name": "Dave Brown"}, {"name": "Eve Green"}]),
        "doi": "10.1000/a2",
    }
    rec2 = _row_to_rec(row2, "review")
    assert rec2["authors"] == "Dave Brown, Eve Green"

    # In-memory list
    row3 = {
        "title": "Author Test 3",
        "authors": ["Frank Black", "Grace Hopper"],
        "doi": "10.1000/a3",
    }
    rec3 = _row_to_rec(row3, "bridge")
    assert rec3["authors"] == "Frank Black, Grace Hopper"


# ---------------------------------------------------------------------------
# 4. _paper_to_rec extracts pdf_urls into pdf_url and pdf_link
# ---------------------------------------------------------------------------

def test_paper_to_rec_extracts_pdf_urls():
    paper = {
        "id": "W123456",
        "title": "PDF Extraction Test",
        "authors": ["John Doe", "Jane Smith"],
        "doi": "10.1000/pdf_test",
        "published_year": 2024,
        "journal": "Nature Plants",
        "pdf_urls": ["https://nature.com/articles/pdf_test.pdf", "https://europepmc.org/pdf"],
    }
    rec = _paper_to_rec(paper, "reference")
    assert rec is not None
    assert rec["pdf_url"] == "https://nature.com/articles/pdf_test.pdf"
    assert rec["pdf_link"] == "https://nature.com/articles/pdf_test.pdf"
    assert rec["authors"] == "John Doe, Jane Smith"
    assert rec["source"] == "inciteful:reference"


# ---------------------------------------------------------------------------
# 5. fetch_direct_citations fetches both citing (references) and cited_by (forward citations)
# ---------------------------------------------------------------------------

def test_fetch_direct_citations_fetches_both_citing_and_cited_by(monkeypatch):
    client = inciteful_api.get_inciteful_client()

    fake_seed_paper = {
        "id": "W_SEED",
        "doi": "10.1000/seed",
        "citing": ["W_REF1", "W_REF2"],
        "cited_by": ["W_CIT1"],
    }

    def fake_get_paper(paper_id):
        if paper_id == "10.1000/seed":
            return fake_seed_paper
        return None

    def fake_get_papers(ids, condensed=False):
        results = []
        for pid in ids:
            results.append({
                "id": pid,
                "title": f"Title of {pid}",
                "doi": f"10.1000/{pid.lower()}",
                "authors": ["Author A"],
                "published_year": 2023,
            })
        return results

    monkeypatch.setattr(client, "get_paper", fake_get_paper)
    monkeypatch.setattr(client, "get_papers", fake_get_papers)

    recs = fetch_direct_citations("10.1000/seed")
    assert len(recs) == 3

    sources = [r["source"] for r in recs]
    assert sources.count("inciteful:reference") == 2
    assert sources.count("inciteful:citation") == 1
    dois = {r["doi"] for r in recs}
    assert dois == {"10.1000/w_ref1", "10.1000/w_ref2", "10.1000/w_cit1"}


# ---------------------------------------------------------------------------
# 6. SQL Templates, Distance Parametrization & Query Syntax
# ---------------------------------------------------------------------------

def test_sql_templates_contain_authors_and_min_distance_clause():
    templates = inciteful_api._load_sql_templates()
    required_templates = {"similar", "important", "bridge", "review", "recent"}
    assert required_templates.issubset(set(templates.keys()))

    for name in required_templates:
        sql = templates[name]
        assert "p.authors" in sql, f"Template '{name}' missing p.authors in SELECT"
        assert "{min_distance_clause}" in sql, f"Template '{name}' missing {{min_distance_clause}}"

    # Check native Inciteful similar formula
    similar_sql = templates["similar"]
    assert "(p.adamic_adar + COALESCE(p.cocite, 0)) AS similarity" in similar_sql
    assert "ORDER  BY similarity DESC, p.page_rank DESC" in similar_sql

    # Check review query
    review_sql = templates["review"]
    assert "p.num_citing > 0" in review_sql
    assert "ORDER  BY p.num_citing DESC" in review_sql

    # Check recent query
    recent_sql = templates["recent"]
    assert "p.published_year >= strftime('%Y', 'now') - 3" in recent_sql


def test_fetch_recommendations_distance_parametrization(monkeypatch):
    client = inciteful_api.get_inciteful_client()
    captured_sqls = []

    def fake_query(ids, sql, limit=None):
        captured_sqls.append(sql)
        return []

    monkeypatch.setattr(client, "query_graph", fake_query)

    # Single-seed should set distance >= 1
    fetch_recommendations(["10.1000/single"], channels=("similar",))
    assert len(captured_sqls) == 1
    assert "p.distance >= 1" in captured_sqls[0]

    captured_sqls.clear()

    # Multi-seed should set distance >= 2
    fetch_recommendations(["10.1000/s1", "10.1000/s2"], channels=("similar",))
    assert len(captured_sqls) == 1
    assert "p.distance >= 2" in captured_sqls[0]


# ---------------------------------------------------------------------------
# 7. Candidate Prefiltering Blends Normalized Graph Centrality
# ---------------------------------------------------------------------------

def test_prefilter_stage2_boosts_high_centrality_graph_candidates():
    candidates = [
        {
            "paper_id": "seed",
            "title": "Seed Paper Wheat Biofortification",
            "title_relevance_score": 85,
            "source_seed_doi": "10.1000/seed",
        },
        {
            "paper_id": "low_lexical_high_graph",
            "title": "Grain micronutrient enhancement in cereals",
            "abstract": "Zinc and iron improvement through agronomic breeding.",
            "_inciteful_page_rank": 0.08,
            "_inciteful_adamic_adar": 4.5,
            "_inciteful_cocite": 3.0,
            "_inciteful_num_cited_by": 120,
            "source_seed_doi": "10.1000/seed",
        },
        {
            "paper_id": "moderate_lexical_zero_graph",
            "title": "Wheat biofortification studies",
            "abstract": "Genetic analysis.",
            "_inciteful_page_rank": 0.0,
            "_inciteful_adamic_adar": 0.0,
            "_inciteful_cocite": 0.0,
            "_inciteful_num_cited_by": 0,
            "source_seed_doi": "10.1000/seed",
        },
        {
            "paper_id": "failed_scope_high_graph",
            "title": "Wheat biofortification with excluded transgenic marker",
            "scope_gate_status": "fail",
            "_inciteful_page_rank": 0.1,
            "_inciteful_adamic_adar": 5.0,
            "source_seed_doi": "10.1000/seed",
        },
    ]

    question = "wheat biofortification zinc iron"
    result = HybridDiscovery._prefilter_stage2_candidates(candidates, question, 2)
    selected_ids = [p["paper_id"] for p in result]

    # Seed is protected, high-graph candidate should be prioritized, and failed scope candidate MUST NEVER be selected
    assert "seed" in selected_ids
    assert "low_lexical_high_graph" in selected_ids
    assert "failed_scope_high_graph" not in selected_ids


# ---------------------------------------------------------------------------
# 8. Graph Metrics Preserved in Internal Fields Serialization
# ---------------------------------------------------------------------------

def test_internal_fields_include_inciteful_graph_metrics():
    from hybrid_discovery import HybridDiscovery
    import inspect

    source = inspect.getsource(HybridDiscovery.run_discovery)
    for field in (
        "_inciteful_paper_id",
        "_inciteful_adamic_adar",
        "_inciteful_cocite",
        "_inciteful_page_rank",
        "_inciteful_num_cited_by",
    ):
        assert field in source, f"Field {field} missing from internal_fields in hybrid_discovery.py"
