import socket
import sys
import types

import pytest
import requests

import hybrid_discovery
import s2_api
import scholarly_search
import tinyfish_adapter
from network_failures import DiscoveryError, NetworkUnavailable, SearchReachability


def test_openalex_normalizes_structured_work(monkeypatch):
    monkeypatch.setattr(
        scholarly_search,
        "_request_json",
        lambda *args, **kwargs: {
            "results": [
                {
                    "id": "https://openalex.org/W1",
                    "doi": "https://doi.org/10.1000/example",
                    "display_name": "A useful paper",
                    "publication_year": 2025,
                    "authorships": [
                        {"author": {"display_name": "Ada Author"}},
                        {"author": {"display_name": "Ben Botanist"}},
                    ],
                    "primary_location": {
                        "source": {"display_name": "Plant Journal"},
                        "pdf_url": "",
                    },
                    "best_oa_location": {"pdf_url": "https://example.org/paper.pdf"},
                    "abstract_inverted_index": {
                        "Genome": [0],
                        "editing": [1],
                        "works": [2],
                    },
                    "cited_by_count": 12,
                }
            ]
        },
    )

    papers = scholarly_search.search_openalex("genome editing", max_results=10)

    assert len(papers) == 1
    assert papers[0]["doi"] == "10.1000/example"
    assert papers[0]["authors"] == "Ada Author; Ben Botanist"
    assert papers[0]["abstract"] == "Genome editing works"
    assert papers[0]["pdf_link"] == "https://example.org/paper.pdf"
    assert papers[0]["source"] == "openalex"


def test_crossref_fills_when_openalex_is_empty(monkeypatch):
    fallback = [
        {"title": "Fallback paper", "doi": "10.1000/fallback", "source": "crossref"}
    ]
    monkeypatch.setattr(scholarly_search, "search_openalex", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        scholarly_search, "search_crossref", lambda *args, **kwargs: fallback
    )

    assert scholarly_search.search_scholarly("topic", max_results=20) == fallback


def test_openalex_request_rotates_key_after_429(monkeypatch):
    class Response:
        def __init__(self, status, payload=None):
            self.status_code = status
            self._payload = payload
            self.headers = {"Retry-After": "0"}

        def json(self):
            return self._payload

    class Session:
        def __init__(self):
            self.responses = [Response(429), Response(200, {"results": []})]
            self.keys = []

        def get(self, _url, **kwargs):
            self.keys.append(kwargs["params"].get("api_key"))
            return self.responses.pop(0)

    session = Session()
    monkeypatch.setenv("OPENALEX_API_KEYS", "oa-a,oa-b")
    monkeypatch.setattr(scholarly_search, "_OPENALEX_KEY_INDEX", 0)
    monkeypatch.setattr(scholarly_search, "_session", lambda: session)
    monkeypatch.setattr(scholarly_search, "_throttle_openalex", lambda *_a, **_k: None)
    monkeypatch.setattr(scholarly_search.time, "sleep", lambda _seconds: None)

    result = scholarly_search._request_json(
        "https://openalex.invalid", {}, openalex=True, max_retries=2
    )

    assert result == {"results": []}
    assert session.keys == ["oa-a", "oa-b"]


def test_hybrid_defaults_to_open_scholarly_provider(monkeypatch):
    discovery = hybrid_discovery.HybridDiscovery(max_workers=1)
    expected = [{"title": "Open paper", "source": "openalex"}]
    monkeypatch.delenv("HYBRID_SCHOLAR_PROVIDER", raising=False)
    monkeypatch.setattr(discovery, "_search_open_scholarly", lambda queries: expected)

    assert discovery._search_google_scholar(["query"]) == expected


def test_serpapi_quota_error_falls_back_to_openalex(monkeypatch):
    class GoogleSearch:
        def __init__(self, _params):
            pass

        def get_dict(self):
            return {"error": "quota exhausted"}

    monkeypatch.setitem(sys.modules, "serpapi", types.SimpleNamespace(GoogleSearch=GoogleSearch))
    monkeypatch.setenv("HYBRID_SCHOLAR_PROVIDER", "serpapi")
    monkeypatch.setenv("SERPAPI_KEY_1", "fake-serp-key")
    discovery = hybrid_discovery.HybridDiscovery(max_workers=1)
    expected = [{"title": "Fallback", "source": "openalex"}]
    monkeypatch.setattr(discovery, "_search_open_scholarly", lambda queries: expected)

    assert discovery._search_google_scholar(["query"]) == expected


def test_semantic_scholar_can_be_disabled_while_tinyfish_remains(monkeypatch):
    tinyfish_result = {
        "paperId": "tf1",
        "title": "TinyFish paper",
        "authors": [{"name": "A. Author"}],
        "externalIds": {"DOI": "10.1000/tinyfish"},
        "year": 2024,
        "abstract": "Abstract",
        "venue": "Journal",
    }
    fake_module = types.SimpleNamespace(
        search_research_papers=lambda query, page=0: [tinyfish_result]
    )
    monkeypatch.setitem(sys.modules, "tinyfish_adapter", fake_module)
    monkeypatch.setenv("SEMANTIC_SCHOLAR_ENABLED", "false")
    monkeypatch.setattr(
        s2_api.s2_manager,
        "make_request",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("Semantic Scholar should be disabled")
        ),
    )

    papers = s2_api.search_papers("topic", max_results=20)

    assert len(papers) == 1
    assert papers[0]["title"] == "TinyFish paper"
    assert papers[0]["doi"] == "10.1000/tinyfish"


def test_exhausted_semantic_keys_fall_back_to_anonymous(monkeypatch):
    monkeypatch.setattr(s2_api.config, "SEMANTIC_SCHOLAR_API_KEYS", "s2-a,s2-b")
    manager = s2_api.SemanticScholarKeyManager()
    manager._dead_keys.update(manager.keys)
    manager._no_key_last_call = 0
    monkeypatch.setattr(s2_api.time, "sleep", lambda _seconds: None)

    assert manager.get_safe_key() is None


def test_get_safe_key_paces_distinct_keys_independently(monkeypatch):
    """Two rapid calls must land on DIFFERENT keys and neither should wait.

    Regression guard for the lock-during-sleep defect: the rate-limit sleep
    used to run *inside* the shared lock, serializing every S2 call
    process-wide regardless of key count. With reservation-based pacing,
    calls that pick different keys proceed without blocking on each other.
    """
    monkeypatch.setattr(s2_api.config, "SEMANTIC_SCHOLAR_API_KEYS", "k1,k2")
    manager = s2_api.SemanticScholarKeyManager()

    sleeps: list[float] = []
    monkeypatch.setattr(s2_api.time, "sleep", lambda s: sleeps.append(s))
    # Freeze the clock so both keys read as immediately due (last_used == 0).
    monkeypatch.setattr(s2_api.time, "time", lambda: 1000.0)

    first = manager.get_safe_key()
    second = manager.get_safe_key()

    assert {first, second} == {"k1", "k2"}  # round-robin, not the same key
    # The concurrency win: neither call had to wait, so nothing serialized
    # them (a positive sleep here would mean the old cross-key stacking).
    assert sum(sleeps) == 0


def test_get_safe_key_still_serializes_a_single_key(monkeypatch):
    """A lone key must still be paced by key_rate_limit between calls."""
    monkeypatch.setattr(s2_api.config, "SEMANTIC_SCHOLAR_API_KEYS", "solo")
    manager = s2_api.SemanticScholarKeyManager()

    sleeps: list[float] = []
    monkeypatch.setattr(s2_api.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(s2_api.time, "time", lambda: 1000.0)

    manager.get_safe_key()
    manager.get_safe_key()

    # The first call is immediately due (no sleep emitted); the second must
    # wait one full rate-limit window for the same key.
    positive_waits = [s for s in sleeps if s > 0]
    assert len(positive_waits) == 1
    assert abs(positive_waits[0] - manager.key_rate_limit) < 1e-6


class _FakeResp:
    def __init__(self, status):
        self.status_code = status

    def json(self):
        return {}


class _FakeSession:
    """Minimal stand-in for the pooled S2 session that always 429s."""
    def __init__(self, status=429):
        self.status = status
        self.calls = 0

    def get(self, url, headers=None, timeout=None):
        self.calls += 1
        return _FakeResp(self.status)


@pytest.mark.parametrize("failure", [
    requests.exceptions.ConnectTimeout,
    requests.exceptions.ReadTimeout,
    429,
    503,
])
def test_s2_strict_connection_mode_still_retries_transient_failures(monkeypatch, failure):
    keys = []

    def get(url, headers, timeout):
        keys.append(headers["x-api-key"])
        if len(keys) == 1:
            if not isinstance(failure, int):
                raise failure()
            return _FakeResp(failure)
        return _FakeResp(200)

    monkeypatch.setattr(s2_api.config, "SEMANTIC_SCHOLAR_API_KEYS", "k1,k2")
    manager = s2_api.SemanticScholarKeyManager()
    monkeypatch.setattr(s2_api, "_get_s2_session", lambda: types.SimpleNamespace(get=get))
    sleeps = []
    monkeypatch.setattr(s2_api.time, "sleep", sleeps.append)

    reachability = SearchReachability()
    result = manager.make_request(
        "https://api.semanticscholar.org/x", max_retries=2, reachability=reachability
    )
    assert result == {}
    assert reachability.search_succeeded and not reachability.unreachable_provider
    assert len(keys) == 2
    if failure == 429:
        assert keys[0] != keys[1]
        assert not sleeps
    else:
        assert any(delay >= 1 for delay in sleeps)


@pytest.mark.parametrize(("tinyfish_status", "s2_state", "expected_error"), [
    (None, "disabled", NetworkUnavailable),
    (None, "breaker-open", NetworkUnavailable),
    (None, "http-404", DiscoveryError),
    (None, "http-200", None),
    (401, "offline", DiscoveryError),
    (200, "disabled", None),
    (200, "offline", None),
])
def test_strict_search_requires_a_successful_provider_not_a_nonempty_result(
    monkeypatch, tinyfish_status, s2_state, expected_error
):
    def offline(*args, **kwargs):
        raise requests.ConnectionError(socket.gaierror(socket.EAI_AGAIN, "DNS unavailable"))

    def tinyfish_response(*args, **kwargs):
        return types.SimpleNamespace(status_code=tinyfish_status, text="", json=lambda: {"results": []})

    monkeypatch.setattr(tinyfish_adapter, "_get_tinyfish_api_key", lambda: "test-key")
    monkeypatch.setattr(tinyfish_adapter.requests, "get", offline if tinyfish_status is None else tinyfish_response)
    monkeypatch.setenv("SEMANTIC_SCHOLAR_ENABLED", "false" if s2_state == "disabled" else "true")
    manager = s2_api.SemanticScholarKeyManager()
    if s2_state == "breaker-open":
        monkeypatch.setattr(manager, "_circuit_open", lambda: True)
    monkeypatch.setattr(s2_api, "s2_manager", manager)
    s2_http_status = 200 if s2_state == "http-200" else 404
    fake_get = offline if s2_state == "offline" else lambda *a, **kw: _FakeResp(s2_http_status)
    monkeypatch.setattr(s2_api, "_get_s2_session", lambda: types.SimpleNamespace(get=fake_get))
    monkeypatch.setattr(s2_api.time, "sleep", lambda seconds: pytest.fail(f"unexpected retry: {seconds}s"))

    if expected_error:
        with pytest.raises(expected_error) as raised:
            s2_api.search_papers("topic", require_connection=True)
        assert type(raised.value) is expected_error
    else:
        assert s2_api.search_papers("topic", require_connection=True) == []


def test_s2_circuit_breaker_trips_and_fast_fails_during_cooldown(monkeypatch):
    """Once every key 429s the breaker opens and subsequent calls return None
    immediately without another HTTP request (no 10-50s per-lookup backoff)."""
    monkeypatch.setattr(s2_api.config, "SEMANTIC_SCHOLAR_API_KEYS", "k1,k2")
    manager = s2_api.SemanticScholarKeyManager()
    manager._circuit_cooldown = 120.0
    monkeypatch.setattr(s2_api.time, "sleep", lambda *_a, **_k: None)
    monkeypatch.setattr(s2_api.time, "time", lambda: 1000.0)  # freeze pacing clock
    fake = _FakeSession(429)
    monkeypatch.setattr(s2_api, "_get_s2_session", lambda: fake)

    # First call tries both keys, marks them dead, and trips the breaker.
    assert manager.make_request("https://api.semanticscholar.org/x") is None
    assert manager._circuit_open() is True
    tried = fake.calls
    assert tried >= 2  # exercised both keys before opening

    # Second call short-circuits: no new HTTP request is issued.
    assert manager.make_request("https://api.semanticscholar.org/x") is None
    assert fake.calls == tried


def test_s2_circuit_breaker_revives_keys_after_cooldown(monkeypatch):
    """When the cooldown elapses the breaker closes and dead keys are revived."""
    monkeypatch.setattr(s2_api.config, "SEMANTIC_SCHOLAR_API_KEYS", "k1,k2")
    manager = s2_api.SemanticScholarKeyManager()
    manager._dead_keys.update(["k1", "k2"])
    manager._circuit_cooldown = 100.0

    clock = {"t": 5000.0}
    monkeypatch.setattr(s2_api.time, "monotonic", lambda: clock["t"])

    manager._open_circuit()                     # until = 5000 + 100 = 5100
    assert manager._circuit_open() is True       # 5000 < 5100
    clock["t"] = 5200.0
    assert manager._circuit_open() is False      # 5200 >= 5100 → close + revive
    assert manager._dead_keys == set()


def test_openalex_reservation_paces_keys_independently(monkeypatch):
    """Reservation-based pacing: the same key serializes (second call waits a
    full interval), different keys are independent (no wait). Regression guard
    for the old throttle that slept inside the lock and serialized all keys."""
    monkeypatch.setattr(scholarly_search, "_OPENALEX_NEXT_AVAILABLE", {})
    clock = {"t": 1000.0}
    monkeypatch.setattr(scholarly_search.time, "monotonic", lambda: clock["t"])
    interval = 0.75

    assert scholarly_search._reserve_openalex_slot("k1", interval) == 0.0
    # Second request on the SAME key must wait one full interval.
    assert abs(scholarly_search._reserve_openalex_slot("k1", interval) - interval) < 1e-9
    # A different key is independent → no wait (concurrency win).
    assert scholarly_search._reserve_openalex_slot("k2", interval) == 0.0
    # The keyless pool ("") is its own independent bucket.
    assert scholarly_search._reserve_openalex_slot("", interval) == 0.0


def test_sanitize_openalex_filter_query():
    assert scholarly_search._sanitize_openalex_filter_query(
        "wheat: pre-harvest sprouting, dormancy"
    ) == "wheat pre-harvest sprouting dormancy"
    assert scholarly_search._sanitize_openalex_filter_query(
        'hyperspectral | "NIR" (spectroscopy)'
    ) == "hyperspectral NIR (spectroscopy)"
    assert scholarly_search._sanitize_openalex_filter_query(
        "  query with   multiple   spaces  "
    ) == "query with multiple spaces"
    assert scholarly_search._sanitize_openalex_filter_query("") == ""
    assert scholarly_search._sanitize_openalex_filter_query(None) == ""


def test_openalex_targeted_search_filter_generation(monkeypatch):
    captured_requests = []

    def fake_request(url, params, **kwargs):
        captured_requests.append((url, dict(params)))
        # Return 50 distinct items to satisfy max_results
        return {
            "results": [
                {
                    "id": f"https://openalex.org/W{i}",
                    "doi": f"https://doi.org/10.1000/p{i}",
                    "display_name": f"Pesticide spectroscopy study {i}",
                    "publication_year": 2024,
                }
                for i in range(1, 51)
            ]
        }

    monkeypatch.setattr(scholarly_search, "_request_json", fake_request)
    results = scholarly_search.search_openalex(
        "novel spectroscopy: pesticide residue, crop systems", max_results=50
    )

    assert len(results) == 50
    assert len(captured_requests) == 1
    url, params = captured_requests[0]
    assert url == scholarly_search._OPENALEX_URL
    assert params["filter"] == (
        "title_and_abstract.search:novel spectroscopy pesticide residue crop systems"
    )
    assert params["per-page"] == 50
    assert "select" in params


def test_openalex_two_tier_broad_topup_and_deduplication(monkeypatch):
    captured_requests = []

    def fake_request(url, params, **kwargs):
        captured_requests.append(dict(params))
        if "filter" in params:
            # Tier 1 returns 2 papers
            return {
                "results": [
                    {
                        "id": "https://openalex.org/W1",
                        "doi": "https://doi.org/10.1000/paper1",
                        "display_name": "Targeted Paper 1",
                        "publication_year": 2024,
                    },
                    {
                        "id": "https://openalex.org/W2",
                        "doi": "https://doi.org/10.1000/paper2",
                        "display_name": "Targeted Paper 2",
                        "publication_year": 2024,
                    },
                ]
            }
        else:
            # Tier 2 returns 3 papers, including duplicate paper2
            return {
                "results": [
                    {
                        "id": "https://openalex.org/W2",
                        "doi": "https://doi.org/10.1000/paper2",
                        "display_name": "Targeted Paper 2 (Duplicate)",
                        "publication_year": 2024,
                    },
                    {
                        "id": "https://openalex.org/W3",
                        "doi": "https://doi.org/10.1000/paper3",
                        "display_name": "Broad Paper 3",
                        "publication_year": 2023,
                    },
                    {
                        "id": "https://openalex.org/W4",
                        "doi": "https://doi.org/10.1000/paper4",
                        "display_name": "Broad Paper 4",
                        "publication_year": 2022,
                    },
                ]
            }

    monkeypatch.setattr(scholarly_search, "_request_json", fake_request)
    results = scholarly_search.search_openalex("hyperspectral imaging", max_results=4)

    assert len(results) == 4
    assert len(captured_requests) == 2
    assert "filter" in captured_requests[0]
    assert "search" in captured_requests[1]
    # Check deduplication & rank ordering (Targeted first, then Broad)
    dois = [r["doi"] for r in results]
    assert dois == [
        "10.1000/paper1",
        "10.1000/paper2",
        "10.1000/paper3",
        "10.1000/paper4",
    ]


def test_openalex_fallback_on_targeted_search_failure(monkeypatch):
    captured_requests = []

    def fake_request(url, params, **kwargs):
        captured_requests.append(dict(params))
        if "filter" in params:
            # Targeted search errors / returns None
            return None
        return {
            "results": [
                {
                    "id": "https://openalex.org/W10",
                    "doi": "https://doi.org/10.1000/fallback1",
                    "display_name": "Broad Fallback Paper",
                    "publication_year": 2024,
                }
            ]
        }

    monkeypatch.setattr(scholarly_search, "_request_json", fake_request)
    results = scholarly_search.search_openalex("pesticide spectroscopy", max_results=5)

    assert len(results) == 1
    assert results[0]["doi"] == "10.1000/fallback1"
    assert len(captured_requests) == 2
    assert "filter" in captured_requests[0]
    assert "search" in captured_requests[1]


def test_openalex_targeted_disabled_via_env(monkeypatch):
    captured_requests = []

    def fake_request(url, params, **kwargs):
        captured_requests.append(dict(params))
        return {"results": []}

    monkeypatch.setenv("OPENALEX_TARGETED_SEARCH_ENABLED", "false")
    monkeypatch.setattr(scholarly_search, "_request_json", fake_request)
    scholarly_search.search_openalex("genomics", max_results=25)

    assert len(captured_requests) == 1
    assert "search" in captured_requests[0]
    assert "filter" not in captured_requests[0]


def test_openalex_pagination_scaling_50_to_100(monkeypatch):
    captured_per_page = []

    def fake_request(url, params, **kwargs):
        captured_per_page.append(params.get("per-page"))
        return {
            "results": [
                {
                    "id": f"https://openalex.org/W{i}",
                    "doi": f"https://doi.org/10.1000/scale{i}",
                    "display_name": f"Paper {i}",
                }
                for i in range(1, params.get("per-page", 50) + 1)
            ]
        }

    monkeypatch.setattr(scholarly_search, "_request_json", fake_request)
    results_80 = scholarly_search.search_openalex("large query", max_results=80)
    assert len(results_80) == 80
    assert captured_per_page[0] == 80

    captured_per_page.clear()
    results_100 = scholarly_search.search_openalex("large query 2", max_results=100)
    assert len(results_100) == 100
    assert captured_per_page[0] == 100


def test_crossref_and_scholarly_defaults(monkeypatch):
    captured_crossref_params = []

    def fake_crossref_request(url, params, **kwargs):
        captured_crossref_params.append(dict(params))
        return {"message": {"items": []}}

    monkeypatch.setattr(scholarly_search, "_request_json", fake_crossref_request)
    scholarly_search.search_crossref("query without max")
    assert captured_crossref_params[0]["rows"] == 50

    # Test search_scholarly default max_results
    captured_openalex_max = []
    monkeypatch.setattr(
        scholarly_search,
        "search_openalex",
        lambda query, max_results=50: captured_openalex_max.append(max_results) or [],
    )
    monkeypatch.setattr(
        scholarly_search,
        "search_crossref",
        lambda query, max_results=50: [],
    )
    scholarly_search.search_scholarly("test default")
    assert captured_openalex_max == [50]


def test_hybrid_discovery_uses_configured_scholarly_max_results(monkeypatch):
    monkeypatch.setenv("SCHOLARLY_SEARCH_MAX_RESULTS", "75")
    captured_limits = []

    monkeypatch.setattr(
        scholarly_search,
        "search_scholarly",
        lambda query, max_results=50: captured_limits.append(max_results) or [],
    )
    discovery = hybrid_discovery.HybridDiscovery(max_workers=1)
    discovery._search_open_scholarly(["sample query"])

    assert captured_limits == [75]
