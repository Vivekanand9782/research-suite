"""Regression tests for repaired downloader/enrichment defects.

Covers:
1. ``proxy_managers._fetch_landing_html_with_firecrawl`` — the helper body was
   severed from its implementation and always returned ``(None, None)``.
2. ``enricher`` DOI prefix stripping — ``str.lstrip`` removed a character set
   instead of a prefix and corrupted ``dx.doi.org`` DOIs.
3. Key-manager ``rotate()`` — must not double-advance the round-robin cursor
   that ``get_key()`` already advances.
"""

import inspect

import enricher
import proxy_managers


class _FakeResponse:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body

    def json(self):
        return self._body


class _FakePost:
    """Captures Firecrawl scrape calls and replays scripted responses."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.headers = []
        self.payloads = []

    def __call__(self, url, json=None, headers=None, timeout=None):
        self.headers.append(dict(headers or {}))
        self.payloads.append(dict(json or {}))
        return self.responses.pop(0)


def _arm_firecrawl(monkeypatch, keys, responses):
    monkeypatch.setattr(proxy_managers, "_FIRECRAWL_ENABLED", True)
    monkeypatch.setattr(proxy_managers.firecrawl_manager, "keys", list(keys))
    monkeypatch.setattr(proxy_managers.firecrawl_manager, "current_index", 0)
    monkeypatch.setattr(
        proxy_managers, "_validate_public_url", lambda url: url
    )
    fake_post = _FakePost(responses)
    monkeypatch.setattr(proxy_managers, "req_lib", _ReqLib(fake_post))
    return fake_post


class _ReqLib:
    def __init__(self, post):
        self.post = post


def test_firecrawl_landing_helper_actually_fetches(monkeypatch):
    """The helper must perform the scrape and return the rendered HTML."""
    fake_post = _arm_firecrawl(
        monkeypatch,
        ["key-a"],
        [
            _FakeResponse(
                200,
                {
                    "success": True,
                    "data": {
                        "rawHtml": "<html>landing</html>",
                        "metadata": {"sourceURL": "https://publisher.example/a"},
                    },
                },
            )
        ],
    )

    html, final_url = proxy_managers._fetch_landing_html_with_firecrawl(
        "https://publisher.example/a"
    )

    assert html == "<html>landing</html>"
    assert final_url == "https://publisher.example/a"
    assert fake_post.payloads[0]["url"] == "https://publisher.example/a"
    assert fake_post.headers[0]["Authorization"] == "Bearer key-a"


def test_firecrawl_landing_helper_prefers_redirected_metadata_url(monkeypatch):
    """After a DOI redirect, metadata.url (final publisher URL) beats sourceURL."""
    _arm_firecrawl(
        monkeypatch,
        ["key-a"],
        [
            _FakeResponse(
                200,
                {
                    "success": True,
                    "data": {
                        "rawHtml": "<html>article</html>",
                        "metadata": {
                            "sourceURL": "https://doi.org/10.1000/xyz",
                            "url": "https://publisher.example/articles/xyz",
                            "statusCode": 200,
                        },
                    },
                },
            )
        ],
    )

    html, final_url = proxy_managers._fetch_landing_html_with_firecrawl(
        "https://doi.org/10.1000/xyz"
    )

    assert html == "<html>article</html>"
    assert final_url == "https://publisher.example/articles/xyz"


def test_firecrawl_landing_helper_rejects_upstream_error_status(monkeypatch):
    """Firecrawl scraping a 403/500 page must return (None, None) so recovery runs."""
    _arm_firecrawl(
        monkeypatch,
        ["key-a"],
        [
            _FakeResponse(
                200,
                {
                    "success": True,
                    "data": {
                        "rawHtml": "<html><body>403 Forbidden</body></html>",
                        "metadata": {
                            "sourceURL": "https://doi.org/10.1000/xyz",
                            "url": "https://publisher.example/articles/xyz",
                            "statusCode": 403,
                        },
                    },
                },
            )
        ],
    )

    assert proxy_managers._fetch_landing_html_with_firecrawl(
        "https://doi.org/10.1000/xyz"
    ) == (None, None)


def test_firecrawl_landing_helper_rotates_after_auth_failure(monkeypatch):
    """A 401 must move on to the next key instead of retrying the bad one."""
    fake_post = _arm_firecrawl(
        monkeypatch,
        ["key-a", "key-b"],
        [
            _FakeResponse(401, {}),
            _FakeResponse(
                200,
                {"success": True, "data": {"rawHtml": "<html/>", "metadata": {}}},
            ),
        ],
    )

    html, _final_url = proxy_managers._fetch_landing_html_with_firecrawl(
        "https://publisher.example/a"
    )

    assert html == "<html/>"
    assert [h["Authorization"] for h in fake_post.headers] == [
        "Bearer key-a",
        "Bearer key-b",
    ]


def test_firecrawl_rotation_visits_every_key_once(monkeypatch):
    """A full retry cycle must cover the whole key pool exactly once."""
    keys = [f"key-{i}" for i in range(1, 7)]
    fake_post = _arm_firecrawl(
        monkeypatch, keys, [_FakeResponse(401, {}) for _ in keys]
    )

    assert proxy_managers._fetch_landing_html_with_firecrawl(
        "https://publisher.example/a"
    ) == (None, None)
    assert [h["Authorization"] for h in fake_post.headers] == [
        f"Bearer {key}" for key in keys
    ]


def test_firecrawl_implementation_is_not_dead_code():
    """The scrape loop must live inside the helper, not after another return."""
    helper_source = inspect.getsource(
        proxy_managers._fetch_landing_html_with_firecrawl
    )
    assert "api.firecrawl.dev/v1/scrape" in helper_source

    openalex_source = inspect.getsource(proxy_managers._openalex_content_pdf_url)
    assert "api.firecrawl.dev" not in openalex_source


def test_doi_prefix_stripping_preserves_dx_dois():
    cases = {
        "http://dx.doi.org/10.1000/xyz.abc": "10.1000/xyz.abc",
        "https://dx.doi.org/10.1000/xyz": "10.1000/xyz",
        "https://doi.org/10.1000/xyz": "10.1000/xyz",
        "http://doi.org/10.1000/xyz": "10.1000/xyz",
        "https://DOI.ORG/10.1000/xyz": "10.1000/xyz",
        "doi.org/10.1000/xyz": "10.1000/xyz",
        "dx.doi.org/10.1000/xyz": "10.1000/xyz",
        "DOI.ORG/10.1000/xyz": "10.1000/xyz",
        "doi:10.1000/xyz": "10.1000/xyz",
        "DOI: 10.1000/xyz": "10.1000/xyz",
        "10.1000/xyz": "10.1000/xyz",
    }
    for raw, expected in cases.items():
        assert enricher._strip_doi_prefix(raw) == expected


def test_fetch_by_doi_queries_crossref_with_clean_doi(monkeypatch):
    endpoints = []

    def fake_crossref_get(endpoint, params, email=""):
        endpoints.append(endpoint)
        return {"status": "ok", "message": {"DOI": "10.1000/xyz.abc"}}

    monkeypatch.setattr(enricher, "crossref_get", fake_crossref_get)
    work = enricher.fetch_by_doi("http://dx.doi.org/10.1000/xyz.abc")

    assert work == {"DOI": "10.1000/xyz.abc"}
    assert endpoints == ["/works/10.1000/xyz.abc"]


def test_fetch_abstract_openalex_uses_clean_doi(monkeypatch):
    seen_urls = []

    class _Session:
        def get(self, url, headers=None, timeout=None):
            seen_urls.append(url)

            class _Resp:
                status_code = 200

                @staticmethod
                def json():
                    return {"abstract_inverted_index": {"abstract": [0]}}

            return _Resp()

    monkeypatch.setattr(enricher, "_get_enricher_session", lambda **_kw: _Session())
    monkeypatch.setattr(
        enricher, "_strip_doi_prefix", enricher._strip_doi_prefix
    )
    import parser as paper_parser

    monkeypatch.setattr(
        paper_parser.openalex_key_manager, "keys", []
    )

    abstract = enricher.fetch_abstract_openalex(
        "http://dx.doi.org/10.1000/xyz.abc"
    )

    assert abstract == "abstract"
    assert seen_urls == [
        "https://api.openalex.org/works/https://doi.org/10.1000/xyz.abc"
    ]


def test_key_manager_rotate_does_not_skip_healthy_keys():
    """rotate() after a failed request must not double-advance the cursor."""
    manager = proxy_managers.OpenAlexKeyManager.__new__(
        proxy_managers.OpenAlexKeyManager
    )
    manager.keys = ["oa-a", "oa-b"]
    manager.current_index = 0
    from threading import Lock

    manager.lock = Lock()

    assert manager.get_key() == "oa-a"
    manager.rotate()  # simulated 401/403/429 on oa-a
    assert manager.get_key() == "oa-b"

    firecrawl = proxy_managers.FirecrawlManager.__new__(
        proxy_managers.FirecrawlManager
    )
    firecrawl.keys = ["fc-a", "fc-b"]
    firecrawl.current_index = 0
    firecrawl.lock = Lock()

    assert firecrawl.get_key() == "fc-a"
    firecrawl.rotate()  # simulated 401/403 on fc-a
    assert firecrawl.get_key() == "fc-b"
