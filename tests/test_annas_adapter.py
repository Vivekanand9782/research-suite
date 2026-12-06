"""Offline tests for the Anna's Archive adapter (no browser launched)."""

from pathlib import Path

import annas_adapter as adapter

_SEARCH_HTML = """
<html><head><title>wheat - Search - Anna's Archive</title></head><body>
<div class="record">
<a href="/md5/b02a9b2f1fe0100100a7fab10b65f3a2">
<div>Wheat Breeding Advances</div>
<div>Smith, J. — Academic Press, 2019 — PDF, 4.2 MB — English</div>
</a>
</div>
<div class="record">
<a href="/md5/b02a9b2f1fe0100100a7fab10b65f3a2">duplicate card, same md5</a>
</div>
<div class="record">
<a href="/search?q=wheat&page=2">next page</a>
</div>
</body></html>
"""

_MD5_HTML = """
<html><head><title>Some Book Title - Anna's Archive</title></head><body>
<a href="/slow_download/b02a9b2f1fe0100100a7fab10b65f3a2/0/0">Slow Partner Server #1</a>
<a href="/slow_download/b02a9b2f1fe0100100a7fab10b65f3a2/0/1">Slow Partner Server #2</a>
<div>IPFS CID bafykbzacebpk7g3yqnotozrk4av5w6rj2wcmzvahjaelywh3stmihbjflsot6</div>
</body></html>
"""


def test_parse_search_results_shape():
    results = adapter.parse_search_results(_SEARCH_HTML, "https://annas-archive.gl", limit=10)
    assert len(results) == 1
    item = results[0]
    assert item["source"] == "annas"
    assert item["md5"] == "b02a9b2f1fe0100100a7fab10b65f3a2"
    assert "Wheat Breeding Advances" in item["title"]
    assert item["year"] == "2019"
    assert item["format"] == "PDF"
    assert item["size"] == "4.2 MB"
    assert item["url"] == "https://annas-archive.gl/md5/b02a9b2f1fe0100100a7fab10b65f3a2"


_TITLE_ANCHOR_HTML = """
<html><body>
<a href="/md5/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" class="custom-a block"><div><img src="x.jpg"></div></a>
<a href="/md5/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" class="line-clamp-[3] js-vim-focus font-semibold">Real Title One</a>
<div>Author A, 2021, PDF</div>
<a href="/md5/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb" class="custom-a block"><div><img src="y.jpg"></div></a>
<a href="/md5/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb" class="line-clamp-[3] js-vim-focus font-semibold">Real Title Two</a>
<div>Author B, 1999, EPUB</div>
</body></html>
"""


def test_parse_prefers_title_anchors_and_bounds_metadata():
    results = adapter.parse_search_results(_TITLE_ANCHOR_HTML, "https://annas-archive.gl", limit=10)
    assert [item["md5"] for item in results] == [
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
    ]
    assert results[0]["title"] == "Real Title One"
    assert results[0]["year"] == "2021"
    assert results[0]["format"] == "PDF"
    assert results[1]["title"] == "Real Title Two"
    assert results[1]["year"] == "1999"
    assert results[1]["format"] == "EPUB"


def test_parse_search_results_limit_and_empty():
    assert adapter.parse_search_results("", "https://annas-archive.gl") == []
    assert adapter.parse_search_results("<html></html>", "https://annas-archive.gl") == []
    results = adapter.parse_search_results(_SEARCH_HTML, "https://annas-archive.gl", limit=1)
    assert len(results) == 1


def test_parse_md5_page_shape():
    details = adapter.parse_md5_page(_MD5_HTML, "https://annas-archive.gl")
    assert details["title"] == "Some Book Title"
    assert details["slow_links"] == [
        "https://annas-archive.gl/slow_download/b02a9b2f1fe0100100a7fab10b65f3a2/0/0",
        "https://annas-archive.gl/slow_download/b02a9b2f1fe0100100a7fab10b65f3a2/0/1",
    ]
    assert details["ipfs_cid"] == "bafykbzacebpk7g3yqnotozrk4av5w6rj2wcmzvahjaelywh3stmihbjflsot6"


def test_parse_md5_page_empty():
    details = adapter.parse_md5_page("", "https://annas-archive.gl")
    assert details == {"title": "", "slow_links": [], "ipfs_cids": [], "ipfs_cid": None}


def test_parse_md5_page_orders_bafy_first():
    html = (
        "<html><body>"
        "<div>IPFS CID QmSiKbfKqSnbHpo7ucG4NYKPd16Bqdb3ZaNTnK1dFhKvC7</div>"
        "<div>IPFS CID bafykbzacedyutrmlmiguxr532syusqnioykvxs62yvhrqq3qm2dpwxqqnf2qc</div>"
        "</body></html>"
    )
    details = adapter.parse_md5_page(html, "https://annas-archive.gl")
    assert details["ipfs_cids"][0].startswith("bafy")
    assert details["ipfs_cid"] == details["ipfs_cids"][0]
    assert len(details["ipfs_cids"]) == 2


def test_sniff_extension_shapes():
    assert adapter._sniff_extension(b"%PDF-1.4 rest") == ".pdf"
    assert adapter._sniff_extension(b"PK\x03\x04 mimetypeapplication/epub") == ".epub"
    assert adapter._sniff_extension(b"PK\x03\x04 other") == ".zip"
    assert adapter._sniff_extension(b"garbage") is None
    assert adapter._sniff_extension(b"") is None


def test_gateway_override(monkeypatch):
    monkeypatch.setenv("ANNAS_IPFS_GATEWAYS", "https://one.example/ipfs/,https://two.example/ipfs")
    assert adapter.annas_ipfs_gateways() == [
        "https://one.example/ipfs",
        "https://two.example/ipfs",
    ]


class _FakeGatewayResponse:
    def __init__(self, status_code, body=b"", content_type="application/octet-stream"):
        self.status_code = status_code
        self.headers = {"content-type": content_type}
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def iter_content(self, chunk_size):
        for index in range(0, len(self._body), chunk_size):
            yield self._body[index:index + chunk_size]


def test_ipfs_rotates_past_failing_gateway(monkeypatch, tmp_path):
    pdf_bytes = b"%PDF-1.4 fake-body" + b"x" * 2048
    calls = []
    responses = {
        "https://gateway-one.example/ipfs/QmTest": _FakeGatewayResponse(500),
        "https://gateway-two.example/ipfs/QmTest": _FakeGatewayResponse(
            200, pdf_bytes, "application/pdf"
        ),
    }

    def fake_safe_get(session, url, **kwargs):
        calls.append(url)
        return responses[url]

    monkeypatch.setattr(adapter, "_safe_get", fake_safe_get)
    monkeypatch.setenv(
        "ANNAS_IPFS_GATEWAYS",
        "https://gateway-one.example/ipfs,https://gateway-two.example/ipfs",
    )
    out = str(tmp_path / "book.annas")
    path, error = adapter.download_annas_ipfs("QmTest", out, timeout=10)

    assert error is None
    assert calls == [
        "https://gateway-one.example/ipfs/QmTest",
        "https://gateway-two.example/ipfs/QmTest",
    ]
    assert path is not None and path.endswith(".pdf")
    assert Path(path).read_bytes() == pdf_bytes


def test_ipfs_rejects_html_content_type_and_disguised_body(monkeypatch, tmp_path):
    html_body = b"<html><body>gateway page</body></html>" + b"y" * 2048
    calls = []

    def fake_safe_get(session, url, **kwargs):
        calls.append(url)
        if "header-html" in url:
            return _FakeGatewayResponse(200, b"%PDF-1.4" + b"x" * 2048, "text/html; charset=utf-8")
        return _FakeGatewayResponse(200, html_body, "application/octet-stream")

    monkeypatch.setattr(adapter, "_safe_get", fake_safe_get)
    monkeypatch.setenv(
        "ANNAS_IPFS_GATEWAYS",
        "https://header-html.example/ipfs,https://disguised-html.example/ipfs",
    )
    out = str(tmp_path / "book.annas")
    path, error = adapter.download_annas_ipfs("QmTest", out, timeout=10)

    assert path is None
    assert error and "HTML" in error
    assert calls == [
        "https://header-html.example/ipfs/QmTest",
        "https://disguised-html.example/ipfs/QmTest",
    ]
    assert not Path(out).exists()
    assert not (tmp_path / "book.pdf").exists()


def test_disabled_channel_short_circuits_without_browser(monkeypatch):
    monkeypatch.setenv("ANNAS_ENABLED", "false")
    assert adapter.annas_enabled() is False
    assert adapter.annas_available() is False
    assert adapter.search_annas_books("wheat") == []
    assert adapter.annas_book_details("b02a9b2f1fe0100100a7fab10b65f3a2") == {}
    path, error = adapter.download_annas_book("b02a9b2f1fe0100100a7fab10b65f3a2", "/tmp/x")
    assert path is None and error


def test_download_rejects_empty_md5():
    path, error = adapter.download_annas_book("  ", "/tmp/x")
    assert path is None and error


def test_base_url_override(monkeypatch):
    monkeypatch.setenv("ANNAS_BASE_URL", "https://annas-archive.gd/")
    assert adapter.annas_base() == "https://annas-archive.gd"
