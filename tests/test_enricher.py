import time
from pathlib import Path

import enricher


def _write_two_papers(path: Path) -> None:
    path.write_text(
        "# Papers\n\n"
        "## First\n\n**Title**: First\n\n---\n\n"
        "## Second\n\n**Title**: Second\n\n---\n",
        encoding="utf-8",
    )


def test_same_path_enrichment_executes_atomically_and_preserves_order(
    tmp_path, monkeypatch
):
    source = tmp_path / "papers.md"
    _write_two_papers(source)
    calls = []

    def fake_enrich(entry, email, skip_abstract=False):
        calls.append(entry["title"])
        if entry["title"] == "First":
            time.sleep(0.04)
        return {**entry, "abstract": f"abstract-{entry['title']}"}

    real_replace = enricher.os.replace
    replacements = []

    def tracked_replace(src, dst):
        replacements.append((Path(src), Path(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(enricher, "enrich_entry", fake_enrich)
    monkeypatch.setattr(enricher.os, "replace", tracked_replace)

    result = enricher.run_enrichment(
        str(source), str(source), max_workers=2, overwrite=True
    )

    assert result == str(source)
    entries = enricher.parse_md_entries(source.read_text(encoding="utf-8"))
    assert [entry["title"] for entry in entries] == ["First", "Second"]
    assert [entry["abstract"] for entry in entries] == [
        "abstract-First",
        "abstract-Second",
    ]
    assert set(calls) == {"First", "Second"}
    assert len(replacements) == 1
    temporary, destination = replacements[0]
    assert temporary.parent == source.parent
    assert destination == source
    assert not temporary.exists()


def test_existing_distinct_output_skips_unless_overwrite(tmp_path, monkeypatch):
    source = tmp_path / "source.md"
    output = tmp_path / "output.md"
    _write_two_papers(source)
    output.write_text("sentinel", encoding="utf-8")
    monkeypatch.setattr(
        enricher,
        "enrich_entry",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("enrichment should have been skipped")
        ),
    )

    assert enricher.run_enrichment(str(source), str(output)) == str(output)
    assert output.read_text(encoding="utf-8") == "sentinel"


def test_pdf_and_ranking_fields_roundtrip_through_markdown():
    paper = {
        "title": "Paper",
        "doi": "10.1000/example",
        "pdf_link": "https://example.org/paper.pdf",
        "pdf_url": "https://mirror.example.org/paper.pdf",
        "local_pdf": "/safe/paper.pdf",
        "title_relevance_score": 91,
        "ranking_status": "ok",
    }

    text = enricher.format_entry_md(paper, 1)
    parsed = enricher.parse_md_entries(text)

    assert len(parsed) == 1
    assert parsed[0]["pdf_link"] == paper["pdf_link"]
    assert parsed[0]["pdf_url"] == paper["pdf_url"]
    assert parsed[0]["local_pdf"] == paper["local_pdf"]
    assert parsed[0]["title_relevance_score"] == "91"
    assert parsed[0]["ranking_status"] == "ok"


def test_abstract_backfill_prioritizes_openalex_over_tinyfish(monkeypatch):
    calls = []

    def fake_openalex(doi, email=""):
        calls.append("openalex")
        return "structured openalex abstract"

    def fake_crossref(doi, email=""):
        calls.append("crossref")
        return {"DOI": "10.1000/sample", "title": ["Sample Paper"]}

    def fake_s2_doi(doi):
        return None

    monkeypatch.setattr(enricher, "try_mcp_enrichment", lambda entry: None)
    monkeypatch.setattr(enricher, "fetch_details_by_doi", fake_s2_doi)
    monkeypatch.setattr(enricher, "fetch_by_doi", fake_crossref)
    monkeypatch.setattr(enricher, "search_paper_by_title", lambda *args, **kwargs: None)
    monkeypatch.setattr(enricher, "search_by_title", lambda *args, **kwargs: None)
    monkeypatch.setattr(enricher, "search_openlibrary", lambda *args, **kwargs: None)
    monkeypatch.setattr(enricher, "fetch_abstract_openalex", fake_openalex)

    entry = {
        "title": "Sample Paper",
        "doi": "10.1000/sample",
        "url": "https://example.org/sample",
    }
    enriched = enricher.enrich_entry(entry, skip_abstract=False)

    assert enriched.get("abstract") == "structured openalex abstract"
    assert "openalex" in calls


def test_enricher_session_scales_pool_size():
    session = enricher._get_enricher_session(max_pool_size=40)
    assert session is not None


def test_enrich_entry_prefers_crossref_over_semantic_scholar_for_doi(monkeypatch):
    """Keyless-first: Crossref is tried before Semantic Scholar, and S2 is not
    called at all when Crossref resolves the DOI (avoids the S2 rate-limit storm)."""
    order = []

    def fake_crossref_doi(doi, email=""):
        order.append("crossref")
        return {"DOI": doi, "title": ["Cross Ref Paper"]}

    def forbidden_s2_doi(doi):
        order.append("s2")
        raise AssertionError(
            "Semantic Scholar must not be called when Crossref resolves the DOI"
        )

    monkeypatch.setattr(enricher, "try_mcp_enrichment", lambda entry: None)
    monkeypatch.setattr(enricher, "fetch_by_doi", fake_crossref_doi)
    monkeypatch.setattr(enricher, "fetch_details_by_doi", forbidden_s2_doi)
    monkeypatch.setattr(
        enricher, "search_paper_by_title",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("S2 title search must not run when Crossref resolves the DOI")
        ),
    )
    monkeypatch.setattr(enricher, "fetch_abstract_openalex", lambda *a, **k: "oa abstract")

    entry = {"title": "Cross Ref Paper", "doi": "10.1000/xref"}
    enriched = enricher.enrich_entry(entry, skip_abstract=False)

    assert order == ["crossref"]  # S2 never invoked
    assert enriched.get("abstract") == "oa abstract"


def test_fetch_openalex_batch_parses_multi_doi_response(monkeypatch):
    """A single multi-DOI OpenAlex request is parsed into {normalized_doi: fields}."""

    class Resp:
        status_code = 200

        def json(self):
            return {
                "results": [
                    {
                        "doi": "https://doi.org/10.1000/aaa",
                        "display_name": "Paper A",
                        "publication_year": 2023,
                        "authorships": [{"author": {"display_name": "Ada L"}}],
                        "primary_location": {"source": {"display_name": "Journal A"}},
                        "abstract_inverted_index": {"Hello": [0], "world": [1]},
                    },
                    {
                        "doi": "https://doi.org/10.2000/bbb",
                        "title": "Paper B",
                        "publication_year": 2024,
                        "authorships": [],
                        "primary_location": {},
                        "abstract_inverted_index": {},
                    },
                ]
            }

    class Sess:
        def __init__(self):
            self.calls = []

        def get(self, url, headers=None, timeout=None):
            self.calls.append(url)
            return Resp()

    sess = Sess()
    monkeypatch.setattr(enricher, "_get_enricher_session", lambda *a, **k: sess)

    out = enricher.fetch_openalex_batch(
        ["10.1000/aaa", "https://doi.org/10.2000/bbb", "10.1000/aaa"], email="e@x.org"
    )

    assert set(out) == {"10.1000/aaa", "10.2000/bbb"}
    assert out["10.1000/aaa"]["title"] == "Paper A"
    assert out["10.1000/aaa"]["authors"] == "Ada L"
    assert out["10.1000/aaa"]["year"] == "2023"
    assert out["10.1000/aaa"]["journal"] == "Journal A"
    assert out["10.1000/aaa"]["abstract"] == "Hello world"
    assert len(sess.calls) == 1  # 2 unique DOIs (<=50) → one batched request


def test_run_enrichment_batch_prefill_skips_per_paper_cascade(tmp_path, monkeypatch):
    """A DOI fully covered by the batch pre-fetch short-circuits enrich_entry's
    early return, so the per-paper Crossref/S2/MCP cascade is never invoked."""
    src = tmp_path / "papers.md"
    src.write_text(
        "## Paper A\n\n**Title**: Paper A\n"
        "**DOI**: https://doi.org/10.1000/aaa\n\n---\n",
        encoding="utf-8",
    )

    def fake_batch(dois, email="", chunk_size=50):
        return {
            "10.1000/aaa": {
                "doi": "10.1000/aaa",
                "title": "Paper A",
                "authors": "Ada Lovelace",
                "year": "2024",
                "journal": "Journal of Fixtures",
                "abstract": "batched abstract",
            }
        }

    monkeypatch.setattr(enricher, "fetch_openalex_batch", fake_batch)
    # Any of these firing means the batch pre-fill failed to short-circuit.
    for name in ("try_mcp_enrichment", "fetch_details_by_doi", "fetch_by_doi",
                 "search_paper_by_title", "search_by_title"):
        monkeypatch.setattr(
            enricher, name,
            lambda *a, **k: (_ for _ in ()).throw(
                AssertionError(f"{name} should not run for a batch-covered DOI")
            ),
        )

    out = tmp_path / "out.md"
    enricher.run_enrichment(str(src), str(out), max_workers=1, overwrite=True)

    parsed = enricher.parse_md_entries(out.read_text(encoding="utf-8"))
    assert parsed[0]["authors"] == "Ada Lovelace"
    assert parsed[0]["journal"] == "Journal of Fixtures"
    assert parsed[0]["abstract"] == "batched abstract"
