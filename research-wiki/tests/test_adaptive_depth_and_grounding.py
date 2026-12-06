"""Regression tests for intent-adaptive retrieval depth and deterministic grounding checks.

Covers the deep-research improvements to ``local-rag``:

1. **Adaptive depth.** ``top_k=None`` maps query intent to evidence depth
   (survey 15 / paper deep-dive 12 / mechanistic 10 / general 8) with
   conservative RRF tail truncation. The adaptive result must stay a strict
   prefix of the explicit ``top_k=15`` result, and explicit ``top_k`` requests
   must never be truncated.
2. **Deterministic grounding.** ``check_grounding`` must flag fabricated DOIs
   and phantom citation IDs (not in corpus), plus out-of-envelope cites in
   strict mode.
3. **DOI normalization.** Bare and ``https://doi.org/``-prefixed DOIs must
   clean to the same canonical form for backfill reconciliation.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _build_index(tmp_path, n_papers: int = 10):
    """Build a real (small) wiki + raw passage index with distinct papers."""
    import research_retrieval as rr

    wiki = tmp_path / "wiki"
    (wiki / "sources").mkdir(parents=True)
    raw_papers = tmp_path / "raw" / "papers"
    raw_papers.mkdir(parents=True)

    for i in range(n_papers):
        study_terms = " ".join(
            f"{term}{i}" for term in (
                "locus", "gene", "cultivar", "site", "allele", "marker",
                "clone", "field", "soil", "season", "assay", "accession",
            )
        )
        (raw_papers / f"paper_{i:02d}.md").write_text(
            f"# Transformation study {i}\n\n"
            f"## Results\n"
            f"Agrobacterium mediated transformation of cassava cultivar C{i} produced "
            f"somatic embryogenesis and regenerated plants in trial {i}. Friable "
            f"embryogenic callus was induced on medium supplemented with picloram, and "
            f"cotyledon stage somatic embryos were recovered after four weeks of "
            f"selection across three independent biological replicates of experiment {i}. "
            f"Study identifiers were {study_terms}.\n\n"
            f"## Discussion\n"
            f"Particle bombardment of banana embryogenic cell suspension {i} gave "
            f"transgene free edited plants after selection. Biolistic delivery of the "
            f"editing cassette avoided stable integration, and the resulting clonal "
            f"lines were screened by PCR to confirm the absence of vector backbone "
            f"sequence in the regenerated population of trial {i}. "
            f"Study identifiers were {study_terms}.\n",
            encoding="utf-8",
        )
        (wiki / "sources" / f"paper_{i:02d}.md").write_text(
            f"# Transformation study {i}\n\n## Abstract Summary\n"
            f"Cassava and banana transformation overview {i}.\n",
            encoding="utf-8",
        )

    fts = rr.FullTextSearch(str(wiki))
    fts.build_index()
    raw_index = tmp_path / "raw" / rr.RAW_PASSAGE_INDEX_FILENAME
    assert raw_index.exists(), "raw passage index should have been built"
    return wiki, raw_index


def _engine_for(tmp_path, n_papers: int = 10):
    rag_engine = pytest.importorskip("rag_engine")
    wiki, raw_index = _build_index(tmp_path, n_papers=n_papers)
    engine = rag_engine.RAGEngine(wiki_folder=str(wiki))
    engine.raw_index_path = raw_index
    engine._db_conn = None
    return engine


def _keys(hits):
    return [f"{h['path']}:{h['lines']}" for h in hits]


# --------------------------------------------------------------------------- #
# 1. Adaptive depth mapping
# --------------------------------------------------------------------------- #

def test_adaptive_top_k_mapping():
    rag_engine = pytest.importorskip("rag_engine")
    assert rag_engine.RAGEngine._adaptive_top_k("survey_list") == 15
    assert rag_engine.RAGEngine._adaptive_top_k("paper_deep_dive") == 12
    assert rag_engine.RAGEngine._adaptive_top_k("mechanistic_deep_dive") == 10
    assert rag_engine.RAGEngine._adaptive_top_k("general") == 8
    assert rag_engine.RAGEngine._adaptive_top_k("unknown_intent") == 8


@pytest.mark.usefixtures("requires_passage_sqlite")
def test_adaptive_intent_depths_on_fixture(tmp_path):
    """Adaptive retrieval honors intent depth caps on a real index."""
    engine = _engine_for(tmp_path)

    survey_hits, survey_intent, _ = engine.retrieve(
        "exhaustive list of all transformation methods in cassava and banana",
        top_k=None,
    )
    assert survey_intent == "survey_list"
    assert 1 <= len(survey_hits) <= 15

    general_hits, general_intent, _ = engine.retrieve(
        "cassava somatic embryogenesis",
        top_k=None,
    )
    assert general_intent == "general"
    assert 1 <= len(general_hits) <= 8


@pytest.mark.usefixtures("requires_passage_sqlite")
def test_adaptive_result_is_prefix_of_explicit(tmp_path):
    """Adaptive output must be a strict prefix of the explicit top-15 ranking."""
    rag_engine = pytest.importorskip("rag_engine")
    engine = _engine_for(tmp_path)
    query = "Agrobacterium transformation of cassava and particle bombardment of banana"

    adaptive, _, _ = engine.retrieve(query, top_k=None)
    large, _, _ = engine.retrieve(query, top_k=rag_engine._ADAPTIVE_MAX_K)

    assert adaptive, "fixture should yield adaptive hits"
    assert _keys(adaptive) == _keys(large)[: len(adaptive)]


def test_truncate_weak_tail_unit():
    """Tail truncation cuts at the first weak hit and never below the floor."""
    rag_engine = pytest.importorskip("rag_engine")
    truncate = rag_engine.RAGEngine._truncate_weak_tail
    floor = rag_engine._ADAPTIVE_MIN_K

    def _hit(rrf):
        return {"rrf_score": rrf, "path": "p", "lines": "1-2"}

    hits = [_hit(0.10), _hit(0.09), _hit(0.08), _hit(0.02), _hit(0.015)]
    assert len(hits) == floor + 2  # guard: fixture sized past the floor
    truncated = truncate(hits)
    assert [h["rrf_score"] for h in truncated] == [0.10, 0.09, 0.08]

    # Strong tail is untouched.
    strong = [_hit(0.10), _hit(0.09), _hit(0.08), _hit(0.07)]
    assert len(truncate(strong)) == 4

    # Short lists are never truncated.
    assert len(truncate([_hit(0.10)])) == 1


@pytest.mark.usefixtures("requires_passage_sqlite")
def test_explicit_top_k_never_truncated(tmp_path):
    """Explicit top_k keeps exact-count behavior (no truncation surprises)."""
    engine = _engine_for(tmp_path)
    query = "cassava banana transformation regenerated plants"

    small, _, _ = engine.retrieve(query, top_k=4)
    large, _, _ = engine.retrieve(query, top_k=9)

    assert len(small) == 4
    assert _keys(small) == _keys(large)[:4]


# --------------------------------------------------------------------------- #
# 2. Deterministic grounding checks
# --------------------------------------------------------------------------- #

def _grounding_wiki(tmp_path) -> Path:
    wiki = tmp_path / "gwiki"
    (wiki / "sources").mkdir(parents=True)
    return wiki


def test_check_grounding_flags_phantom_citation(tmp_path):
    rag_engine = pytest.importorskip("rag_engine")
    wiki = _grounding_wiki(tmp_path)
    hits = [{
        "path": "raw/papers/sub/other_2021_y.md",
        "paper": "other_2021_y",
        "full_context": "field trial results for wheat dormancy study",
    }]
    report = rag_engine.check_grounding(
        "field results were reported [[phantom_2099_zzz_nope]]",
        hits,
        wiki_dir=wiki,
    )
    assert report["ok"] is False
    assert "phantom_2099_zzz_nope" in report["phantom"]


def test_check_grounding_flags_fabricated_doi(tmp_path):
    rag_engine = pytest.importorskip("rag_engine")
    wiki = _grounding_wiki(tmp_path)
    hits = [{
        "path": "raw/papers/sub/other_2021_y.md",
        "paper": "other_2021_y",
        "full_context": "field trial results for wheat dormancy study",
    }]
    report = rag_engine.check_grounding(
        "field results were reported, see doi 10.9999/definitely-fake-doi-12345",
        hits,
        wiki_dir=wiki,
    )
    assert report["fabricated_dois"] == ["10.9999/definitely-fake-doi-12345"]
    assert report["ok"] is False


def test_check_grounding_accepts_retrieved_citation(tmp_path):
    rag_engine = pytest.importorskip("rag_engine")
    wiki = _grounding_wiki(tmp_path)
    hits = [{
        "path": "raw/papers/sub/real_valid_2020_paper.md",
        "paper": "real_valid_2020_paper",
        "full_context": "field trial results for wheat dormancy study",
    }]
    report = rag_engine.check_grounding(
        "field results were reported [[real_valid_2020_paper]]",
        hits,
        wiki_dir=wiki,
    )
    assert report["phantom"] == []
    assert report["fabricated_dois"] == []
    assert report["ok"] is True


def test_check_grounding_strict_envelope(tmp_path):
    rag_engine = pytest.importorskip("rag_engine")
    wiki = _grounding_wiki(tmp_path)
    (wiki / "sources" / "real_but_unretrieved_2020_x.md").write_text(
        "# Real paper\n\n## Abstract\nWheat dormancy field study.\n", encoding="utf-8"
    )
    hits = [{
        "path": "raw/papers/sub/other_2021_y.md",
        "paper": "other_2021_y",
        "full_context": "field trial results for wheat dormancy study",
    }]
    answer = "field results were reported [[real_but_unretrieved_2020_x]]"

    lax = rag_engine.check_grounding(answer, hits, wiki_dir=wiki)
    assert lax["ok"] is True
    assert lax["out_of_envelope"] == []

    strict = rag_engine.check_grounding(answer, hits, wiki_dir=wiki, strict_envelope=True)
    assert strict["out_of_envelope"] == ["real_but_unretrieved_2020_x"]
    assert strict["ok"] is False


@pytest.mark.usefixtures("requires_passage_sqlite")
def test_engine_check_grounding_method_uses_own_wiki_dir(tmp_path):
    rag_engine = pytest.importorskip("rag_engine")
    wiki = _grounding_wiki(tmp_path)
    engine = rag_engine.RAGEngine(wiki_folder=str(wiki))
    report = engine.check_grounding("plain text without citations", [])
    assert report["ok"] is True


# --------------------------------------------------------------------------- #
# 3. DOI normalization
# --------------------------------------------------------------------------- #

def test_doi_normalization_ignores_resolver_prefix():
    paper_metadata = pytest.importorskip("paper_metadata")
    clean = paper_metadata._clean_doi_candidate
    assert clean("https://doi.org/10.1234/abc-def") == "10.1234/abc-def"
    assert clean("10.1234/abc-def") == "10.1234/abc-def"
    assert clean("doi:10.1234/abc-def.") == "10.1234/abc-def"


# --------------------------------------------------------------------------- #
# 4. CLI --adaptive-k wiring
# --------------------------------------------------------------------------- #

def _dummy_evidence_response():
    return type("DummyRes", (), {
        "answer": "",
        "hits": [],
        "total_ms": 10.0,
        "retrieval_ms": 5.0,
        "synthesis_ms": 0.0,
        "grounding_ok": True,
        "grounding_confidence": 1.0,
        "verified_entities": [],
        "unsupported_entities": [],
    })()


def test_cli_adaptive_k_passes_none_top_k(capsys):
    query_mod = pytest.importorskip("query")
    with patch("query.RAGEngine") as mock_engine_cls:
        mock_engine_cls.return_value.query.return_value = _dummy_evidence_response()
        exit_code = query_mod.main(["cassava transformation", "--adaptive-k"])
        assert exit_code == 0
        _, kwargs = mock_engine_cls.return_value.query.call_args
        assert kwargs.get("top_k") is None
    assert "TOP-K: adaptive" in capsys.readouterr().out


def test_cli_explicit_top_k_wins_over_adaptive():
    query_mod = pytest.importorskip("query")
    with patch("query.RAGEngine") as mock_engine_cls:
        mock_engine_cls.return_value.query.return_value = _dummy_evidence_response()
        exit_code = query_mod.main(["cassava transformation", "--adaptive-k", "--top-k", "5"])
        assert exit_code == 0
        _, kwargs = mock_engine_cls.return_value.query.call_args
        assert kwargs.get("top_k") == 5


def test_cli_default_top_k_is_ten():
    query_mod = pytest.importorskip("query")
    with patch("query.RAGEngine") as mock_engine_cls:
        mock_engine_cls.return_value.query.return_value = _dummy_evidence_response()
        exit_code = query_mod.main(["cassava transformation"])
        assert exit_code == 0
        _, kwargs = mock_engine_cls.return_value.query.call_args
        assert kwargs.get("top_k") == 10
