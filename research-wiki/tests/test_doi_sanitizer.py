"""tests/test_doi_sanitizer.py — Comprehensive tests for DOI integrity and anti-fabrication gates.
"""

from __future__ import annotations

import pytest
from pathlib import Path
from types import SimpleNamespace
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from paper_metadata import _clean_doi_candidate
from rag_engine import RAGEngine, audit_and_sanitize_dois, verify_rag_grounding


@pytest.fixture
def isolated_paper_corpus(tmp_path, requires_passage_sqlite):
    """Build a complete two-paper catalog through the real raw indexer."""
    wiki = tmp_path / "wiki"
    raw = tmp_path / "raw" / "papers"
    wiki.mkdir(parents=True)
    raw.mkdir(parents=True)
    papers = {
        "rocha_2025_transgenefree_genome_editing.md": (
            "Transgene-free genome editing fixture",
            "10.1007/s00299-025-03627-2",
            "Rocha, D.; Osman, B.",
            2025,
            "codA negative selection enables transgene-free genome editing in the measured fixture source sentence.",
        ),
        "Selma_2022_potato_virus_x_delivered_crispr_activation_programs_lead_to_strong.md": (
            "Potato virus X delivered CRISPR activation fixture",
            "10.1101/2022.04.21.489058",
            "Selma, S.; Gianoglio, S.",
            2022,
            "Potato virus X delivered activation produced the measured fixture response.",
        ),
    }
    for filename, (title, doi, authors, year, sentence) in papers.items():
        (raw / filename).write_text(
            "---\n"
            f"title: {title}\n"
            f"doi: {doi}\n"
            f"authors: {authors}\n"
            f"year: {year}\n"
            "journal: Fixture Journal\n"
            f"reference: {authors.split(',', 1)[0]} et al. ({year}). {title}. Fixture Journal.\n"
            "---\n\n"
            f"# {title}\n\n"
            f"## Results\n{sentence}\n",
            encoding="utf-8",
        )
    engine = RAGEngine(wiki_folder=wiki)
    conn, paths = engine.search_engine._ensure_raw_passage_index(force=True)
    assert conn is not None and len(paths) == 2
    yield engine, engine.catalog
    engine.close()



def test_doi_cleaning_and_parentheses():
    """Verify DOI cleaning handles balanced/unbalanced punctuation correctly."""
    assert _clean_doi_candidate("10.1007/s00299-025-03627-2.") == "10.1007/s00299-025-03627-2"
    assert _clean_doi_candidate("10.1007/s00299-025-03627-2,") == "10.1007/s00299-025-03627-2"
    assert _clean_doi_candidate("(doi: 10.1007/s10681-016-1796-x)") == "10.1007/s10681-016-1796-x"
    assert _clean_doi_candidate("https://doi.org/10.1101/2022.04.21.489058") == "10.1101/2022.04.21.489058"
    assert _clean_doi_candidate("10.1002/(sici)1097-0061(19960915)12:11<1021::aid-yea996>3.0.co;2-f") is not None


def test_catalog_lookup(isolated_paper_corpus):
    """Verify paper catalog provides fast, accurate metadata lookups."""
    _, paper_catalog = isolated_paper_corpus
    meta = paper_catalog.get_metadata("rocha_2025_transgenefree_genome_editing")
    assert meta is not None
    assert meta.doi == "10.1007/s00299-025-03627-2"
    assert meta.doi_verified is True
    assert "Rocha" in meta.first_author or "Rocha" in meta.authors


def test_audit_and_sanitize_dois_reconciliation(isolated_paper_corpus):
    """Verify sanitizer automatically replaces fabricated DOIs with true verified DOIs for cited papers."""
    sample_text = (
        "1. Rocha et al. (2025). Transgene-free editing. "
        "DOI: https://doi.org/10.9999/hallucinated_fake_doi_12345 [[rocha_2025_transgenefree_genome_editing]]\n"
        "2. Selma et al. (2022). Potato virus X. "
        "doi: 10.1016/j.plantsci.2099.99999 [[Selma_2022_potato_virus_x_delivered_crispr_activation_programs_lead_to_strong]]\n"
    )

    _, paper_catalog = isolated_paper_corpus
    cleaned, verified, sanitized = audit_and_sanitize_dois(sample_text, paper_catalog=paper_catalog)

    # Both fake DOIs should be replaced with true DOIs
    assert "10.1007/s00299-025-03627-2" in cleaned
    assert "10.1101/2022.04.21.489058" in cleaned
    assert "10.9999/hallucinated_fake_doi_12345" not in cleaned
    assert "10.1016/j.plantsci.2099.99999" not in cleaned

    assert len(sanitized) == 2
    assert "10.1007/s00299-025-03627-2" in verified
    assert "10.1101/2022.04.21.489058" in verified


def test_audit_and_sanitize_dois_purging(isolated_paper_corpus):
    """Verify sanitizer neutralizes fabricated DOIs that have no grounding in the knowledge base."""
    sample_text = (
        "3. Unknown Author (2023). Fake Study. "
        "DOI: https://doi.org/10.9999/totally_fabricated_doi_99999 [[nonexistent_paper_slug_xyz]]\n"
    )

    _, paper_catalog = isolated_paper_corpus
    cleaned, verified, sanitized = audit_and_sanitize_dois(sample_text, paper_catalog=paper_catalog)

    assert "[DOI NOT REPORTED in indexed knowledge base]" in cleaned
    assert "10.9999/totally_fabricated_doi_99999" not in cleaned
    assert len(sanitized) == 1
    assert "Purged" in sanitized[0]


def test_audit_and_sanitize_dois_preserves_valid(isolated_paper_corpus):
    """Verify sanitizer preserves DOIs that match true verified DOIs."""
    sample_text = (
        "1. Rocha et al. (2025). Transgene-free editing. "
        "DOI: https://doi.org/10.1007/s00299-025-03627-2 [[rocha_2025_transgenefree_genome_editing]]\n"
    )

    _, paper_catalog = isolated_paper_corpus
    cleaned, verified, sanitized = audit_and_sanitize_dois(sample_text, paper_catalog=paper_catalog)

    assert "10.1007/s00299-025-03627-2" in cleaned
    assert len(sanitized) == 0
    assert "10.1007/s00299-025-03627-2" in verified


def test_missing_reference_uses_local_catalog_without_network(monkeypatch):
    meta = SimpleNamespace(path="", authors="Smith", first_author="Smith", year=2020,
                           title="Local study", journal="Journal", doi="10.1234/example")
    monkeypatch.setattr("rag_engine.catalog.get_metadata", lambda slug: meta)
    with patch("socket.socket.connect") as connect:
        cleaned, verified, _ = audit_and_sanitize_dois("A claim [[smith_2020_study]].")
    connect.assert_not_called()
    assert "Local study" in cleaned
    assert "10.1234/example" in verified


def test_verify_rag_grounding_catches_fabricated_doi(isolated_paper_corpus):
    """Verify verify_rag_grounding rejects answers containing ungrounded fabricated DOIs."""
    engine, paper_catalog = isolated_paper_corpus
    wiki_dir = engine.wiki_dir
    answer = (
        "According to research, TaMFT controls seed dormancy (Author, 2021)[[rocha_2025_transgenefree_genome_editing]]. "
        "DOI: 10.9999/fabricated_doi_xyz.\n\n"
        "## References\n"
        "- Author (2021). [[rocha_2025_transgenefree_genome_editing]]"
    )
    evidence_chunks = ["TaMFT controls seed dormancy."]
    retrieved_paths = {"raw/papers/genome_editing_transgene_free/rocha_2025_transgenefree_genome_editing.md"}

    ok, conf, verified, unsupported, invalid_cits = verify_rag_grounding(
        answer, evidence_chunks, retrieved_paths, wiki_dir, paper_catalog=paper_catalog
    )

    assert ok is False
    assert any("Fabricated DOI" in c for c in invalid_cits)


def test_backfill_citation_uses_catalog_doi(isolated_paper_corpus):
    """Verify citation backfill returns clean verified DOI without trailing punctuation."""
    engine, _ = isolated_paper_corpus
    res = engine.backfill_citation("codA negative selection enables transgene-free genome editing")
    assert res.doi == "10.1007/s00299-025-03627-2"
    assert not res.doi.endswith(")")
    assert not res.doi.endswith(".")
    assert res.slug == "rocha_2025_transgenefree_genome_editing"
