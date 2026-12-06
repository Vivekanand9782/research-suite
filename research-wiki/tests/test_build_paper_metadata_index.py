"""Regression tests for scripts/build_paper_metadata_index.py DOI extraction.

Guards the citation-integrity fix: truncated first matches (e.g. extraction
artifact "10.1371/journal. pone.0164533") must not be stored as verified DOIs
when the intact DOI appears later in the header.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = ROOT.parent


def _import_builder():
    spec = importlib.util.spec_from_file_location(
        "build_paper_metadata_index",
        WORKSPACE_ROOT / "scripts" / "build_paper_metadata_index.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BUILDER = _import_builder()


def test_prefers_intact_doi_over_truncated_first_match():
    header = (
        "**Citation:** Kawasaki A, et al. (2016) Microbiome and Exudates. "
        "PLoS ONE 11(10): e0164533. doi:10.1371/journal. pone.0164533\n\n"
        "PLOS ONE | DOI:10.1371/journal.pone.0164533 October 11, 2016\n"
    )
    assert (
        BUILDER.extract_doi_from_header(header) == "10.1371/journal.pone.0164533"
    )


def test_single_doi_unchanged():
    assert (
        BUILDER.extract_doi_from_header("Frontiers in Plant Science\nDOI: 10.3389/fpls.2023.1201446\n")
        == "10.3389/fpls.2023.1201446"
    )


def test_no_doi_returns_none():
    assert BUILDER.extract_doi_from_header("# Some title without identifiers\n") is None


def test_references_section_doi_ignored():
    text = "# Title\n\n## References\n\n1. Someone (2020). doi:10.1000/xyz123\n"
    assert BUILDER.extract_doi_from_header(text) is None


def test_archived_paths_excluded():
    assert BUILDER._is_archived(Path("raw/papers/.attic/uncategorized/x.md"))
    assert BUILDER._is_archived(Path("raw/papers/y.pre-agent.md"))
    assert not BUILDER._is_archived(Path("raw/papers/uncategorized/y.md"))


def test_mixed_case_slug_yields_author_and_year():
    title, first_author, authors, year, journal = BUILDER.extract_title_and_authors(
        "# Whole-genome Sequence Analysis to Confirm the Absence of Transgene\n",
        "Junichi_MANO_2023_Whole-genome_Sequence_Analysis_a477b8f690",
    )
    assert first_author == "Junichi"
    assert year == 2023
    assert authors == "Junichi et al."
