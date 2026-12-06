#!/usr/bin/env python3
"""Regression tests for the corpus label-integrity guards.

Two defects motivated these tests:

1. ``scripts/audit_cited_sentences.py`` wrote fetched evidence under the slug of
   the citation that was *requested*. The multi-channel fetchers return the
   first search hit, not necessarily the requested paper, so records such as
   ``jit_dbt_2022.md`` ended up holding an unrelated paper. The guard
   ``fetched_matches_request`` must reject such evidence.

2. ``paper_agent/src/pdf_renamer.py`` skipped every PDF whose name already
   matched the naming convention, so a mis-fetched PDF kept a plausible but
   wrong name forever. ``verify_name_matches_content`` must detect that.

No test touches the network: Crossref is exercised through injected
responses, and the corpus audit runs against temporary fixtures.
"""

import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent
RESEARCH_WIKI = SCRIPTS_DIR.parent / "research-wiki"
PAPER_AGENT_SRC = (
    SCRIPTS_DIR.parent / "src"
    if (SCRIPTS_DIR.parent / "src").is_dir()
    else SCRIPTS_DIR.parent / "paper_agent" / "src"
)

sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(RESEARCH_WIKI / "scripts"))
sys.path.insert(0, str(PAPER_AGENT_SRC))

import audit_cited_sentences as acs  # noqa: E402


class TestFetchedMatchesRequest(unittest.TestCase):
    """The ingest-time guard must reject evidence from a different paper."""

    def test_same_doi_is_accepted(self):
        self.assertTrue(acs.fetched_matches_request(
            "Gene editing in potato via CRISPR",
            "Gene editing in potato via CRISPR",
            "10.1111/ppl.12731",
            "10.1111/ppl.12731",
        ))

    def test_mismatched_doi_and_unrelated_title_is_rejected(self):
        """The defect that produced jit_dbt_2022.md: a Canadian regulatory
        paper served for a request for India's DBT guidelines."""
        self.assertFalse(acs.fetched_matches_request(
            "Evolution of the Canadian regulatory system for plant biotechnology",
            "Guidelines for the Regulation of Genome-Edited Plants in India",
            "10.1016/j.pped.2026.100001",
            "10.1038/s41598-022-19937-4",
        ))

    def test_mismatched_doi_same_title_is_accepted(self):
        """A DOI that differs but describes the same work is not an error."""
        self.assertTrue(acs.fetched_matches_request(
            "Genetic modification of flavone biosynthesis in rice enhances biofilm formation",
            "Genetic modification of flavone biosynthesis in rice enhances biofilm formation",
            "10.1073/pnas.2219023120",
            "10.1073/pnas.2219023119",
        ))

    def test_empty_fetched_title_is_rejected(self):
        self.assertFalse(acs.fetched_matches_request(
            "", "Any requested title", "", "10.1000/xyz",
        ))

    def test_no_doi_requires_title_agreement(self):
        self.assertFalse(acs.fetched_matches_request(
            "China's regulatory regime for medical biotechnology",
            "Gene technology regulations in Australia",
            "", "",
        ))
        self.assertTrue(acs.fetched_matches_request(
            "Gene technology regulations in Australia",
            "Gene technology regulations in Australia",
            "", "",
        ))


class TestJitIngestionGuard(unittest.TestCase):
    """ingest_paper_to_local_rag must not write a mismatched record."""

    def _make_db(self):
        conn = sqlite3.connect(":memory:")
        conn.execute("""
            CREATE TABLE paper_metadata (
                slug TEXT PRIMARY KEY, path TEXT NOT NULL, title TEXT NOT NULL,
                first_author TEXT, authors TEXT, year INTEGER, journal TEXT,
                doi TEXT, doi_verified INTEGER DEFAULT 0, source_method TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE passages (
                id INTEGER PRIMARY KEY AUTOINCREMENT, path TEXT NOT NULL,
                section TEXT NOT NULL, line_start INTEGER NOT NULL,
                line_end INTEGER NOT NULL, text TEXT NOT NULL
            )
        """)
        return conn

    def test_mismatched_content_is_not_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            downloads = Path(tmp) / "downloaded_pdfs"
            with mock.patch.object(acs, "DOWNLOADS_DIR", downloads):
                conn = self._make_db()
                written = acs.ingest_paper_to_local_rag(
                    slug="jit_dbt_2022",
                    title="Evolution of the Canadian regulatory system for plant biotechnology",
                    authors="Luque L, Hubert J.",
                    year=2026,
                    doi="10.1016/j.pped.2026.100001",
                    content="Canada was one of the first countries...",
                    db_conn=conn,
                    requested_title="Guidelines for the Regulation of Genome-Edited Plants in India",
                    requested_doi="10.1038/s41598-022-19937-4",
                )
                self.assertFalse(written)
                self.assertFalse((downloads / "jit_dbt_2022.md").exists())
                count = conn.execute("SELECT COUNT(*) FROM paper_metadata").fetchone()[0]
                self.assertEqual(count, 0)

    def test_matching_content_is_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            downloads = Path(tmp) / "downloaded_pdfs"
            with mock.patch.object(acs, "DOWNLOADS_DIR", downloads):
                conn = self._make_db()
                written = acs.ingest_paper_to_local_rag(
                    slug="jit_woodward_2024",
                    title="Soil inoculation with nitrogen-fixing bacteria to supplement maize fertilizer need",
                    authors="Woodward Logan P.",
                    year=2024,
                    doi="10.1111/1750743",
                    content="We evaluated inoculation...",
                    db_conn=conn,
                    requested_title="Soil inoculation with nitrogen-fixing bacteria to supplement maize fertilizer need",
                    requested_doi="10.1111/1750743",
                )
                self.assertTrue(written)
                self.assertTrue((downloads / "jit_woodward_2024.md").exists())


class TestCorpusLabelAudit(unittest.TestCase):
    """The corpus auditor must detect both modes of mislabelling."""

    def _audit(self, filename: str, body: str, canonical_title: str):
        """Audit one fixture file with a stubbed Crossref.

        ``canonical_title`` is what the DOI *inside the fixture* resolves to,
        which is how Crossref actually behaves: the DOI in the file determines
        the record returned.
        """
        import audit_corpus_labels as acl
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / filename).write_text(body, encoding="utf-8")
            cache = acl.DoiCache(root / "cache.json")
            with mock.patch.object(acl, "fetch_crossref_title",
                                   return_value={"title": canonical_title, "journal": "J",
                                                 "year": 2022, "authors": ["Author A"]}):
                return acl.audit_file(root / filename, cache)

    def test_doi_contradicting_filename_is_flagged(self):
        """The filename claims the nitrogenase/rice paper; the file's own DOI
        resolves to an unrelated fat-tissue paper."""
        finding = self._audit(
            "baysal_2022_nitrogenase_fe_protein_rice.md",
            "## Measurement of subcutaneous fat tissue: reliability and comparison\n"
            "doi: 10.1038/s41598-022-19937-4\n",
            "Measurement of subcutaneous fat tissue: reliability and comparison of "
            "caliper and ultrasound via systematic body mapping",
        )
        self.assertIsNotNone(finding)
        self.assertEqual(finding["mode"], "doi")

    def test_doi_agreeing_with_filename_is_not_flagged(self):
        finding = self._audit(
            "baysal_2022_nitrogenase_fe_protein_rice.md",
            "## Functional expression of the nitrogenase Fe protein in transgenic rice\n"
            "doi: 10.1038/s42003-022-03921-9\n",
            "Functional expression of the nitrogenase Fe protein in transgenic rice",
        )
        self.assertIsNone(finding)

    def test_reference_list_doi_does_not_cause_a_false_flag(self):
        """A DOI that only appears in the reference list identifies a cited
        work, not this document, so it must not trigger a mismatch."""
        finding = self._audit(
            "ajay_gupta_2021_genotyping_strategies_for_crispr_mutations.md",
            "Genotyping strategies for detecting CRISPR mutations in polyploid species\n"
            + ("filler text " * 2000)
            + "\nReferences\n10.1038/nature09886\n",
            "CRISPR RNA maturation by trans-encoded small RNA and host factor RNase III",
        )
        self.assertIsNone(finding)

    def test_embedded_header_contradiction_is_flagged(self):
        finding = self._audit(
            "jit_ogtr_2019.md",
            "# China's regulatory regime for medical biotechnology: evolution, challenges.\n"
            "**Authors:** Zhang E.  \n"
            "**Year:** 2026  \n"
            "**DOI:** [NOT REPORTED]  \n",
            "",
        )
        self.assertIsNotNone(finding)
        self.assertEqual(finding["mode"], "embedded-header")


class TestPdfRenamerGuard(unittest.TestCase):
    """pdf_renamer must verify an already-conforming name against content."""

    def test_mismatch_is_detected(self):
        """The PDF's own DOI resolves to a paper other than the one the
        filename claims, so the name must be rejected."""
        import pdf_renamer
        with mock.patch.object(pdf_renamer, "extract_doi_from_pdf", return_value="10.1038/s41598-022-19937-4"), \
             mock.patch.object(pdf_renamer, "resolve_metadata", return_value={
                 "title": "Measurement of subcutaneous fat tissue: reliability and comparison "
                          "of caliper and ultrasound via systematic body mapping"}):
            self.assertFalse(pdf_renamer.verify_name_matches_content(
                "x.pdf", "baysal_2022_nitrogenase_fe_protein_rice"))

    def test_match_is_accepted(self):
        import pdf_renamer
        with mock.patch.object(pdf_renamer, "extract_doi_from_pdf", return_value="10.1038/s42003-022-03921-9"), \
             mock.patch.object(pdf_renamer, "resolve_metadata", return_value={
                 "title": "Functional expression of the nitrogenase Fe protein in transgenic rice"}):
            self.assertTrue(pdf_renamer.verify_name_matches_content(
                "x.pdf", "can_baysal_2022_functional_expression_nitrogenase_fe_protein"))

    def test_no_doi_is_not_a_failure(self):
        import pdf_renamer
        with mock.patch.object(pdf_renamer, "extract_doi_from_pdf", return_value=None):
            self.assertTrue(pdf_renamer.verify_name_matches_content(
                "x.pdf", "baysal_2022_nitrogenase_fe_protein_rice"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
