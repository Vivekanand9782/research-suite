#!/usr/bin/env python3
"""
Unit tests for the cite-then-ground sentence auditor (scripts/audit_cited_sentences.py v2).

Covers the fail-closed guarantees: atomic citation parsing, bib resolution by exact
surname+year, stub exclusion, the DOI liveness gate, and same-paper-only grounding.
No test touches the network or the real corpus: Crossref is exercised through a
pre-seeded cache with urlopen hard-blocked.
"""

import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_cited_sentences as acs


BIB = {
    "Andersson_2018": {
        "first_author": "Andersson", "authors": "Andersson, M., Turesson, H.",
        "year": 2018, "title": "Genome editing in potato via CRISPR-Cas9 ribonucleoprotein delivery",
        "doi": "10.1111/ppl.12731",
    },
    "Lassoued_2019a": {
        "first_author": "Lassoued", "authors": "Lassoued, R., Macall, D. M.",
        "year": 2019, "title": "Risk and safety considerations of genome edited crops",
        "doi": "10.1016/j.crbiot.2019.01.001",
    },
    "Lassoued_2019b": {
        "first_author": "Lassoued", "authors": "Lassoued, R., Phillips, P. W. B.",
        "year": 2019, "title": "Estimating the cost of regulating genome edited crops",
        "doi": "10.1080/21645698.2019.1612689",
    },
    "Willingham_2021": {
        "first_author": "Willingham", "authors": "Willingham, T.",
        "year": 2021, "title": "A study of willing participants",
        "doi": "10.0000/example.2021",
    },
}


def block_network():
    return mock.patch.object(acs.urllib.request, "urlopen",
                             side_effect=AssertionError("network must not be used"))


class TestAtomicParsing(unittest.TestCase):

    def test_parenthetical_multi_author(self):
        p = acs.parse_atomic_fragment("Barrangou & Doudna, 2016")
        self.assertEqual(p["year"], 2016)
        self.assertIn("Barrangou", p["surnames"])
        self.assertIn("Doudna", p["surnames"])

    def test_narrative_with_initials(self):
        p = acs.parse_atomic_fragment("T. Li et al. (2021)")
        self.assertEqual(p["year"], 2021)
        self.assertIn("Li", p["surnames"])

    def test_multiword_surname(self):
        p = acs.parse_atomic_fragment("Van den Broeck et al., 2025")
        self.assertTrue(any("Broeck" in s for s in p["surnames"]))

    def test_non_literature_fragments_rejected(self):
        for frag in ["Supplementary Table S8", "Section 5.1",
                     "Normative Resolution 16/2018", "July 2026 cutoff",
                     "see Section 2 for details"]:
            self.assertIsNone(acs.parse_atomic_fragment(frag), frag)

    def test_year_suffix_accepted(self):
        p = acs.parse_atomic_fragment("Zhan et al., 2023a")
        self.assertEqual(p["year"], 2023)

    def test_multi_year_expansion(self):
        parsed = acs.parse_atomic_fragments("Zhong et al., 2019, 2020")
        self.assertEqual([p["year"] for p in parsed], [2019, 2020])
        self.assertTrue(all(p["surnames"] == ["Zhong"] for p in parsed))
        dup = acs.parse_atomic_fragments("Saini et al. (2026a, 2026b)")
        self.assertEqual([p["year"] for p in dup], [2026])

    def test_initial_captured(self):
        p = acs.parse_atomic_fragment("Y. Yang et al., 2024")
        self.assertEqual(p["initial"], "Y")
        self.assertIn("Yang", p["surnames"])
        self.assertIsNone(acs.parse_atomic_fragment("Yang et al., 2024")["initial"])


class TestBibMatching(unittest.TestCase):

    def test_exact_match(self):
        hits = acs.match_bib_entries({"surnames": ["Andersson"], "year": 2018}, BIB)
        self.assertEqual([k for k, _ in hits], ["Andersson_2018"])

    def test_ab_siblings_both_returned(self):
        hits = acs.match_bib_entries({"surnames": ["Lassoued"], "year": 2019}, BIB)
        self.assertEqual({k for k, _ in hits}, {"Lassoued_2019a", "Lassoued_2019b"})

    def test_no_substring_false_positive(self):
        hits = acs.match_bib_entries({"surnames": ["Li"], "year": 2021}, BIB)
        self.assertEqual(hits, [])

    def test_year_must_match_exactly(self):
        hits = acs.match_bib_entries({"surnames": ["Andersson"], "year": 2019}, BIB)
        self.assertEqual(hits, [])

    def test_coauthor_does_not_match(self):
        bib = {"Cao_2023": {"first_author": "Cao", "authors": "Cao, X. and Huang, Y.",
                             "year": 2023, "title": "Cut dip budding", "doi": ""}}
        hits = acs.match_bib_entries({"surnames": ["Huang"], "year": 2023}, bib)
        self.assertEqual(hits, [])

    def test_initial_disambiguates_same_surname_year(self):
        bib = {
            "Wang_2019_H": {"first_author": "Wang", "authors": "Wang, H. and Li, X.",
                             "year": 2019, "title": "Sweet potato starch", "doi": ""},
            "Wang_2019_B": {"first_author": "Wang", "authors": "Wang, B. and Chen, Y.",
                             "year": 2019, "title": "Haploid inducer editing", "doi": ""},
        }
        hits = acs.match_bib_entries({"surnames": ["Wang"], "year": 2019, "initial": "H"}, bib)
        self.assertEqual([k for k, _ in hits], ["Wang_2019_H"])
        both = acs.match_bib_entries({"surnames": ["Wang"], "year": 2019, "initial": None}, bib)
        self.assertEqual({k for k, _ in both}, {"Wang_2019_H", "Wang_2019_B"})


class TestOverlapBar(unittest.TestCase):

    def test_absolute_and_fraction_bars(self):
        self.assertTrue(acs.overlap_passes(6, 40, 6))
        self.assertTrue(acs.overlap_passes(5, 7, 6))
        self.assertTrue(acs.overlap_passes(3, 4, 6))
        self.assertFalse(acs.overlap_passes(2, 3, 6))
        self.assertFalse(acs.overlap_passes(3, 15, 6))
        self.assertFalse(acs.overlap_passes(5, 27, 6))


class TestBibtexParsing(unittest.TestCase):

    def test_mixed_single_and_multiline_entries_all_parse(self):
        bib_text = (
            "@article{One_2020,\n"
            "  author = {Alpha, A.},\n"
            "  title = {{First paper}},\n"
            "  year = {2020},\n"
            "  doi = {10.0000/first}\n"
            "}\n"
            "@article{Two_2021, title={Second paper}, author={Beta, B.}, year={2021}, DOI={10.0000/second} }\n"
            "@article{Three_2022,\n"
            "  author = {Gamma, G.},\n"
            "  title = {{Third paper}},\n"
            "  year = {2022},\n"
            "  doi = {10.0000/third}\n"
            "}\n"
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "t.bib"
            p.write_text(bib_text)
            entries = acs.parse_bibtex(str(p))
        # The single-line entry must not swallow the multiline entry after it.
        self.assertEqual(set(entries), {"One_2020", "Two_2021", "Three_2022"})
        self.assertEqual(entries["Two_2021"]["first_author"], "Beta")
        self.assertEqual(entries["Three_2022"]["doi"], "10.0000/third")


class TestContentWords(unittest.TestCase):

    def test_acronyms_digits_kept_stopwords_dropped(self):
        words = acs.content_words("RNP delivery into potato protoplasts with PEG and the vector")
        for keep in ("rnp", "potato", "protoplasts", "delivery"):
            self.assertIn(keep, words)
        for drop in ("with", "and", "the"):
            self.assertNotIn(drop, words)


class TestEvidenceQuality(unittest.TestCase):

    def test_stub_card_excluded(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "stub.md"
            p.write_text("# Title\n**DOI:** 10.1/x\n---\n**Document Type:** Structured Synthesis & Abstract Card\nfiller")
            row = {"path": str(p), "source_method": "header"}
            self.assertEqual(acs.evidence_quality(row), "STUB")

    def test_jit_record_capped(self):
        row = {"path": "/nonexistent.md", "source_method": "jit_abstract_only"}
        self.assertEqual(acs.evidence_quality(row), "JIT_ONLY")

    def test_substantive_jit_text_counts_as_full(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "jitfull.md"
            p.write_text("# Paper\n\n" + ("substantive abstract content " * 100))
            row = {"path": str(p), "source_method": "jit_abstract_only"}
            self.assertEqual(acs.evidence_quality(row), "FULL")

    def test_web_snippet_always_capped(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "snap.md"
            p.write_text("# Snippet\n\n" + ("scraped web content " * 200))
            row = {"path": str(p), "source_method": "jit_web_snippet"}
            self.assertEqual(acs.evidence_quality(row), "JIT_ONLY")

    def test_full_text_accepted(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "full.md"
            p.write_text("# Real paper\n\n" + ("Methods results discussion " * 60))
            row = {"path": str(p), "source_method": "header"}
            self.assertEqual(acs.evidence_quality(row), "FULL")


class TestLocalEvidence(unittest.TestCase):

    def test_doi_match_wins_and_stub_excluded(self):
        with tempfile.TemporaryDirectory() as td:
            stub = Path(td) / "stub.md"
            stub.write_text("x\n---\nStructured Synthesis & Abstract Card\nshort")
            full = Path(td) / "full.md"
            # Realistic full-text head: carries the paper's own title/authors,
            # which the content-anchored identity check requires.
            full.write_text("# Genome editing in potato via CRISPR-Cas9 ribonucleoprotein delivery\n"
                            "Andersson, M., Turesson, H. (2018)\n\n" + ("content " * 200))
            rows = [
                {"slug": "s1", "path": str(stub), "title": "Genome editing in potato",
                 "first_author": "Andersson", "year": 2018, "doi": "10.1111/ppl.12731",
                 "source_method": "header"},
                {"slug": "s2", "path": str(full), "title": "Genome editing in potato",
                 "first_author": "Andersson", "year": 2018, "doi": "10.1111/ppl.12731",
                 "source_method": "header"},
            ]
            ev = acs.find_local_evidence(BIB["Andersson_2018"], rows)
            self.assertEqual(len(ev), 1)
            self.assertEqual(ev[0]["slug"], "s2")
            self.assertEqual(ev[0]["quality"], "FULL")

    def test_title_fallback_requires_first_author(self):
        # Generic colliding titles must not match across different first authors.
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "other.md"
            p.write_text("# Other\n\n" + ("genome editing plants tools " * 100))
            rows = [{"slug": "ox", "path": str(p),
                     "title": "Genome editing tools in plants",
                     "first_author": "Mohanta", "year": 2017,
                     "doi": "", "source_method": "header"}]
            bib = {"first_author": "Gao", "year": 2026,
                   "title": "Transgene-free genome editing in plants",
                   "doi": "10.1016/j.abiote.2026.100057"}
            self.assertEqual(acs.find_local_evidence(bib, rows), [])

    def test_poisoned_doi_row_skipped(self):
        # Local row carries the right DOI but belongs to a different paper:
        # title disagreement must veto the match (fail-closed, never wrong-paper grounding).
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "poison.md"
            p.write_text("# Wrong paper\n\n" + ("morphogenic regulators monocots " * 100))
            rows = [{"slug": "px", "path": str(p),
                     "title": "Morphogenic regulators enable widespread transformation of monocots",
                     "first_author": "Lowe", "year": 2018,
                     "doi": "10.1111/ppl.12731", "source_method": "header"}]
            ev = acs.find_local_evidence(BIB["Andersson_2018"], rows)
            self.assertEqual(ev, [])


LUO_STRAWBERRY_BIB = {
    "first_author": "Luo", "authors": "Luo, J., Jin, J., Ma, Y.",
    "year": 2026,
    "title": ("Fvchli deficiency impairs ABA-mediated stomatal closure and enhances "
              "susceptibility to Xanthomonas fragariae in strawberry"),
    "doi": "10.1016/j.plantsci.2026.113068",
}

RICE_PAPER_HEAD = (
    "# Multiplex Editing of OsMads26, OsBsr-d1, OsELF3-2 and OsERF922 with CRISPR/Cas9 "
    "Confers Enhanced Resistance to Pathogens and Abiotic Stresses and Boosts Grain "
    "Yield in Rice (Oryza sativa)\nHailing Luo, Hengwei Zou, Shengli Lin (2026)\n\n"
    + ("rice blast yield CRISPR field trial " * 120)
)


class TestContentAnchoredIdentity(unittest.TestCase):
    """Same-surname+year poison rows must be vetoed by FILE CONTENT, not metadata.

    Regression coverage for the luo_2026/sharma_2025 false-VERIFIED incidents:
    rows carried the cited DOI with a same-surname first author, but the files
    contained different papers. Metadata alone cannot distinguish these; the
    candidate file's own head (DOI or title) must agree with the bib record.
    """

    def test_degenerate_title_poison_row_excluded(self):
        # Row DOI == cited DOI, row title is a filename stub, FILE is another paper.
        with tempfile.TemporaryDirectory() as td:
            p = str(Path(td) / "luo_2026.md")
            Path(p).write_text(RICE_PAPER_HEAD)
            rows = [{"slug": "luo_2026", "path": p, "title": "Luo 2026",
                     "first_author": "Luo", "year": 2026,
                     "doi": "10.1016/j.plantsci.2026.113068",
                     "source_method": "header"}]
            self.assertEqual(acs.find_local_evidence(LUO_STRAWBERRY_BIB, rows), [])

    def test_full_title_poison_row_excluded(self):
        # Row metadata is PERFECT (full cited title + DOI) but the file content
        # is a different paper: only a content check can catch this.
        with tempfile.TemporaryDirectory() as td:
            p = str(Path(td) / "Luo_2026.md")
            Path(p).write_text(RICE_PAPER_HEAD)
            rows = [{"slug": "Luo_2026", "path": p,
                     "title": LUO_STRAWBERRY_BIB["title"],
                     "first_author": "Luo", "year": 2026,
                     "doi": "10.1016/j.plantsci.2026.113068",
                     "source_method": "header"}]
            self.assertEqual(acs.find_local_evidence(LUO_STRAWBERRY_BIB, rows), [])

    def test_tier80_requires_same_year(self):
        # Surname + agreeing file head from a DIFFERENT year must not reach tier 80.
        with tempfile.TemporaryDirectory() as td:
            p = str(Path(td) / "luo_honest.md")
            Path(p).write_text(
                "# " + LUO_STRAWBERRY_BIB["title"]
                + "\n**Authors:** Luo, J., Jin, J., Ma, Y.\n**Year:** 2026\n"
                + ("stomatal ABA Xanthomonas strawberry " * 120))
            rows = [{"slug": "luo_ok", "path": p, "title": "Luo 2026",
                     "first_author": "Luo", "year": 2026,
                     "doi": "10.0000/wrong-doi",
                     "source_method": "header"}]
            bib = dict(LUO_STRAWBERRY_BIB, year=2025,
                       doi="10.1016/j.plantsci.2025.999999")
            ev = acs.find_local_evidence(bib, rows)
            self.assertTrue(all(e["score"] < 80 for e in ev))

    def test_honest_file_with_stub_row_title_passes(self):
        # Honest files whose row title is a filename stub still match when the
        # FILE head carries the cited title/authors (the common ingested case).
        with tempfile.TemporaryDirectory() as td:
            p = str(Path(td) / "luo_honest.md")
            Path(p).write_text(
                "# " + LUO_STRAWBERRY_BIB["title"]
                + "\n**Authors:** Luo, J., Jin, J., Ma, Y.\n**Year:** 2026\n"
                + ("stomatal ABA Xanthomonas strawberry " * 120))
            rows = [{"slug": "luo_ok", "path": p, "title": "Luo 2026",
                     "first_author": "Luo", "year": 2026,
                     "doi": "10.1016/j.plantsci.2026.113068",
                     "source_method": "header"}]
            ev = acs.find_local_evidence(LUO_STRAWBERRY_BIB, rows)
            self.assertEqual(len(ev), 1)
            self.assertEqual(ev[0]["slug"], "luo_ok")


class TestDoiGate(unittest.TestCase):

    def test_empty_doi_not_applicable(self):
        self.assertEqual(acs.check_doi_liveness("", "t", {}, True)[0], "NOT_APPLICABLE")

    def test_cached_dead_without_network(self):
        cache = {"10.1111/pbi.14782": {"status": "DEAD", "title": ""}}
        with block_network():
            status, _ = acs.check_doi_liveness("10.1111/pbi.14782", "whatever", cache, True)
        self.assertEqual(status, "DEAD")

    def test_offline_skips(self):
        with block_network():
            status, _ = acs.check_doi_liveness("10.1111/ppl.12731", "t", {}, False)
        self.assertEqual(status, "SKIPPED")


def make_conn(path_to_texts):
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE passages (path TEXT, section TEXT, line_start INT, line_end INT, text TEXT)")
    for path, texts in path_to_texts.items():
        for t in texts:
            conn.execute("INSERT INTO passages VALUES (?, 's', 1, 1, ?)", (path, t))
    return conn


class TestGrounding(unittest.TestCase):

    def test_best_passage_wins_with_snippet(self):
        conn = make_conn({"/a.md": ["unrelated filler words here",
                                    "potato protoplasts transfected via polyethylene glycol delivery of ribonucleoproteins"]})
        ov, path, snippet = acs.ground_sentence_in_paths(
            conn, "Enzymatically isolated potato protoplasts transfected via polyethylene glycol delivery",
            ["/a.md"])
        self.assertGreaterEqual(ov, 6)
        self.assertEqual(path, "/a.md")
        self.assertIn("polyethylene", snippet)

    def test_no_paths_no_grounding(self):
        conn = make_conn({})
        self.assertEqual(acs.ground_sentence_in_paths(conn, "some sentence", [])[0], 0)


class TestAdjudication(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.full = str(Path(self.tmp.name) / "andersson.md")
        Path(self.full).write_text("# Andersson\n\n" + ("potato genome editing ribonucleoprotein delivery " * 40))
        self.rows = [{"slug": "andersson", "path": self.full,
                      "title": BIB["Andersson_2018"]["title"],
                      "first_author": "Andersson", "year": 2018,
                      "doi": "10.1111/ppl.12731", "source_method": "header"}]
        self.conn = make_conn({self.full: [
            "potato protoplasts transfected via polyethylene glycol delivery of ribonucleoproteins for genome editing"]})
        acs.CURRENT_SENTENCE[0] = ("Enzymatically isolated potato protoplasts transfected "
                                   "via polyethylene glycol delivery of ribonucleoproteins")

    def tearDown(self):
        self.tmp.cleanup()

    def test_missing_bib(self):
        with block_network():
            d = acs.adjudicate_citation(self.conn, {"surnames": ["Nobody"], "year": 2020, "raw": "Nobody (2020)"},
                                        BIB, self.rows, {}, True, 6)
        self.assertEqual(d["status"], "MISSING_BIB")

    def test_phantom_doi_dead(self):
        cache = {"10.1111/pbi.14782": {"status": "DEAD", "title": ""}}
        bib = {"Blumberg_2026": {"first_author": "Blumberg", "authors": "Blumberg, K.",
                                 "year": 2026, "title": "Rapid marker-free visual tracking",
                                 "doi": "10.1111/pbi.14782"}}
        with block_network():
            d = acs.adjudicate_citation(self.conn, {"surnames": ["Blumberg"], "year": 2026, "raw": "Blumberg (2026)"},
                                        bib, [], cache, True, 6)
        self.assertEqual(d["status"], "DOI_DEAD")

    def test_ok_path(self):
        cache = {"10.1111/ppl.12731": {"status": "LIVE", "title": BIB["Andersson_2018"]["title"]}}
        with block_network():
            d = acs.adjudicate_citation(self.conn, {"surnames": ["Andersson"], "year": 2018, "raw": "Andersson (2018)"},
                                        BIB, self.rows, cache, True, 6)
        self.assertEqual(d["status"], "OK")
        self.assertGreaterEqual(d["overlap"], 6)

    def test_weak_match_below_bar(self):
        cache = {"10.1111/ppl.12731": {"status": "LIVE", "title": BIB["Andersson_2018"]["title"]}}
        acs.CURRENT_SENTENCE[0] = "Completely unrelated remark about ancient maritime trade winds"
        with block_network():
            d = acs.adjudicate_citation(self.conn, {"surnames": ["Andersson"], "year": 2018, "raw": "Andersson (2018)"},
                                        BIB, self.rows, cache, True, 6)
        self.assertEqual(d["status"], "WEAK_MATCH")

    def test_surname_year_identity_capped(self):
        # Same surname + year but no DOI/title agreement: strong overlap still
        # cannot verify outright (common-surname collision guard).
        with tempfile.TemporaryDirectory() as td:
            p = str(Path(td) / "other.md")
            Path(p).write_text("# Other\n\n" + ("potato genome editing " * 200))
            rows = [{"slug": "ox", "path": p, "title": "Something else entirely",
                     "first_author": "Andersson", "year": 2018,
                     "doi": "", "source_method": "header"}]
            conn = make_conn({p: ["potato protoplasts transfected via polyethylene glycol "
                                  "delivery of ribonucleoproteins for genome editing"]})
            cache = {"10.1111/ppl.12731": {"status": "LIVE", "title": "t"}}
            with block_network():
                d = acs.adjudicate_citation(conn, {"surnames": ["Andersson"], "year": 2018,
                                                 "raw": "Andersson (2018)"},
                                            BIB, rows, cache, True, 6)
            self.assertEqual(d["status"], "WEAK_IDENTITY")

    def test_no_source_without_local_record(self):
        cache = {"10.1111/ppl.12731": {"status": "LIVE", "title": BIB["Andersson_2018"]["title"]}}
        with block_network():
            d = acs.adjudicate_citation(self.conn, {"surnames": ["Andersson"], "year": 2018, "raw": "Andersson (2018)"},
                                        BIB, [], cache, True, 6)
        self.assertEqual(d["status"], "NO_SOURCE")

    def test_abstract_only_evidence_never_verifies(self):
        # v2 guard: abstract/snippet-level (JIT_ONLY) evidence caps at soft
        # status even when lexical overlap passes — overlap may come from the
        # auto-generated header, not paper content (FINAL #440 Carpita case).
        with tempfile.TemporaryDirectory() as td:
            p = str(Path(td) / "jit_fake_2020.md")
            Path(p).write_text("# Genome editing in potato via CRISPR-Cas9 ribonucleoprotein delivery\n\n"
                               "**Authors:** Andersson M.  \n**Year:** 2018  \n"
                               "**DOI:** 10.1111/ppl.12731  \n\n## Abstract & Findings\n"
                               + ("Potato protoplast transfection findings. " * 28))
            rows = [{"slug": "jit_fake_2020", "path": p,
                     "title": BIB["Andersson_2018"]["title"],
                     "first_author": "Andersson", "year": 2018,
                     "doi": "10.1111/ppl.12731", "source_method": "jit_abstract_only"}]
            conn = make_conn({p: ["potato protoplasts transfected via polyethylene glycol "
                                  "delivery of ribonucleoproteins for genome editing"]})
            cache = {"10.1111/ppl.12731": {"status": "LIVE", "title": BIB["Andersson_2018"]["title"]}}
            with block_network():
                d = acs.adjudicate_citation(conn, {"surnames": ["Andersson"], "year": 2018,
                                                 "raw": "Andersson (2018)"},
                                            BIB, rows, cache, True, 6)
            self.assertEqual(d["status"], "JIT_ONLY")


class TestBotanicalAndAcademicTokenizer(unittest.TestCase):

    def test_cultivar_abbreviations_preserved(self):
        text = "In grapevine (Vitis vinifera cv. Nebbiolo), protoplast regeneration is recalcitrant."
        sents = acs.split_sentences(text)
        self.assertEqual(len(sents), 1)
        self.assertEqual(sents[0], text)

    def test_multiple_cultivars_and_species_preserved(self):
        text = "Field trials evaluated cvs. Russet Burbank and Desiree under S. tuberosum subsp. andigena conditions."
        sents = acs.split_sentences(text)
        self.assertEqual(len(sents), 1)
        self.assertIn("cvs.", sents[0])
        self.assertIn("subsp.", sents[0])

    def test_latin_genus_initial_preserved(self):
        text = "Transformation of O. sativa and Z. mays proceeded with 98.5% efficiency. Next sentence begins here."
        sents = acs.split_sentences(text)
        self.assertEqual(len(sents), 2)
        self.assertTrue(sents[0].startswith("Transformation of O. sativa and Z. mays"))

    def test_decimal_numbers_preserved(self):
        text = "Yield increased by 33.9% to 83.6% in edited lines. Controls showed 12.4% baseline."
        sents = acs.split_sentences(text)
        self.assertEqual(len(sents), 2)
        self.assertIn("33.9%", sents[0])
        self.assertIn("83.6%", sents[0])


class TestMorphologicalStemming(unittest.TestCase):

    def test_inflections_match(self):
        self.assertEqual(acs.simple_stem("mutations"), "mut")
        self.assertEqual(acs.simple_stem("mutated"), "mut")
        self.assertEqual(acs.simple_stem("protoplasts"), "protoplast")
        self.assertEqual(acs.simple_stem("protoplast"), "protoplast")
        self.assertEqual(acs.simple_stem("transforming"), "transform")
        self.assertEqual(acs.simple_stem("transformation"), "transform")

    def test_short_words_not_overtruncated(self):
        self.assertEqual(acs.simple_stem("dna"), "dna")
        self.assertEqual(acs.simple_stem("rna"), "rna")
        self.assertEqual(acs.simple_stem("cas"), "cas")


class TestCachingPerformance(unittest.TestCase):

    def test_head_and_evidence_quality_cached(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "test_cache_paper.md"
            p.write_text("# Test Title\n\nSome body text here.\n" + ("content " * 100))
            
            # First call populates cache
            head1, cwords1 = acs.get_cached_file_head(str(p))
            q1 = acs.evidence_quality({"path": str(p), "source_method": "header"})
            
            # Mutate file on disk to verify memory cache is returned
            p.write_text("# Completely Different Text\n")
            head2, cwords2 = acs.get_cached_file_head(str(p))
            q2 = acs.evidence_quality({"path": str(p), "source_method": "header"})
            
            self.assertEqual(head1, head2)
            self.assertEqual(cwords1, cwords2)
            self.assertEqual(q1, q2)


class TestVerdictCombining(unittest.TestCase):
    """Fail-closed sentence verdicts: every leg must pass. Regression coverage
    against the multi-cite bailout (one OK leg rescuing WEAK_MATCH legs)."""

    def test_multi_cite_one_weak_leg_fails_sentence(self):
        details = [
            {"status": "OK", "label": "Good et al., 2020", "note": "",
             "evidence_path": "/g.md", "overlap": 8, "snippet": "good passage"},
            {"status": "WEAK_MATCH", "label": "Weak et al., 2021",
             "note": "best same-paper overlap 2/20 below bar in weak.md"},
        ]
        verdict, reason = acs.combine_sentence_verdict(details)
        # WEAK_MATCH is lexically inconclusive (measured 0/13 actionable on
        # FINAL.docx: all manually verified sound), so it must queue Tier-2
        # entailment rather than assert terminal UNGROUNDED. Fail-closed is
        # preserved: the sentence still cannot verify (no multi-cite bailout).
        self.assertEqual(verdict, "NEEDS_TIER2_WEAK_GROUNDING")
        self.assertIn("Weak et al., 2021", reason)

    def test_multi_cite_all_ok_verifies(self):
        details = [
            {"status": "OK", "label": "A et al., 2020", "note": "",
             "evidence_path": "/a.md", "overlap": 8, "snippet": "passage a"},
            {"status": "OK", "label": "B et al., 2021", "note": "",
             "evidence_path": "/b.md", "overlap": 7, "snippet": "passage b"},
        ]
        verdict, _ = acs.combine_sentence_verdict(details)
        self.assertEqual(verdict, "VERIFIED")

    def test_no_legs_needs_review(self):
        verdict, reason = acs.combine_sentence_verdict([])
        self.assertEqual(verdict, "NEEDS_REVIEW")
        self.assertIn("no literature citations", reason)

    def test_soft_leg_needs_review(self):
        details = [{"status": "JIT_ONLY", "label": "Jit et al., 2022",
                    "note": "only abstract-level record"}]
        verdict, _ = acs.combine_sentence_verdict(details)
        self.assertEqual(verdict, "NEEDS_REVIEW")


class TestGroundingPrecision(unittest.TestCase):
    """Token-set matching: substrings must not ground; stems must."""

    def test_substring_does_not_match(self):
        conn = make_conn({"/a.md": ["the market price of grain rose sharply this quarter"]})
        ov, _, _ = acs.ground_sentence_in_paths(conn, "rice blast resistance in paddy fields", ["/a.md"])
        self.assertEqual(ov, 0)

    def test_stem_match_counts(self):
        conn = make_conn({"/a.md": ["seed potatoes stored over winter"]})
        ov, _, _ = acs.ground_sentence_in_paths(conn, "potato storage physiology", ["/a.md"])
        self.assertGreaterEqual(ov, 1)


class TestTimelineInvariant(unittest.TestCase):
    """RULE_24_BREEDING_TIMELINE_CONFLATION is a triage net: broad recall on
    '<N> <unit> per <...> cycle' phrasings, silent on correct denominators,
    and negation-aware (mention-vs-use)."""

    RULE = "RULE_24_BREEDING_TIMELINE_CONFLATION"

    def _hits(self, s):
        return [i for i in acs.audit_sentence_soundness(s) if i["rule"] == self.RULE]

    def test_known_flaw_phrasings_hit(self):
        for s in ["Classical pedigree breeding demands 10 to 15 years per cycle.",
                  "demanding over a decade per conventional selection cycle.",
                  "backcrossing campaigns require 10 to 15 years per cycle."]:
            self.assertEqual(len(self._hits(s)), 1, s)

    def test_generalized_variants_hit(self):
        for s in ["takes 15 years per breeding cycle.",
                  "takes 12 years per cycle.",
                  "over 15 years per selection cycle.",
                  "requires 10-15 yr per cycle.",
                  "takes 10 to 15 years per conventional recurrent clonal selection cycle."]:
            self.assertEqual(len(self._hits(s)), 1, s)

    def test_correct_denominators_miss(self):
        for s in ["takes 10 to 15 years from crossing to release.",
                  "spanning 10 to 20+ years per commercial cultivar."]:
            self.assertEqual(self._hits(s), [], s)

    def test_negation_flagged_not_asserted(self):
        hits = self._hits("Contrary to myth, it does not take 10 to 15 years per cycle.")
        self.assertEqual(len(hits), 1)
        self.assertTrue(hits[0]["negation_suspect"])

    def test_affirmative_not_suspect(self):
        hits = self._hits("Classical breeding demands 10 to 15 years per cycle.")
        self.assertEqual(len(hits), 1)
        self.assertFalse(hits[0]["negation_suspect"])

    def test_severity_is_triage(self):
        # Tier-1 never asserts terminal flaws; hits queue Tier-2 adjudication.
        hits = self._hits("takes 12 years per cycle.")
        self.assertEqual(hits[0]["severity"], "TRIAGE")


class TestInvariantNegationGuards(unittest.TestCase):
    """Refutations of known errors must be flagged as mention-vs-use, never
    asserted as flaws."""

    def _hits(self, s, rule):
        return [i for i in acs.audit_sentence_soundness(s) if i["rule"] == rule]

    def test_della_refutation_flagged(self):
        hits = self._hits("DELLA proteins are not transcription factors.",
                          "RULE_24_ROLE_INVARIANT_DELLA")
        self.assertEqual(len(hits), 1)
        self.assertTrue(hits[0]["negation_suspect"])

    def test_della_affirmative_error_clean_hit(self):
        hits = self._hits("RGA is a key transcription factor in GA signaling.",
                          "RULE_24_ROLE_INVARIANT_DELLA")
        self.assertEqual(len(hits), 1)
        self.assertFalse(hits[0]["negation_suspect"])

    def test_mft_refutation_flagged(self):
        hits = self._hits("Unlike transcription factors, MFT acts as a mobile signal.",
                          "RULE_24_ROLE_INVARIANT_MFT")
        self.assertEqual(len(hits), 1)
        self.assertTrue(hits[0]["negation_suspect"])

    def test_cassava_refutation_flagged(self):
        hits = self._hits("Cassava is not a polysomic polyploid but a functional diploid.",
                          "RULE_24_CASSAVA_PLOIDY")
        self.assertEqual(len(hits), 1)
        self.assertTrue(hits[0]["negation_suspect"])

    def test_rnp_affirmative_clean_hit(self):
        hits = self._hits("RNP transgenic integration was observed at the locus.",
                          "RULE_24_RNP_TRANSGENIC_CONFLATION")
        self.assertEqual(len(hits), 1)
        self.assertFalse(hits[0]["negation_suspect"])


class TestUncitedTriage(unittest.TestCase):
    """Uncited sentences are risk-stratified, never default-passed as sound."""

    def test_quantitative_claim_queued(self):
        v, r, _ = acs.triage_uncited_sentence(
            "Editing efficiency reached 45% in transgenic lines.", [])
        self.assertEqual(v, "NEEDS_TIER2_UNCITED_CLAIM")
        self.assertIn("RULE_24_BREEDING_TIMELINE_CONFLATION", r)  # rules named

    def test_mechanistic_claim_queued(self):
        v, _, _ = acs.triage_uncited_sentence(
            "WUS2 overexpression induces somatic embryogenesis in recalcitrant genotypes.", [])
        self.assertEqual(v, "NEEDS_TIER2_UNCITED_CLAIM")

    def test_connective_prose_structural_not_sound(self):
        v, r, _ = acs.triage_uncited_sentence(
            "The following section reviews delivery methods in detail.", [])
        self.assertEqual(v, "STRUCTURAL_LOW_RISK")
        self.assertIn("NOT verified sound", r)

    def test_rule_hit_takes_precedence(self):
        s = "Classical breeding demands 10 to 15 years per cycle."
        v, r, _ = acs.triage_uncited_sentence(s, acs.audit_sentence_soundness(s))
        self.assertEqual(v, "NEEDS_TIER2_RULE_HIT")
        self.assertIn("RULE_24_BREEDING_TIMELINE_CONFLATION", r)

    def test_marker_preserved_statute_queued(self):
        v, _, _ = acs.triage_uncited_sentence("1.", [])
        self.assertEqual(v, "METADATA_OR_MARKER")
        # Terminal REGULATORY_STATUTE by Tier-1 keyword overclaimed gazette
        # verification; statutes queue Tier-2 like every other claim class.
        v, r, _ = acs.triage_uncited_sentence("Such lines are exempt under 7 CFR 340.1(b).", [])
        self.assertEqual(v, "NEEDS_TIER2_STATUTE")
        self.assertIn("gazette", r.lower())


class TestSoundnessOverride(unittest.TestCase):
    """Rule-hit override must preserve the prior grounding verdict (it was
    destroyed by in-place overwrite: '[Citation status: FLAWED_SOUNDNESS]')."""

    def test_prior_grounding_verdict_preserved(self):
        issues = acs.audit_sentence_soundness(
            "Demanding over a decade per conventional selection cycle.")
        self.assertEqual(len(issues), 1)
        v, r, _ = acs.apply_soundness_override(
            "VERIFIED", "Nadakuduti et al. -> nadakuduti.md (overlap 7)", issues)
        self.assertEqual(v, "NEEDS_TIER2_RULE_HIT")
        self.assertIn("VERIFIED", r)
        self.assertIn("overlap 7", r)


class TestWeakMatchTier2Routing(unittest.TestCase):
    """Lexical near-misses queue entailment review; structural failures stay terminal."""

    def test_weak_match_queues_tier2(self):
        v, r = acs.combine_sentence_verdict(
            [{"status": "WEAK_MATCH", "label": "W et al., 2021",
              "note": "overlap 5/13 below bar"}])
        self.assertEqual(v, "NEEDS_TIER2_WEAK_GROUNDING")
        self.assertIn("W et al., 2021", r)

    def test_no_bailout_preserved(self):
        v, _ = acs.combine_sentence_verdict([
            {"status": "OK", "label": "G", "note": "", "evidence_path": "/g.md",
             "overlap": 8, "snippet": "x"},
            {"status": "WEAK_MATCH", "label": "W", "note": "below bar"}])
        self.assertEqual(v, "NEEDS_TIER2_WEAK_GROUNDING")

    def test_structural_failures_still_terminal(self):
        for st in ["MISSING_BIB", "DOI_DEAD", "DOI_MISMATCH", "NO_SOURCE"]:
            v, _ = acs.combine_sentence_verdict(
                [{"status": st, "label": "X", "note": "n"}])
            self.assertEqual(v, "UNGROUNDED", st)


class TestTier2Resolutions(unittest.TestCase):
    """Tier-2 adjudications merge into results with detection-source attribution."""

    def test_resolution_overrides_with_source(self):
        rows = [{"id": 5, "verdict": "NEEDS_TIER2_RULE_HIT",
                 "reason": "triage", "triage_source": "tier1:rule"}]
        n = acs.apply_tier2_resolutions(
            rows, {"5": {"verdict": "FLAWED_SOUNDNESS", "reason": "L is 1-3yr; confirmed"}})
        self.assertEqual(n, 1)
        self.assertEqual(rows[0]["verdict"], "FLAWED_SOUNDNESS")
        self.assertEqual(rows[0]["triage_source"], "tier2:llm")
        self.assertEqual(rows[0]["prior_triage"], "NEEDS_TIER2_RULE_HIT")

    def test_unknown_id_rejected(self):
        with self.assertRaises(ValueError):
            acs.apply_tier2_resolutions([{"id": 5}], {"999": {"verdict": "X", "reason": "y"}})


class TestClaimSignalRecall(unittest.TestCase):
    """Demonstrated v3.1 misses (FINAL.docx STRUCTURAL false negatives) must queue."""

    def test_gene_symbol_mechanistic_claim(self):
        v, _, _ = acs.triage_uncited_sentence(
            "In potato, fusing the endogenous phloem-mobile StBEL5 3' UTR similarly "
            "mediates targeted translocation into developing stolon tips.", [])
        self.assertEqual(v, "NEEDS_TIER2_UNCITED_CLAIM")

    def test_viral_acronym_factual_claim(self):
        v, _, _ = acs.triage_uncited_sentence(
            "Delivering in vitro RNA transcripts of RNA viruses (such as TRV, PVX, "
            "and SYNV) introduces no recombinant DNA into the host cell.", [])
        self.assertEqual(v, "NEEDS_TIER2_UNCITED_CLAIM")

    def test_replicon_claim(self):
        v, _, _ = acs.triage_uncited_sentence(
            "Conversely, DNA geminiviruses (such as BeYDV) generate high-copy "
            "episomal circular dsDNA replicons.", [])
        self.assertEqual(v, "NEEDS_TIER2_UNCITED_CLAIM")

    def test_depth_quantitative_claim(self):
        v, _, _ = acs.triage_uncited_sentence(
            "Resolving true multi-allelic dosage requires high-throughput targeted "
            "amplicon sequencing at \u2265 10,000\u00d7 depth.", [])
        self.assertEqual(v, "NEEDS_TIER2_UNCITED_CLAIM")

    def test_requires_method_claim(self):
        v, _, _ = acs.triage_uncited_sentence(
            "Recovering non-transgenic edits through unselected culture requires "
            "substantial screening infrastructure.", [])
        self.assertEqual(v, "NEEDS_TIER2_UNCITED_CLAIM")

    def test_cross_reference_stays_structural(self):
        v, _, _ = acs.triage_uncited_sentence("See Supplementary Table S2 for details.", [])
        self.assertEqual(v, "STRUCTURAL_LOW_RISK")

    def test_narrative_bridge_stays_structural(self):
        v, _, _ = acs.triage_uncited_sentence(
            "Bridging laboratory repair kinetics to global field governance, "
            "we map fourteen frameworks.", [])
        self.assertEqual(v, "STRUCTURAL_LOW_RISK")


if __name__ == "__main__":
    unittest.main()
