"""Unit tests for scripts/backfill_raw_dois.py matching guards (no network).

Guards against verified false-positive incidents: CIP front-matter matches
across unrelated textbooks, book-review DOIs on textbooks, and generic-title
matches without author evidence.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = ROOT.parent


def _import_backfill():
    spec = importlib.util.spec_from_file_location(
        "backfill_raw_dois", WORKSPACE_ROOT / "scripts" / "backfill_raw_dois.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses need a registered module
    spec.loader.exec_module(mod)
    return mod


BF = _import_backfill()


def test_front_matter_detection():
    assert BF.is_front_matter("Library of Congress Cataloging-In-Publication Data")
    assert BF.is_front_matter("Related titles from Woodhead's food science list")
    assert not BF.is_front_matter("Introduction to Plant Breeding")
    assert not BF.is_front_matter("Nitrogen Fixation by Rhizobacterial Nif Mechanism")


def test_candidate_usability():
    cip = BF.Candidate("10.1515/9780295800929-014", "Library of Congress Cataloging-In-Publication Data", 2011, [], "", "Crossref-backfill")
    assert not BF._cand_usable(cip, "Plant Breeding")
    fm = BF.Candidate("10.1533/9781855736399.frontmatter", "Related titles", 2003, [], "", "Crossref-backfill")
    assert not BF._cand_usable(fm, "Food preservation techniques")
    review = BF.Candidate("10.5580/246b", "Book Review: Principles of Gene Manipulation", 2006, [], "", "Crossref-backfill")
    assert not BF._cand_usable(review, "Principles of Gene Manipulation and Genomics")
    assert BF._cand_usable(review, "Review of Principles of Gene Manipulation")
    paper = BF.Candidate("10.1186/1471-2164-11-600", "Annotation and comparative analysis of the glycoside hydrolase genes", 2010, ["Tyler L"], "", "Crossref-backfill")
    assert BF._cand_usable(paper, "Annotation and comparative analysis")


def test_slug_author_tokens_and_agreement():
    toks = BF.slug_author_tokens("Isabel_Martinez-Argudo_2004_A_crucial_arginine")
    assert "martinez" in toks and "argudo" in toks
    assert BF.author_agrees("Isabel_Martinez-Argudo_2004_X", ["Martinez-Argudo I"])
    assert not BF.author_agrees("Briggs FN introduction to plant breeding", ["Priyadarshan P"])
    assert not BF.author_agrees("quantitative genetics", ["Kearsey M"])
    assert not BF.author_agrees("Some_2020_Title", [])


def test_builder_parsed():
    assert BF._builder_parsed("Junichi_MANO_2023_Whole-genome_Analysis_a477b8f690")
    assert BF._builder_parsed("unknown_2010_unknown")
    assert not BF._builder_parsed("Briggs FN introduction to plant breeding")
    assert not BF._builder_parsed("quantitative genetics")
