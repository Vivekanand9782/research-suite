"""Tests for pdftext_markdown.py (hybrid pdftext + recovered headings).

Covers the heading classifier against verified false-positive incidents
(decimal-led table rows, footnote lines, letterspaced figure fragments,
single-char figure labels, numbered reference items) plus an end-to-end
extraction over a generated PDF.
"""
from __future__ import annotations

import re

import fitz  # pymupdf: generate fixture PDFs only, not extraction
import pytest

import pdftext_markdown as h

BODY = 10.0  # body-text line height used across classifier tests


def test_numbered_sections():
    assert h.classify_heading("1. Introduction", BODY, BODY, False) == 2
    assert h.classify_heading("2.1. Plant materials", BODY, BODY, False) == 3
    assert h.classify_heading("3 Results", BODY, BODY, False) == 2


def test_known_sections():
    assert h.classify_heading("Abstract", BODY, BODY, False) == 2
    assert h.classify_heading("References", BODY, BODY, False) == 2
    assert h.classify_heading("LITERATURE CITED", BODY, BODY, False) == 2
    assert h.classify_heading("a b s t r a c t", BODY, BODY, False) == 2
    assert h.classify_heading("References and recommended reading",
                              BODY, BODY, False) == 2


def test_tall_and_caps():
    assert h.classify_heading("Some Title Here", 14.0, BODY, False) == 2
    assert h.classify_heading("Some Title Here", 14.0, BODY, True) == 1
    assert h.classify_heading("MATERIALS AND METHODS", BODY, BODY, False) == 2
    assert h.classify_heading("FIELD TRIAL DESIGN", BODY, BODY, False) == 3


def test_rejects_decimal_table_rows():
    assert h.classify_heading("0.033 mg/g. Durum cultivars showed",
                              BODY, BODY, False) is None
    assert h.classify_heading("12 plants were sampled per plot.",
                              BODY, BODY, False) is None


def test_rejects_footnotes_and_fragments():
    long_footnote = ("1 The strain referred to as Klebsiella was later "
                     "reclassified as Kosakonia")
    assert h.classify_heading(long_footnote, BODY, BODY, False) is None
    assert h.classify_heading("A I I I", 14.0, BODY, False) is None
    assert h.classify_heading("0", 14.0, BODY, False) is None
    body = ("Given the technical challenges of engineering plants for "
            "nitrogen fixation, an alternative approach was pursued")
    assert h.classify_heading(body, 14.0, BODY, False) is None


def test_references_cutoff():
    assert h.classify_heading("12. Smith J: Some paper title here",
                              BODY, BODY, False) == 2
    assert h.classify_heading("12. Smith J: Some paper title here",
                              BODY, BODY, False,
                              allow_numbered=False) is None


def test_strip_line_number():
    assert h.strip_line_number("32 Abstract") == "Abstract"
    assert h.strip_line_number("2.1. Plant materials") == "2.1. Plant materials"
    assert h.strip_line_number("2006 2007 2006") == "2006 2007 2006"


def _make_fixture_pdf(path):
    doc = fitz.open()
    page = doc.new_page()
    y = 72
    # Wide gaps between logical blocks mirror real papers (title, sections,
    # and references each group into their own pdftext blocks).
    page.insert_text((72, y), "Harnessing Nitrogen Fixation", fontsize=20)
    y += 48
    page.insert_text((72, y), "1. Introduction", fontsize=12)
    y += 24
    page.insert_text((72, y), "Nitrogen is an essential macronutrient for plant growth.",
                     fontsize=10)
    y += 48
    page.insert_text((72, y), "2.1. Plant materials", fontsize=12)
    y += 24
    page.insert_text((72, y), "Seeds were surface sterilized before sowing.", fontsize=10)
    y += 48
    page.insert_text((72, y), "References", fontsize=12)
    y += 24
    page.insert_text((72, y), "1. Borlaug NE: Nobel lecture, December 11, 1970.",
                     fontsize=9)
    doc.save(path)
    doc.close()


def test_extract_end_to_end(tmp_path):
    pytest.importorskip("pdftext")
    pdf = tmp_path / "fixture.pdf"
    _make_fixture_pdf(str(pdf))
    md, n = h.extract(pdf)
    assert n >= 4
    assert "Harnessing Nitrogen Fixation" in md
    # Title fused as first block line is still detected as a heading.
    assert re.search(r"(?m)^#+ Harnessing Nitrogen Fixation", md)
    assert "## 1. Introduction" in md
    assert "### 2.1. Plant materials" in md
    assert "## References" in md
    # Numbered reference item stays body text (references cutoff).
    assert "## 1. Borlaug" not in md
    assert "Borlaug NE" in md
    assert "surface sterilized" in md


def test_concurrent_extract_consistent(tmp_path):
    """pdfium is not thread-safe; the extractor must serialize internally.

    Regression test for the SIGABRT seen when the ingest pre-pass called
    extract() from a 12-thread pool: concurrent calls must all succeed
    with identical output.
    """
    pytest.importorskip("pdftext")
    from concurrent.futures import ThreadPoolExecutor

    pdf = tmp_path / "fixture.pdf"
    _make_fixture_pdf(str(pdf))
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: h.extract(pdf), range(4)))
    assert all(md == results[0][0] for md, _ in results)
    assert all(n == results[0][1] for _, n in results)


def _pages(blocks, page_no=0):
    """Build a minimal pdftext-style page from [(text, height)] blocks."""
    out = []
    y = 0.0
    for text, h in blocks:
        out.append({"lines": [{
            "bbox": [0, y, 100, y + h],
            "spans": [{"text": text}],
        }]})
        y += h + 12.0
    return [{"page": page_no, "blocks": out}]


def _body_filler(n=6, h=6.0):
    return [(f"Body paragraph line number {i} with enough words.", h)
            for i in range(n)]


def test_title_run_merges(monkeypatch):
    pages = _pages([
        ("Journal of Testing", 6.0),  # running head -> body (repeated below)
        ("Nitrogenase activity in wheat seedlings", 12.0),
        ("bearing para-nodules under assay", 11.0),
        ("inoculated with Azospirillum strains", 12.5),
        ("A. Author, B. Writer and C. Researcher", 6.0),
        *[(t, hh) for t, hh in _body_filler(12)],
    ])
    # Extra body-size lines pin down the body-height quartile.
    pages.append({"page": 1, "blocks": [
        {"lines": [{"bbox": [0, 0, 100, 6],
                    "spans": [{"text": "Journal of Testing"}]}]},
        {"lines": [{"bbox": [0, 12, 100, 18],
                    "spans": [{"text": "Journal of Testing"}]}]},
    ]})
    monkeypatch.setattr(h, "dictionary_output", lambda *a, **k: pages)
    md, n = h.extract("dummy.pdf")
    assert n == 1, md
    heads = [ln for ln in md.splitlines() if ln.startswith("# ")]
    assert len(heads) == 1, md
    assert heads[0].startswith("# Nitrogenase activity"), md
    assert "Azospirillum strains" in heads[0]


def test_title_run_without_max_splits(monkeypatch):
    # Tall run with no max-height line: each line classified separately.
    pages = _pages([
        ("Some Tall Standalone Line Here", 9.0),
        ("Another Tall Standalone Line", 9.0),
        *[(t, hh) for t, hh in _body_filler(12)],
        ("A Very Prominent Display Banner Title Words", 20.0),
    ])
    monkeypatch.setattr(h, "dictionary_output", lambda *a, **k: pages)
    md, n = h.extract("dummy.pdf")
    heads = [ln for ln in md.splitlines() if ln.startswith("#")]
    assert n == 3, md
    assert heads[0].startswith("## Some Tall"), md
    assert heads[1].startswith("## Another Tall"), md
    assert heads[2].startswith("## A Very Prominent"), md


def test_title_run_after_caps_label(monkeypatch):
    pages = _pages([
        ("REVIEW", 6.0),
        ("Competition, Nodule Occupancy, and", 12.0),
        ("Persistence of Inoculant Strains", 12.0),
        ("INTRODUCTION", 6.0),
        *[(t, hh) for t, hh in _body_filler(12)],
    ])
    monkeypatch.setattr(h, "dictionary_output", lambda *a, **k: pages)
    md, n = h.extract("dummy.pdf")
    assert "# Competition, Nodule Occupancy, and Persistence" in md, md


def test_convert_one_writes_file(tmp_path):
    pytest.importorskip("pdftext")
    pdf = tmp_path / "fixture.pdf"
    _make_fixture_pdf(str(pdf))
    out = tmp_path / "out" / "fixture.md"
    md = h.convert_one(pdf, out)
    assert out.read_text(encoding="utf-8") == md
    assert len(md) > 100
