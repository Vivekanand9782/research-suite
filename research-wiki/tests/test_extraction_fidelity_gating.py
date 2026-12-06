"""Downstream extraction-fidelity gating tests across retrieval, agent, RAG, CLI, and citation auditing."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import query as rag_query_cli  # noqa: E402
import rag_engine  # noqa: E402
import research_retrieval  # noqa: E402
from corpus_identity_gate import CorpusIdentityGate  # noqa: E402
from gemma_retrieval import GemmaRetriever  # noqa: E402
from research_agent import agent, verifier, wiki_tools  # noqa: E402
from research_retrieval import FullTextSearch, RAW_PASSAGE_INDEX_VERSION  # noqa: E402
from scripts import audit_cited_sentences  # noqa: E402


@pytest.fixture
def isolated_fidelity_corpus(tmp_path, monkeypatch):
    """Create an isolated wiki + raw corpus containing clean, partial, and unresolved papers."""
    wiki = tmp_path / "wiki"
    (wiki / "sources" / "uncategorized").mkdir(parents=True)
    raw_dir = tmp_path / "raw" / "papers" / "uncategorized"
    raw_dir.mkdir(parents=True)

    # 1. Clean paper
    (raw_dir / "smith_2024_clean_study.md").write_text(
        "---\n"
        'title: "Clean Nitrogenase Study"\n'
        'authors: "Smith, A."\n'
        "year: 2024\n"
        'doi: "10.1000/clean2024"\n'
        'extraction_status: "clean"\n'
        'extraction_pdf_path: "/tmp/smith_2024.pdf"\n'
        "---\n\n"
        "<!-- pdf_page: 1 status=clean -->\n\n"
        "# Clean Nitrogenase Study\n\n"
        "## Results\n\n"
        "AlphaCleanToken nitrogenase activity reached 480 nmol per hour in wild-type roots.\n",
        encoding="utf-8",
    )
    (wiki / "sources" / "uncategorized" / "smith_2024_clean_study.md").write_text(
        "---\n"
        "tags: [nitrogenase]\n"
        "type: source\n"
        "date_created: 2026-12-06\n"
        "date_updated: 2026-12-06\n"
        "source_count: 1\n"
        'extraction_status: "clean"\n'
        "---\n\n"
        "## Title & Metadata\nClean Nitrogenase Study\n\n"
        "## Abstract Summary\nAlphaCleanToken summary in roots.\n",
        encoding="utf-8",
    )

    # 2. Partial paper: clean page 1, low_fidelity page 2, unresolved page 3
    (raw_dir / "jones_2023_partial_study.md").write_text(
        "---\n"
        'title: "Partial Scanned Study"\n'
        'authors: "Jones, B."\n'
        "year: 2023\n"
        'doi: "10.1000/partial2023"\n'
        'citation: "(Jones et al., 2023)"\n'
        'extraction_status: "partial"\n'
        'extraction_pdf_path: "/pdfs/jones_2023.pdf"\n'
        "extraction_flagged_pages: [2, 3]\n"
        'extraction_flag_reasons: "p.2:ocr_low_fidelity; p.3:image_only_low_text"\n'
        "---\n\n"
        "<!-- pdf_page: 1 status=clean -->\n\n"
        "# Partial Scanned Study\n\n"
        "## Clean Findings\n\n"
        "PartialCleanFact TaMFT expression regulates seed dormancy in wheat cultivars.\n\n"
        "<!-- pdf_page: 2 status=low_fidelity reason=ocr_low_fidelity -->\n\n"
        "## Degraded OCR Section\n\n"
        "PartialLowFidelityFact garbled OCR table asserted 999 fold yield boost in barley.\n\n"
        "<!-- pdf_page: 3 status=unresolved reason=image_only_low_text -->\n\n"
        "UnresolvedGhostToken phantom OCR text that must never be indexed.\n",
        encoding="utf-8",
    )
    (wiki / "sources" / "uncategorized" / "jones_2023_partial_study.md").write_text(
        "---\n"
        "tags: [seed-dormancy]\n"
        "type: source\n"
        "date_created: 2026-12-06\n"
        "date_updated: 2026-12-06\n"
        "source_count: 1\n"
        'extraction_status: "partial"\n'
        'extraction_pdf_path: "/pdfs/jones_2023.pdf"\n'
        "extraction_flagged_pages: [2, 3]\n"
        'extraction_flag_reasons: "p.2:ocr_low_fidelity; p.3:image_only_low_text"\n'
        "---\n\n"
        "## Title & Metadata\nPartial Scanned Study\n\n"
        "## Abstract Summary\nPartialCleanFact TaMFT seed dormancy summary.\n",
        encoding="utf-8",
    )

    # 3. Document-level unresolved paper
    (raw_dir / "legacy_1982_unresolved.md").write_text(
        "---\n"
        'title: "Legacy Scanned Paper"\n'
        'extraction_status: "unresolved"\n'
        'extraction_pdf_path: "/pdfs/legacy_1982.pdf"\n'
        "extraction_flagged_pages: [1]\n"
        'extraction_flag_reasons: "p.1:scanned_or_invisible_ocr_layer"\n'
        "---\n\n"
        "<!-- pdf_page: 1 status=unresolved reason=scanned_or_invisible_ocr_layer -->\n\n"
        "LegacyUnresolvedToken corrupted 3 Tr OCR content.\n",
        encoding="utf-8",
    )
    (wiki / "sources" / "uncategorized" / "legacy_1982_unresolved.md").write_text(
        "---\n"
        "tags: [legacy]\n"
        "type: source\n"
        "date_created: 2026-12-06\n"
        "date_updated: 2026-12-06\n"
        "source_count: 1\n"
        'extraction_status: "unresolved"\n'
        "---\n\n"
        "## Title & Metadata\nLegacy Scanned Paper\n\n"
        "## Abstract Summary\nLegacyUnresolvedToken summary.\n",
        encoding="utf-8",
    )

    # Corpus manifest with a PDF-only unresolved entry as well
    (tmp_path / "raw" / "extraction_fidelity_manifest.json").write_text(
        json.dumps(
            {
                "papers": {
                    "only_scanned_1980": {
                        "paper_id": "only_scanned_1980",
                        "pdf_path": "/pdfs/only_scanned_1980.pdf",
                        "raw_path": "",
                        "extraction_status": "unresolved",
                        "total_pages": 5,
                        "flagged_pages": [{"page": p, "status": "unresolved", "reason": "scanned_or_invisible_ocr_layer"} for p in range(1, 6)],
                    }
                }
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("CORPUS_IDENTITY_POLICY", "off")
    CorpusIdentityGate.reset()
    monkeypatch.setattr(rag_engine, "WIKI_DIR", wiki)
    monkeypatch.setattr(agent, "HERE", tmp_path)
    monkeypatch.setattr(wiki_tools, "WIKI_DIR", wiki)
    research_retrieval._MANIFEST_CACHE.clear()

    yield tmp_path, wiki, raw_dir

    CorpusIdentityGate.reset()


@pytest.mark.usefixtures("requires_passage_sqlite")
def test_raw_passage_index_version_4_and_split_passages_behavior(isolated_fidelity_corpus):
    assert RAW_PASSAGE_INDEX_VERSION == 4
    tmp_path, wiki, raw_dir = isolated_fidelity_corpus

    fts = FullTextSearch(str(wiki))
    fts.build_index()

    partial_md = (raw_dir / "jones_2023_partial_study.md").read_text(encoding="utf-8")
    passages = fts._split_passages(partial_md)
    assert len(passages) >= 3
    for p in passages:
        assert "<!-- pdf_page:" not in p.text

    clean_p = next(p for p in passages if "PartialCleanFact" in p.text)
    low_p = next(p for p in passages if "PartialLowFidelityFact" in p.text)
    unres_p = next(p for p in passages if "UnresolvedGhostToken" in p.text)

    assert clean_p.pdf_page == 1 and clean_p.fidelity_flag == ""
    assert low_p.pdf_page == 2 and low_p.fidelity_flag == "low_fidelity"
    assert low_p.fidelity_reason == "ocr_low_fidelity"
    assert unres_p.pdf_page == 3 and unres_p.fidelity_flag == "unresolved"

    # Verify line_start points accurately to the real content line in raw markdown
    raw_lines = partial_md.splitlines()
    assert "PartialCleanFact" in "\n".join(raw_lines[clean_p.line_start - 1 : clean_p.line_end])

    # Verify SQLite v4 schema skips indexing unresolved passages in passages & passage_fts
    conn = sqlite3.connect(str(tmp_path / "raw" / "raw_passage_index.sqlite3"))
    conn.row_factory = sqlite3.Row
    try:
        assert conn.execute("SELECT value FROM metadata WHERE key='version'").fetchone()[0] == "4"
        doc_row = conn.execute(
            "SELECT extraction_status, extraction_pdf_path, extraction_flagged_pages FROM raw_documents WHERE path LIKE '%jones_2023%'"
        ).fetchone()
        assert doc_row["extraction_status"] == "partial"
        assert doc_row["extraction_pdf_path"] == "/pdfs/jones_2023.pdf"
        assert "2" in doc_row["extraction_flagged_pages"]

        unres_rows = conn.execute(
            "SELECT * FROM passages WHERE text LIKE '%UnresolvedGhostToken%' OR text LIKE '%LegacyUnresolvedToken%'"
        ).fetchall()
        assert unres_rows == []
        fts_ghost = conn.execute(
            "SELECT rowid FROM passage_fts WHERE passage_fts MATCH '\"unresolvedghosttoken\"'"
        ).fetchall()
        assert fts_ghost == []
    finally:
        conn.close()
        fts._close_raw_index()


@pytest.mark.usefixtures("requires_passage_sqlite")
def test_full_text_search_policy_strict_vs_annotate_and_wiki_tools_agent(isolated_fidelity_corpus, monkeypatch):
    tmp_path, wiki, _ = isolated_fidelity_corpus
    fts = FullTextSearch(str(wiki))
    fts.build_index()
    monkeypatch.setattr(wiki_tools, "_SEARCH", fts)

    # Strict mode (default)
    monkeypatch.setenv("RESEARCH_WIKI_EXTRACTION_FIDELITY_POLICY", "strict")
    assert fts.search("UnresolvedGhostToken", mode="evidence") == []
    assert fts.search("LegacyUnresolvedToken", mode="evidence") == []
    assert fts.search("PartialLowFidelityFact", mode="evidence") == []

    clean_hits = fts.search("PartialCleanFact", mode="evidence")
    assert len(clean_hits) == 1
    assert "extraction_partial" in clean_hits[0].quality_flags
    assert clean_hits[0].extraction_status == "partial"
    assert clean_hits[0].extraction_pdf_path == "/pdfs/jones_2023.pdf"
    assert clean_hits[0].extraction_flagged_pages == [2, 3]
    assert "PARTIAL EXTRACTION" in clean_hits[0].extraction_warning
    assert "<!-- pdf_page:" not in clean_hits[0].snippet

    # wiki_search forwards quality_flags and extraction metadata
    wt_hits = wiki_tools.wiki_search("PartialCleanFact", mode="evidence")
    assert len(wt_hits) == 1
    assert "extraction_partial" in wt_hits[0]["quality_flags"]
    assert wt_hits[0]["extraction_flagged_pages"] == [2, 3]
    assert "PARTIAL EXTRACTION" in wt_hits[0]["extraction_warning"]

    # agent deterministic listing surfaces flags & warning
    listing = agent._deterministic_hit_list("PartialCleanFact", mode="evidence")
    assert "flags=extraction_partial" in listing
    assert "warning: PARTIAL EXTRACTION" in listing

    # Annotate mode keeps low_fidelity with quality_flags + warning + demoted quality, while still dropping unresolved
    monkeypatch.setenv("RESEARCH_WIKI_EXTRACTION_FIDELITY_POLICY", "annotate")
    assert fts.search("UnresolvedGhostToken", mode="evidence") == []
    assert fts.search("LegacyUnresolvedToken", mode="evidence") == []

    low_hits = fts.search("PartialLowFidelityFact", mode="evidence")
    assert len(low_hits) == 1
    assert "extraction_low_fidelity" in low_hits[0].quality_flags
    assert "extraction_partial" in low_hits[0].quality_flags
    assert low_hits[0].evidence_quality <= 0.35
    assert "LOW EXTRACTION FIDELITY" in low_hits[0].extraction_warning
    assert low_hits[0].pdf_page == 2

    # Hybrid mode also respects policy & surfaces quality_flags
    assert fts.search("LegacyUnresolvedToken", mode="hybrid") == []
    fts._close_raw_index()


def test_research_agent_verifier_blocks_unresolved_and_strict_low_fidelity_chunks(monkeypatch):
    monkeypatch.setenv("RESEARCH_WIKI_EXTRACTION_FIDELITY_POLICY", "strict")
    claim = "Seed dormancy in wheat is governed by TaMFT alleles."
    retrieved = {"raw/papers/uncategorized/jones_2023_partial_study.md"}

    # Chunk marked unresolved -> stripped completely -> evidence_empty=True -> ok=False
    unres_chunk = (
        "<!-- pdf_page: 3 status=unresolved reason=image_only_low_text -->\n"
        f"{claim}"
    )
    rep_unres = verifier.verify_answer(
        f"{claim}\n\nReferences:\n- raw/papers/uncategorized/jones_2023_partial_study.md",
        [unres_chunk],
        retrieved,
        path_exists=lambda _: True,
    )
    assert rep_unres.evidence_empty is True
    assert rep_unres.ok is False

    # Chunk marked low_fidelity -> blocked under strict policy
    low_chunk = (
        "<!-- pdf_page: 2 status=low_fidelity reason=ocr_low_fidelity -->\n"
        f"{claim}"
    )
    rep_low = verifier.verify_answer(
        f"{claim}\n\nReferences:\n- raw/papers/uncategorized/jones_2023_partial_study.md",
        [low_chunk],
        retrieved,
        path_exists=lambda _: True,
    )
    assert rep_low.evidence_empty is True
    assert rep_low.ok is False

    # Mixed chunk: page 1 clean + page 2 low_fidelity -> page 1 supports clean claim, page 2 claim fails
    mixed_chunk = (
        "<!-- pdf_page: 1 status=clean -->\n"
        "CleanPageFact TaMFT controls wheat dormancy.\n"
        "<!-- pdf_page: 2 status=low_fidelity reason=ocr_low_fidelity -->\n"
        "FlaggedOnlyFact barley yield jumped 999 fold.\n"
    )
    rep_ok = verifier.verify_answer(
        "CleanPageFact TaMFT controls wheat dormancy.\n\nReferences:\n- raw/papers/uncategorized/jones_2023_partial_study.md",
        [mixed_chunk],
        retrieved,
        path_exists=lambda _: True,
    )
    assert rep_ok.ok is True

    rep_blocked_p2 = verifier.verify_answer(
        "FlaggedOnlyFact barley yield jumped 999 fold.\n\nReferences:\n- raw/papers/uncategorized/jones_2023_partial_study.md",
        [mixed_chunk],
        retrieved,
        path_exists=lambda _: True,
    )
    assert rep_blocked_p2.ok is False


@pytest.mark.usefixtures("requires_passage_sqlite")
def test_rag_engine_retrieve_verify_and_backfill_enforce_fidelity(isolated_fidelity_corpus, monkeypatch):
    _, wiki, _ = isolated_fidelity_corpus
    engine = rag_engine.RAGEngine(wiki_folder=str(wiki))
    engine.search_engine.build_index()

    try:
        # Strict mode
        monkeypatch.setenv("RESEARCH_WIKI_EXTRACTION_FIDELITY_POLICY", "strict")
        hits_unres, _, _ = engine.retrieve("UnresolvedGhostToken", top_k=5)
        assert hits_unres == []
        hits_legacy, _, _ = engine.retrieve("LegacyUnresolvedToken", top_k=5)
        assert hits_legacy == []
        hits_low, _, _ = engine.retrieve("PartialLowFidelityFact", top_k=5)
        assert hits_low == []

        hits_clean_partial, _, _ = engine.retrieve("PartialCleanFact TaMFT seed dormancy", top_k=5)
        assert len(hits_clean_partial) == 1
        hit = hits_clean_partial[0]
        assert hit["extraction_status"] == "partial"
        assert hit["extraction_pdf_path"] == "/pdfs/jones_2023.pdf"
        assert hit["extraction_flagged_pages"] == [2, 3]
        assert "PARTIAL EXTRACTION" in hit["extraction_warning"]
        assert "<!-- pdf_page:" not in hit["snippet"]
        assert "<!-- pdf_page:" not in hit["full_context"]

        # verify_claim & backfill_citation reject low_fidelity even in annotate mode
        for policy in ("strict", "annotate"):
            monkeypatch.setenv("RESEARCH_WIKI_EXTRACTION_FIDELITY_POLICY", policy)
            ver_low = engine.verify_claim("PartialLowFidelityFact garbled OCR table asserted 999 fold yield boost in barley.")
            assert ver_low.verdict == "NOT_FOUND"
            bf_low = engine.backfill_citation("PartialLowFidelityFact garbled OCR table asserted 999 fold yield boost")
            assert bf_low.markdown_citation == ""

        # Clean passage on partial paper verifies and backfills WITH extraction warning attached
        monkeypatch.setenv("RESEARCH_WIKI_EXTRACTION_FIDELITY_POLICY", "strict")
        ver_clean = engine.verify_claim("PartialCleanFact TaMFT expression regulates seed dormancy in wheat cultivars.")
        assert ver_clean.verdict == "SUPPORTED"
        assert "PARTIAL EXTRACTION" in ver_clean.extraction_warning
        assert ver_clean.extraction_pdf_path == "/pdfs/jones_2023.pdf"
        assert ver_clean.extraction_flagged_pages == [2, 3]

        bf_clean = engine.backfill_citation("PartialCleanFact TaMFT expression regulates seed dormancy in wheat cultivars")
        assert "(Jones et al., 2023)[[jones_2023_partial_study]]" == bf_clean.markdown_citation
        assert "PARTIAL EXTRACTION" in bf_clean.extraction_warning

        # Annotate mode surfaces low_fidelity in retrieve() with warning + demotion
        monkeypatch.setenv("RESEARCH_WIKI_EXTRACTION_FIDELITY_POLICY", "annotate")
        hits_ann, _, _ = engine.retrieve("PartialLowFidelityFact", top_k=5)
        assert len(hits_ann) == 1
        assert hits_ann[0]["fidelity_flag"] == "low_fidelity"
        assert hits_ann[0]["pdf_page"] == 2
        assert "LOW EXTRACTION FIDELITY" in hits_ann[0]["extraction_warning"]
        assert hits_ann[0]["evidence_quality"] <= 0.35
    finally:
        engine.close()


def test_gemma_retriever_excludes_unresolved_and_gates_low_fidelity(tmp_path, monkeypatch):
    class DeterministicWorker:
        info = {"model": "google/embeddinggemma-2", "revision": "test", "runtime": "test", "dtype": "f32", "dim": 768}

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def embed(self, texts):
            vecs = np.zeros((len(texts), 768), dtype="<f4")
            vecs[:, 0] = 1.0
            return vecs

    raw = sqlite3.connect(":memory:")
    raw.row_factory = sqlite3.Row
    raw.executescript(
        """
        CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT);
        INSERT INTO metadata VALUES ('signature', 'v4sig');
        CREATE TABLE raw_documents (
            path TEXT PRIMARY KEY, title TEXT, size INTEGER, mtime_ns INTEGER,
            extraction_status TEXT, extraction_pdf_path TEXT,
            extraction_flagged_pages TEXT, extraction_flag_reasons TEXT
        );
        CREATE TABLE passages (
            id INTEGER PRIMARY KEY, path TEXT, section TEXT,
            line_start INTEGER, line_end INTEGER, text TEXT,
            pdf_page INTEGER, fidelity_flag TEXT, fidelity_reason TEXT
        );
        INSERT INTO raw_documents VALUES (
            'raw/papers/clean.md', 'Clean Doc', 100, 1, 'clean', '/p/clean.pdf', '[]', ''
        );
        INSERT INTO raw_documents VALUES (
            'raw/papers/partial.md', 'Partial Doc', 100, 1, 'partial', '/p/partial.pdf', '[2]', 'p.2:ocr_low_fidelity'
        );
        INSERT INTO raw_documents VALUES (
            'raw/papers/unres.md', 'Unresolved Doc', 100, 1, 'unresolved', '/p/unres.pdf', '[1]', 'p.1:scanned'
        );
        INSERT INTO passages VALUES (
            1, 'raw/papers/clean.md', 'Results', 1, 3, 'Clean nitrogenase fixation finding.', 1, '', ''
        );
        INSERT INTO passages VALUES (
            2, 'raw/papers/partial.md', 'Results', 5, 8, 'Flagged low fidelity nitrogenase line.', 2, 'low_fidelity', 'ocr_low_fidelity'
        );
        INSERT INTO passages VALUES (
            3, 'raw/papers/unres.md', 'Results', 1, 2, 'Unresolved scanned OCR line.', 1, 'unresolved', 'scanned'
        );
        """
    )

    retriever = GemmaRetriever(raw, tmp_path / "gemma.sqlite3", DeterministicWorker)
    try:
        n_sources = retriever.build(lambda _: None)
        assert n_sources == 2  # unresolved row excluded from sources

        monkeypatch.setenv("RESEARCH_WIKI_EXTRACTION_FIDELITY_POLICY", "strict")
        strict_hits = retriever.rerank("nitrogenase", [])
        assert [h["paper"] for h in strict_hits] == ["clean"]

        monkeypatch.setenv("RESEARCH_WIKI_EXTRACTION_FIDELITY_POLICY", "annotate")
        ann_hits = retriever.rerank("nitrogenase", [])
        assert [h["paper"] for h in ann_hits] == ["clean", "partial"]
        assert "extraction_low_fidelity" in ann_hits[1]["quality_flags"]
        assert ann_hits[1]["evidence_quality"] <= 0.35
        assert ann_hits[1]["score"] < ann_hits[0]["score"]
    finally:
        raw.close()


def test_query_cli_drawer_save_and_verify_surface_extraction_warnings(tmp_path, capsys):
    hit = {
        "rank": 1,
        "path": "raw/papers/jones_2023.md",
        "lines": "10-15",
        "title": "Partial Study",
        "section": "Clean Findings",
        "score": 4.2,
        "doi": "10.1000/partial2023",
        "snippet": "TaMFT regulates dormancy.",
        "extraction_warning": "PARTIAL EXTRACTION: flagged pages [2, 3]; PDF: /pdfs/jones_2023.pdf",
        "extraction_pdf_path": "/pdfs/jones_2023.pdf",
        "extraction_flagged_pages": [2, 3],
    }

    rag_query_cli.print_evidence_drawer([hit])
    drawer_out = capsys.readouterr().out
    assert "Warning: PARTIAL EXTRACTION: flagged pages [2, 3]; PDF: /pdfs/jones_2023.pdf" in drawer_out

    save_md = tmp_path / "evidence.md"
    with patch("query.RAGEngine") as mock_cls:
        mock_cls.return_value.query.return_value = type(
            "Resp", (), {"hits": [hit], "retrieval_ms": 1.2, "intent": "general"}
        )()
        rc = rag_query_cli.main(["TaMFT", "--save", str(save_md)])
    assert rc == 0
    _ = capsys.readouterr()
    saved_text = save_md.read_text(encoding="utf-8")
    assert "**Extraction Warning:** PARTIAL EXTRACTION: flagged pages [2, 3]; PDF: /pdfs/jones_2023.pdf" in saved_text
    assert "**Source PDF:** `/pdfs/jones_2023.pdf`" in saved_text

    ver_res = rag_engine.ClaimVerificationResult(
        claim="TaMFT regulates dormancy.",
        verdict="SUPPORTED",
        confidence=0.95,
        reason="Direct evidence.",
        primary_source="Jones et al. (2023) [[jones_2023]]",
        path="raw/papers/jones_2023.md",
        section="Clean Findings",
        line_start=10,
        line_end=15,
        evidence_snippet="TaMFT regulates dormancy.",
        extraction_warning="PARTIAL EXTRACTION: flagged pages [2, 3]",
        extraction_pdf_path="/pdfs/jones_2023.pdf",
        extraction_flagged_pages=[2, 3],
        total_ms=1.0,
    )
    rag_query_cli.print_verification_report(ver_res)
    ver_out = capsys.readouterr().out
    assert "WARNING:          PARTIAL EXTRACTION: flagged pages [2, 3]" in ver_out


def test_audit_cited_sentences_ignores_flagged_and_unresolved_passages(tmp_path, monkeypatch):
    monkeypatch.setattr(audit_cited_sentences, "WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr(audit_cited_sentences, "RAW_DIR", tmp_path / "research-wiki" / "raw" / "papers")
    audit_cited_sentences._EVIDENCE_QUALITY_CACHE.clear()
    audit_cited_sentences._FILE_HEAD_CACHE.clear()
    research_retrieval._MANIFEST_CACHE.clear()

    raw_papers = tmp_path / "research-wiki" / "raw" / "papers"
    raw_papers.mkdir(parents=True)
    unres_file = raw_papers / "unres_paper.md"
    unres_file.write_text(
        "---\n"
        'extraction_status: "unresolved"\n'
        "---\n\n"
        + ("Substantive looking text exceeding threshold characters. " * 20),
        encoding="utf-8",
    )
    assert audit_cited_sentences.evidence_quality({"path": "raw/papers/unres_paper.md", "source_method": ""}) == "STUB"

    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE raw_documents (
            path TEXT PRIMARY KEY, title TEXT,
            extraction_status TEXT, extraction_pdf_path TEXT,
            extraction_flagged_pages TEXT, extraction_flag_reasons TEXT
        );
        CREATE TABLE passages (
            id INTEGER PRIMARY KEY, path TEXT, section TEXT,
            line_start INTEGER, line_end INTEGER, text TEXT,
            pdf_page INTEGER, fidelity_flag TEXT, fidelity_reason TEXT
        );
        INSERT INTO raw_documents VALUES (
            'raw/papers/partial.md', 'Partial', 'partial', '/p/partial.pdf', '[2]', 'p.2:ocr_low_fidelity'
        );
        INSERT INTO raw_documents VALUES (
            'raw/papers/unres.md', 'Unres', 'unresolved', '/p/unres.pdf', '[1]', 'p.1:scanned'
        );
        INSERT INTO passages VALUES (
            1, 'raw/papers/partial.md', 'Results', 5, 8,
            '<!-- pdf_page: 2 status=low_fidelity reason=ocr_low_fidelity --> Nitrogenase mutation doubled grain yield.',
            2, 'low_fidelity', 'ocr_low_fidelity'
        );
        INSERT INTO passages VALUES (
            2, 'raw/papers/unres.md', 'Results', 1, 3,
            'Nitrogenase mutation doubled grain yield.',
            1, 'unresolved', 'scanned'
        );
        """
    )
    try:
        for policy in ("strict", "annotate"):
            monkeypatch.setenv("RESEARCH_WIKI_EXTRACTION_FIDELITY_POLICY", policy)
            ov, path, _ = audit_cited_sentences.ground_sentence_in_paths(
                conn,
                "Nitrogenase mutation doubled grain yield.",
                ["raw/papers/partial.md", "raw/papers/unres.md"],
            )
            assert ov == 0 and path == ""

        # Clean passage verifies cleanly and strips residual markers
        conn.execute(
            "INSERT INTO passages VALUES (3, 'raw/papers/partial.md', 'Results', 1, 4, "
            "'<!-- pdf_page: 1 status=clean --> Nitrogenase mutation doubled grain yield in wheat.', 1, '', '')"
        )
        monkeypatch.setenv("RESEARCH_WIKI_EXTRACTION_FIDELITY_POLICY", "strict")
        ov_ok, path_ok, snippet_ok = audit_cited_sentences.ground_sentence_in_paths(
            conn,
            "Nitrogenase mutation doubled grain yield.",
            ["raw/papers/partial.md"],
        )
        assert ov_ok >= 4
        assert path_ok == "raw/papers/partial.md"
        assert "<!-- pdf_page:" not in snippet_ok
    finally:
        conn.close()


def test_process_single_pdf_and_prompts_enforce_unresolved_and_partial_fidelity(tmp_path, monkeypatch):
    import lint_wiki
    import pdf_extractor
    import prompts

    # Verify prompt builders render EXTRACTION FIDELITY WARNING when supplied
    warn = "Source PDF `/pdfs/partial.pdf` had extraction_status=partial (flagged pages: 2, 3; reasons: p.2-3:image_only_low_text)."
    main_prompt = prompts.build_main_prompt("Body text", extraction_warning=warn)
    stage_a_prompt = prompts.build_stage_a_prompt("Body text", extraction_warning=warn)
    assert "EXTRACTION FIDELITY WARNING:" in main_prompt
    assert "flagged pages: 2, 3" in main_prompt
    assert "EXTRACTION FIDELITY WARNING:" in stage_a_prompt
    assert "Limitations & Caveats" in stage_a_prompt

    class _NoopLogger:
        def __init__(self):
            self.current_paper = {}

        def start_paper(self, _path):
            self.current_paper = {}

        def finish_paper(self):
            return None

        def log_error(self, _msg):
            return None

    pdf_root = tmp_path / "data"
    raw_dir = tmp_path / "raw" / "papers"
    out_dir = tmp_path / "wiki" / "sources"
    pdf_root.mkdir(parents=True)
    raw_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    ext = pdf_extractor.ResearchPaperExtractor.__new__(pdf_extractor.ResearchPaperExtractor)
    ext.base_dir = tmp_path
    ext.pdf_folder = pdf_root
    ext.output_folder = out_dir
    ext.text_folder = raw_dir
    ext.logger = _NoopLogger()
    monkeypatch.setattr(ext, "populate_wiki_nodes", lambda *_a, **_kw: None)
    monkeypatch.setattr(ext, "update_wiki_indexes", lambda *_a, **_kw: None)
    monkeypatch.setattr(pdf_extractor, "_resolve_verified_metadata", lambda *_a, **_kw: (None, {}))
    monkeypatch.setattr(pdf_extractor, "_resolve_citation_bundle", lambda *_a, **_kw: None)
    monkeypatch.setattr(lint_wiki, "validate_source_page", lambda *_a, **_kw: [])

    # 1. Unresolved PDF: manifest marks unresolved -> skipped_low_fidelity & skipped_no_text, zero LLM calls
    unres_pdf = pdf_root / "scanned_1982.pdf"
    unres_pdf.write_bytes(b"%PDF-1.4\n")
    (tmp_path / "raw" / "extraction_fidelity_manifest.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "papers": {
                    "scanned_1982": {
                        "paper_id": "scanned_1982",
                        "pdf_path": str(unres_pdf),
                        "extraction_status": "unresolved",
                        "flagged_pages": [{"page": 1, "status": "unresolved", "reason": "scanned_or_invisible_ocr_layer"}],
                        "flag_reasons": "p.1:scanned_or_invisible_ocr_layer",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    llm_calls = []

    def fail_summary(*_a, **_kw):
        llm_calls.append("called")
        raise AssertionError("LLM summarization must not run on unresolved PDF")

    monkeypatch.setattr(ext, "_extract_raw_text", lambda *_a, **_kw: "")
    monkeypatch.setattr(ext, "_generate_and_validate_summary", fail_summary)
    res_unres = ext.process_single_pdf(unres_pdf, "uncategorized", skip_summary=False, skip_pageindex=True)
    assert res_unres["skipped_no_text"] is True
    assert res_unres["skipped_low_fidelity"] is True
    assert res_unres["extraction_status"] == "unresolved"
    assert llm_calls == []

    # 2. Partial PDF: warning forwarded to summary generator & fidelity metadata stamped onto wiki page
    partial_pdf = pdf_root / "partial_2025.pdf"
    partial_pdf.write_bytes(b"%PDF-1.4\n")
    partial_raw = (
        "---\n"
        'extraction_status: "partial"\n'
        f'extraction_pdf_path: {json.dumps(str(partial_pdf))}\n'
        "extraction_flagged_pages: [2, 3]\n"
        'extraction_flag_reasons: "p.2-3:image_only_low_text"\n'
        "---\n\n"
        "<!-- pdf_page: 1 status=clean -->\n\n"
        + ("Nitrogen fixation field results on digital page one. " * 6)
        + "\n\n<!-- pdf_page: 2 status=unresolved reason=image_only_low_text -->\n"
    )
    seen_warnings = []

    def ok_summary(full_text, pdf_name, extracted_doi=None, api_metadata=None, *, extraction_warning=""):
        seen_warnings.append(extraction_warning)
        return (
            "---\n"
            "tags: [nitrogenase]\n"
            "type: source\n"
            "date_created: 2026-12-06\n"
            "date_updated: 2026-12-06\n"
            "source_count: 1\n"
            "---\n\n"
            "## Title & Metadata\nPartial Study\n\n"
            "## Abstract Summary\nPage 1 findings.\n"
        )

    monkeypatch.setattr(ext, "_extract_raw_text", lambda *_a, **_kw: partial_raw)
    monkeypatch.setattr(ext, "_generate_and_validate_summary", ok_summary)
    res_partial = ext.process_single_pdf(partial_pdf, "uncategorized", skip_summary=False, skip_pageindex=True)
    assert len(seen_warnings) == 1
    assert "extraction_status=partial" in seen_warnings[0]
    assert "2, 3" in seen_warnings[0]
    assert str(partial_pdf) in seen_warnings[0]

    wiki_md = Path(res_partial["md_file"]).read_text(encoding="utf-8")
    assert 'extraction_status: "partial"' in wiki_md
    assert "extraction_flagged_pages: [2, 3]" in wiki_md
    assert 'extraction_flag_reasons: "p.2-3:image_only_low_text"' in wiki_md
