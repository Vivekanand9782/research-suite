"""Unit tests for incremental SQLite FTS5 passage indexing and auto-sync (Milestone 1)."""

import os
import sqlite3
import time
from pathlib import Path

import pytest
from research_retrieval import FullTextSearch, RAW_PASSAGE_INDEX_VERSION


pytestmark = pytest.mark.usefixtures("requires_passage_sqlite")


def _setup_corpus(tmp_path: Path) -> tuple[FullTextSearch, Path, Path]:
    """Create a test wiki and raw papers folder with initial test files."""
    wiki = tmp_path / "wiki"
    (wiki / "sources").mkdir(parents=True)
    raw_dir = tmp_path / "raw" / "papers" / "sample"
    raw_dir.mkdir(parents=True)

    (wiki / "sources" / "paper_a.md").write_text(
        "# Paper A\n\n## Abstract Summary\nInitial summary for paper A.\n",
        encoding="utf-8",
    )
    paper_a = raw_dir / "paper_a.md"
    paper_a.write_text(
        "# Paper A: Genetic Discovery\n\n## Results\n"
        "TaMFT gene expression controls wheat seed dormancy phenotypes.\n\n"
        "## Methods\nCRISPR editing in wheat embryos.\n",
        encoding="utf-8",
    )

    search = FullTextSearch(str(wiki))
    search.build_index()
    return search, wiki, raw_dir


class TestIncrementalIndexingSchema:
    def test_schema_version_4_structure(self, tmp_path):
        search, _, _ = _setup_corpus(tmp_path)
        conn, _ = search._ensure_raw_passage_index()
        assert conn is not None

        # Check metadata
        meta = dict(conn.execute("SELECT key, value FROM metadata").fetchall())
        assert meta.get("version") == str(RAW_PASSAGE_INDEX_VERSION)
        assert meta.get("version") == "4"
        assert "signature" in meta

        # Check raw_documents columns
        doc_cols = [r[1] for r in conn.execute("PRAGMA table_info(raw_documents)").fetchall()]
        assert set(doc_cols) == {
            "path",
            "title",
            "size",
            "mtime_ns",
            "extraction_status",
            "extraction_pdf_path",
            "extraction_flagged_pages",
            "extraction_flag_reasons",
        }

        # Check passages columns and indices
        passage_cols = [r[1] for r in conn.execute("PRAGMA table_info(passages)").fetchall()]
        assert set(passage_cols) == {
            "id",
            "path",
            "section",
            "line_start",
            "line_end",
            "text",
            "pdf_page",
            "fidelity_flag",
            "fidelity_reason",
        }

        indices = [r[1] for r in conn.execute("PRAGMA index_list(passages)").fetchall()]
        assert "idx_passages_path" in indices
        assert "idx_passages_fidelity" in indices

        # Check passage_fts multi-column virtual table
        fts_cols = [r[1] for r in conn.execute("PRAGMA table_info(passage_fts)").fetchall()]
        assert "title" in fts_cols
        assert "section" in fts_cols
        assert "body" in fts_cols


class TestIncrementalAddModifyDelete:
    def test_incremental_add_paper(self, tmp_path):
        search, _, raw_dir = _setup_corpus(tmp_path)

        # 1. Add new paper with a unique token
        new_paper = raw_dir / "new_paper.md"
        new_paper.write_text(
            "# Novel Discovery\n\n## Results\n"
            "XyloseIsomeraseNovelAllele confers high efficiency transformation.\n",
            encoding="utf-8",
        )

        start_time = time.perf_counter()
        conn, paths = search._ensure_raw_passage_index()
        elapsed = time.perf_counter() - start_time

        assert elapsed < 1.5, f"Sync took too long: {elapsed:.3f}s"
        assert conn is not None

        # 2. Verify new passage is immediately searchable
        results = search.search("XyloseIsomeraseNovelAllele", mode="evidence", doc_type="paper")
        assert len(results) >= 1
        assert "XyloseIsomeraseNovelAllele" in results[0].snippet or "xyloseisomerasenovelallel" in results[0].snippet.lower()
        assert results[0].source_path == "raw/papers/sample/new_paper.md"
        assert search.last_search_report["raw_index_used"] is True

    def test_incremental_modify_paper(self, tmp_path):
        search, _, raw_dir = _setup_corpus(tmp_path)

        new_paper = raw_dir / "mutable_paper.md"
        new_paper.write_text(
            "# Mutable Paper\n\n## Results\n"
            "InitialAlleleToken active in target lines.\n",
            encoding="utf-8",
        )
        search._ensure_raw_passage_index()
        assert len(search.search("InitialAlleleToken", mode="evidence", doc_type="paper")) == 1

        # Modify file: replace token and change mtime
        st = new_paper.stat()
        new_paper.write_text(
            "# Mutable Paper\n\n## Results\n"
            "UpdatedVariantMarker replaces the previous allele.\n",
            encoding="utf-8",
        )
        os.utime(new_paper, ns=(st.st_atime_ns, st.st_mtime_ns + 100_000_000))

        search._ensure_raw_passage_index()

        # Old token must return 0 results; new token must return 1 result
        assert search.search("InitialAlleleToken", mode="evidence", doc_type="paper") == []
        updated_hits = search.search("UpdatedVariantMarker", mode="evidence", doc_type="paper")
        assert len(updated_hits) == 1
        assert updated_hits[0].source_path == "raw/papers/sample/mutable_paper.md"

        # Check no duplicate document records
        conn, _ = search._ensure_raw_passage_index()
        doc_count = conn.execute(
            "SELECT count(*) FROM raw_documents WHERE path = 'raw/papers/sample/mutable_paper.md'"
        ).fetchone()[0]
        assert doc_count == 1

    def test_incremental_delete_paper(self, tmp_path):
        search, _, raw_dir = _setup_corpus(tmp_path)

        new_paper = raw_dir / "ephemeral_paper.md"
        new_paper.write_text(
            "# Ephemeral Paper\n\n## Results\n"
            "EphemeralGeneMarker detected.\n",
            encoding="utf-8",
        )
        search._ensure_raw_passage_index()
        assert len(search.search("EphemeralGeneMarker", mode="evidence", doc_type="paper")) == 1

        # Delete file
        new_paper.unlink()
        search._ensure_raw_passage_index()

        assert search.search("EphemeralGeneMarker", mode="evidence", doc_type="paper") == []

        conn, _ = search._ensure_raw_passage_index()
        rel_path = "raw/papers/sample/ephemeral_paper.md"
        assert conn.execute("SELECT count(*) FROM raw_documents WHERE path = ?", (rel_path,)).fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM passages WHERE path = ?", (rel_path,)).fetchone()[0] == 0


class TestSchemaMigrationAndIntegrity:
    @pytest.mark.parametrize("old_version", ["2", "3"])
    def test_outdated_schema_triggers_rebuild(self, tmp_path, old_version):
        search, _, _ = _setup_corpus(tmp_path)
        conn, _ = search._ensure_raw_passage_index()

        # Simulate older schema version (v2 or legacy v3)
        conn.execute("UPDATE metadata SET value = ? WHERE key = 'version'", (old_version,))
        conn.commit()
        search._close_raw_index()

        # Next sync must detect version mismatch and rebuild to v4
        new_conn, _ = search._ensure_raw_passage_index()
        assert new_conn is not None
        version = new_conn.execute("SELECT value FROM metadata WHERE key = 'version'").fetchone()[0]
        assert version == "4"

    def test_excluded_paths_are_skipped(self, tmp_path):
        search, _, raw_dir = _setup_corpus(tmp_path)

        attic_dir = raw_dir / ".attic"
        attic_dir.mkdir(parents=True)
        (attic_dir / "old_draft.md").write_text(
            "# Attic Draft\n\n## Results\nAtticUniqueDraftToken in storage.\n",
            encoding="utf-8",
        )

        preagent_file = raw_dir / "notes.pre-agent.md"
        preagent_file.write_text(
            "# Pre-agent\n\n## Results\nPreAgentSecretToken in storage.\n",
            encoding="utf-8",
        )

        search._ensure_raw_passage_index()
        assert search.search("AtticUniqueDraftToken", mode="evidence", doc_type="paper") == []
        assert search.search("PreAgentSecretToken", mode="evidence", doc_type="paper") == []

    def test_reference_sections_excluded_from_indexing(self, tmp_path):
        search, _, raw_dir = _setup_corpus(tmp_path)

        ref_paper = raw_dir / "ref_paper.md"
        ref_paper.write_text(
            "# Reference Test\n\n## Results\nValidTargetGene was characterized.\n\n"
            "## References\n1. Smith et al. IsolatedBibliographyCitationToken (2021) Nature 10.1038/s41586-021-00000-0\n"
            "2. Jones et al. (2022) Science 10.1126/science.1234567\n",
            encoding="utf-8",
        )
        search._ensure_raw_passage_index()

        # Valid content in Results is indexed
        assert len(search.search("ValidTargetGene", mode="evidence", doc_type="paper")) == 1

        # Pure citation tokens from bibliography are excluded
        assert search.search("IsolatedBibliographyCitationToken", mode="evidence", doc_type="paper") == []

    def test_citation_frontmatter_does_not_drop_opening_passage_and_populates_metadata(self, tmp_path):
        search, _, raw_dir = _setup_corpus(tmp_path)

        cited_paper = raw_dir / "smanski_2014_nif.md"
        cited_paper.write_text(
            "---\n"
            'title: "Functional optimization of gene clusters"\n'
            'authors: "Smanski, Michael J.; Voigt, Christopher A."\n'
            "year: 2014\n"
            'journal: "Nature Biotechnology"\n'
            'doi: "10.1038/nbt.3063"\n'
            'citation: "(Smanski & Voigt, 2014)"\n'
            'citation_narrative: "Smanski and Voigt (2014)"\n'
            'reference: "Smanski, M. J., & Voigt, C. A. (2014). Functional optimization of gene clusters. Nature Biotechnology, 32(12), 1241-1249. https://doi.org/10.1038/nbt.3063"\n'
            'citation_style: "apa"\n'
            'citation_source: "Zotero (translator)"\n'
            "---\n\n"
            "CombinatorialNifClusterOpeningToken was assayed directly in the opening paragraph without a heading.\n",
            encoding="utf-8",
        )
        search._ensure_raw_passage_index()

        # Opening body paragraph must remain searchable despite two DOIs in YAML frontmatter
        hits = search.search("CombinatorialNifClusterOpeningToken", mode="evidence", doc_type="paper")
        assert len(hits) == 1
        assert hits[0].line_start == 14

        # paper_metadata must be populated automatically from frontmatter
        conn = sqlite3.connect(search._raw_index_path)
        row = conn.execute(
            "SELECT slug, title, first_author, year, journal, doi, doi_verified, source_method "
            "FROM paper_metadata WHERE slug = 'smanski_2014_nif'"
        ).fetchone()
        conn.close()
        assert row == (
            "smanski_2014_nif",
            "Functional optimization of gene clusters",
            "Smanski",
            2014,
            "Nature Biotechnology",
            "10.1038/nbt.3063",
            1,
            "frontmatter",
        )

    def test_rag_engine_surfaces_saved_frontmatter_citation_and_reference(self, tmp_path, monkeypatch):
        from rag_engine import RAGEngine, audit_and_sanitize_dois
        from paper_catalog import PaperMetadata

        search, wiki_dir, raw_dir = _setup_corpus(tmp_path)
        paper_path = raw_dir / "dong_2021_shr_scr.md"
        saved_ref = (
            "Dong, W., Zhu, Y., Chang, H., Wang, C., Yang, J., Shi, J., Gao, J., Yang, W., "
            "Lan, L., Wang, Y., Zhang, X., Dai, H., Miao, Y., Xu, L., He, Z., Song, C., "
            "Wu, S., Wang, D., Yu, N., & Wang, E. (2021). An SHR-SCR module specifies legume "
            "cortical cell fate to enable nodulation. Nature, 589(7843), 586-590. "
            "https://doi.org/10.1038/s41586-020-3016-z"
        )
        paper_path.write_text(
            "---\n"
            'title: "An SHR-SCR module specifies legume cortical cell fate to enable nodulation"\n'
            'authors: "Dong, Wentao; Wang, Ertao"\n'
            "year: 2021\n"
            'journal: "Nature"\n'
            'doi: "10.1038/s41586-020-3016-z"\n'
            'citation: "(Dong et al., 2021)"\n'
            'citation_narrative: "Dong et al. (2021)"\n'
            f'reference: "{saved_ref}"\n'
            'citation_style: "apa"\n'
            'citation_source: "Zotero (translator)"\n'
            "---\n\n"
            "## Results\n\n"
            "UniqueShrScrCorticalFateMarker activates legume cortical cell division for nodulation.\n",
            encoding="utf-8",
        )
        search._ensure_raw_passage_index()

        engine = RAGEngine(
            wiki_folder=wiki_dir,
            raw_index_path=search._raw_index_path,
        )
        monkeypatch.setattr("rag_engine.CorpusIdentityGate", None)
        hits, _intent, _ms = engine.retrieve("UniqueShrScrCorticalFateMarker", top_k=5)
        assert len(hits) == 1
        assert hits[0]["citation"] == "(Dong et al., 2021)"
        assert hits[0]["reference"] == saved_ref
        assert hits[0]["doi"] == "10.1038/s41586-020-3016-z"

        # audit_and_sanitize_dois must use the saved frontmatter reference offline
        fake_meta = PaperMetadata(
            slug="dong_2021_shr_scr",
            path=str(paper_path),
            title="An SHR-SCR module specifies legume cortical cell fate to enable nodulation",
            first_author="Dong",
            authors="Dong, Wentao; Wang, Ertao",
            year=2021,
            journal="Nature",
            doi="10.1038/s41586-020-3016-z",
            doi_verified=True,
            source_method="frontmatter",
        )
        monkeypatch.setattr("rag_engine.catalog.get_metadata", lambda key: fake_meta if key == "dong_2021_shr_scr" else None)
        monkeypatch.setattr("urllib.request.urlopen", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not hit network")))
        sanitized, _dois, _sanitized = audit_and_sanitize_dois(
            "SHR-SCR enables cortical cell division (Dong et al., 2021)[[dong_2021_shr_scr]].",
            hits,
        )
        assert f"{saved_ref} [[dong_2021_shr_scr]]" in sanitized
