"""Unit tests verifying fixes for ponytail-audit findings.

Tests:
1. mcp_server._within_wiki path traversal & symlink prevention.
2. research_retrieval._build_raw_passage_index preserves paper_metadata across rebuilds.
3. rag_engine._get_db allows concurrent thread access without check_same_thread crash.
"""

from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path
import pytest

from mcp_server import _within_wiki
from research_retrieval import FullTextSearch
from rag_engine import RAGEngine


def test_mcp_server_within_wiki_symlink_safety(tmp_path: Path):
    """Verify _within_wiki detects and rejects symlinks pointing outside the wiki."""
    wiki_dir = tmp_path / "wiki"
    wiki_dir.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    secret_file = outside_dir / "secret.txt"
    secret_file.write_text("classified", encoding="utf-8")

    # Symlink inside wiki pointing outside
    leak_link = wiki_dir / "leak.txt"
    leak_link.symlink_to(secret_file)

    # Legitimate internal file
    legit_file = wiki_dir / "page.md"
    legit_file.write_text("# Hello", encoding="utf-8")

    assert _within_wiki(str(wiki_dir), str(legit_file)) is True
    assert _within_wiki(str(wiki_dir), str(leak_link)) is False
    assert _within_wiki(str(wiki_dir), str(wiki_dir / "../outside/secret.txt")) is False


@pytest.mark.usefixtures("requires_passage_sqlite")
def test_paper_metadata_preserved_on_index_rebuild(tmp_path: Path):
    """Verify paper_metadata table exists and rows survive an index rebuild."""
    search = FullTextSearch(wiki_folder=str(tmp_path / "wiki"))
    db_path = tmp_path / "raw_passage_index.sqlite3"
    search._raw_index_path = db_path

    # Create dummy raw file
    raw_dir = tmp_path / "raw" / "papers"
    raw_dir.mkdir(parents=True)
    paper = raw_dir / "test_paper_2026.md"
    paper.write_text("# Test Title\n\nSome body text here for testing.", encoding="utf-8")

    # First build
    search._build_raw_passage_index("sig1", [paper])

    # Ensure paper_metadata table exists
    with sqlite3.connect(str(db_path)) as conn:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        assert "paper_metadata" in tables

        # Insert a metadata record
        conn.execute(
            "INSERT INTO paper_metadata (slug, path, title, doi) VALUES (?, ?, ?, ?)",
            ("test_slug", "path/to/test", "Test Title", "10.1234/test.doi"),
        )
        conn.commit()

    # Rebuild index (simulating corpus update)
    paper2 = raw_dir / "test_paper_2.md"
    paper2.write_text("# Test Title 2\n\nMore body text.", encoding="utf-8")
    search._build_raw_passage_index("sig2", [paper, paper2])

    # Verify paper_metadata row survived the rebuild
    with sqlite3.connect(str(db_path)) as conn:
        row = conn.execute("SELECT slug, doi FROM paper_metadata WHERE slug = 'test_slug'").fetchone()
        assert row is not None
        assert row[0] == "test_slug"
        assert row[1] == "10.1234/test.doi"


@pytest.mark.usefixtures("requires_passage_sqlite")
def test_rag_engine_multi_thread_query(tmp_path: Path):
    """Verify RAGEngine read-only connection works across background threads."""
    engine = RAGEngine()
    errors = []

    def run_query():
        try:
            # Query the database from a separate thread
            db = engine._get_db()
            if db is not None:
                cur = db.cursor()
                cur.execute("SELECT count(*) FROM passages")
                _ = cur.fetchone()
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run_query) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(errors) == 0, f"Cross-thread query failed: {errors}"
