import sqlite3

import pytest

from query import main as query_main
from research_agent.agent import main as agent_main
from research_retrieval import FullTextSearch, UnsupportedSQLiteVersion, require_passage_sqlite
from search import main as search_main


def _set_sqlite_version(monkeypatch, version):
    monkeypatch.setattr(sqlite3, "sqlite_version_info", version)
    monkeypatch.setattr(sqlite3, "sqlite_version", ".".join(map(str, version)))


@pytest.mark.parametrize("version", [(3, 37, 2), (3, 42, 99)])
def test_search_rejects_older_sqlite_before_creating_the_index(monkeypatch, tmp_path, version):
    _set_sqlite_version(monkeypatch, version)

    with pytest.raises(UnsupportedSQLiteVersion, match=r"requires SQLite 3\.43\.0 or newer") as error:
        FullTextSearch(str(tmp_path / "wiki"))
    assert f"Python is using SQLite {sqlite3.sqlite_version}" in str(error.value)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("version", [(3, 43, 0), (3, 100, 0)])
def test_minimum_and_newer_sqlite_are_accepted(monkeypatch, version):
    _set_sqlite_version(monkeypatch, version)

    require_passage_sqlite()


@pytest.mark.parametrize("entrypoint", [query_main, search_main, agent_main])
def test_search_cli_reports_old_sqlite_without_a_traceback(monkeypatch, capsys, entrypoint):
    _set_sqlite_version(monkeypatch, (3, 37, 2))
    monkeypatch.setattr("sys.argv", ["search", "evidence"])

    assert entrypoint() == 1
    error = capsys.readouterr().err
    assert error.startswith("Error: Research Wiki search requires SQLite 3.43.0 or newer")
    assert "Python is using SQLite 3.37.2" in error
    assert "uv-managed Python 3.12" in error
    assert "Traceback" not in error


@pytest.mark.parametrize("complete", [False, True], ids=["missing-pdf", "complete-corpus"])
def test_sync_missing_pdfs_checks_sqlite_only_when_sync_is_needed(monkeypatch, tmp_path, capsys, complete):
    from scripts import sync_missing_corpus_pdfs

    _set_sqlite_version(monkeypatch, (3, 37, 2))
    monkeypatch.setattr("sys.argv", ["sync_missing_corpus_pdfs.py"])
    data_dir = tmp_path / "data"
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "paper.md").write_text("# Paper\n", encoding="utf-8")
    if complete:
        data_dir.mkdir()
        (data_dir / "paper.pdf").write_bytes(b"%PDF-" + b" " * 10_000)
    monkeypatch.setattr(sync_missing_corpus_pdfs, "DATA_DIR", data_dir)
    monkeypatch.setattr(sync_missing_corpus_pdfs, "RAW_PAPERS_DIR", raw_dir)

    assert sync_missing_corpus_pdfs.main() == (0 if complete else 1)
    output = capsys.readouterr()
    if complete:
        assert "100% Corpus Parity" in output.out
        assert not output.err
    else:
        assert not data_dir.exists()
        assert "Error: Research Wiki search requires SQLite 3.43.0 or newer" in output.err
