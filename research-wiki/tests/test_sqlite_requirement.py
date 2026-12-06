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


def test_reconcile_rejects_old_sqlite_before_writing_files(monkeypatch, tmp_path, capsys):
    import pipeline_state
    import reconcile_wiki

    _set_sqlite_version(monkeypatch, (3, 37, 2))
    monkeypatch.setattr(reconcile_wiki, "RW", tmp_path)
    monkeypatch.setattr(reconcile_wiki, "SRC_ROOT", tmp_path / "wiki" / "sources")
    monkeypatch.setattr(pipeline_state, "DEFAULT_STATE_PATH", tmp_path / "pipeline_state.json")

    with pytest.raises(SystemExit) as exc:
        reconcile_wiki.main()

    assert exc.value.code == 1
    assert not list(tmp_path.iterdir())
    assert "Error: Research Wiki search requires SQLite 3.43.0 or newer" in capsys.readouterr().err


def test_auto_improve_rejects_old_sqlite_before_running_steps(monkeypatch, capsys):
    import auto_improve_wiki

    _set_sqlite_version(monkeypatch, (3, 37, 2))
    monkeypatch.setattr("sys.argv", ["auto_improve_wiki.py"])
    monkeypatch.setattr(
        auto_improve_wiki, "_run_step_1_reconcile", lambda **kwargs: pytest.fail("ran reconciliation")
    )

    with pytest.raises(SystemExit) as exc:
        auto_improve_wiki.main()

    assert exc.value.code == 1
    assert "Error: Research Wiki search requires SQLite 3.43.0 or newer" in capsys.readouterr().err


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
