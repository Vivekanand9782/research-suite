"""Freshness, atomic publication, and writer-race regressions for retrieval indexes."""

from __future__ import annotations

import json
import multiprocessing
import os
import sqlite3
import threading
import time
from pathlib import Path

import pytest

from rag_engine import RAGEngine
from research_retrieval import FullTextSearch, INDEX_FILENAME, RAW_PASSAGE_INDEX_FILENAME


pytestmark = pytest.mark.usefixtures("requires_passage_sqlite")


def _write_corpus(tmp_path: Path, text: str = "AlphaToken original result sentence.") -> tuple[Path, Path]:
    wiki = tmp_path / "wiki"
    (wiki / "sources").mkdir(parents=True)
    raw_papers = tmp_path / "raw" / "papers"
    raw_papers.mkdir(parents=True)
    (wiki / "sources" / "paper.md").write_text(
        "# Paper\n\n## Abstract Summary\nPaper summary.\n", encoding="utf-8"
    )
    source = raw_papers / "paper.md"
    source.write_text(f"# Paper\n\n## Results\n{text}\n", encoding="utf-8")
    return wiki, source


def _engine(tmp_path: Path, text: str = "AlphaToken original result sentence.") -> tuple[RAGEngine, Path]:
    wiki, source = _write_corpus(tmp_path, text)
    engine = RAGEngine(wiki_folder=str(wiki))
    engine.search_engine.build_index()
    return engine, source


def _bump_mtime(path: Path, delta: int = 100_000_000) -> None:
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + delta))


def test_generation_marker_refreshes_warm_reader_and_removes_last_document(tmp_path, monkeypatch):
    monkeypatch.setenv("WIKI_SEARCH_VALIDATION_INTERVAL", "30")
    engine, source = _engine(tmp_path)
    marker = tmp_path / "raw" / ".ingest-generation"

    assert engine._fast_fts_search("AlphaToken", candidate_pool_size=5)

    source.write_text("# Paper\n\n## Results\nBetaToken replacement result sentence.\n", encoding="utf-8")
    _bump_mtime(source)
    # Within the bounded validation interval the warm reader may still use the old manifest.
    assert engine._fast_fts_search("BetaToken", candidate_pool_size=5) == []

    marker.write_text(str(time.time_ns()), encoding="utf-8")
    assert engine._fast_fts_search("BetaToken", candidate_pool_size=5)
    assert engine._fast_fts_search("AlphaToken", candidate_pool_size=5) == []

    added = source.with_name("added.md")
    added.write_text("# Added\n\n## Results\nGammaToken newly added paper.\n", encoding="utf-8")
    marker.write_text(str(time.time_ns() + 1), encoding="utf-8")
    assert any("GammaToken" in hit["full_context"] for hit in engine._fast_fts_search("GammaToken", candidate_pool_size=5))

    replacement = source.with_name("replacement.tmp")
    replacement.write_text("# Paper\n\n## Results\nDeltaToken atomically replaced text.\n", encoding="utf-8")
    os.replace(replacement, source)
    marker.write_text(str(time.time_ns() + 2), encoding="utf-8")
    assert engine._fast_fts_search("DeltaToken", candidate_pool_size=5)
    assert engine._fast_fts_search("BetaToken", candidate_pool_size=5) == []

    source.unlink()
    added.unlink()
    marker.write_text(str(time.time_ns() + 3), encoding="utf-8")
    assert engine._fast_fts_search("DeltaToken", candidate_pool_size=5) == []
    assert engine._fast_fts_search("GammaToken", candidate_pool_size=5) == []
    conn = engine._get_db()
    assert conn is not None
    assert conn.execute("SELECT COUNT(*) FROM passages").fetchone()[0] == 0
    engine.close()


def test_interval_zero_revalidates_in_place_edit_immediately(tmp_path, monkeypatch):
    monkeypatch.setenv("WIKI_SEARCH_VALIDATION_INTERVAL", "0")
    engine, source = _engine(tmp_path)
    assert engine._fast_fts_search("AlphaToken", candidate_pool_size=5)

    source.write_text("# Paper\n\n## Results\nBetaToken replacement result sentence.\n", encoding="utf-8")
    _bump_mtime(source)

    assert engine._fast_fts_search("BetaToken", candidate_pool_size=5)
    assert engine._fast_fts_search("AlphaToken", candidate_pool_size=5) == []
    engine.close()


def test_replaced_sqlite_index_inode_discards_warm_reader_handles(tmp_path, monkeypatch):
    monkeypatch.setenv("WIKI_SEARCH_VALIDATION_INTERVAL", "30")
    engine, source = _engine(tmp_path)
    assert engine._fast_fts_search("AlphaToken", candidate_pool_size=5)
    index_path = tmp_path / "raw" / RAW_PASSAGE_INDEX_FILENAME

    # Replacing the SQLite file must be detected by dev/inode even inside the
    # validation interval; the next sync rebuilds from the current raw corpus.
    stale_copy = tmp_path / "raw" / "stale-copy.sqlite3"
    stale_copy.write_bytes(index_path.read_bytes())
    source.write_text("# Paper\n\n## Results\nBetaToken replacement result sentence.\n", encoding="utf-8")
    _bump_mtime(source)
    os.replace(stale_copy, index_path)

    assert engine._fast_fts_search("BetaToken", candidate_pool_size=5)
    assert engine._fast_fts_search("AlphaToken", candidate_pool_size=5) == []
    engine.close()


def test_embedded_documents_are_one_atomic_index_generation(tmp_path):
    wiki, _ = _write_corpus(tmp_path)
    search = FullTextSearch(str(wiki))
    search.build_index()
    index_path = wiki / INDEX_FILENAME
    docs_path = index_path.with_name(index_path.stem + "_docs.json")

    payload = json.loads(index_path.read_text(encoding="utf-8"))
    assert payload["generation"]
    assert payload["documents"] == search.documents

    docs_path.unlink()
    reread = FullTextSearch(str(wiki))
    reread.load_index()
    assert reread.documents == search.documents
    assert reread.index == search.index


def _process_writer(wiki_text: str, source_text: str, name: str, token: str, queue) -> None:
    try:
        wiki = Path(wiki_text)
        source = Path(source_text)
        search = FullTextSearch(str(wiki))
        for iteration in range(2):
            extra = source.with_name(f"{name}_{iteration}.md")
            extra.write_text(
                f"# {name} {iteration}\n\n## Results\n{token}{iteration} process writer text.\n",
                encoding="utf-8",
            )
            search._ensure_raw_passage_index()
        search._close_raw_index()
        queue.put(None)
    except BaseException as exc:
        queue.put(repr(exc))


def test_racing_raw_index_writers_converge_without_losing_documents(tmp_path):
    wiki, source = _write_corpus(tmp_path)
    first = FullTextSearch(str(wiki))
    second = FullTextSearch(str(wiki))
    first.build_index()
    first._close_raw_index()
    start = threading.Barrier(3)
    errors: list[BaseException] = []

    def writer(name: str, token: str) -> None:
        try:
            search = FullTextSearch(str(wiki))
            start.wait(timeout=5)
            for iteration in range(4):
                extra = source.with_name(f"{name}_{iteration}.md")
                extra.write_text(
                    f"# {name} {iteration}\n\n## Results\n{token}{iteration} racing writer text.\n",
                    encoding="utf-8",
                )
                search._ensure_raw_passage_index()
            search._close_raw_index()
        except BaseException as exc:  # collected rather than losing the other thread's failure
            errors.append(exc)

    threads = [
        threading.Thread(target=writer, args=("first", "FirstRaceToken")),
        threading.Thread(target=writer, args=("second", "SecondRaceToken")),
    ]
    for thread in threads:
        thread.start()
    start.wait(timeout=5)
    for thread in threads:
        thread.join(timeout=20)

    assert not errors
    assert not any(thread.is_alive() for thread in threads)
    conn, paths = first._ensure_raw_passage_index()
    assert conn is not None
    expected = {path.relative_to(tmp_path).as_posix() for path in paths}
    actual = {row[0] for row in conn.execute("SELECT path FROM raw_documents")}
    assert actual == expected
    assert first.search("FirstRaceToken3", mode="evidence", doc_type="paper")
    assert second.search("SecondRaceToken3", mode="evidence", doc_type="paper")
    first._close_raw_index()
    second._close_raw_index()


def test_interrupted_private_build_artifacts_are_not_published(tmp_path):
    wiki, _ = _write_corpus(tmp_path)
    search = FullTextSearch(str(wiki))
    search.build_index()
    index_path = tmp_path / "raw" / RAW_PASSAGE_INDEX_FILENAME
    before = index_path.read_bytes()

    stray = tmp_path / "raw" / f".{RAW_PASSAGE_INDEX_FILENAME}.interrupted.tmp"
    stray.write_bytes(b"partial sqlite writer state")
    conn, _ = search._ensure_raw_passage_index()

    assert conn is not None
    assert stray.exists(), "test fixture should not clean up the simulated interrupted file"
    assert index_path.read_bytes() == before
    assert search.search("AlphaToken", mode="evidence", doc_type="paper")
    search._close_raw_index()


def test_racing_raw_index_writers_in_processes_converge(tmp_path):
    wiki, source = _write_corpus(tmp_path)
    search = FullTextSearch(str(wiki))
    search.build_index()
    search._close_raw_index()

    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    processes = [
        ctx.Process(target=_process_writer, args=(str(wiki), str(source), "proca", "ProcAToken", queue)),
        ctx.Process(target=_process_writer, args=(str(wiki), str(source), "procb", "ProcBToken", queue)),
    ]
    for process in processes:
        process.start()
    errors = [queue.get(timeout=30) for _ in processes]
    for process in processes:
        process.join(timeout=30)

    assert errors == [None, None]
    assert all(process.exitcode == 0 for process in processes)
    reader = FullTextSearch(str(wiki))
    conn, paths = reader._ensure_raw_passage_index()
    assert conn is not None
    expected = {path.relative_to(tmp_path).as_posix() for path in paths}
    actual = {row[0] for row in conn.execute("SELECT path FROM raw_documents")}
    assert actual == expected
    assert reader.search("ProcAToken1", mode="evidence", doc_type="paper")
    assert reader.search("ProcBToken1", mode="evidence", doc_type="paper")
    reader._close_raw_index()


def test_forced_rebuild_preserves_live_database_inode(tmp_path):
    wiki, _source = _write_corpus(tmp_path)
    search = FullTextSearch(str(wiki))
    search.build_index()
    index_path = tmp_path / "raw" / RAW_PASSAGE_INDEX_FILENAME
    before = index_path.stat()
    reader = sqlite3.connect(f"file:{index_path}?mode=ro", uri=True)
    try:
        conn, _ = search._sync_raw_passage_index(force_rebuild=True)
        after = index_path.stat()
        assert conn is not None
        assert (before.st_dev, before.st_ino) == (after.st_dev, after.st_ino)
        assert conn.execute("SELECT COUNT(*) FROM passages").fetchone()[0] > 0
    finally:
        reader.close()
        search._close_raw_index()


def test_sync_error_never_reopens_stale_cached_index(tmp_path, monkeypatch):
    monkeypatch.setenv("WIKI_SEARCH_VALIDATION_INTERVAL", "0")
    engine, _source = _engine(tmp_path)
    assert engine._fast_fts_search("AlphaToken", candidate_pool_size=5)

    def fail_sync(*args, **kwargs):
        raise sqlite3.Error("simulated sync failure")

    monkeypatch.setattr(engine.search_engine, "_ensure_raw_passage_index", fail_sync)
    assert engine._fast_fts_search("AlphaToken", candidate_pool_size=5) == []
    assert engine._get_db() is None
    engine.close()


def test_paper_catalog_rebinds_and_refreshes_with_custom_corpus(tmp_path, monkeypatch):
    monkeypatch.setenv("WIKI_SEARCH_VALIDATION_INTERVAL", "0")
    wiki = tmp_path / "wiki"
    (wiki / "sources").mkdir(parents=True)
    raw_papers = tmp_path / "raw" / "papers"
    raw_papers.mkdir(parents=True)
    (wiki / "sources" / "dong_2021_test.md").write_text("# Dong\n\n## Abstract Summary\nDong summary.\n", encoding="utf-8")
    source = raw_papers / "dong_2021_test.md"

    def write_doi(doi: str) -> None:
        source.write_text(
            "---\n"
            'title: "Catalog refresh test"\n'
            'authors: "Dong, Wentao"\n'
            "year: 2021\n"
            f'doi: "{doi}"\n'
            "---\n\n## Results\nCatalogToken metadata refresh passage.\n",
            encoding="utf-8",
        )

    write_doi("10.1111/first")
    engine = RAGEngine(wiki_folder=str(wiki))
    engine.search_engine.build_index()
    assert engine._fast_fts_search("CatalogToken", candidate_pool_size=5)
    assert engine.catalog.get_metadata("dong_2021_test").doi == "10.1111/first"

    write_doi("10.1111/second")
    _bump_mtime(source)
    assert engine._fast_fts_search("CatalogToken", candidate_pool_size=5)
    assert engine.catalog.get_metadata("dong_2021_test").doi == "10.1111/second"
    engine.close()


def test_legacy_index_docs_pair_remains_readable(tmp_path):
    wiki, _ = _write_corpus(tmp_path)
    search = FullTextSearch(str(wiki))
    search.build_index()
    index_path = wiki / INDEX_FILENAME
    docs_path = index_path.with_name(index_path.stem + "_docs.json")

    payload = json.loads(index_path.read_text(encoding="utf-8"))
    generation = payload.pop("generation")
    embedded_documents = payload.pop("documents")
    index_path.write_text(json.dumps(payload), encoding="utf-8")
    docs_path.with_name(docs_path.name + ".generation").unlink(missing_ok=True)

    reread = FullTextSearch(str(wiki))
    reread.load_index()
    assert reread.documents == embedded_documents
    assert generation


def test_mixed_legacy_generation_is_rejected_and_rebuilt(tmp_path):
    wiki, _ = _write_corpus(tmp_path)
    search = FullTextSearch(str(wiki))
    search.build_index()
    index_path = wiki / INDEX_FILENAME
    docs_path = index_path.with_name(index_path.stem + "_docs.json")
    generation_path = docs_path.with_name(docs_path.name + ".generation")

    payload = json.loads(index_path.read_text(encoding="utf-8"))
    authoritative_documents = payload.pop("documents")
    index_path.write_text(json.dumps(payload), encoding="utf-8")
    generation_path.write_text(json.dumps({"generation": "wrong-generation"}), encoding="utf-8")

    reread = FullTextSearch(str(wiki))
    reread.load_index()
    assert reread.documents == authoritative_documents
    repaired = json.loads(index_path.read_text(encoding="utf-8"))
    assert repaired["documents"] == authoritative_documents


def test_racing_json_index_writers_publish_matching_generations(tmp_path):
    wiki, _ = _write_corpus(tmp_path)
    first = FullTextSearch(str(wiki))
    second = FullTextSearch(str(wiki))
    first.build_index()
    second.load_index()
    first.documents["sources/race_a"] = "first racing document"
    second.documents["sources/race_b"] = "second racing document"
    barrier = threading.Barrier(3)
    errors = []

    def writer(search):
        try:
            barrier.wait(timeout=5)
            for _ in range(10):
                search.save_index()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(first,)), threading.Thread(target=writer, args=(second,))]
    for thread in threads:
        thread.start()
    barrier.wait(timeout=5)
    for thread in threads:
        thread.join(timeout=10)

    assert not errors
    index_path = wiki / INDEX_FILENAME
    docs_path = index_path.with_name(index_path.stem + "_docs.json")
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    docs = json.loads(docs_path.read_text(encoding="utf-8"))
    assert payload["documents"] == docs
    assert ("sources/race_a" in docs) != ("sources/race_b" in docs)
    assert payload["generation"]


def test_unreadable_nested_raw_scan_never_deletes_existing_index_rows(tmp_path, monkeypatch):
    search, _, raw_dir = None, None, None
    wiki = tmp_path / "wiki"
    (wiki / "sources").mkdir(parents=True)
    raw_papers = tmp_path / "raw" / "papers"
    raw_papers.mkdir(parents=True)
    source = raw_papers / "kept.md"
    source.write_text("# Kept\n\n## Results\nKeptToken remains indexed.\n", encoding="utf-8")
    search = FullTextSearch(str(wiki))
    conn, _ = search._ensure_raw_passage_index()
    assert conn is not None
    assert conn.execute("SELECT COUNT(*) FROM raw_documents").fetchone()[0] == 1

    nested = raw_papers / "nested"
    nested.mkdir()
    (nested / "added.md").write_text("# Added\n\n## Results\nAddedToken appears after retry.\n", encoding="utf-8")
    real_scandir = os.scandir

    def failing_scandir(path):
        if Path(path) == nested:
            raise PermissionError("fixture unreadable nested directory")
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", failing_scandir)
    try:
        try:
            search._ensure_raw_passage_index()
            raise AssertionError("unreadable nested scan must abort")
        except PermissionError:
            pass
    finally:
        monkeypatch.setattr(os, "scandir", real_scandir)

    check = sqlite3.connect(tmp_path / "raw" / RAW_PASSAGE_INDEX_FILENAME)
    try:
        rows = check.execute("SELECT path FROM raw_documents").fetchall()
        assert rows == [("raw/papers/kept.md",)]
    finally:
        check.close()

    conn, _ = search._ensure_raw_passage_index()
    assert conn is not None
    rows = {row[0] for row in conn.execute("SELECT path FROM raw_documents").fetchall()}
    assert rows == {"raw/papers/kept.md", "raw/papers/nested/added.md"}


def test_unchanged_empty_raw_index_second_reader_gets_live_connection(tmp_path):
    wiki = tmp_path / "wiki"
    (wiki / "sources").mkdir(parents=True)
    raw_papers = tmp_path / "raw" / "papers"
    raw_papers.mkdir(parents=True)
    source = raw_papers / "temporary.md"
    source.write_text("# Temporary\n\n## Results\nTemporaryToken.\n", encoding="utf-8")
    first = FullTextSearch(str(wiki))
    conn, _ = first._ensure_raw_passage_index()
    assert conn is not None
    source.unlink()
    conn, paths = first._ensure_raw_passage_index()
    assert paths == []

    second = FullTextSearch(str(wiki))
    conn, paths = second._ensure_raw_passage_index()
    assert paths == []
    assert conn is not None
    assert conn.execute("SELECT COUNT(*) FROM raw_documents").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM passages").fetchone()[0] == 0
