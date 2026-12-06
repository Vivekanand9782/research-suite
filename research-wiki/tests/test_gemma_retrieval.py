"""Embedding retrieval tests use deterministic vectors, never an answer model."""
import base64
import hashlib
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time

import numpy as np
import pytest

from gemma_retrieval import GemmaError, GemmaRetriever, GemmaWorker, _document_input


class FakeWorker:
    calls = []
    info = {"model": "google/embeddinggemma-2", "revision": "test", "runtime": "test", "dtype": "f32", "dim": 768}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def embed(self, texts):
        self.calls.extend(texts)
        values = np.zeros((len(texts), 768), dtype="<f4")
        for i, text in enumerate(texts):
            values[i, 0 if any(word in text.lower() for word in ("excision", "recombinase", "introduced")) else 1] = 1
        return values


@pytest.fixture
def index(tmp_path):
    raw = sqlite3.connect(":memory:")
    raw.row_factory = sqlite3.Row
    raw.executescript("""
        CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT);
        INSERT INTO metadata VALUES ('signature','original');
        CREATE TABLE raw_documents (path TEXT PRIMARY KEY, title TEXT);
        CREATE TABLE passages (id INTEGER PRIMARY KEY, path TEXT, section TEXT, line_start INTEGER, line_end INTEGER, text TEXT);
        INSERT INTO raw_documents VALUES ('raw/papers/editing.md','Editing');
        INSERT INTO raw_documents VALUES ('raw/papers/water.md','Water');
        INSERT INTO passages VALUES (1,'raw/papers/editing.md','Summary',3,6,'Recombinase excision removes a cassette.');
        INSERT INTO passages VALUES (2,'raw/papers/water.md','Results',10,12,'Drought reduces crop growth.');
    """)
    FakeWorker.calls = []
    retriever = GemmaRetriever(raw, tmp_path / "vectors.sqlite3", FakeWorker)
    yield retriever
    raw.close()


def test_default_worker_uses_text_only():
    assert GemmaWorker().command[-2:] == ["worker", "--text-only"]


def test_hybrid_fusion_boosts_lexical_overlap_and_semantic_only_preserves_order(index):
    index.build(lambda _: None)
    unequal = index.rerank("introduced DNA", [])
    assert [hit["paper"] for hit in unequal] == ["editing", "water"]
    assert unequal[0]["semantic_score"] > unequal[1]["semantic_score"]

    index.raw.execute("UPDATE passages SET text='Neutral biological growth finding.' WHERE id=1")
    index.build(lambda _: None)
    semantic = index.rerank("growth", [])
    assert [hit["paper"] for hit in semantic] == ["editing", "water"]
    assert semantic[0]["semantic_score"] == semantic[1]["semantic_score"]
    assert all("rrf_score" not in hit for hit in semantic)

    hybrid = index.rerank("growth", [semantic[1]])
    assert [hit["paper"] for hit in hybrid] == ["water", "editing"]
    assert hybrid[0]["semantic_score"] == hybrid[1]["semantic_score"]
    assert hybrid[0]["rrf_score"] > hybrid[1]["rrf_score"]
    assert hybrid[0]["score"] == pytest.approx(hybrid[0]["rrf_score"] * 1000)

@pytest.mark.parametrize(("path", "section"), [
    ("raw/papers/jit_editing.md", "Results"),
    ("raw/papers/editing.md", "Publisher key message"),
])
def test_stub_demotion_in_semantic_and_hybrid_results(index, path, section):
    index.raw.execute("UPDATE raw_documents SET path=? WHERE path='raw/papers/editing.md'", (path,))
    index.raw.execute(
        "UPDATE passages SET path=?, section=?, text='Neutral biological growth finding.' WHERE id=1",
        (path, section),
    )
    index.build(lambda _: None)
    semantic = index.rerank("growth", [])
    assert [hit["paper"] for hit in semantic] == ["water", Path(path).stem]
    assert semantic[0]["semantic_score"] == semantic[1]["semantic_score"]
    assert semantic[0]["score"] == pytest.approx(1.0)
    assert semantic[1]["score"] == pytest.approx(0.7)
    hybrid = index.rerank("growth", [semantic[1], semantic[0]])
    assert [hit["paper"] for hit in hybrid] == ["water", Path(path).stem]
    assert hybrid[1]["rrf_score"] == pytest.approx(0.7 / 61)


@pytest.mark.parametrize("lambda_rel", [0.70, 0.80, 1.0])
@pytest.mark.usefixtures("requires_passage_sqlite")
def test_mmr_drops_duplicate_corpus_passages_with_distinct_keys(tmp_path, lambda_rel):
    from rag_engine import RAGEngine

    engine = RAGEngine(wiki_folder=tmp_path / "wiki")
    candidates = [
        {"paper": paper, "path": f"raw/papers/{paper}.md", "section": "Results",
         "canonical_key": paper, "score": score, "full_context": text}
        for paper, score, text in [
            ("first", 3, "alpha beta gamma delta"),
            ("duplicate", 2, "alpha beta gamma"),
            ("different", 1, "wheat potato barley maize"),
        ]
    ]
    hits = engine._apply_section_aware_mmr(candidates, top_k=3, max_per_paper=1, lambda_rel=lambda_rel)
    assert [hit["paper"] for hit in hits] == ["first", "different"]


def test_rerank_loads_sources_in_primary_key_batches(index, monkeypatch):
    index.raw.executemany(
        "INSERT INTO raw_documents VALUES (?, ?)",
        [(f"raw/papers/extra_{i:04d}.md", f"Extra {i}") for i in range(900)],
    )
    index.raw.executemany(
        "INSERT INTO passages VALUES (?, ?, 'Results', 1, 1, 'Additional text')",
        [(i + 3, f"raw/papers/extra_{i:04d}.md") for i in range(900)],
    )
    index.build(lambda _: None)
    monkeypatch.setattr(index, "_sources", lambda: pytest.fail("rerank scanned all passages"))
    assert index.rerank("introduced DNA", [])


@pytest.mark.parametrize("damage", ["missing_source", "wrong_passage", "missing_vector"])
def test_rerank_rejects_incomplete_source_mapping(index, damage):
    index.build(lambda _: None)
    with sqlite3.connect(index.cache_path) as cache:
        if damage == "missing_source":
            cache.execute("DELETE FROM sources WHERE path='raw/papers/editing.md'")
        elif damage == "wrong_passage":
            cache.execute("UPDATE sources SET passage_id=999999 WHERE path='raw/papers/editing.md'")
        else:
            cache.execute("DELETE FROM vectors WHERE key=(SELECT input_key FROM sources WHERE path='raw/papers/editing.md')")
    message = "vector is missing" if damage == "missing_vector" else "coverage is incomplete"
    with pytest.raises(GemmaError, match=message):
        index.rerank("introduced DNA", [])


def test_encode_batches_cache_lookups_and_commits_once(index):
    inputs = [f"input {i}" for i in range(901)]
    with index._open_cache() as cache:
        trace = []
        cache.set_trace_callback(trace.append)
        keys, vectors = index._encode(cache, FakeWorker(), inputs + inputs[:1])
        assert len(keys) == len(vectors) == 902
        assert keys[0] == keys[-1]
        assert len([sql for sql in trace if sql.startswith("SELECT key, value FROM vectors")]) == 2
        assert len([sql for sql in trace if sql == "COMMIT"]) == 1
        trace.clear()
        FakeWorker.calls.clear()
        index._encode(cache, FakeWorker(), inputs)
        assert len([sql for sql in trace if sql.startswith("SELECT key, value FROM vectors")]) == 2
        assert FakeWorker.calls == []


@pytest.mark.parametrize("matching_section", ["Results", "Methods"])
def test_multi_section_index_discovers_buried_passages(index, matching_section):
    neutral = "Plants were studied under controlled conditions. " * 8
    index.raw.execute("UPDATE passages SET section='Abstract', text=? WHERE id=1", (neutral,))
    for pid, section in [(3, "Results"), (4, "Methods"), (5, "Background")]:
        text = neutral + (" introduced" if section == matching_section else "")
        index.raw.execute(
            "INSERT INTO passages VALUES (?, 'raw/papers/editing.md', ?, ?, ?, ?)",
            (pid, section, pid * 10, pid * 10 + 2, text),
        )
    index.raw.executemany(
        "INSERT INTO raw_documents VALUES (?, ?)",
        [(f"raw/papers/extra_{i:02d}.md", f"Extra {i}") for i in range(35)],
    )
    index.raw.executemany(
        "INSERT INTO passages VALUES (?, ?, 'Results', 1, 2, ?)",
        [(100 + i, f"raw/papers/extra_{i:02d}.md", neutral) for i in range(35)],
    )
    assert index.build(lambda _: None) == 39
    selected = [hit["section"] for hit in index._sources() if hit["paper"] == "editing"]
    assert selected == ["Abstract", "Results", "Methods"]
    hits = index.rerank("introduced DNA", [])
    assert hits[0]["paper"] == "editing"
    assert hits[0]["section"] == matching_section
    assert len(hits) == 30


def test_legacy_source_schema_and_model_migration_preserves_vectors(index):
    sources = index._sources()
    inputs = [_document_input(hit) for hit in sources]
    vectors = FakeWorker().embed(inputs)
    keys = [hashlib.sha256(text.encode()).hexdigest() for text in inputs]
    with sqlite3.connect(index.cache_path) as cache:
        cache.execute("CREATE TABLE state (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        cache.execute("CREATE TABLE vectors (key TEXT PRIMARY KEY, value BLOB NOT NULL)")
        cache.execute("CREATE TABLE sources (path TEXT PRIMARY KEY, input_key TEXT NOT NULL, passage_id INTEGER NOT NULL)")
        cache.executemany("INSERT INTO vectors VALUES (?, ?)", [(key, vector.tobytes()) for key, vector in zip(keys, vectors)])
        cache.execute("INSERT INTO vectors VALUES (?, ?)", ("unused", vectors[0].tobytes()))
        cache.executemany(
            "INSERT INTO sources VALUES (?, ?, ?)",
            [(hit["path"], key, hit["passage_id"]) for hit, key in zip(sources, keys)],
        )
        cache.executemany("INSERT INTO state VALUES (?, ?)", [
            ("model", json.dumps({"representation_version": 1, **FakeWorker.info}, sort_keys=True)),
            ("corpus", "original"),
        ])
    FakeWorker.calls.clear()
    assert index.build(lambda _: None) == 2
    assert FakeWorker.calls == []
    with sqlite3.connect(index.cache_path) as cache:
        assert cache.execute("SELECT COUNT(*) FROM vectors").fetchone()[0] == 3
        assert cache.execute("SELECT value FROM vectors WHERE key='unused'").fetchone()[0] == vectors[0].tobytes()
        assert {row[1]: row[5] for row in cache.execute("PRAGMA table_info(sources)")}["passage_id"] == 1
        state = dict(cache.execute("SELECT key, value FROM state"))
        assert json.loads(state["model"]) == FakeWorker.info
        assert state["representation"] == "v2:top3"
    assert len(index.rerank("introduced DNA", [])) == 2


def test_representation_change_requires_rebuild(index):
    index.build(lambda _: None)
    index.max_passages_per_source = 1
    with pytest.raises(GemmaError, match="missing or stale"):
        index.rerank("introduced DNA", [])
    FakeWorker.calls.clear()
    index.build(lambda _: None)
    assert FakeWorker.calls == []
    assert len(index.rerank("introduced DNA", [])) == 2


@pytest.fixture
def fake_daemon(tmp_path):
    helper = tmp_path / "fake_worker.py"
    starts = tmp_path / "starts"
    helper.write_text(
        "import base64,json,sys\n"
        "with open(sys.argv[1], 'a') as f: f.write('started\\n')\n"
        f"print(json.dumps({{'ready': True, 'info': {FakeWorker.info!r}}}), flush=True)\n"
        "for line in sys.stdin:\n"
        " request=json.loads(line); n=len(request['inputs'])\n"
        " raw=(b'\\x00\\x00\\x80\\x3f'+bytes(767*4))*n\n"
        " print(json.dumps({'id': request['id'], 'ok': True, 'dim': 768, 'count': n, "
        "'vectors': base64.b64encode(raw).decode(), 'errors': [None]*n}), flush=True)\n"
    )
    launcher = (
        "import gemma_retrieval as g,sys; cls=g.GemmaWorker; "
        "g.GemmaWorker=lambda **kw: cls([sys.executable,'-u',sys.argv[2],sys.argv[3]],**kw); "
        "g._serve_worker_daemon(sys.argv[1],float(sys.argv[4]))"
    )
    processes = []
    with tempfile.TemporaryDirectory(prefix="gemma-test-", dir="/tmp") as directory:
        path = Path(directory) / "worker.sock"

        def start(idle=10):
            proc = subprocess.Popen(
                [sys.executable, "-c", launcher, str(path), str(helper), str(starts), str(idle)],
                cwd=Path(__file__).resolve().parent.parent,
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )
            processes.append(proc)
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and not (path.exists() and starts.exists()):
                if proc.poll() is not None:
                    pytest.fail(f"fake daemon exited: {proc.stderr.read().decode()}")
                time.sleep(0.02)
            assert path.exists() and starts.exists()
            return path, proc

        yield start, helper, starts, path
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)
            proc.stderr.close()


def test_daemon_reuses_worker_and_shuts_down(fake_daemon):
    start, _, starts, _ = fake_daemon
    path, proc = start()
    assert path.stat().st_mode & 0o777 == 0o600
    for text in ("first", "second"):
        with GemmaWorker(use_daemon=True, socket_path=path) as worker:
            assert worker.socket is not None
            assert worker.info == FakeWorker.info
            assert worker.embed([text])[0, 0] == pytest.approx(1)
    assert starts.read_text() == "started\n"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.connect(str(path))
        client.sendall(b'{"op":"shutdown"}\n')
        assert json.loads(client.makefile("rb").readline()) == {"ok": True}
    assert proc.wait(timeout=5) == 0
    assert not path.exists()


def test_daemon_recovers_stale_socket(fake_daemon):
    start, _, _, path = fake_daemon
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stale:
        stale.bind(str(path))
    path, proc = start()
    with GemmaWorker(use_daemon=True, socket_path=path) as worker:
        assert worker.socket is not None
        assert worker.embed(["recovered"])[0, 0] == pytest.approx(1)
    proc.terminate()
    assert proc.wait(timeout=5) == 0
    assert not path.exists()


def test_daemon_sigterm_while_client_is_not_reading(fake_daemon):
    start, _, _, _ = fake_daemon
    path, proc = start()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(5)
        client.connect(str(path))
        request = {"id": 1, "op": "text", "inputs": ["x"] * 1024}
        client.sendall((json.dumps(request) + "\n").encode())
        assert client.recv(1, socket.MSG_PEEK) == b"{"
        proc.terminate()
        assert proc.wait(timeout=3) == 0
        assert not path.exists()


@pytest.mark.parametrize("terminate", [False, True])
def test_daemon_idle_and_sigterm_cleanup(fake_daemon, terminate):
    start, _, _, _ = fake_daemon
    path, proc = start(idle=30 if terminate else 0.5)
    if terminate:
        proc.terminate()
    assert proc.wait(timeout=5) == 0
    assert not path.exists()


def test_daemon_start_failure_falls_back_to_direct_worker(fake_daemon, monkeypatch):
    _, helper, starts, path = fake_daemon
    original = subprocess.Popen

    def launch(command, **kwargs):
        if "--worker-daemon" in command:
            raise OSError("daemon unavailable")
        return original(command, **kwargs)

    monkeypatch.setattr("gemma_retrieval.subprocess.Popen", launch)
    with GemmaWorker([sys.executable, "-u", str(helper), str(starts)],
                     use_daemon=True, socket_path=path) as worker:
        assert worker.socket is None
        assert worker.embed(["fallback"])[0, 0] == pytest.approx(1)


def test_global_discovery_preserves_source_text_and_lines(index):
    assert index.build(lambda _: None) == 2
    hits = index.rerank("remove introduced DNA", [])
    assert hits[0]["path"] == "raw/papers/editing.md"
    assert hits[0]["lines"] == "3-6"
    assert hits[0]["full_context"] == "Recombinase excision removes a cassette."
    assert hits[0]["semantic_score"] == pytest.approx(1)


def test_build_reuses_cached_vectors(index):
    index.build(lambda _: None)
    FakeWorker.calls.clear()
    index.build(lambda _: None)
    assert FakeWorker.calls == []


def test_missing_and_stale_index_fail_explicitly(index):
    with pytest.raises(GemmaError, match="missing or stale"):
        index.rerank("introduced DNA", [])
    index.build(lambda _: None)
    index.raw.execute("UPDATE metadata SET value='changed'")
    with pytest.raises(GemmaError, match="missing or stale"):
        index.rerank("introduced DNA", [])


def test_changed_corpus_rebuilds_source_mapping(index):
    index.build(lambda _: None)
    index.raw.execute("DELETE FROM passages WHERE id=1")
    index.raw.execute("DELETE FROM raw_documents WHERE path='raw/papers/editing.md'")
    index.raw.execute("UPDATE metadata SET value='changed'")
    assert index.build(lambda _: None) == 1
    assert all(hit["path"] != "raw/papers/editing.md" for hit in index.rerank("introduced DNA", []))


def test_corrupt_vectors_are_rejected(index):
    index.build(lambda _: None)
    with sqlite3.connect(index.cache_path) as cache:
        cache.execute("UPDATE vectors SET value=?", (b"bad",))
    with pytest.raises(GemmaError, match="vector length"):
        index.rerank("introduced DNA", [])
    index.build(lambda _: None)
    assert index.rerank("introduced DNA", [])[0]["path"] == "raw/papers/editing.md"


def test_runtime_change_requires_rebuild(index):
    index.build(lambda _: None)

    class ChangedWorker(FakeWorker):
        info = {**FakeWorker.info, "runtime": "changed"}

    index.worker_factory = ChangedWorker
    with pytest.raises(GemmaError, match="runtime changed"):
        index.rerank("introduced DNA", [])


def test_source_content_hash_is_checked_even_without_signature_change(index):
    index.build(lambda _: None)
    index.raw.execute("UPDATE passages SET text='Changed source text' WHERE id=1")
    with pytest.raises(GemmaError, match="coverage is incomplete"):
        index.rerank("introduced DNA", [])


@pytest.mark.parametrize("verified", [0, 1])
def test_catalog_doi_groups_duplicate_source_identities(index, verified):
    index.raw.executescript("CREATE TABLE paper_metadata (path TEXT, doi TEXT, doi_verified INTEGER);")
    index.raw.execute("INSERT INTO paper_metadata VALUES ('raw/papers/editing.md','10.1234/same',1)")
    index.raw.execute("INSERT INTO paper_metadata VALUES ('raw/papers/water.md','10.1234/same',?)", (verified,))
    index.build(lambda _: None)
    hits = index.rerank("introduced DNA", [])
    assert (hits[0]["canonical_key"] == hits[1]["canonical_key"]) == bool(verified)


def test_failed_rebuild_cannot_serve_partial_index(index):
    index.build(lambda _: None)
    index.raw.execute("UPDATE passages SET text='A newly introduced cassette' WHERE id=1")
    index.raw.execute("UPDATE metadata SET value='changed'")

    class FailedWorker(FakeWorker):
        def embed(self, _):
            raise GemmaError("test failure")

    index.worker_factory = FailedWorker
    with pytest.raises(GemmaError, match="test failure"):
        index.build(lambda _: None)
    index.worker_factory = FakeWorker
    with pytest.raises(GemmaError, match="missing or stale"):
        index.rerank("introduced DNA", [])
    assert index.build(lambda _: None) == 2


@pytest.mark.parametrize("bad_response", [False, True])
def test_helper_protocol_and_process_cleanup(tmp_path, bad_response):
    vector = base64.b64encode(np.eye(1, 768, dtype="<f4").tobytes()).decode()
    helper = tmp_path / "helper.py"
    response = {"id": 1, "ok": True, "dim": 768, "count": 1,
                "vectors": "AAAA" if bad_response else vector, "errors": [None]}
    helper.write_text(
        "import json,sys\n"
        + f"print({json.dumps(json.dumps({'ready': True, 'info': FakeWorker.info}))}, flush=True)\n"
        + "for line in sys.stdin:\n"
        + f" print({json.dumps(json.dumps(response))}, flush=True)\n"
    )
    worker = GemmaWorker([sys.executable, "-u", str(helper)])
    with worker:
        if bad_response:
            with pytest.raises(GemmaError, match="vector length"):
                worker.embed(["test"])
        else:
            assert worker.embed(["test"]).shape == (1, 768)
    assert worker.process.poll() is not None


@pytest.mark.usefixtures("requires_passage_sqlite")
def test_gemma_api_cannot_generate_answers(tmp_path):
    from rag_engine import RAGEngine

    engine = RAGEngine(wiki_folder=tmp_path / "wiki", gemma=True)
    with pytest.raises(ValueError, match="evidence-only"):
        engine.query("test", mode="hybrid")
    lexical = RAGEngine(wiki_folder=tmp_path / "wiki", gemma=False)
    with pytest.raises(ValueError, match="evidence-only"):
        lexical.query("test", mode="hybrid")
    with pytest.raises(ValueError, match="evidence-only"):
        lexical.query("test", stream_callback=lambda _: None)


@pytest.mark.usefixtures("requires_passage_sqlite")
def test_gemma_runs_through_evidence_pipeline_without_synthesis(index, tmp_path, monkeypatch):
    from rag_engine import RAGEngine

    index.build(lambda _: None)
    engine = RAGEngine(wiki_folder=tmp_path / "wiki", gemma=True)
    monkeypatch.setattr(engine, "_fast_fts_search", lambda *args, **kwargs: [])
    monkeypatch.setattr(engine, "_gemma_retriever", lambda: index)
    assert not hasattr(engine, "synthesize")
    assert not hasattr(engine, "synthesize_stream")
    small = engine.query("remove introduced DNA", mode="evidence", top_k=1)
    large = engine.query("remove introduced DNA", mode="evidence", top_k=2)
    assert small.synthesis_ms == 0
    assert small.hits[0]["path"] == "raw/papers/editing.md"
    assert small.hits[0]["lines"] == "3-6"
    assert [hit["path"] for hit in small.hits] == [hit["path"] for hit in large.hits[:1]]


@pytest.mark.parametrize("args", [
    ["--gemma", "--llm", "test"], ["--gemma", "--interactive"], ["--gemma"],
    ["--gemma", "--verify", "test"], ["--gemma", "--backfill", "test"],
])
def test_cli_rejects_generation_and_interactive_modes(args):
    from query import main

    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2


def test_cli_gemma_returns_complete_evidence_json(monkeypatch):
    from query import main
    from rag_engine import RAGEngine, RAGResponse

    engine = RAGEngine.__new__(RAGEngine)
    hit = {"path": "raw/papers/test.md", "lines": "3-6", "full_context": "Complete evidence.", "semantic_score": 0.9}
    engine.query = lambda *args, **kwargs: RAGResponse(
        query="test", answer="", hits=[hit], model="", retrieval_mode="evidence", intent="general",
        retrieval_ms=1, synthesis_ms=0, total_ms=1, grounding_ok=True, grounding_confidence=1,
        verified_entities=[], unsupported_entities=[], invalid_citations=[])
    monkeypatch.setattr("query.RAGEngine", lambda **kwargs: engine)
    import contextlib
    import io
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        assert main(["test", "--gemma", "--json"]) == 0
    result = json.loads(output.getvalue())
    assert result["evidence_only"] and result["retrieval"] == "lexical+gemma"
    assert result["hits"][0] == hit
    assert "grounding_confidence" not in result


def test_verified_sources_load_once_across_unchanged_reranks(index, monkeypatch):
    index.build(lambda _: None)
    calls = 0
    original = index._load_verified_sources

    def counted(cache):
        nonlocal calls
        calls += 1
        return original(cache)

    monkeypatch.setattr(index, "_load_verified_sources", counted)
    assert index.rerank("introduced DNA", [])
    assert index.rerank("introduced DNA", [])
    assert calls == 1


def test_warm_reader_refuses_source_edit_on_same_connection(index):
    index.build(lambda _: None)
    assert index.rerank("introduced DNA", [])
    index.raw.execute("UPDATE passages SET text='Changed through the same connection' WHERE id=1")
    with pytest.raises(GemmaError, match="coverage is incomplete"):
        index.rerank("introduced DNA", [])


def test_warm_reader_refuses_external_vector_deletion(index):
    index.build(lambda _: None)
    assert index.rerank("introduced DNA", [])
    with sqlite3.connect(index.cache_path) as cache:
        cache.execute("DELETE FROM vectors")
    with pytest.raises(GemmaError, match="vector is missing"):
        index.rerank("introduced DNA", [])


@pytest.mark.usefixtures("requires_passage_sqlite")
def test_engine_reuses_gemma_retriever_and_close_releases_observer(index, tmp_path, monkeypatch):
    from rag_engine import RAGEngine

    index.build(lambda _: None)
    engine = RAGEngine(wiki_folder=tmp_path / "wiki", gemma=True)
    monkeypatch.setattr(engine, "_get_db", lambda: index.raw)
    monkeypatch.setattr(GemmaRetriever, "build", lambda self, progress=print: 0)
    first = engine._gemma_retriever()
    second = engine._gemma_retriever()
    assert first is second
    first._observer()
    assert first._cache_observer is not None
    engine.close()
    assert engine._gemma_instance is None
    assert first._cache_observer is None


def test_warm_reader_refuses_external_source_deletion(tmp_path):
    raw_path = tmp_path / "raw.sqlite3"
    setup = sqlite3.connect(raw_path)
    setup.executescript("""
        CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT);
        INSERT INTO metadata VALUES ('signature','original');
        CREATE TABLE raw_documents (path TEXT PRIMARY KEY, title TEXT);
        CREATE TABLE passages (id INTEGER PRIMARY KEY, path TEXT, section TEXT, line_start INTEGER, line_end INTEGER, text TEXT);
        INSERT INTO raw_documents VALUES ('raw/papers/editing.md','Editing');
        INSERT INTO passages VALUES (1,'raw/papers/editing.md','Summary',3,6,'Recombinase excision removes a cassette.');
    """)
    setup.commit()
    setup.close()
    raw = sqlite3.connect(raw_path)
    raw.row_factory = sqlite3.Row
    retriever = GemmaRetriever(raw, tmp_path / "vectors.sqlite3", FakeWorker)
    retriever.build(lambda _: None)
    assert retriever.rerank("excision", [])

    external = sqlite3.connect(raw_path)
    external.execute("DELETE FROM passages WHERE id=1")
    external.commit()
    external.close()

    with pytest.raises(GemmaError, match="coverage is incomplete"):
        retriever.rerank("excision", [])
    retriever.close()
    raw.close()


def test_cache_file_replacement_or_deletion_is_not_served_from_stale_observer(index):
    index.build(lambda _: None)
    assert index.rerank("introduced DNA", [])
    index.cache_path.unlink()
    with pytest.raises(GemmaError, match="missing or stale"):
        index.rerank("introduced DNA", [])


def test_file_backed_raw_index_replacement_is_refused(tmp_path):
    raw_path = tmp_path / "raw.sqlite3"
    setup = sqlite3.connect(raw_path)
    setup.executescript("""
        CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT);
        INSERT INTO metadata VALUES ('signature','original');
        CREATE TABLE raw_documents (path TEXT PRIMARY KEY, title TEXT);
        CREATE TABLE passages (id INTEGER PRIMARY KEY, path TEXT, section TEXT, line_start INTEGER, line_end INTEGER, text TEXT);
        INSERT INTO raw_documents VALUES ('raw/papers/editing.md','Editing');
        INSERT INTO passages VALUES (1,'raw/papers/editing.md','Summary',3,6,'Recombinase excision removes a cassette.');
    """)
    setup.commit()
    setup.close()
    raw = sqlite3.connect(raw_path)
    raw.row_factory = sqlite3.Row
    retriever = GemmaRetriever(raw, tmp_path / "vectors.sqlite3", FakeWorker)
    retriever.build(lambda _: None)
    assert retriever.rerank("excision", [])

    replacement = tmp_path / "replacement.sqlite3"
    replacement.write_bytes(raw_path.read_bytes())
    os.replace(replacement, raw_path)
    with pytest.raises(GemmaError, match="replaced"):
        retriever.rerank("excision", [])
    retriever.close()
    raw.close()
