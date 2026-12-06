import asyncio
import hashlib
import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import ingest_parallel
import lint_wiki
import pageindex_ingest_hook
import pdf_extractor
import ingest_watch
from pdf_extractor import ResearchPaperExtractor, paper_id_for
from pipeline_state import PipelineState


def _write_pdf(path: Path, text: str) -> None:
    import fitz
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()


def _extractor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str = "x" * 300):
    pdf_root = tmp_path / "data"
    raw_dir = tmp_path / "raw" / "papers"
    out_dir = tmp_path / "wiki" / "sources"
    pdf_root.mkdir(parents=True)
    ext = ResearchPaperExtractor(
        pdf_folder=str(pdf_root),
        output_folder=str(out_dir),
        text_folder=str(raw_dir),
    )
    calls = {"extract": 0}

    def fake_extract(pdf_path, pdf_part, target_path, force=False):
        calls["extract"] += 1
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(text, encoding="utf-8")
        return text

    monkeypatch.setattr(ext, "_extract_raw_text_impl", fake_extract)
    def fake_summary(full_text, pdf_name, *a, **k):
        sidecar = ext.text_folder / f"{pdf_name}.summary.json"
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        sidecar.write_text('{"ok": true}', encoding="utf-8")
        return "## Summary\n\nok\n\n## Key Findings\n\nok\n"

    monkeypatch.setattr(ext, "_generate_and_validate_summary", fake_summary)
    monkeypatch.setattr(ext, "populate_wiki_nodes", lambda *a, **k: None)
    monkeypatch.setattr(ext, "update_wiki_indexes", lambda *a, **k: None)
    monkeypatch.setattr(pdf_extractor, "_resolve_verified_metadata", lambda *a, **k: (None, {}))
    monkeypatch.setattr(pdf_extractor, "_resolve_citation_bundle", lambda *a, **k: None)
    monkeypatch.setattr(lint_wiki, "validate_source_page", lambda *a, **k: [])
    original_paper_paths = ext.paper_paths

    def isolated_paper_paths(pdf_path, paper_id=None):
        paths = original_paper_paths(pdf_path, paper_id)
        pid = paper_id or ext.paper_id(pdf_path)
        paths["tree"] = tmp_path / "PageIndex" / "extracted_trees" / f"{pid}.tree.json"
        return paths

    monkeypatch.setattr(ext, "paper_paths", isolated_paper_paths)
    ext._test_extract_calls = calls
    return ext, pdf_root, raw_dir, out_dir, calls


def _fake_pageindex(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    tree_dir = tmp_path / "PageIndex" / "extracted_trees"
    tree_dir.mkdir(parents=True)
    calls = {"hook": 0}

    def fake_hook(file_path, md_path=None, force=False, paper_id=None, pdf_fingerprint=None):
        calls["hook"] += 1
        pid = paper_id or Path(file_path).stem
        tree = tree_dir / f"{pid}.tree.json"
        tree.write_text(json.dumps({"doc_id": pid, "markdown": Path(md_path).read_text(encoding="utf-8") if md_path else ""}), encoding="utf-8")
        return {"status": "completed", "doc_id": pid, "tree_file": str(tree)}

    monkeypatch.setattr(pageindex_ingest_hook, "hook_pageindex_index", fake_hook)
    return calls, tree_dir


def test_nested_same_names_canonical_outputs_and_unchanged_rerun_zero_extractions(tmp_path, monkeypatch):
    ext, pdf_root, raw_dir, out_dir, extract_calls = _extractor(tmp_path, monkeypatch)
    hook_calls, tree_dir = _fake_pageindex(tmp_path, monkeypatch)
    pdf_a = pdf_root / "a" / "same.pdf"
    pdf_b = pdf_root / "b" / "same.pdf"
    _write_pdf(pdf_a, "paper a")
    _write_pdf(pdf_b, "paper b")
    pdfs = [pdf_a, pdf_b]
    fp_map = ingest_parallel._run_fingerprint_map(pdfs, pdf_root, False, False)
    state = PipelineState(tmp_path / "state.json")

    first = asyncio.run(ingest_parallel._run_all(pdfs, ext, state, 2, False, False, False, False, fp_map))
    assert first["ok"] == 2
    assert extract_calls["extract"] == 2
    assert hook_calls["hook"] == 2

    ids = {fp_map[p]["paper_id"] for p in pdfs}
    assert len(ids) == 2
    assert all("--" in pid for pid in ids)
    for pid in ids:
        assert (raw_dir / f"{pid}.md").is_file()
        assert (out_dir / "uncategorized" / f"{pid}.md").is_file()
        assert (tree_dir / f"{pid}.tree.json").is_file()

    second = asyncio.run(ingest_parallel._run_all(pdfs, ext, state, 2, False, False, False, False, fp_map))
    assert second["skipped_cache"] == 2
    assert extract_calls["extract"] == 2
    assert hook_calls["hook"] == 2


def test_changed_pdf_does_not_accept_old_outputs_and_extractor_exception_not_marked_done(tmp_path, monkeypatch):
    ext, pdf_root, raw_dir, out_dir, calls = _extractor(tmp_path, monkeypatch)
    _fake_pageindex(tmp_path, monkeypatch)
    pdf = pdf_root / "nested" / "paper.pdf"
    _write_pdf(pdf, "first")
    fp_map = ingest_parallel._run_fingerprint_map([pdf], pdf_root, False, False)
    state = PipelineState(tmp_path / "state.json")
    first = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, False, False, False, False, fp_map))
    assert first["ok"] == 1
    pid = fp_map[pdf]["paper_id"]
    raw_path = raw_dir / f"{pid}.md"
    old_raw = raw_path.read_text(encoding="utf-8")

    _write_pdf(pdf, "changed source")
    monkeypatch.setattr(ext, "_extract_raw_text_impl", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("extractor exploded")))
    changed_map = ingest_parallel._run_fingerprint_map([pdf], pdf_root, False, False)
    second = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, False, False, False, False, changed_map))
    assert second["error"] == 1
    assert second["ok"] == 0
    assert raw_path.read_text(encoding="utf-8") == old_raw
    cached = state.get("ingest", ingest_parallel._ingest_slot(ext.paper_paths(pdf, pid)))
    assert cached is not None
    assert not ingest_parallel._outputs_valid(
        cached["payload"], pid, ext.paper_paths(pdf, pid),
        skip_summary=False, skip_pageindex=False, allow_no_text=True,
        input_fingerprint=changed_map[pdf]["ingest_fp"],
    )


def test_preexisting_unverified_output_never_short_circuits_extraction(tmp_path, monkeypatch):
    ext, pdf_root, raw_dir, out_dir, calls = _extractor(tmp_path, monkeypatch)
    _fake_pageindex(tmp_path, monkeypatch)
    pdf = pdf_root / "paper.pdf"
    _write_pdf(pdf, "content")
    pid = paper_id_for(pdf, pdf_root)
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / f"{pid}.md").write_text("stale raw", encoding="utf-8")
    (out_dir / "uncategorized").mkdir(parents=True, exist_ok=True)
    (out_dir / "uncategorized" / f"{pid}.md").write_text("stale summary", encoding="utf-8")

    state = PipelineState(tmp_path / "state.json")
    fp_map = ingest_parallel._run_fingerprint_map([pdf], pdf_root, False, False)
    result = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, False, False, False, False, fp_map))
    assert result["ok"] == 1
    assert calls["extract"] == 1
    assert (raw_dir / f"{pid}.md").read_text(encoding="utf-8") != "stale raw"
    assert (out_dir / "uncategorized" / f"{pid}.md").read_text(encoding="utf-8") != "stale summary"


def test_ingest_dry_run_validates_without_constructing_outputs_or_state(tmp_path, capsys):
    pdf_root = tmp_path / "data"
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "wiki"
    _write_pdf(pdf_root / "paper.pdf", "content")
    rc = ingest_parallel.main([
        "--pdf-folder", str(pdf_root),
        "--output-folder", str(out_dir),
        "--text-folder", str(raw_dir),
        "--dry-run",
    ])
    assert rc == 0
    assert "would process" in capsys.readouterr().out
    assert not raw_dir.exists()
    assert not out_dir.exists()


def test_fingerprint_map_hashes_more_than_lru_capacity_once_per_pdf(tmp_path):
    import pipeline_state
    pdfs = []
    for i in range(270):
        pdf = tmp_path / f"p{i}.pdf"
        pdf.write_bytes(f"pdf-{i}".encode())
        pdfs.append(pdf)
    pipeline_state._cached_file_hasher.cache_clear()
    ingest_parallel._run_fingerprint_map(pdfs, tmp_path, False, False)
    info = pipeline_state._cached_file_hasher.cache_info()
    assert info.misses == 270
    assert info.hits >= 270


def test_pipeline_state_merges_concurrent_instance_marks(tmp_path):
    path = tmp_path / "state.json"
    a = PipelineState(path)
    b = PipelineState(path)
    a.mark_done("ingest", "a")
    b.mark_done("ingest", "b")
    a.save()
    b.save()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert set(data["ingest"]) == {"a", "b"}


def _isolate_pageindex(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "piroot"
    trees = root / "PageIndex" / "extracted_trees"
    mds = root / "PageIndex" / "extracted_mds"
    manifest = root / "PageIndex" / "indexed_manifest.json"
    lock = root / "PageIndex" / "indexed_manifest.json.lock"
    monkeypatch.setattr(pageindex_ingest_hook, "REPO_ROOT", root)
    monkeypatch.setattr(pageindex_ingest_hook, "PAGEINDEX_DIR", root / "PageIndex")
    monkeypatch.setattr(pageindex_ingest_hook, "TREES_DIR", trees)
    monkeypatch.setattr(pageindex_ingest_hook, "MDS_DIR", mds)
    monkeypatch.setattr(pageindex_ingest_hook, "MANIFEST_FILE", manifest)
    monkeypatch.setattr(pageindex_ingest_hook, "LOCK_FILE", lock)
    return root, trees, mds, manifest


def test_pageindex_freshness_atomic_outputs_and_full_paper_id(tmp_path, monkeypatch):
    root, trees, mds, manifest = _isolate_pageindex(tmp_path, monkeypatch)
    md = tmp_path / "source.md"
    long_id = "averylongpaperidentifier" * 3 + "--0123456789abcdef"
    md.write_text("# Introduction\n\n" + ("first text. " * 20) + "\n# Methods\n\n" + ("method text. " * 20), encoding="utf-8")

    first = pageindex_ingest_hook.hook_pageindex_index(md, paper_id=long_id)
    assert first["status"] == "completed"
    tree = trees / f"{long_id}.tree.json"
    assert tree.is_file()
    assert long_id in first["doc_id"]
    assert not list(trees.glob("*.tmp"))
    assert (mds / f"{long_id}.md").is_file()
    first_tree = tree.read_text(encoding="utf-8")

    second = pageindex_ingest_hook.hook_pageindex_index(md, paper_id=long_id)
    assert second["status"] == "already_indexed"

    md.write_text("# Introduction\n\n" + ("changed text. " * 20) + "\n# Methods\n\n" + ("method text. " * 20), encoding="utf-8")
    third = pageindex_ingest_hook.hook_pageindex_index(md, paper_id=long_id)
    assert third["status"] == "completed"
    assert tree.read_text(encoding="utf-8") != first_tree

    tree.unlink()
    fourth = pageindex_ingest_hook.hook_pageindex_index(md, paper_id=long_id)
    assert fourth["status"] == "completed"
    assert tree.is_file()
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert f"{long_id}.md" in data["indexed"]


def test_pageindex_failed_input_records_failure_without_tree(tmp_path, monkeypatch):
    root, trees, mds, manifest = _isolate_pageindex(tmp_path, monkeypatch)
    bad = tmp_path / "bad.md"
    bad.write_text("tiny", encoding="utf-8")
    result = pageindex_ingest_hook.hook_pageindex_index(bad, paper_id="bad--0123456789abcdef")
    assert result["status"] == "failed"
    assert not (trees / "bad--0123456789abcdef.tree.json").exists()
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert "bad--0123456789abcdef.md" in data["failed"]


def test_watcher_filename_acceptance_and_dry_run_writes_nothing(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "watch"
    folder.mkdir()
    valid_legacy = folder / "Smith_2024_Multi_word_legacy_title.pdf"
    valid_actual = folder / "Smith_2024_Multi_word_Title_0123456789.pdf"
    raw = folder / "incoming_scan.pdf"
    hidden = folder / ".hidden_2024_x.pdf"
    partial = folder / "Smith_2024_Title_0123456789.pdf.part"
    for p in [valid_legacy, valid_actual, raw, hidden, partial]:
        p.write_bytes(b"%PDF-1.4\n")

    found = ingest_watch._find_new_pdfs(folder, 0, {})
    assert set(found) == {valid_legacy, valid_actual}

    monkeypatch.setattr(ingest_watch, "LOG_DIR", tmp_path / "watch-state")
    monkeypatch.setattr(ingest_watch, "STATE_FILE", tmp_path / "watch-state" / "state.json")
    monkeypatch.setattr(ingest_watch, "LOG_FILE", tmp_path / "watch-state" / "log")
    monkeypatch.setattr(ingest_watch, "PID_FILE", tmp_path / "watch-state" / "pid")
    monkeypatch.setattr(ingest_watch, "LOCK_FILE", tmp_path / "watch-state" / "lock")
    monkeypatch.setattr(sys, "argv", ["ingest_watch.py", "--folder", str(folder), "--once", "--dry-run"])
    assert ingest_watch._main() == 0
    out = capsys.readouterr().out
    assert str(valid_legacy) in out
    assert str(valid_actual) in out
    assert not (tmp_path / "watch-state").exists()


def test_watcher_deferred_and_missing_markers_do_not_increment_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest_watch, "LOG_DIR", tmp_path / "watch-state")
    monkeypatch.setattr(ingest_watch, "STATE_FILE", tmp_path / "watch-state" / "state.json")
    monkeypatch.setattr(ingest_watch, "LOG_FILE", tmp_path / "watch-state" / "log")
    pdf = tmp_path / "Smith_2024_Title_0123456789.pdf"
    pdf.write_bytes(b"one")
    state = {"processed": {}, "failures": {}}
    unresolved = {"done": set(), "failed": set(), "deferred": {str(pdf.resolve())}}
    for _ in range(3):
        ingest_watch._record_batch(state, [pdf], unresolved)
        assert state["failures"] == {}
        assert state["processed"] == {}

    failed_once = {"done": set(), "failed": {str(pdf.resolve())}, "deferred": set()}
    ingest_watch._record_batch(state, [pdf], failed_once)
    assert state["failures"][str(pdf.resolve())]["count"] == 1
    data = json.loads((tmp_path / "watch-state" / "state.json").read_text(encoding="utf-8"))
    assert data["failures"][str(pdf.resolve())]["count"] == 1


def test_prepass_cache_reused_by_ai_phase_and_missing_summary_revalidates(tmp_path, monkeypatch):
    ext, pdf_root, raw_dir, out_dir, extract_calls = _extractor(tmp_path, monkeypatch)
    hook_calls, tree_dir = _fake_pageindex(tmp_path, monkeypatch)
    pdf = pdf_root / "nested" / "paper.pdf"
    _write_pdf(pdf, "prepass flow")
    fp_map = ingest_parallel._run_fingerprint_map([pdf], pdf_root, False, False)
    state = PipelineState(tmp_path / "state.json")

    prepass = ingest_parallel._bulk_raw_prepass(
        ext, [pdf], 1, False, state, skip_pageindex=False, fp_map=fp_map
    )
    assert prepass["prepass_ok"] == 1
    assert extract_calls["extract"] == 1
    first = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, False, False, False, False, fp_map))
    assert first["ok"] == 1
    assert extract_calls["extract"] == 1
    pid = fp_map[pdf]["paper_id"]
    assert (raw_dir / f"{pid}.md").is_file()
    assert (out_dir / "uncategorized" / f"{pid}.md").is_file()
    assert (tree_dir / f"{pid}.tree.json").is_file()

    (out_dir / "uncategorized" / f"{pid}.md").unlink()
    second = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, False, False, False, False, fp_map))
    assert second["ok"] == 1
    assert extract_calls["extract"] == 1
    assert (out_dir / "uncategorized" / f"{pid}.md").is_file()


def test_provider_outage_three_passes_is_deferred_not_cached_or_failed(tmp_path, monkeypatch):
    ext, pdf_root, raw_dir, out_dir, _ = _extractor(tmp_path, monkeypatch)
    pdfs = []
    for name in ["a.pdf", "b.pdf", "c.pdf"]:
        pdf = pdf_root / name
        _write_pdf(pdf, name)
        pdfs.append(pdf)
    state = PipelineState(tmp_path / "state.json")
    fp_map = ingest_parallel._run_fingerprint_map(pdfs, pdf_root, False, False)

    def outage(*args, **kwargs):
        return "provider_unavailable", {"pdf": str(args[1]), "error": "provider down", "retryable": True}

    monkeypatch.setattr(ingest_parallel, "_process_one", outage)
    for _ in range(3):
        result = asyncio.run(ingest_parallel._run_all(pdfs, ext, state, 1, False, False, False, False, fp_map))
        assert result["deferred_provider"] >= 2
        assert result["ok"] == 0
        assert result["failed"] == 0
    assert state.stats() == {}


def test_missing_pageindex_result_does_not_fallback_to_stale_tree(tmp_path):
    stale = tmp_path / "stale.tree.json"
    stale.write_text("old", encoding="utf-8")
    raw = tmp_path / "raw.md"
    raw.write_text("x" * 200, encoding="utf-8")
    payload = {"paper_id": "pid", "raw_path": str(raw), "pageindex_tree": None}
    assert not ingest_parallel._outputs_valid(
        payload,
        "pid",
        {"raw": raw, "summary": tmp_path / "summary.md", "tree": stale},
        skip_summary=True,
        skip_pageindex=False,
    )


def test_pipeline_state_clear_does_not_resurrect_deleted_key_on_merge(tmp_path):
    path = tmp_path / "state.json"
    a = PipelineState(path)
    a.mark_done("ingest", "delete-me")
    a.save()
    b = PipelineState(path)
    a.clear("ingest", "delete-me")
    b.mark_done("ingest", "keep-me")
    b.save()
    a.save()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert set(data["ingest"]) == {"keep-me"}


def test_cross_process_pipeline_lock_serializes_and_merges_cli_marks(tmp_path):
    state_path = tmp_path / "pipeline_state.json"
    script = """
import sys, time
sys.path.insert(0, {rw!r})
from pipeline_state import PipelineState, pipeline_job_lock
key = sys.argv[2]
with pipeline_job_lock(sys.argv[1]):
    state = PipelineState(sys.argv[1])
    state.mark_done('ingest', key)
    time.sleep(0.05)
    state.save()
""".format(rw=str(Path(__file__).resolve().parents[1]))
    import subprocess
    procs = [
        subprocess.Popen([sys.executable, "-c", script, str(state_path), key], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        for key in ["proc-a", "proc-b"]
    ]
    for proc in procs:
        out, err = proc.communicate(timeout=10)
        assert proc.returncode == 0, err.decode()
    data = json.loads(state_path.read_text(encoding="utf-8"))
    assert set(data["ingest"]) == {"proc-a", "proc-b"}


def test_pageindex_pdf_hook_uses_supplied_fingerprint_and_markdown_hash(tmp_path, monkeypatch):
    root, trees, mds, manifest = _isolate_pageindex(tmp_path, monkeypatch)
    pdf = tmp_path / "paper.pdf"
    _write_pdf(pdf, "1 Introduction\n\nA paper body with enough text for PageIndex extraction.")
    md = tmp_path / "paper.md"
    md.write_text("# Introduction\n\n" + ("pdf extraction text. " * 20), encoding="utf-8")
    pid = "paper--0123456789abcdef"
    first = pageindex_ingest_hook.hook_pageindex_index(
        pdf, md_path=md, paper_id=pid, pdf_fingerprint="supplied-fp"
    )
    assert first["status"] == "completed"
    entry = json.loads(manifest.read_text(encoding="utf-8"))["indexed"][f"{pid}.pdf"]
    assert entry["pdf_fingerprint"] == "supplied-fp"
    assert entry["markdown_sha256"] == hashlib.sha256(md.read_bytes()).hexdigest()
    assert (mds / f"{pid}.md").read_text(encoding="utf-8") == md.read_text(encoding="utf-8")
    assert (trees / f"{pid}.tree.json").is_file()

    md.write_text("# Introduction\n\n" + ("changed extraction text. " * 20), encoding="utf-8")
    second = pageindex_ingest_hook.hook_pageindex_index(
        pdf, md_path=md, paper_id=pid, pdf_fingerprint="supplied-fp"
    )
    assert second["status"] == "completed"


def test_watcher_run_ingest_classifies_exact_done_failed_deferred_markers(tmp_path, monkeypatch):
    pdf_done = tmp_path / "Smith_2024_Done_0123456789.pdf"
    pdf_fail = tmp_path / "Smith_2024_Fail_0123456789.pdf"
    pdf_defer = tmp_path / "Smith_2024_Defer_0123456789.pdf"
    for pdf in [pdf_done, pdf_fail, pdf_defer]:
        pdf.write_bytes(b"%PDF-1.4\n")

    class Result:
        returncode = 1
        stdout = (
            f"__DONE__\t{pdf_done.resolve()}\n"
            f"__FAILED__\t{pdf_fail.resolve()}\n"
            f"__DEFERRED__\t{pdf_defer.resolve()}\n"
        )
        stderr = "batch exited"

    monkeypatch.setattr(ingest_watch.subprocess, "run", lambda *a, **k: Result())
    monkeypatch.setattr(ingest_watch, "_log", lambda msg: None)
    markers = ingest_watch._run_ingest([pdf_done, pdf_fail, pdf_defer], 1, False)
    assert markers == {
        "done": {str(pdf_done.resolve())},
        "failed": {str(pdf_fail.resolve())},
        "deferred": {str(pdf_defer.resolve())},
    }


def test_input_changed_during_processing_is_deferred_and_not_completion_marked(tmp_path, monkeypatch):
    ext, pdf_root, raw_dir, out_dir, _ = _extractor(tmp_path, monkeypatch)
    pdf = pdf_root / "paper.pdf"
    _write_pdf(pdf, "before")
    state = PipelineState(tmp_path / "state.json")
    fp_map = ingest_parallel._run_fingerprint_map([pdf], pdf_root, False, False)

    def changing_worker(*args, **kwargs):
        _write_pdf(pdf, "after")
        return "ok", {"paper_id": fp_map[pdf]["paper_id"]}

    monkeypatch.setattr(ingest_parallel, "_process_one", changing_worker)
    result = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, False, False, False, False, fp_map))
    assert result["deferred_provider"] == 1
    assert result["ok"] == 0
    assert state.stats() == {}


def test_prepass_and_skip_prepass_produce_same_canonical_artifacts(tmp_path, monkeypatch):
    results = {}
    for label in ["with-prepass", "skip-prepass"]:
        case = tmp_path / label
        ext, pdf_root, raw_dir, out_dir, _ = _extractor(case, monkeypatch)
        hook_calls, tree_dir = _fake_pageindex(case, monkeypatch)
        pdf = pdf_root / "nested" / "same.pdf"
        _write_pdf(pdf, "same input")
        fp_map = ingest_parallel._run_fingerprint_map([pdf], pdf_root, False, False)
        state = PipelineState(case / "state.json")
        if label == "with-prepass":
            prepass = ingest_parallel._bulk_raw_prepass(ext, [pdf], 1, False, state, False, fp_map)
            assert prepass["prepass_ok"] == 1
        result = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, False, False, False, False, fp_map))
        assert result["ok"] == 1
        pid = fp_map[pdf]["paper_id"]
        results[label] = {
            "raw_name": (raw_dir / f"{pid}.md").name,
            "raw_text": (raw_dir / f"{pid}.md").read_text(encoding="utf-8"),
            "summary_name": (out_dir / "uncategorized" / f"{pid}.md").name,
            "summary_text": (out_dir / "uncategorized" / f"{pid}.md").read_text(encoding="utf-8"),
            "tree_name": (tree_dir / f"{pid}.tree.json").name,
            "sidecar_name": (ext.text_folder / f"{pid}.summary.json").name,
        }
    assert results["with-prepass"] == results["skip-prepass"]


def test_top_level_hashed_name_is_not_double_hashed_and_id_stays_within_filename_limit(tmp_path):
    root = tmp_path.resolve()
    top = root / "Smith_2024_Title_0123456789.pdf"
    assert paper_id_for(top, root) == "Smith_2024_Title_0123456789"
    long_name = "é" * 200 + ".pdf"
    nested = root / "nested" / long_name
    pid = paper_id_for(nested, root)
    assert len((pid + ".md").encode("utf-8")) < 255
    assert "--" in pid


def _pdf_label(pdf_path) -> str:
    import fitz
    with fitz.open(str(pdf_path)) as doc:
        return "-".join(doc[0].get_text("text").split()) or "empty"


def _content_dependent_extractor(ext, monkeypatch):
    counter = getattr(ext, "_test_extract_calls", None)

    def text_for(pdf_path):
        return f"content-{_pdf_label(pdf_path)}\n" + ("x" * 300)

    def variable_extract(pdf_path, pdf_part, target_path, force=False):
        if counter is not None:
            counter["extract"] += 1
        text = text_for(pdf_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(text, encoding="utf-8")
        return text

    monkeypatch.setattr(ext, "_extract_raw_text_impl", variable_extract)
    return text_for



def test_a_b_a_rollback_never_accepts_mutable_outputs_from_prior_content(tmp_path, monkeypatch):
    ext, pdf_root, raw_dir, out_dir, extract_calls = _extractor(tmp_path, monkeypatch)
    _fake_pageindex(tmp_path, monkeypatch)
    expected_text = _content_dependent_extractor(ext, monkeypatch)
    pdf = pdf_root / "nested" / "same.pdf"
    state = PipelineState(tmp_path / "state.json")

    _write_pdf(pdf, "version A")
    map_a = ingest_parallel._run_fingerprint_map([pdf], pdf_root, False, False)
    result_a = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, False, False, False, False, map_a))
    assert result_a["ok"] == 1
    text_a = expected_text(pdf)

    _write_pdf(pdf, "version B")
    map_b = ingest_parallel._run_fingerprint_map([pdf], pdf_root, False, False)
    result_b = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, False, False, False, False, map_b))
    assert result_b["ok"] == 1
    pid = map_b[pdf]["paper_id"]
    raw_path = raw_dir / f"{pid}.md"
    assert raw_path.read_text(encoding="utf-8") != text_a

    _write_pdf(pdf, "version A")
    map_a2 = ingest_parallel._run_fingerprint_map([pdf], pdf_root, False, False)
    paths = ext.paper_paths(pdf, pid)
    cached = state.get("ingest", ingest_parallel._ingest_slot(paths))
    assert cached is not None
    assert not ingest_parallel._outputs_valid(
        cached["payload"], pid, paths,
        skip_summary=False, skip_pageindex=False, allow_no_text=True,
        input_fingerprint=map_a2[pdf]["ingest_fp"],
    )
    result_a2 = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, False, False, False, False, map_a2))
    assert result_a2["ok"] == 1
    assert result_a2["skipped_cache"] == 0
    assert extract_calls["extract"] == 3
    assert raw_path.read_text(encoding="utf-8") == text_a


def test_raw_publish_then_summary_failure_keeps_raw_ownership_without_accepting_old_summary(tmp_path, monkeypatch):
    ext, pdf_root, raw_dir, out_dir, extract_calls = _extractor(tmp_path, monkeypatch)
    _fake_pageindex(tmp_path, monkeypatch)
    expected_text = _content_dependent_extractor(ext, monkeypatch)
    pdf = pdf_root / "nested" / "same.pdf"
    state = PipelineState(tmp_path / "state.json")

    _write_pdf(pdf, "version A")
    map_a = ingest_parallel._run_fingerprint_map([pdf], pdf_root, False, False)
    assert asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, False, False, False, False, map_a))["ok"] == 1
    pid = map_a[pdf]["paper_id"]
    paths = ext.paper_paths(pdf, pid)
    raw_path = raw_dir / f"{pid}.md"
    text_a = expected_text(pdf)

    _write_pdf(pdf, "version B")
    map_b = ingest_parallel._run_fingerprint_map([pdf], pdf_root, False, False)

    def failing_summary(*args, **kwargs):
        raise RuntimeError("summary exploded")
    monkeypatch.setattr(ext, "_generate_and_validate_summary", failing_summary)
    failed = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, False, False, False, False, map_b))
    assert failed["error"] == 1
    text_b = expected_text(pdf)
    assert raw_path.read_text(encoding="utf-8") == text_b
    assert raw_path.read_text(encoding="utf-8") != text_a

    raw_cached = state.get("raw_prepass", ingest_parallel._raw_slot(paths))
    assert ingest_parallel._outputs_valid(
        raw_cached["payload"], pid, paths,
        skip_summary=True, skip_pageindex=False,
        input_fingerprint=map_b[pdf]["raw_fp"], require_tree=False,
    )
    ingest_cached = state.get("ingest", ingest_parallel._ingest_slot(paths))
    assert not ingest_parallel._outputs_valid(
        ingest_cached["payload"], pid, paths,
        skip_summary=False, skip_pageindex=False, allow_no_text=True,
        input_fingerprint=map_b[pdf]["ingest_fp"],
    )

    def working_summary(full_text, pdf_name, *a, **k):
        return "## Summary\n\nok\n\n## Key Findings\n\nok\n"
    monkeypatch.setattr(ext, "_generate_and_validate_summary", working_summary)
    before = extract_calls["extract"]
    recovered = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, False, False, False, False, map_b))
    assert recovered["ok"] == 1
    assert extract_calls["extract"] == before

    _write_pdf(pdf, "version A")
    map_a2 = ingest_parallel._run_fingerprint_map([pdf], pdf_root, False, False)
    reverted = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, False, False, False, False, map_a2))
    assert reverted["ok"] == 1
    assert raw_path.read_text(encoding="utf-8") == text_a


def test_optional_missing_sidecar_still_validates_and_checkpoint_is_minimal(tmp_path, monkeypatch):
    ext, pdf_root, raw_dir, out_dir, extract_calls = _extractor(tmp_path, monkeypatch)
    _fake_pageindex(tmp_path, monkeypatch)
    pdf = pdf_root / "paper.pdf"
    _write_pdf(pdf, "single stage")
    monkeypatch.setattr(ext, "_generate_and_validate_summary", lambda *a, **k: "## Summary\n\nok\n\n## Key Findings\n\nok\n")
    pid = paper_id_for(pdf, pdf_root)
    sidecar = ext.text_folder / f"{pid}.summary.json"
    sidecar.write_text('{"stale": true}', encoding="utf-8")
    state = PipelineState(tmp_path / "state.json")
    fp_map = ingest_parallel._run_fingerprint_map([pdf], pdf_root, False, False)
    first = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, False, False, False, False, fp_map))
    assert first["ok"] == 1
    assert sidecar.read_text(encoding="utf-8") == '{"stale": true}'
    payload = state.get("ingest", ingest_parallel._ingest_slot(ext.paper_paths(pdf, pid)))["payload"]
    assert "sidecar" not in payload["stamps"]
    forbidden = {"ai_structured_summary", "images", "text", "full_raw_text", "error"}
    assert forbidden.isdisjoint(payload)
    assert set(payload) <= {"schema", "paper_id", "input_fingerprint", "raw_input_fingerprint", "ingest_input_fingerprint", "flags", "paths", "stamps", "skipped_no_text"}
    before = extract_calls["extract"]
    second = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, False, False, False, False, fp_map))
    assert second["skipped_cache"] == 1
    assert extract_calls["extract"] == before


def test_force_reextracts_raw_even_without_prepass(tmp_path, monkeypatch):
    ext, pdf_root, raw_dir, out_dir, extract_calls = _extractor(tmp_path, monkeypatch)
    _fake_pageindex(tmp_path, monkeypatch)
    pdf = pdf_root / "paper.pdf"
    _write_pdf(pdf, "force input")
    state = PipelineState(tmp_path / "state.json")
    fp_map = ingest_parallel._run_fingerprint_map([pdf], pdf_root, False, False)
    assert asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, False, False, False, False, fp_map))["ok"] == 1
    assert extract_calls["extract"] == 1
    forced = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, False, True, False, False, fp_map))
    assert forced["ok"] == 1
    assert extract_calls["extract"] == 2


def test_fingerprint_bytes_read_once_across_prepass_and_ai_phase_for_270_pdfs(tmp_path, monkeypatch):
    ext, pdf_root, raw_dir, out_dir, extract_calls = _extractor(tmp_path, monkeypatch)
    _fake_pageindex(tmp_path, monkeypatch)
    monkeypatch.setattr(pdf_extractor, "_extract_header_doi", lambda *a, **k: None)
    pdfs = []
    for i in range(270):
        pdf = pdf_root / f"paper_{i:03d}.pdf"
        pdf.write_bytes(b"%PDF-1.4\n" + bytes([i % 256]) * 32)
        pdfs.append(pdf)
    import builtins
    real_open = builtins.open
    opens = {"pdfs": 0}

    def counting_open(file, *args, **kwargs):
        if str(file).endswith(".pdf"):
            opens["pdfs"] += 1
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", counting_open)
    state = PipelineState(tmp_path / "state.json")
    fp_map = ingest_parallel._run_fingerprint_map(pdfs, pdf_root, False, False)
    prepass = ingest_parallel._bulk_raw_prepass(ext, pdfs, 4, False, state, False, fp_map)
    assert prepass["prepass_ok"] == 270
    result = asyncio.run(ingest_parallel._run_all(pdfs, ext, state, 4, False, False, False, False, fp_map))
    assert result["ok"] == 270
    assert opens["pdfs"] == 270


def test_watcher_unchanged_processed_poll_uses_no_pdf_byte_reads(tmp_path, monkeypatch):
    folder = tmp_path / "watch"
    folder.mkdir()
    pdf = folder / "Smith_2024_Title_0123456789.pdf"
    pdf.write_bytes(b"%PDF-1.4\npayload")
    stamp = ingest_watch._stat_stamp(pdf)
    processed = {str(pdf.resolve()): list(stamp)}
    import builtins
    real_open = builtins.open

    def forbidden_pdf_open(file, *args, **kwargs):
        if str(file).endswith(".pdf"):
            raise AssertionError("unchanged watcher poll read PDF bytes")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", forbidden_pdf_open)
    assert ingest_watch._find_new_pdfs(folder, time.time(), processed) == []
    assert ingest_watch._scan_pdf_stamps(folder, time.time(), processed) == []


def test_watcher_replacement_after_worker_is_not_marked_done_and_failure_counts_are_stamp_scoped(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest_watch, "LOG_DIR", tmp_path / "watch-state")
    monkeypatch.setattr(ingest_watch, "STATE_FILE", tmp_path / "watch-state" / "state.json")
    monkeypatch.setattr(ingest_watch, "LOG_FILE", tmp_path / "watch-state" / "log")
    monkeypatch.setattr(ingest_watch, "_log", lambda msg: None)
    pdf = tmp_path / "Smith_2024_Title_0123456789.pdf"
    pdf.write_bytes(b"first")
    key = str(pdf.resolve())
    first_stamp = list(ingest_watch._stat_stamp(pdf))
    state = {"processed": {}, "failures": {}}

    pdf.write_bytes(b"replacement-after-worker")
    ingest_watch._record_batch(state, [pdf], {"done": {key}, "failed": set(), "deferred": set()}, {key: first_stamp})
    assert key not in state["processed"]

    pdf.write_bytes(b"bad one")
    bad1_stamp = list(ingest_watch._stat_stamp(pdf))
    ingest_watch._record_batch(state, [pdf], {"done": set(), "failed": {key}, "deferred": set()}, {key: bad1_stamp})
    assert state["failures"][key]["count"] == 1
    pdf.write_bytes(b"bad two is a fresh replacement")
    bad2_stamp = list(ingest_watch._stat_stamp(pdf))
    ingest_watch._record_batch(state, [pdf], {"done": set(), "failed": {key}, "deferred": set()}, {key: bad2_stamp})
    assert state["failures"][key]["count"] == 1
    assert state["failures"][key]["stamp"] == bad2_stamp


def test_pageindex_changed_input_during_parse_leaves_old_tree_and_indexed_manifest(tmp_path, monkeypatch):
    root, trees, mds, manifest = _isolate_pageindex(tmp_path, monkeypatch)
    md = tmp_path / "paper.md"
    original_text = "# Introduction\n\n" + ("alpha text. " * 30)
    changed_text = "# Introduction\n\n" + ("bravo text. " * 30)
    concurrent_text = "# Introduction\n\n" + ("charlie text. " * 30)
    md.write_text(original_text, encoding="utf-8")
    first = pageindex_ingest_hook.hook_pageindex_index(md)
    assert first["status"] == "completed"
    key = "paper.md"
    tree = trees / "paper.tree.json"
    original_tree = tree.read_bytes()
    original_entry = json.loads(manifest.read_text(encoding="utf-8"))["indexed"][key]

    md.write_text(changed_text, encoding="utf-8")
    real_parse = pageindex_ingest_hook.parse_markdown_to_tree

    def changing_parse(*args, **kwargs):
        result = real_parse(*args, **kwargs)
        md.write_text(concurrent_text, encoding="utf-8")
        return result

    monkeypatch.setattr(pageindex_ingest_hook, "parse_markdown_to_tree", changing_parse)
    second = pageindex_ingest_hook.hook_pageindex_index(md)
    assert second["status"] == "failed"
    assert "input changed" in second["error"]
    assert tree.read_bytes() == original_tree
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["indexed"][key] == original_entry
    assert key in data["failed"]
    assert not list(trees.glob("*.stage"))


def test_pageindex_supplied_pdf_fingerprint_uses_stat_recheck_not_pdf_rehash(tmp_path, monkeypatch):
    root, trees, mds, manifest = _isolate_pageindex(tmp_path, monkeypatch)
    pdf = tmp_path / "paper.pdf"
    _write_pdf(pdf, "1 Introduction\n\nA paper body with enough text for PageIndex extraction.")
    md = tmp_path / "paper.md"
    md.write_text("# Introduction\n\n" + ("pdf extraction text. " * 20), encoding="utf-8")

    def no_pdf_sha256(path):
        if Path(path).suffix.lower() == ".pdf":
            raise AssertionError("supplied fingerprint should avoid PDF rehash")
        return pageindex_ingest_hook._sha256_file.__wrapped__(path) if hasattr(pageindex_ingest_hook._sha256_file, "__wrapped__") else hashlib.sha256(Path(path).read_bytes()).hexdigest()

    monkeypatch.setattr(pageindex_ingest_hook, "_sha256_file", no_pdf_sha256)
    result = pageindex_ingest_hook.hook_pageindex_index(pdf, md_path=md, pdf_fingerprint="supplied-fp")
    assert result["status"] == "completed"
    assert f"paper.pdf" in json.loads(manifest.read_text(encoding="utf-8"))["indexed"]


def test_pageindex_sync_all_does_not_replace_fresh_pdf_tree_with_derived_markdown(tmp_path, monkeypatch):
    root, trees, mds, manifest = _isolate_pageindex(tmp_path, monkeypatch)
    raw_dir = root / "research-wiki" / "raw" / "papers"
    raw_dir.mkdir(parents=True)
    pdf = tmp_path / "paper.pdf"
    _write_pdf(pdf, "1 Introduction\n\nA paper body with enough text for PageIndex extraction.")
    md = raw_dir / "paper.md"
    md.write_text("# Introduction\n\n" + ("same extracted text. " * 20), encoding="utf-8")
    first = pageindex_ingest_hook.hook_pageindex_index(pdf, md_path=md, pdf_fingerprint="fp")
    assert first["status"] == "completed"
    tree_bytes = (trees / "paper.tree.json").read_bytes()

    calls = {"hook": 0}
    real_hook = pageindex_ingest_hook.hook_pageindex_index
    def counting_hook(*args, **kwargs):
        calls["hook"] += 1
        return real_hook(*args, **kwargs)
    monkeypatch.setattr(pageindex_ingest_hook, "hook_pageindex_index", counting_hook)
    pageindex_ingest_hook.sync_all_raw_papers()
    assert calls["hook"] == 0
    assert (trees / "paper.tree.json").read_bytes() == tree_bytes


def test_pageindex_symlink_alias_does_not_migrate_to_target_identity(tmp_path, monkeypatch):
    root, trees, mds, manifest = _isolate_pageindex(tmp_path, monkeypatch)
    target = tmp_path / "targetname.md"
    target.write_text("# Introduction\n\n" + ("target text. " * 30), encoding="utf-8")
    alias = tmp_path / "alias.md"
    alias.symlink_to(target)
    result = pageindex_ingest_hook.hook_pageindex_index(alias)
    assert result["status"] == "completed"
    assert (trees / "alias.tree.json").is_file()
    assert not (trees / "targetname.tree.json").exists()
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert "alias.md" in data["indexed"]
    assert "targetname.md" not in data["indexed"]


def test_raw_publish_os_replace_error_is_error_not_no_text(tmp_path, monkeypatch):
    ext, pdf_root, raw_dir, out_dir, _ = _extractor(tmp_path, monkeypatch)
    pdf = pdf_root / "paper.pdf"
    _write_pdf(pdf, "write failure")
    target = ext.paper_paths(pdf)["raw"]

    def failing_replace(*args, **kwargs):
        raise OSError("simulated replace failure")
    monkeypatch.setattr(pdf_extractor.os, "replace", failing_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        ext._extract_raw_text(pdf, None, target, force=True)
    assert not target.exists()


def test_update_index_failure_is_not_completion_marked(tmp_path, monkeypatch):
    ext, pdf_root, raw_dir, out_dir, _ = _extractor(tmp_path, monkeypatch)
    _fake_pageindex(tmp_path, monkeypatch)
    pdf = pdf_root / "paper.pdf"
    _write_pdf(pdf, "index failure")
    monkeypatch.setattr(ext, "update_wiki_indexes", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("index exploded")))
    state = PipelineState(tmp_path / "state.json")
    fp_map = ingest_parallel._run_fingerprint_map([pdf], pdf_root, False, False)
    result = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, False, False, False, False, fp_map))
    assert result["error"] == 1
    assert result["ok"] == 0
    assert "index update failed" in result["errors"][0]["error"]
    assert state.stats().get("ingest", 0) == 0


def test_outputs_valid_rejects_arbitrary_checkpoint_paths(tmp_path):
    raw = tmp_path / "raw.md"
    summary = tmp_path / "summary.md"
    tree = tmp_path / "tree.json"
    for path in [raw, summary, tree]:
        path.write_text("x" * 200, encoding="utf-8")
    paths = {"raw": raw, "summary": summary, "tree": tree}
    payload = {
        "schema": 2,
        "paper_id": "pid",
        "input_fingerprint": "fp",
        "flags": {"skip_summary": False, "skip_pageindex": False},
        "paths": {"raw": str(tmp_path / "elsewhere.md"), "summary": str(summary.resolve()), "tree": str(tree.resolve())},
        "stamps": {
            "raw": list(ingest_parallel._stat_stamp(raw)),
            "summary": list(ingest_parallel._stat_stamp(summary)),
            "tree": list(ingest_parallel._stat_stamp(tree)),
        },
    }
    assert not ingest_parallel._outputs_valid(payload, "pid", paths, skip_summary=False, skip_pageindex=False, input_fingerprint="fp")


def test_cli_dedupes_explicit_pdf_files_in_input_order_for_dry_run(tmp_path, capsys):
    pdf_root = tmp_path / "data"
    pdf_root.mkdir()
    first = pdf_root / "a.pdf"
    second = pdf_root / "b.pdf"
    first.write_bytes(b"%PDF-1.4\na")
    second.write_bytes(b"%PDF-1.4\nb")
    rc = ingest_parallel.main([
        "--pdf-folder", str(pdf_root), "--dry-run",
        str(second), str(first), str(second),
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "PDFs found     : 2" in out
    assert out.count(str(second)) == 1
    assert out.index(str(second)) < out.index(str(first))


def test_top_level_overlong_name_gets_collision_safe_bounded_id(tmp_path):
    root = tmp_path.resolve()
    long_name = "a" * 230 + ".pdf"
    pdf = root / long_name
    pid = paper_id_for(pdf, root)
    assert pid != pdf.stem
    assert "--" in pid
    for suffix in [".md", ".summary.json", ".tree.json"]:
        assert len((pid + suffix).encode("utf-8")) < 220


def test_watcher_legacy_processed_record_adopted_only_when_unchanged_since_checkpoint(tmp_path):
    folder = tmp_path / "watch"
    folder.mkdir()
    pdf = folder / "Smith_2024_Title_0123456789.pdf"
    pdf.write_bytes(b"legacy")
    key = str(pdf.resolve())
    checkpoint = pdf.stat().st_mtime + 1
    assert ingest_watch._find_new_pdfs(folder, checkpoint, [key]) == []
    assert ingest_watch._find_new_pdfs(folder, 0, [key]) == [pdf]


def test_force_with_prepass_does_not_extract_same_pdf_twice(tmp_path, monkeypatch):
    ext, pdf_root, raw_dir, out_dir, extract_calls = _extractor(tmp_path, monkeypatch)
    _fake_pageindex(tmp_path, monkeypatch)
    pdf = pdf_root / "paper.pdf"
    _write_pdf(pdf, "force prepass")
    fp_map = ingest_parallel._run_fingerprint_map([pdf], pdf_root, False, False)
    state = PipelineState(tmp_path / "state.json")
    prepass = ingest_parallel._bulk_raw_prepass(ext, [pdf], 1, True, state, False, fp_map)
    assert prepass["prepass_ok"] == 1
    assert extract_calls["extract"] == 1
    result = asyncio.run(ingest_parallel._run_all(
        [pdf], ext, state, 1, False, True, False, False, fp_map, prepass_used=True
    ))
    assert result["ok"] == 1
    assert extract_calls["extract"] == 1


def test_cached_raw_replaced_during_processing_is_deferred_not_completion_marked(tmp_path, monkeypatch):
    ext, pdf_root, raw_dir, out_dir, extract_calls = _extractor(tmp_path, monkeypatch)
    _fake_pageindex(tmp_path, monkeypatch)
    pdf = pdf_root / "paper.pdf"
    _write_pdf(pdf, "stable input")
    fp_map = ingest_parallel._run_fingerprint_map([pdf], pdf_root, False, False)
    state = PipelineState(tmp_path / "state.json")
    first = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, False, False, False, False, fp_map))
    assert first["ok"] == 1
    pid = fp_map[pdf]["paper_id"]
    summary = out_dir / "uncategorized" / f"{pid}.md"
    raw = raw_dir / f"{pid}.md"
    summary.unlink()

    original_summary = ext._generate_and_validate_summary
    def corrupting_summary(*args, **kwargs):
        raw.write_text("externally replaced raw", encoding="utf-8")
        return original_summary(*args, **kwargs)
    monkeypatch.setattr(ext, "_generate_and_validate_summary", corrupting_summary)
    result = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, False, False, False, False, fp_map))
    assert result["deferred_provider"] == 1
    assert result["ok"] == 0
    paths = ext.paper_paths(pdf, pid)
    cached = state.get("ingest", ingest_parallel._ingest_slot(paths))
    assert not ingest_parallel._outputs_valid(
        cached["payload"], pid, paths,
        skip_summary=False, skip_pageindex=False, allow_no_text=True,
        input_fingerprint=fp_map[pdf]["ingest_fp"], raw_fingerprint=fp_map[pdf]["raw_fp"],
    )


def test_raw_prepass_version_is_v10_and_bump_invalidates_fingerprints(tmp_path, monkeypatch):
    assert ingest_parallel.RAW_PREPASS_VERSION == "raw-prepass:v10-digital-fidelity"

    ext, pdf_root, raw_dir, out_dir, extract_calls = _extractor(tmp_path, monkeypatch)
    _fake_pageindex(tmp_path, monkeypatch)
    pdf = pdf_root / "fidelity_paper.pdf"
    _write_pdf(pdf, "digital fidelity fingerprint check " * 10)

    state = PipelineState(tmp_path / "state.json")
    fp_v10 = ingest_parallel._run_fingerprint_map([pdf], pdf_root, False, False)
    first = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, False, False, False, False, fp_v10))
    assert first["ok"] == 1
    assert extract_calls["extract"] == 1

    pid = fp_v10[pdf]["paper_id"]
    paths = ext.paper_paths(pdf, pid)
    cached = state.get("ingest", ingest_parallel._ingest_slot(paths))
    assert cached is not None

    monkeypatch.setattr(ingest_parallel, "RAW_PREPASS_VERSION", "raw-prepass:v11-test-bump")
    fp_bumped = ingest_parallel._run_fingerprint_map([pdf], pdf_root, False, False)
    assert fp_bumped[pdf]["raw_fp"] != fp_v10[pdf]["raw_fp"]
    assert fp_bumped[pdf]["ingest_fp"] != fp_v10[pdf]["ingest_fp"]
    assert not ingest_parallel._outputs_valid(
        cached["payload"], pid, paths,
        skip_summary=False, skip_pageindex=False, allow_no_text=True,
        input_fingerprint=fp_bumped[pdf]["ingest_fp"], raw_fingerprint=fp_bumped[pdf]["raw_fp"],
    )

    prepass = ingest_parallel._bulk_raw_prepass(ext, [pdf], 1, False, state, False, fp_bumped)
    assert prepass["prepass_ok"] == 1
    assert extract_calls["extract"] == 2


def test_fidelity_manifest_only_written_after_atomic_publish_and_records_unresolved(tmp_path, monkeypatch):
    import os
    import fitz

    pdf_root = tmp_path / "data"
    raw_dir = tmp_path / "raw" / "papers"
    out_dir = tmp_path / "wiki" / "sources"
    pdf_root.mkdir(parents=True)

    ext = ResearchPaperExtractor(
        pdf_folder=str(pdf_root),
        output_folder=str(out_dir),
        text_folder=str(raw_dir),
    )
    monkeypatch.setattr(pdf_extractor, "_resolve_verified_metadata", lambda *a, **k: (None, {}))
    monkeypatch.setattr(pdf_extractor, "_resolve_citation_bundle", lambda *a, **k: None)

    clean_pdf = pdf_root / "clean_digital.pdf"
    _write_pdf(
        clean_pdf,
        "Wheat nitrogen transporter TaNRT2.1 enhances nitrate uptake across field trials. " * 6,
    )
    clean_text = raw_dir / "clean_digital.md"
    manifest_path = ext._resolve_fidelity_manifest_path(clean_text)
    assert manifest_path == tmp_path / "raw" / "extraction_fidelity_manifest.json"

    real_replace = os.replace

    def fail_on_target_publish(src, dst):
        if Path(dst) == clean_text:
            raise OSError("simulated atomic replace failure")
        return real_replace(src, dst)

    monkeypatch.setattr(pdf_extractor.os, "replace", fail_on_target_publish)
    with pytest.raises(OSError, match="simulated atomic replace failure"):
        ext._extract_raw_text(clean_pdf, None, clean_text, force=True)

    assert not clean_text.exists()
    assert not manifest_path.exists()
    assert list(raw_dir.glob("*.tmp")) == []

    monkeypatch.setattr(pdf_extractor.os, "replace", real_replace)

    unresolved_pdf = pdf_root / "scanned_tr3.pdf"
    doc = fitz.open()
    pg = doc.new_page(width=612, height=792)
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 200, 200), False)
    pix.clear_with(255)
    pg.insert_image(fitz.Rect(10, 10, 600, 780), pixmap=pix)
    pg.insert_text((72, 120), "GARBAGE_OCR_INVISIBLE_TEXT", fontsize=11, render_mode=3)
    doc.save(unresolved_pdf)
    doc.close()

    unresolved_text = raw_dir / "scanned_tr3.md"
    result = ext._extract_raw_text(unresolved_pdf, None, unresolved_text, force=True)
    assert result == ""
    assert not unresolved_text.exists()
    assert list(raw_dir.glob("*.tmp")) == []
    assert manifest_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = manifest["papers"]["scanned_tr3"]
    assert entry["extraction_status"] == "unresolved"
    assert entry["pdf_path"] == str(unresolved_pdf)
    assert entry["raw_path"] == ""
    assert [f["page"] for f in entry["flagged_pages"]] == [1]
    assert "raw_prepass_version" in entry
