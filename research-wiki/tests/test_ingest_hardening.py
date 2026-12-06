import asyncio
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import ingest_parallel
import pdf_extractor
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
    monkeypatch.setattr(pdf_extractor, "_resolve_verified_metadata", lambda *a, **k: (None, {}))
    monkeypatch.setattr(pdf_extractor, "_resolve_citation_bundle", lambda *a, **k: None)
    ext._test_extract_calls = calls
    return ext, pdf_root, raw_dir, out_dir, calls


def test_nested_same_names_canonical_outputs_and_unchanged_rerun_zero_extractions(tmp_path, monkeypatch):
    ext, pdf_root, raw_dir, out_dir, extract_calls = _extractor(tmp_path, monkeypatch)
    pdf_a = pdf_root / "a" / "same.pdf"
    pdf_b = pdf_root / "b" / "same.pdf"
    _write_pdf(pdf_a, "paper a")
    _write_pdf(pdf_b, "paper b")
    pdfs = [pdf_a, pdf_b]
    fp_map = ingest_parallel._run_fingerprint_map(pdfs, pdf_root, True)
    state = PipelineState(tmp_path / "state.json")

    first = asyncio.run(ingest_parallel._run_all(pdfs, ext, state, 2, True, False, False, fp_map=fp_map))
    assert first["ok"] == 2
    assert extract_calls["extract"] == 2

    ids = {fp_map[p]["paper_id"] for p in pdfs}
    assert len(ids) == 2
    assert all("--" in pid for pid in ids)
    for pid in ids:
        assert (raw_dir / f"{pid}.md").is_file()

    second = asyncio.run(ingest_parallel._run_all(pdfs, ext, state, 2, True, False, False, fp_map=fp_map))
    assert second["skipped_cache"] == 2
    assert extract_calls["extract"] == 2


def test_changed_pdf_does_not_accept_old_outputs_and_extractor_exception_not_marked_done(tmp_path, monkeypatch):
    ext, pdf_root, raw_dir, out_dir, calls = _extractor(tmp_path, monkeypatch)
    pdf = pdf_root / "nested" / "paper.pdf"
    _write_pdf(pdf, "first")
    fp_map = ingest_parallel._run_fingerprint_map([pdf], pdf_root, True)
    state = PipelineState(tmp_path / "state.json")
    first = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, True, False, False, fp_map=fp_map))
    assert first["ok"] == 1
    pid = fp_map[pdf]["paper_id"]
    raw_path = raw_dir / f"{pid}.md"
    old_raw = raw_path.read_text(encoding="utf-8")

    _write_pdf(pdf, "changed source")
    monkeypatch.setattr(ext, "_extract_raw_text_impl", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("extractor exploded")))
    changed_map = ingest_parallel._run_fingerprint_map([pdf], pdf_root, True)
    second = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, True, False, False, fp_map=changed_map))
    assert second["error"] == 1
    assert second["ok"] == 0
    assert raw_path.read_text(encoding="utf-8") == old_raw
    cached = state.get("ingest", ingest_parallel._ingest_slot(ext.paper_paths(pdf, pid)))
    assert cached is not None
    assert not ingest_parallel._outputs_valid(
        cached["payload"], pid, ext.paper_paths(pdf, pid),
        skip_summary=True, allow_no_text=True,
        input_fingerprint=changed_map[pdf]["ingest_fp"],
    )


def test_preexisting_unverified_output_never_short_circuits_extraction(tmp_path, monkeypatch):
    ext, pdf_root, raw_dir, out_dir, calls = _extractor(tmp_path, monkeypatch)
    pdf = pdf_root / "paper.pdf"
    _write_pdf(pdf, "content")
    pid = paper_id_for(pdf, pdf_root)
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / f"{pid}.md").write_text("stale raw", encoding="utf-8")

    state = PipelineState(tmp_path / "state.json")
    fp_map = ingest_parallel._run_fingerprint_map([pdf], pdf_root, True)
    result = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, True, False, False, fp_map=fp_map))
    assert result["ok"] == 1
    assert calls["extract"] == 1
    assert (raw_dir / f"{pid}.md").read_text(encoding="utf-8") != "stale raw"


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


def test_ingest_folder_finds_uppercase_pdf_extensions(tmp_path, capsys):
    (tmp_path / "upper.PDF").write_bytes(b"%PDF fixture")
    (tmp_path / "lower.pdf").write_bytes(b"%PDF fixture")
    (tmp_path / "not-a-pdf.PDF").mkdir()

    assert ingest_parallel.main(["--pdf-folder", str(tmp_path), "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "PDFs found     : 2" in output
    assert "upper.PDF" in output
    assert "lower.pdf" in output
    assert "not-a-pdf.PDF" not in output


@pytest.mark.parametrize("mode", ["raw", "all"])
def test_legacy_extractor_finds_uppercase_pdf_extensions(tmp_path, monkeypatch, mode):
    extractor, pdf_root, _, _, _ = _extractor(tmp_path, monkeypatch)
    pdf = pdf_root / "upper.PDF"
    pdf.write_bytes(b"%PDF fixture")
    seen = []

    if mode == "raw":
        monkeypatch.setattr(
            extractor, "_extract_raw_text",
            lambda path, *args, **kwargs: seen.append(path) or "fixture",
        )
        extractor.extract_all_raw(max_workers=1)
    else:
        monkeypatch.setattr(extractor, "_validate_runtime_config", lambda: None)
        monkeypatch.setattr(extractor, "rename_pdf_if_needed", lambda path: path)
        monkeypatch.setattr(extractor.logger, "print_run_summary", lambda: None)
        monkeypatch.setattr(
            extractor, "process_single_pdf",
            lambda path, *args, **kwargs: seen.append(path) or {"extraction_method": "fixture"},
        )
        extractor._process_all_pdfs_unlocked(skip_summary=True)

    assert seen == [pdf]


def test_fingerprint_map_hashes_more_than_lru_capacity_once_per_pdf(tmp_path):
    import pipeline_state
    pdfs = []
    for i in range(270):
        pdf = tmp_path / f"p{i}.pdf"
        pdf.write_bytes(f"pdf-{i}".encode())
        pdfs.append(pdf)
    pipeline_state._cached_file_hasher.cache_clear()
    ingest_parallel._run_fingerprint_map(pdfs, tmp_path, True)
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


def test_prepass_cache_reused_by_ai_phase(tmp_path, monkeypatch):
    ext, pdf_root, raw_dir, out_dir, extract_calls = _extractor(tmp_path, monkeypatch)
    pdf = pdf_root / "nested" / "paper.pdf"
    _write_pdf(pdf, "prepass flow")
    fp_map = ingest_parallel._run_fingerprint_map([pdf], pdf_root, True)
    state = PipelineState(tmp_path / "state.json")

    prepass = ingest_parallel._bulk_raw_prepass(
        ext, [pdf], 1, False, state, fp_map=fp_map
    )
    assert prepass["prepass_ok"] == 1
    assert extract_calls["extract"] == 1
    first = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, True, False, False, fp_map=fp_map))
    assert first["ok"] == 1
    assert extract_calls["extract"] == 1
    pid = fp_map[pdf]["paper_id"]
    assert (raw_dir / f"{pid}.md").is_file()


def test_provider_outage_three_passes_is_deferred_not_cached_or_failed(tmp_path, monkeypatch):
    ext, pdf_root, raw_dir, out_dir, _ = _extractor(tmp_path, monkeypatch)
    pdfs = []
    for name in ["a.pdf", "b.pdf", "c.pdf"]:
        pdf = pdf_root / name
        _write_pdf(pdf, name)
        pdfs.append(pdf)
    state = PipelineState(tmp_path / "state.json")
    fp_map = ingest_parallel._run_fingerprint_map(pdfs, pdf_root, True)

    def outage(*args, **kwargs):
        return "provider_unavailable", {"pdf": str(args[1]), "error": "provider down", "retryable": True}

    monkeypatch.setattr(ingest_parallel, "_process_one", outage)
    for _ in range(3):
        result = asyncio.run(ingest_parallel._run_all(pdfs, ext, state, 1, True, False, False, fp_map=fp_map))
        assert result["deferred_provider"] >= 2
        assert result["ok"] == 0
        assert result["failed"] == 0
    assert state.stats() == {}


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


def test_input_changed_during_processing_is_deferred_and_not_completion_marked(tmp_path, monkeypatch):
    ext, pdf_root, raw_dir, out_dir, _ = _extractor(tmp_path, monkeypatch)
    pdf = pdf_root / "paper.pdf"
    _write_pdf(pdf, "before")
    state = PipelineState(tmp_path / "state.json")
    fp_map = ingest_parallel._run_fingerprint_map([pdf], pdf_root, True)

    def changing_worker(*args, **kwargs):
        _write_pdf(pdf, "after")
        return "ok", {"paper_id": fp_map[pdf]["paper_id"]}

    monkeypatch.setattr(ingest_parallel, "_process_one", changing_worker)
    result = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, True, False, False, fp_map=fp_map))
    assert result["deferred_provider"] == 1
    assert result["ok"] == 0
    assert state.stats() == {}


def test_prepass_and_skip_prepass_produce_same_canonical_artifacts(tmp_path, monkeypatch):
    results = {}
    for label in ["with-prepass", "skip-prepass"]:
        case = tmp_path / label
        ext, pdf_root, raw_dir, out_dir, _ = _extractor(case, monkeypatch)
        pdf = pdf_root / "nested" / "same.pdf"
        _write_pdf(pdf, "same input")
        fp_map = ingest_parallel._run_fingerprint_map([pdf], pdf_root, True)
        state = PipelineState(case / "state.json")
        if label == "with-prepass":
            prepass = ingest_parallel._bulk_raw_prepass(ext, [pdf], 1, False, state, fp_map=fp_map)
            assert prepass["prepass_ok"] == 1
        result = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, True, False, False, fp_map=fp_map))
        assert result["ok"] == 1
        pid = fp_map[pdf]["paper_id"]
        results[label] = {
            "raw_name": (raw_dir / f"{pid}.md").name,
            "raw_text": (raw_dir / f"{pid}.md").read_text(encoding="utf-8"),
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
    expected_text = _content_dependent_extractor(ext, monkeypatch)
    pdf = pdf_root / "nested" / "same.pdf"
    state = PipelineState(tmp_path / "state.json")

    _write_pdf(pdf, "version A")
    map_a = ingest_parallel._run_fingerprint_map([pdf], pdf_root, True)
    result_a = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, True, False, False, fp_map=map_a))
    assert result_a["ok"] == 1
    text_a = expected_text(pdf)

    _write_pdf(pdf, "version B")
    map_b = ingest_parallel._run_fingerprint_map([pdf], pdf_root, True)
    result_b = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, True, False, False, fp_map=map_b))
    assert result_b["ok"] == 1
    pid = map_b[pdf]["paper_id"]
    raw_path = raw_dir / f"{pid}.md"
    assert raw_path.read_text(encoding="utf-8") != text_a

    _write_pdf(pdf, "version A")
    map_a2 = ingest_parallel._run_fingerprint_map([pdf], pdf_root, True)
    paths = ext.paper_paths(pdf, pid)
    cached = state.get("ingest", ingest_parallel._ingest_slot(paths))
    assert cached is not None
    assert not ingest_parallel._outputs_valid(
        cached["payload"], pid, paths,
        skip_summary=True, allow_no_text=True,
        input_fingerprint=map_a2[pdf]["ingest_fp"],
    )
    result_a2 = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, True, False, False, fp_map=map_a2))
    assert result_a2["ok"] == 1
    assert result_a2["skipped_cache"] == 0
    assert extract_calls["extract"] == 3
    assert raw_path.read_text(encoding="utf-8") == text_a


def test_optional_missing_sidecar_still_validates_and_checkpoint_is_minimal(tmp_path, monkeypatch):
    ext, pdf_root, raw_dir, out_dir, extract_calls = _extractor(tmp_path, monkeypatch)
    pdf = pdf_root / "paper.pdf"
    _write_pdf(pdf, "single stage")
    pid = paper_id_for(pdf, pdf_root)
    state = PipelineState(tmp_path / "state.json")
    fp_map = ingest_parallel._run_fingerprint_map([pdf], pdf_root, True)
    first = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, True, False, False, fp_map=fp_map))
    assert first["ok"] == 1
    payload = state.get("ingest", ingest_parallel._ingest_slot(ext.paper_paths(pdf, pid)))["payload"]
    forbidden = {"ai_structured_summary", "images", "text", "full_raw_text", "error"}
    assert forbidden.isdisjoint(payload)
    assert set(payload) <= {"schema", "paper_id", "input_fingerprint", "raw_input_fingerprint", "ingest_input_fingerprint", "flags", "paths", "stamps", "skipped_no_text"}
    before = extract_calls["extract"]
    second = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, True, False, False, fp_map=fp_map))
    assert second["skipped_cache"] == 1
    assert extract_calls["extract"] == before


def test_force_reextracts_raw_even_without_prepass(tmp_path, monkeypatch):
    ext, pdf_root, raw_dir, out_dir, extract_calls = _extractor(tmp_path, monkeypatch)
    pdf = pdf_root / "paper.pdf"
    _write_pdf(pdf, "force input")
    state = PipelineState(tmp_path / "state.json")
    fp_map = ingest_parallel._run_fingerprint_map([pdf], pdf_root, True)
    assert asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, True, False, False, fp_map=fp_map))["ok"] == 1
    assert extract_calls["extract"] == 1
    forced = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, True, True, False, fp_map=fp_map))
    assert forced["ok"] == 1
    assert extract_calls["extract"] == 2


def test_fingerprint_bytes_read_once_across_prepass_and_ai_phase_for_270_pdfs(tmp_path, monkeypatch):
    ext, pdf_root, raw_dir, out_dir, extract_calls = _extractor(tmp_path, monkeypatch)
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
    fp_map = ingest_parallel._run_fingerprint_map(pdfs, pdf_root, True)
    prepass = ingest_parallel._bulk_raw_prepass(ext, pdfs, 4, False, state, fp_map=fp_map)
    assert prepass["prepass_ok"] == 270
    result = asyncio.run(ingest_parallel._run_all(pdfs, ext, state, 4, True, False, False, fp_map=fp_map))
    assert result["ok"] == 270
    assert opens["pdfs"] == 270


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


def test_outputs_valid_rejects_arbitrary_checkpoint_paths(tmp_path):
    raw = tmp_path / "raw.md"
    summary = tmp_path / "summary.md"
    for path in [raw, summary]:
        path.write_text("x" * 200, encoding="utf-8")
    paths = {"raw": raw, "summary": summary}
    payload = {
        "schema": 2,
        "paper_id": "pid",
        "input_fingerprint": "fp",
        "flags": {"skip_summary": False},
        "paths": {"raw": str(tmp_path / "elsewhere.md"), "summary": str(summary.resolve())},
        "stamps": {
            "raw": list(ingest_parallel._stat_stamp(raw)),
            "summary": list(ingest_parallel._stat_stamp(summary)),
        },
    }
    assert not ingest_parallel._outputs_valid(payload, "pid", paths, skip_summary=False, input_fingerprint="fp")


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
    for suffix in [".md", ".summary.json"]:
        assert len((pid + suffix).encode("utf-8")) < 220


def test_force_with_prepass_does_not_extract_same_pdf_twice(tmp_path, monkeypatch):
    ext, pdf_root, raw_dir, out_dir, extract_calls = _extractor(tmp_path, monkeypatch)
    pdf = pdf_root / "paper.pdf"
    _write_pdf(pdf, "force prepass")
    fp_map = ingest_parallel._run_fingerprint_map([pdf], pdf_root, True)
    state = PipelineState(tmp_path / "state.json")
    prepass = ingest_parallel._bulk_raw_prepass(ext, [pdf], 1, True, state, fp_map=fp_map)
    assert prepass["prepass_ok"] == 1
    assert extract_calls["extract"] == 1
    result = asyncio.run(ingest_parallel._run_all(
        [pdf], ext, state, 1, True, True, False, fp_map=fp_map, prepass_used=True
    ))
    assert result["ok"] == 1
    assert extract_calls["extract"] == 1


def test_cached_raw_replaced_during_processing_is_deferred_not_completion_marked(tmp_path, monkeypatch):
    ext, pdf_root, raw_dir, out_dir, extract_calls = _extractor(tmp_path, monkeypatch)
    pdf = pdf_root / "paper.pdf"
    _write_pdf(pdf, "stable input")
    fp_map = ingest_parallel._run_fingerprint_map([pdf], pdf_root, True)
    state = PipelineState(tmp_path / "state.json")
    prepass = ingest_parallel._bulk_raw_prepass(ext, [pdf], 1, False, state, fp_map=fp_map)
    assert prepass["prepass_ok"] == 1
    pid = fp_map[pdf]["paper_id"]
    raw = raw_dir / f"{pid}.md"

    def corrupting_worker(*args, **kwargs):
        raw.write_text("externally replaced raw", encoding="utf-8")
        return "ok", {"paper_id": pid, "raw_path": str(raw)}

    monkeypatch.setattr(ingest_parallel, "_process_one", corrupting_worker)
    result = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, True, False, False, fp_map=fp_map))
    assert result["deferred_provider"] == 1
    assert result["ok"] == 0
    paths = ext.paper_paths(pdf, pid)
    # A deferred paper must not leave a completion mark a later run would trust.
    assert state.get("ingest", ingest_parallel._ingest_slot(paths)) is None


def test_raw_prepass_version_is_v10_and_bump_invalidates_fingerprints(tmp_path, monkeypatch):
    assert ingest_parallel.RAW_PREPASS_VERSION == "raw-prepass:v10-digital-fidelity"

    ext, pdf_root, raw_dir, out_dir, extract_calls = _extractor(tmp_path, monkeypatch)
    pdf = pdf_root / "fidelity_paper.pdf"
    _write_pdf(pdf, "digital fidelity fingerprint check " * 10)

    state = PipelineState(tmp_path / "state.json")
    fp_v10 = ingest_parallel._run_fingerprint_map([pdf], pdf_root, True)
    first = asyncio.run(ingest_parallel._run_all([pdf], ext, state, 1, True, False, False, fp_map=fp_v10))
    assert first["ok"] == 1
    assert extract_calls["extract"] == 1

    pid = fp_v10[pdf]["paper_id"]
    paths = ext.paper_paths(pdf, pid)
    cached = state.get("ingest", ingest_parallel._ingest_slot(paths))
    assert cached is not None

    monkeypatch.setattr(ingest_parallel, "RAW_PREPASS_VERSION", "raw-prepass:v11-test-bump")
    fp_bumped = ingest_parallel._run_fingerprint_map([pdf], pdf_root, True)
    assert fp_bumped[pdf]["raw_fp"] != fp_v10[pdf]["raw_fp"]
    assert fp_bumped[pdf]["ingest_fp"] != fp_v10[pdf]["ingest_fp"]
    assert not ingest_parallel._outputs_valid(
        cached["payload"], pid, paths,
        skip_summary=True, allow_no_text=True,
        input_fingerprint=fp_bumped[pdf]["ingest_fp"], raw_fingerprint=fp_bumped[pdf]["raw_fp"],
    )

    prepass = ingest_parallel._bulk_raw_prepass(ext, [pdf], 1, False, state, fp_map=fp_bumped)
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
