import shutil
import subprocess
import sys
from pathlib import Path

import pytest


WIKI_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def checkout(tmp_path):
    wiki = tmp_path / "research suite" / "research-wiki"
    wiki.mkdir(parents=True)
    return wiki


def test_build_summary_reads_raw_paper_next_to_script(checkout, tmp_path):
    script = checkout / "build_summary.py"
    shutil.copyfile(WIKI_ROOT / script.name, script)
    raw = checkout / "raw/papers/vpc_transgene_free"
    raw.mkdir(parents=True)
    paper = (
        "Ana_Luisa_Garcia-Oliveira_2025_The_importance_of_genotyping_within_the_"
        "climate-smart_plant_breeding_value_chain_3c3050f9fd.md"
    )
    (raw / paper).write_text("", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(script)], cwd=tmp_path, check=True, capture_output=True, text=True
    )

    assert "All quotes verified:" in result.stdout


def test_dispatch_uses_home_for_spec_and_checkout_for_chunks(checkout, tmp_path, monkeypatch):
    script = checkout / "dispatch_batch.py"
    shutil.copyfile(WIKI_ROOT / script.name, script)
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    spec = home / ".mirasim/skills/graphify/skills/kiro/references/extraction-spec.md"
    spec.parent.mkdir(parents=True)
    spec.write_text("```\nFiles (chunk CHUNK_NUM of TOTAL_CHUNKS)\n```\n", encoding="utf-8")
    output = checkout / "graphify-out"
    output.mkdir()
    (output / ".graphify_chunk_00_files.txt").write_text("sample.md", encoding="utf-8")

    subprocess.run(
        [sys.executable, str(script), "0", "0"], cwd=tmp_path, check=True, capture_output=True
    )

    prompt = (output / ".graphify_chunk_00_prompt.txt").read_text(encoding="utf-8")
    assert "sample.md" in prompt
    assert str(output / ".graphify_chunk_00.json") in prompt


@pytest.mark.parametrize("name", ["detached_launcher.py", "launch_daemon.py"])
def test_driver_launcher_has_no_machine_specific_path(name):
    source = (WIKI_ROOT / name).read_text(encoding="utf-8")
    assert "/Users/" not in source
