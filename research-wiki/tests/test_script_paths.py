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
