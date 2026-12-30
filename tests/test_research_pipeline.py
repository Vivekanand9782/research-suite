"""Offline checks of the pipeline runner and coding-agent entry points."""

import runpy
import subprocess
from pathlib import Path
from unittest.mock import ANY, Mock, call

import pytest
import yaml

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
RUNNER = "scripts/research_pipeline.py"
SKILL = ".agents/skills/research/SKILL.md"


@pytest.mark.parametrize(
    ("path", "argument_marker"),
    [
        (SKILL, None),
        (".claude/commands/research.md", "$ARGUMENTS"),
        (".cursor/commands/research.md", None),
        (".gemini/commands/research.toml", "{{args}}"),
        (".github/prompts/research.prompt.md", None),
        (".github/skills/research/SKILL.md", None),
        (".grok/skills/research/SKILL.md", None),
        (".windsurf/workflows/research.md", None),
        (".opencode/commands/research.md", "$ARGUMENTS"),
        (".qwen/commands/research.md", "{{args}}"),
        (".kiro/skills/research/SKILL.md", None),
        (".codex/prompts/research.md", "$ARGUMENTS"),
    ],
)
def test_agent_entry_point(path, argument_marker):
    text = (ROOT / path).read_text(encoding="utf-8")
    if path.endswith(".toml"):
        metadata = tomllib.loads(text)
        instructions = metadata["prompt"]
    elif path == ".cursor/commands/research.md":
        metadata = None
        instructions = text
    else:
        header, frontmatter, instructions = text.split("---", 2)
        assert not header.strip()
        metadata = yaml.safe_load(frontmatter)
    if metadata is not None:
        assert metadata["description"]
        if path.endswith("SKILL.md"):
            assert metadata["name"] == "research"
    assert RUNNER in instructions
    if path != SKILL:
        assert SKILL in instructions
    if argument_marker:
        assert argument_marker in instructions


@pytest.fixture
def main():
    return runpy.run_path(str(ROOT / RUNNER))["main"]


@pytest.fixture
def run(monkeypatch):
    process = Mock(return_value=subprocess.CompletedProcess([], 0))
    monkeypatch.setattr(subprocess, "run", process)
    return process


@pytest.mark.parametrize(
    ("args", "topic", "question"),
    [
        (["  wheat rust  "], "wheat rust", "wheat rust"),
        (["wheat rust", "Which varieties resist it?"], "wheat rust", "Which varieties resist it?"),
        (["wheat rust", "  "], "wheat rust", "wheat rust"),
        (["--", "-topic; $(echo text)", "--question"], "-topic; $(echo text)", "--question"),
    ],
)
def test_runner_passes_literal_arguments(main, run, args, topic, question):
    assert main(args) == 0
    assert run.call_args_list == [
        call(
            ["paper-agent", "scrape-hybrid", "--yes", "--output-dir", ANY, "--", topic],
            check=False,
        ),
        call(["rag-query", "--", question], check=False),
    ]


def test_runner_keeps_separate_reports_and_checkpoints_per_topic(main, run):
    root = Path("pipeline_output") / "hybrid_discovery"
    for args in (["Wheat / Rust"], [" Wheat / Rust ", "More detail?"], ["Wheat Rust"]):
        assert main(args) == 0
    first, repeat, other = [Path(invocation.args[0][4]) for invocation in run.call_args_list[::2]]

    assert first == repeat
    assert first != other
    assert first.parent == other.parent == root
    assert first.name.startswith("wheat-rust-")
    assert other.name.startswith("wheat-rust-")


@pytest.mark.parametrize("args", [[], ["   "], ["topic", "question", "extra"]])
def test_runner_rejects_invalid_arguments(main, run, args):
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    run.assert_not_called()


def test_runner_stops_after_failed_ingestion(main, run, capsys):
    run.return_value = subprocess.CompletedProcess([], 17)

    assert main(["wheat rust"]) == 17
    run.assert_called_once_with(
        ["paper-agent", "scrape-hybrid", "--yes", "--output-dir", ANY, "--", "wheat rust"],
        check=False,
    )
    assert "Paper discovery and ingestion failed (exit status 17)" in capsys.readouterr().err


def test_runner_reports_failed_query(main, run, capsys):
    run.side_effect = [
        subprocess.CompletedProcess([], 0),
        subprocess.CompletedProcess([], 9),
    ]

    assert main(["wheat rust"]) == 9
    assert "Research Wiki query failed (exit status 9)" in capsys.readouterr().err


def test_runner_explains_missing_cli(main, run, capsys):
    run.side_effect = FileNotFoundError

    assert main(["wheat rust"]) == 127
    run.assert_called_once()
    assert "Could not find paper-agent" in capsys.readouterr().err
