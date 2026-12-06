import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


WIKI_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(params=["detached_launcher.py", "launch_daemon.py"])
def launcher(tmp_path, request):
    wiki = tmp_path / "suite" / "research-wiki"
    wiki.mkdir(parents=True)
    script = wiki / request.param
    shutil.copyfile(WIKI_ROOT / script.name, script)
    shutil.copyfile(WIKI_ROOT / "launcher_env.py", wiki / "launcher_env.py")
    (wiki / "driver.sh").write_text(
        'printf "%s\\n" "$HCNSEC_KEYS" "$DRIVER_SETTING" > "$RESULT_PATH"\n'
    )
    return script


def run_launcher(launcher, result_path, **env):
    return subprocess.run(
        [
            sys.executable,
            "-c",
            # Exercise the final exec synchronously without spawning a daemon.
            "import os, runpy, sys; "
            "os.fork = lambda: 0; os.setsid = lambda: None; "
            "sys.path.insert(0, sys.argv[1]); runpy.run_path(sys.argv[2])",
            str(launcher.parent),
            str(launcher),
        ],
        cwd=result_path.parent,
        env={"PATH": os.defpath, "RESULT_PATH": str(result_path), **env},
        capture_output=True,
        text=True,
        timeout=10,
    )


@pytest.mark.parametrize(
    ("wiki_env", "exported", "expected"),
    [
        (None, {}, "suite-key"),
        ("'wiki-a; wiki-b, wiki-c\nwiki-d'", {}, "wiki-a,wiki-b,wiki-c,wiki-d"),
        (
            "wiki-key",
            {"GENERAL_COMPUTE_API_KEYS": "exported-key", "HCNSEC_KEYS": "legacy-key"},
            "exported-key",
        ),
        ("wiki-key", {"HCNSEC_KEYS": "legacy-key"}, "legacy-key"),
    ],
)
def test_launcher_loads_and_passes_keys(launcher, tmp_path, wiki_env, exported, expected):
    wiki = launcher.parent
    (wiki.parent / ".env").write_text(
        "GENERAL_COMPUTE_API_KEYS=suite-key\nDRIVER_SETTING=loaded\n"
    )
    if wiki_env is not None:
        (wiki / ".env").write_text(f"GENERAL_COMPUTE_API_KEYS={wiki_env}\n")
    result_path = tmp_path / "result"

    result = run_launcher(launcher, result_path, **exported)

    assert result.returncode == 0, result.stderr
    assert result_path.read_text().splitlines() == [expected, "loaded"]


def test_launcher_accepts_legacy_hcnsec_keys(launcher, tmp_path):
    result_path = tmp_path / "result"

    result = run_launcher(launcher, result_path, HCNSEC_KEYS="legacy-key")

    assert result.returncode == 0, result.stderr
    assert result_path.read_text().splitlines()[0] == "legacy-key"


@pytest.mark.parametrize("dotenv_location", ["invoking-directory", "."])
def test_launcher_ignores_dotenv_outside_workspace(launcher, tmp_path, dotenv_location):
    cwd = tmp_path / "invoking-directory"
    cwd.mkdir()
    (tmp_path / dotenv_location / ".env").write_text("GENERAL_COMPUTE_API_KEYS=external-key\n")
    result_path = cwd / "result"

    result = run_launcher(launcher, result_path)

    assert result.returncode == 1
    assert "GENERAL_COMPUTE_API_KEYS" in result.stderr
    assert not result_path.exists()


def test_launcher_rejects_empty_key_list(launcher, tmp_path):
    result_path = tmp_path / "result"
    (launcher.parent / ".env").write_text("GENERAL_COMPUTE_API_KEYS=' , ; '\n")

    result = run_launcher(launcher, result_path)

    assert result.returncode == 1
    assert "GENERAL_COMPUTE_API_KEYS" in result.stderr
    assert not result_path.exists()
