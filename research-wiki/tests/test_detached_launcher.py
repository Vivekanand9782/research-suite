import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


WIKI_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def wiki(tmp_path):
    wiki = tmp_path / "research-wiki"
    wiki.mkdir()
    for filename in ("driver.sh", "detached_launcher.py", "launcher_env.py"):
        shutil.copyfile(WIKI_ROOT / filename, wiki / filename)
    return wiki


def run_entry_point(wiki, executable, filename):
    return subprocess.run(
        [executable, str(wiki / filename)],
        cwd=wiki.parent,
        env={
            "PATH": os.pathsep.join((str(Path(sys.executable).parent), os.defpath)),
            "HCNSEC_KEYS": "test-key",
        },
        capture_output=True,
        text=True,
        timeout=10,
    )


@pytest.mark.parametrize(
    ("executable", "filename"),
    [("bash", "driver.sh"), (sys.executable, "detached_launcher.py")],
)
def test_missing_worklist_is_a_startup_error(wiki, executable, filename):
    result = run_entry_point(wiki, executable, filename)

    assert result.returncode == 1
    assert result.stderr == f"Error: missing agent_worklist.json (expected in {wiki})\n"
    assert "DETACHED_DRIVER_PID=" not in result.stdout
    if filename == "detached_launcher.py":
        assert result.stderr in (wiki / "driver.detached.log").read_text()


def test_launcher_propagates_driver_exit_code(wiki):
    (wiki / "driver.sh").write_text("echo 'startup failed' >&2\nexit 17\n")

    result = run_entry_point(wiki, sys.executable, "detached_launcher.py")

    assert result.returncode == 17
    assert result.stderr == "startup failed\n"
    assert result.stdout == ""


def test_launcher_returns_while_driver_is_running_in_new_session(wiki):
    (wiki / "agent_worklist.json").write_text("[]")
    (wiki / "raw" / "papers").mkdir(parents=True)
    (wiki / "ingest_agent.py").write_text(
        "import time\n"
        "from pathlib import Path\n"
        "for _ in range(200):\n"
        "    if Path('release').exists():\n"
        "        break\n"
        "    time.sleep(0.05)\n"
    )
    try:
        result = run_entry_point(wiki, sys.executable, "detached_launcher.py")

        assert result.returncode == 0, result.stderr
        assert result.stderr == ""
        prefix, pid = result.stdout.strip().split("=", 1)
        assert prefix == "DETACHED_DRIVER_PID"
        assert os.getsid(int(pid)) == int(pid)
    finally:
        (wiki / "release").touch()
