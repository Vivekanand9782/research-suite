from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPTS_DIR = Path(__file__).parents[1] / "scripts"
RUNNERS = (
    ("run_crispr_wheat_searches.sh", "01_landscape"),
    ("run_vpc_searches.sh", "01_landscape_definitions"),
)


def _fixture_root(tmp_path: Path, dns_exit: int) -> tuple[Path, Path]:
    root = tmp_path / "antigravity"
    source = root / "paper_agent" / "src"
    scripts = root / "paper_agent" / "scripts"
    source.mkdir(parents=True)
    scripts.mkdir(parents=True)

    sentinel = root / "main_invoked.txt"
    (scripts / "check_provider_dns.py").write_text(
        f"raise SystemExit({dns_exit})\n", encoding="utf-8"
    )
    (source / "main.py").write_text(
        """from pathlib import Path
import sys
Path(sys.argv[0]).parents[2].joinpath('main_invoked.txt').write_text('yes')
if len(sys.argv) > 1 and sys.argv[1] == 'scrape-hybrid':
    out = Path(sys.argv[sys.argv.index('--output-dir') + 1])
    out.mkdir(parents=True, exist_ok=True)
    (out / 'hybrid_final_to_download.md').write_text('# ranked\\n')
    print('Crossref request failed: nodename nor servname provided')
    print('Open Library request failed: temporary failure in name resolution')
raise SystemExit(0)
""",
        encoding="utf-8",
    )
    return root, sentinel


def _runner_env(root: Path, out: Path, only: str) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "ANTIGRAVITY_ROOT": str(root),
            "PAPER_AGENT_PYTHON": sys.executable,
            "OUT_ROOT": str(out),
            "PDF_DIR": str(root / "pdfs"),
            "LOCK_DIR": str(root / "batch.lock"),
            "ONLY": only,
            "FORCE": "1",
            "KEY_CONCURRENCY": "1",
            "WORKERS_PER_PIPELINE": "1",
            "DISCOVERY_ATTEMPTS": "1",
            "DOWNLOAD_WORKERS": "1",
            "GENERAL_COMPUTE_API_KEYS": "dummy-key-never-sent",
            "DNS_READINESS_ATTEMPTS": "1",
            "DNS_READINESS_DELAY_SECONDS": "0",
            "DNS_FAILURE_THRESHOLD": "2",
        }
    )
    return env


@pytest.mark.parametrize(("runner_name", "only"), RUNNERS)
def test_runner_blocks_before_launch_when_required_dns_is_unavailable(
    tmp_path: Path, runner_name: str, only: str
):
    root, sentinel = _fixture_root(tmp_path, dns_exit=75)
    out = root / "outputs"

    result = subprocess.run(
        ["bash", str(SCRIPTS_DIR / runner_name)],
        env=_runner_env(root, out, only),
        text=True,
        capture_output=True,
        timeout=20,
    )

    assert result.returncode == 75
    assert "no production jobs were launched" in result.stderr
    assert not sentinel.exists()
    assert not (root / "batch.lock").exists()
    assert not out.exists()


@pytest.mark.parametrize(("runner_name", "only"), RUNNERS)
def test_runner_quarantines_output_after_systemic_dns_failures(
    tmp_path: Path, runner_name: str, only: str
):
    root, sentinel = _fixture_root(tmp_path, dns_exit=0)
    out = root / "outputs"

    result = subprocess.run(
        ["bash", str(SCRIPTS_DIR / runner_name)],
        env=_runner_env(root, out, only),
        text=True,
        capture_output=True,
        timeout=20,
    )

    theme = out / only
    assert result.returncode == 1
    assert sentinel.exists()
    assert not (root / "batch.lock").exists()
    assert not (theme / ".discovery_complete").exists()
    assert not (theme / "hybrid_final_to_download.md").exists()
    assert (theme / "hybrid_final_to_download.dns_degraded_attempt_1.md").is_file()
    log = (theme / "discovery.log").read_text(encoding="utf-8")
    assert "Systemic DNS failure detected (2 events, threshold 2)" in log
    assert "Quarantined degraded ranked list" in log
