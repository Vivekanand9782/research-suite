import os
import shutil
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if (REPO_ROOT / "src" / "config.py").exists():
    CONFIG_SOURCE = REPO_ROOT / "src" / "config.py"
else:
    CONFIG_SOURCE = REPO_ROOT / "paper_agent" / "src" / "config.py"


def test_config_defaults_are_source_relative_and_tracing_is_opt_in(tmp_path):
    workspace = tmp_path / "workspace"
    config_path = workspace / "paper_agent" / "src" / "config.py"
    config_path.parent.mkdir(parents=True)
    shutil.copy2(CONFIG_SOURCE, config_path)

    script = """
import importlib.util
import os
import pathlib
import sys
path = pathlib.Path(sys.argv[1])
spec = importlib.util.spec_from_file_location('isolated_config', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert module.WORKSPACE_ROOT == path.resolve().parents[2]
assert module.PAPER_AGENT_ROOT == path.resolve().parents[1]
assert module.SHARED_PDF_DIR == str(module.WORKSPACE_ROOT / 'data')
assert module.SOURCE_TITLES_WORKBOOK == module.PAPER_AGENT_ROOT / 'src' / 'source_titles.xlsx'
assert module.DEFAULT_EMAIL == ''
assert module.PAPER_SEARCH_MCP_DISCOVERY_ENABLED is True
assert module.PAPER_SEARCH_MCP_DISCOVERY_SOURCES == (
    'pubmed', 'pmc', 'europepmc'
)
assert module.PAPER_SEARCH_MCP_MAX_RESULTS_PER_SOURCE == 20
assert module.PAPER_SEARCH_MCP_MAX_WORKERS == 8
assert 'PAPER_SEARCH_MCP_UNPAYWALL_EMAIL' not in os.environ
assert 'LANGCHAIN_TRACING_V2' not in os.environ
"""
    env = dict(os.environ)
    for key in (
        "DEFAULT_EMAIL",
        "SHARED_PDF_DIR",
        "SOURCE_TITLES_WORKBOOK",
        "PAPER_AGENT_ENABLE_TRACING",
        "LANGCHAIN_TRACING_V2",
        "LANGCHAIN_PROJECT",
        "CORE_API_KEY",
        "CORE_API_KEYS",
        "SEMANTIC_SCHOLAR_API_KEYS",
        "UNPAYWALL_EMAIL",
        "PAPER_SEARCH_MCP_UNPAYWALL_EMAIL",
        "PAPER_SEARCH_MCP_CORE_API_KEY",
        "PAPER_SEARCH_MCP_SEMANTIC_SCHOLAR_API_KEY",
        "PAPER_SEARCH_MCP_DISCOVERY_ENABLED",
        "PAPER_SEARCH_MCP_DISCOVERY_SOURCES",
        "PAPER_SEARCH_MCP_MAX_RESULTS_PER_SOURCE",
        "PAPER_SEARCH_MCP_MAX_WORKERS",
    ):
        env.pop(key, None)
    result = subprocess.run(
        [sys.executable, "-c", script, str(config_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_config_bridges_existing_credentials_for_paper_search_mcp(tmp_path):
    workspace = tmp_path / "workspace"
    config_path = workspace / "paper_agent" / "src" / "config.py"
    config_path.parent.mkdir(parents=True)
    shutil.copy2(CONFIG_SOURCE, config_path)

    script = """
import importlib.util
import os
import pathlib
import sys
path = pathlib.Path(sys.argv[1])
spec = importlib.util.spec_from_file_location('isolated_config_bridge', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert os.environ['PAPER_SEARCH_MCP_UNPAYWALL_EMAIL'] == 'researcher@example.org'
assert os.environ['PAPER_SEARCH_MCP_CORE_API_KEY'] == 'core-one'
assert os.environ['PAPER_SEARCH_MCP_SEMANTIC_SCHOLAR_API_KEY'] == 's2-one'
"""
    env = dict(os.environ)
    for key in (
        "CORE_API_KEY",
        "UNPAYWALL_EMAIL",
        "PAPER_SEARCH_MCP_UNPAYWALL_EMAIL",
        "PAPER_SEARCH_MCP_CORE_API_KEY",
        "PAPER_SEARCH_MCP_SEMANTIC_SCHOLAR_API_KEY",
    ):
        env.pop(key, None)
    env["DEFAULT_EMAIL"] = "researcher@example.org"
    env["CORE_API_KEYS"] = "core-one,core-two"
    env["SEMANTIC_SCHOLAR_API_KEYS"] = "s2-one,s2-two"
    result = subprocess.run(
        [sys.executable, "-c", script, str(config_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_requirements_are_exactly_pinned():
    req_file = REPO_ROOT / "requirements.txt"
    if not req_file.exists():
        req_file = REPO_ROOT / "paper_agent" / "requirements.txt"
    requirements = req_file.read_text(encoding="utf-8").splitlines()
    package_lines = [
        line.strip()
        for line in requirements
        if line.strip() and not line.lstrip().startswith("#")
    ]

    assert package_lines
    assert all(line.count("==") == 1 for line in package_lines)
    assert any(line.startswith("numpy==") for line in package_lines)
    assert any(line.startswith("PyMuPDF==") for line in package_lines)
    assert any(line.startswith("paper-search-mcp==") for line in package_lines)
    assert any(line.startswith("playwright==") for line in package_lines)
    assert any(line.startswith("sentence-transformers==") for line in package_lines)


def test_tracked_readme_uses_credential_placeholders():
    readme_file = REPO_ROOT / "README.md"
    if not readme_file.exists():
        readme_file = REPO_ROOT / "paper_agent" / "README.md"
    readme = readme_file.read_text(encoding="utf-8")

    assert "GENERAL_COMPUTE_API_KEYS=<comma-separated-general-compute-keys>" in readme
    assert "TINYFISH_API_KEY=<tinyfish-api-key>" in readme



def test_config_supports_plural_tinyfish_keys_and_legacy_alias(tmp_path):
    workspace = tmp_path / "workspace"
    config_path = workspace / "paper_agent" / "src" / "config.py"
    config_path.parent.mkdir(parents=True)
    shutil.copy2(CONFIG_SOURCE, config_path)

    script = """
import importlib.util
import pathlib
import sys
path = pathlib.Path(sys.argv[1])
spec = importlib.util.spec_from_file_location('isolated_tinyfish_config', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert module.TINYFISH_API_KEYS == ['one', 'two', 'three', 'four']
assert module.TINYFISH_API_KEY == 'one'
assert module.TINYFISH_ENABLED is True
"""
    env = dict(os.environ)
    for key in ("TINYFISH_API_KEY", "TINYFISH_API_KEYS", "TINYFISH_ENABLED"):
        env.pop(key, None)
    env["TINYFISH_API_KEYS"] = "one,two three, four"
    result = subprocess.run(
        [sys.executable, "-c", script, str(config_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
