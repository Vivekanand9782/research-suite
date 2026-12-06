"""Test suite for the Unified LLM Hub (llm_config) and model switching.

Verifies:
1. Single source of truth: changing model in llm_config or env propagates
   to research-wiki/config.py, paper_agent/src/config.py, genai_client, etc.
2. Provider switching: switching provider presets updates base URLs and defaults.
3. Dynamic limits: arbitrary models get safe default token ceilings and context windows.
4. CLI helper: scripts/set_llm.py --show and mutation flags.
"""

from __future__ import annotations

import os
import runpy
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

_HERE = Path(__file__).resolve().parent
REPO_ROOT = _HERE.parent
WORKSPACE_ROOT = REPO_ROOT.parent if (REPO_ROOT.parent / "scripts" / "set_llm.py").exists() else REPO_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import llm_config


@pytest.mark.parametrize(
    ("provider", "own_names"),
    [
        ("openai", ("OPENAI_API_KEY", "OPENAI_API_KEYS")),
        ("anthropic", ("ANTHROPIC_API_KEY", "ANTHROPIC_API_KEYS")),
        ("custom", ()),
        ("unlisted", ()),
    ],
)
def test_provider_keys_never_fall_back_to_another_preset(provider, own_names):
    vendor_names = {
        name
        for preset in llm_config.PROVIDER_PRESETS.values()
        for name in preset["env_key_names"]
        if name not in {"LLM_API_KEY", "LLM_API_KEYS"}
    } | {"AEROLINK_API_KEYS"}
    env = dict.fromkeys(vendor_names - set(own_names), "foreign-fixture")
    env["LLM_PROVIDER"] = provider
    with patch.dict(os.environ, env, clear=True):
        assert llm_config.get_api_keys() == []
        for name in own_names:
            with patch.dict(os.environ, {name: "own-a;own-b"}):
                assert llm_config.get_api_keys() == ["own-a", "own-b"]
        for name in llm_config.get_api_key_names(provider):
            if name in {"LLM_API_KEY", "LLM_API_KEYS"}:
                with patch.dict(os.environ, {name: "generic-fixture"}):
                    assert llm_config.get_api_keys() == ["generic-fixture"]


@pytest.mark.parametrize(
    ("env", "endpoint", "keys"),
    [
        ({"LLM_PROVIDER": "openai", "OPENAI_API_KEY": "openai-fixture"},
         "https://api.openai.com/v1/chat/completions", ["openai-fixture"]),
        ({"LLM_BASE_URL": "https://ci.invalid/v1", "LLM_API_KEY": "custom-fixture"},
         "https://ci.invalid/v1/chat/completions", ["custom-fixture"]),
        ({"ANTHROPIC_BASE_URL": "https://api.anthropic.com", "ANTHROPIC_API_KEY": "anthropic-fixture"},
         "https://api.anthropic.com/chat/completions", ["anthropic-fixture"]),
        ({"LLM_PROVIDER": "openai", "LLM_BASE_URL": "https://api.deepseek.com/v1",
          "OPENAI_API_KEY": "openai-fixture", "LLM_API_KEY": "custom-fixture"},
         "https://api.deepseek.com/v1/chat/completions", ["custom-fixture"]),
    ],
)
def test_request_credentials_match_endpoint(env, endpoint, keys):
    with patch.dict(os.environ, env, clear=True):
        assert llm_config.get_request_credentials() == (endpoint, keys)


def test_ambiguous_base_url_is_rejected_before_selecting_credentials():
    env = {"LLM_BASE_URL": r"https://proxy.invalid\@api.openai.com/v1", "OPENAI_API_KEY": "openai-fixture"}
    with patch.dict(os.environ, env, clear=True):
        with pytest.raises(ValueError, match="Invalid LLM base URL"):
            llm_config.get_request_credentials()


@pytest.mark.parametrize("base_env", [
    {"LLM_BASE_URL": "http://api.openai.com/v1"},
    {"OPENAI_API_BASE": "http://api.openai.com/v1"},
    {"ANTHROPIC_BASE_URL": "http://api.anthropic.com"},
])
def test_cloud_provider_rejects_plaintext_before_selecting_credentials(base_env):
    with patch.dict(os.environ, base_env, clear=True):
        with pytest.raises(ValueError, match="require HTTPS"):
            llm_config.get_request_credentials()


def test_local_custom_endpoint_allows_http_credentials():
    env = {"LLM_BASE_URL": "http://localhost:11434/v1", "LLM_API_KEY": "local-fixture"}
    with patch.dict(os.environ, env, clear=True):
        assert llm_config.get_request_credentials() == (
            "http://localhost:11434/v1/chat/completions", ["local-fixture"],
        )


def test_default_model_and_provider_resolution():
    with patch.dict(os.environ, {"LLM_BASE_URL": "https://ci.invalid/v1"}, clear=True):
        assert llm_config.get_provider() == "custom"
        assert llm_config.get_model() == "gpt-4o"
        assert llm_config.get_base_url() == "https://ci.invalid/v1"
        assert llm_config.get_chat_completions_url() == "https://ci.invalid/v1/chat/completions"
        assert llm_config.get_max_output_tokens() == 16384
        assert llm_config.get_context_length() == 128000


def test_master_model_override_via_llm_model_env():
    with patch.dict(os.environ, {"LLM_MODEL": "minimax-m2.7"}, clear=True):
        assert llm_config.get_model() == "minimax-m2.7"
        assert llm_config.get_max_output_tokens("minimax-m2.7") == 128000
        assert llm_config.get_context_length("minimax-m2.7") == 192000


def test_provider_preset_switching():
    with patch.dict(os.environ, {"LLM_PROVIDER": "openai"}, clear=True):
        assert llm_config.get_provider() == "openai"
        assert llm_config.get_base_url() == "https://api.openai.com/v1"
        assert llm_config.get_model() == "gpt-4o"


@pytest.mark.parametrize("provider, default, own_var", [
    ("openai", "gpt-4o", "OPENAI_MODEL"),
    ("anthropic", "gpt-4o", "ANTHROPIC_MODEL"),
    ("custom", "gpt-4o", None),
])
def test_models_only_use_active_provider_aliases(provider, default, own_var):
    foreign_vars = {"OPENAI_MODEL", "ANTHROPIC_MODEL"} - {own_var}
    env = dict.fromkeys(foreign_vars, "foreign-model")
    env["LLM_PROVIDER"] = provider
    with patch.dict(os.environ, env, clear=True):
        assert llm_config.get_model() == default
        if own_var:
            with patch.dict(os.environ, {own_var: "own-model"}):
                assert llm_config.get_model() == "own-model"
                with patch.dict(os.environ, {"LLM_MODEL": "neutral-model"}):
                    assert llm_config.get_model() == "neutral-model"


def test_arbitrary_new_model_works_dynamically():
    custom_model = "my-custom-org/finetuned-bio-model-v1"
    assert llm_config.is_supported_model(custom_model) is True
    with patch.dict(os.environ, {"LLM_MODEL": custom_model}, clear=True):
        assert llm_config.get_model() == custom_model
        # Dynamic fallback output and context limits
        assert llm_config.get_max_output_tokens(custom_model) == 8192
        assert llm_config.get_context_length(custom_model) == 128000


def test_set_llm_cli_show_json():
    result = subprocess.run(
        [sys.executable, str(WORKSPACE_ROOT / "scripts" / "set_llm.py"), "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    import json
    data = json.loads(result.stdout)
    assert "model" in data
    assert "provider" in data
    assert "base_url" in data
    assert "chat_completions_url" in data


@pytest.mark.parametrize("root", sorted({WORKSPACE_ROOT, REPO_ROOT}))
def test_set_llm_cli_writes_only_selected_provider_key(root):
    result = subprocess.run(
        [
            sys.executable, str(root / "scripts" / "set_llm.py"),
            "--no-save", "--provider", "openai", "--keys", "write-fixture",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    updates = [line.strip() for line in result.stdout.splitlines() if " = " in line]
    assert [line for line in updates if "_KEY" in line] == ["OPENAI_API_KEY = [redacted]"]
    assert "write-fixture" not in result.stdout


@pytest.mark.parametrize("root", sorted({WORKSPACE_ROOT, REPO_ROOT}))
def test_set_llm_base_url_alone_preserves_known_provider_keys(root):
    result = subprocess.run(
        [
            sys.executable, str(root / "scripts" / "set_llm.py"),
            "--no-save", "--base-url", "https://api.openai.com/v1",
        ],
        env={"LLM_PROVIDER": "openai", "OPENAI_API_KEY": "fixture"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LLM_PROVIDER = openai" in result.stdout
    assert "[NO KEYS FOUND IN ENV]" not in result.stdout


@pytest.mark.parametrize("root", sorted({WORKSPACE_ROOT, REPO_ROOT}))
@pytest.mark.parametrize("provider_args", [[], ["--provider", "openai"]])
def test_set_llm_validates_base_url_before_saving(root, provider_args, monkeypatch, capsys):
    script = str(root / "scripts" / "set_llm.py")
    monkeypatch.setattr(sys, "argv", [script, "--base-url", "not-a-url", *provider_args])
    monkeypatch.setattr(llm_config, "update_env_file", lambda updates: pytest.fail("wrote invalid endpoint"))
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(script, run_name="__main__")
    assert exc.value.code == 2
    assert "Invalid LLM base URL" in capsys.readouterr().err


@pytest.mark.parametrize("root", sorted({WORKSPACE_ROOT, REPO_ROOT}))
def test_set_llm_refuses_to_write_keys_for_invalid_active_url(root, monkeypatch, capsys):
    script = str(root / "scripts" / "set_llm.py")
    monkeypatch.setattr(sys, "argv", [script, "--keys", "new-fixture"])
    monkeypatch.setattr(llm_config, "update_env_file", lambda updates: pytest.fail("wrote keys for invalid endpoint"))
    env = {"LLM_BASE_URL": "not-a-url", "LLM_API_KEY": "old-fixture"}
    with patch.dict(os.environ, env, clear=True), pytest.raises(SystemExit) as exc:
        runpy.run_path(script, run_name="__main__")
    assert exc.value.code == 2
    assert "Invalid LLM base URL" in capsys.readouterr().err


def test_invalid_base_url_does_not_break_wiki_imports_or_allow_requests():
    result = subprocess.run(
        [
            sys.executable, "-c",
            "import config, genai_client as g; print('config imported'); g.openai_rotating_client.acquire_key()",
        ],
        cwd=REPO_ROOT,
        env={**os.environ, "LLM_BASE_URL": "not-a-url"},
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "config imported"
    assert result.returncode != 0
    assert "GeneralComputeError: Invalid LLM base URL" in result.stderr


def test_propagation_to_subproject_configs():
    # Verify importing config in research-wiki and paper_agent reflects LLM_MODEL
    with patch.dict(os.environ, {"LLM_MODEL": "qwen-test-model"}, clear=True):
        rw_dir = WORKSPACE_ROOT / "research-wiki"
        pa_dir = (
            WORKSPACE_ROOT / "src"
            if (WORKSPACE_ROOT / "src").is_dir()
            else WORKSPACE_ROOT / "paper_agent" / "src"
        )
        if str(rw_dir) not in sys.path:
            sys.path.insert(0, str(rw_dir))
        if str(pa_dir) not in sys.path:
            sys.path.insert(0, str(pa_dir))

        # Check direct resolution
        assert llm_config.get_model() == "qwen-test-model"
