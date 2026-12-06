import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import patch

import pytest
import requests

import genai_client


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text="", headers=None):
        self.status_code = status_code
        self._payload = payload
        self.text = text
        self.headers = headers or {}

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.responses.pop(0)


def test_environment_keys_are_bound_to_the_provider_endpoint(monkeypatch):
    settings = {
        "LLM_PROVIDER": "deepseek",
        "GENERAL_COMPUTE_BASE_URL": "https://ci.invalid/v1",
        "GENERAL_COMPUTE_API_KEYS": "compute-fixture",
    }
    with patch.dict(os.environ, settings, clear=True):
        assert genai_client.RotatingOpenAIClient().api_keys == []
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "deepseek-fixture"}):
            manager = genai_client.RotatingOpenAIClient()

    session = FakeSession([FakeResponse(payload={"choices": [{"message": {"content": "ok"}}]})])
    monkeypatch.setattr(genai_client, "openai_rotating_client", manager)
    monkeypatch.setattr(genai_client, "_get_http_session", lambda: session)
    with patch.dict(os.environ, {"LLM_PROVIDER": "openai"}, clear=True):
        genai_client.generate_content_with_retry("minimax-m2.7", "prompt", retries=1)

    url, kwargs = session.calls[0]
    assert url == "https://api.deepseek.com/v1/chat/completions"
    assert kwargs["headers"]["Authorization"] == "Bearer deepseek-fixture"


def test_paper_agent_help_works_with_invalid_llm_base_url():
    result = subprocess.run(
        [sys.executable, str(Path(genai_client.__file__).with_name("main.py")), "--help"],
        env={**os.environ, "LLM_BASE_URL": "not-a-url"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "usage:" in result.stdout


def _configure(monkeypatch, session, *, retries="4"):
    # Clear the real .env credentials so only the test keys are visible.
    for name in (
        "AEROLINK_API_KEYS",
        "HCN_SEC_API_KEYS",
        "AEROLINK_BASE_URL",
        "HCN_SEC_BASE_URL",
        "AEROLINK_MODEL",
        "AEROLINK_LONG_CONTEXT_MODEL",
        "LLM_API_KEYS",
        "LLM_BASE_URL",
        "LLM_MODEL",
        "LLM_LONG_CONTEXT_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GENERAL_COMPUTE_API_KEYS", "key-a,key-b")
    monkeypatch.setenv(
        "GENERAL_COMPUTE_BASE_URL",
        "https://llm.invalid/v1/chat/completions",
    )
    monkeypatch.setenv("GENERAL_COMPUTE_MAX_RETRIES", retries)
    # The module-level client captured the real .env keys at import time;
    # replace it with the test pool so rotation assertions are deterministic.
    monkeypatch.setattr(
        genai_client,
        "openai_rotating_client",
        genai_client.RotatingOpenAIClient(["key-a", "key-b"]),
    )
    monkeypatch.setattr(genai_client, "_get_http_session", lambda: session)


def test_constructs_system_and_user_messages_without_duplicating_endpoint(monkeypatch):
    session = FakeSession([
        FakeResponse(
            payload={"choices": [{"message": {"content": '{"ok": true}'}}]}
        )
    ])
    _configure(monkeypatch, session)

    response = genai_client.ModelsService().generate_content(
        model="gpt-oss-120b",
        contents="user prompt",
        config={
            "system_instruction": "system prompt",
            "max_output_tokens": 321,
            "temperature": 0,
            "top_p": 0.8,
            "response_mime_type": "application/json",
        },
    )

    assert response.text == '{"ok": true}'
    url, request = session.calls[0]
    assert url == "https://llm.invalid/v1/chat/completions"
    assert request["json"]["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "user prompt"},
    ]
    assert request["json"]["max_tokens"] == 321
    assert request["json"]["temperature"] == 0.0
    assert request["json"]["top_p"] == 0.8
    assert request["json"]["response_format"] == {"type": "json_object"}


def test_permanent_error_is_not_retried_or_leaked(monkeypatch):
    session = FakeSession([
        FakeResponse(status_code=400, text="provider echoed key-a and a secret")
    ])
    _configure(monkeypatch, session)

    with pytest.raises(genai_client.LLMClientError) as raised:
        genai_client.ModelsService().generate_content(contents="prompt")

    assert len(session.calls) == 1
    assert "key-a" not in str(raised.value)
    assert "secret" not in str(raised.value)
    assert "HTTP 400" in str(raised.value)
    assert raised.value.status_code == 400
    assert raised.value.category == "request"


def test_initial_key_index_honors_process_offset(monkeypatch):
    monkeypatch.setenv("GENERAL_COMPUTE_KEY_OFFSET", "5")

    assert genai_client._initial_key_index() == 5


def test_rotating_client_seeds_cursor_from_process_offset(monkeypatch):
    monkeypatch.setenv("GENERAL_COMPUTE_API_KEYS", "a,b,c,d")
    monkeypatch.setenv("GENERAL_COMPUTE_KEY_OFFSET", "2")

    client = genai_client.RotatingOpenAIClient(["a", "b", "c", "d"])

    assert client.current_index == 2
    index, key = client.acquire_key()
    assert (index, key) == (2, "c")


def test_401_retries_with_next_key(monkeypatch):
    session = FakeSession([
        FakeResponse(status_code=401, text="expired key"),
        FakeResponse(payload={"choices": [{"message": {"content": "recovered"}}]}),
    ])
    _configure(monkeypatch, session, retries="2")
    monkeypatch.setattr(genai_client.time, "sleep", lambda _seconds: None)

    result = genai_client.ModelsService().generate_content(contents="prompt")

    assert result.text == "recovered"
    auth_headers = [call[1]["headers"]["Authorization"] for call in session.calls]
    assert auth_headers == ["Bearer key-a", "Bearer key-b"]


def test_429_retries_with_next_key(monkeypatch):
    session = FakeSession([
        FakeResponse(status_code=429, headers={"Retry-After": "0"}),
        FakeResponse(payload={"choices": [{"message": {"content": "done"}}]}),
    ])
    _configure(monkeypatch, session, retries="2")
    sleeps = []
    monkeypatch.setattr(genai_client.time, "sleep", sleeps.append)

    result = genai_client.ModelsService().generate_content(contents="prompt")

    assert result.text == "done"
    assert len(session.calls) == 2
    auth_headers = [call[1]["headers"]["Authorization"] for call in session.calls]
    assert auth_headers == ["Bearer key-a", "Bearer key-b"]
    assert sleeps == [0.0]


@pytest.mark.parametrize("failure", [
    requests.exceptions.ConnectTimeout,
    requests.exceptions.ReadTimeout,
    503,
])
def test_transient_transport_failure_retries(monkeypatch, failure):
    class TransientSession(FakeSession):
        def post(self, url, **kwargs):
            result = super().post(url, **kwargs)
            if isinstance(result, BaseException):
                raise result
            return result

    first = FakeResponse(status_code=failure) if isinstance(failure, int) else failure()
    session = TransientSession([
        first,
        FakeResponse(payload={"choices": [{"message": {"content": "recovered"}}]}),
    ])
    _configure(monkeypatch, session, retries="2")
    monkeypatch.setattr(genai_client, "_provider_circuit_until", 0)
    monkeypatch.setattr(genai_client, "_reserve_request_slot", lambda: None)
    sleeps = []
    monkeypatch.setattr(genai_client.time, "sleep", sleeps.append)

    assert genai_client.generate_content_with_retry(None, "prompt", retries=2).text == "recovered"
    assert len(session.calls) == 2
    assert sleeps == [genai_client.config.GENERAL_COMPUTE_RETRY_BASE_SECONDS]


def test_invalid_json_protocol_response_is_retried(monkeypatch):
    session = FakeSession([
        FakeResponse(payload=json.JSONDecodeError("bad", "x", 0)),
        FakeResponse(payload={"choices": [{"message": {"content": "ok"}}]}),
    ])
    _configure(monkeypatch, session, retries="2")
    monkeypatch.setattr(genai_client.time, "sleep", lambda _seconds: None)

    assert genai_client.ModelsService().generate_content(contents="prompt").text == "ok"
    assert len(session.calls) == 2


def test_http_413_is_typed_and_not_retried(monkeypatch):
    session = FakeSession([FakeResponse(status_code=413, text="payload too large")])
    _configure(monkeypatch, session, retries="2")

    with pytest.raises(genai_client.LLMClientError) as raised:
        genai_client.ModelsService().generate_content(contents="prompt")

    assert len(session.calls) == 1
    assert raised.value.status_code == 413
    assert raised.value.category == "request"


def test_non_object_success_body_retries_only_inside_transport(monkeypatch):
    session = FakeSession([
        FakeResponse(payload=[]),
        FakeResponse(payload={"choices": [{"message": {"content": "recovered"}}]}),
    ])
    _configure(monkeypatch, session, retries="2")
    monkeypatch.setattr(genai_client.time, "sleep", lambda _seconds: None)

    result = genai_client.ModelsService().generate_content(contents="prompt")

    assert result.text == "recovered"
    assert len(session.calls) == 2


def test_context_error_escalates_to_long_context_model(monkeypatch):
    session = FakeSession([
        FakeResponse(
            status_code=400,
            text='{"error":{"code":"context_length_exceeded"}}',
        ),
        FakeResponse(payload={"choices": [{"message": {"content": "long ok"}}]}),
    ])
    _configure(monkeypatch, session, retries="2")
    monkeypatch.setattr(genai_client.time, "sleep", lambda _seconds: None)

    result = genai_client.ModelsService().generate_content(
        model="gpt-oss-120b",
        contents="prompt",
    )

    assert result.text == "long ok"
    assert len(session.calls) == 2
    assert session.calls[1][1]["json"]["model"] != "gpt-oss-120b"


def test_context_escalation_then_hard_400_preserves_status(monkeypatch):
    session = FakeSession([
        FakeResponse(
            status_code=400,
            text='{"error":{"code":"context_length_exceeded"}}',
        ),
        FakeResponse(status_code=400, text="still too long"),
    ])
    _configure(monkeypatch, session, retries="2")
    monkeypatch.setattr(genai_client.time, "sleep", lambda _seconds: None)

    with pytest.raises(genai_client.LLMClientError) as raised:
        genai_client.ModelsService().generate_content(
            model="gpt-oss-120b",
            contents="prompt",
        )

    assert len(session.calls) == 2
    assert raised.value.status_code == 400
    assert raised.value.category == "request"


def test_model_validation_rejects_unknown_model(monkeypatch):
    _configure(monkeypatch, FakeSession([]))

    with pytest.raises(genai_client.LLMClientError) as raised:
        genai_client.ModelsService().generate_content(
            model="not-a-real-model",
            contents="prompt",
        )

    assert raised.value.category == "configuration"


def test_unsupported_model_raises_before_network(monkeypatch):
    session = FakeSession([])
    _configure(monkeypatch, session)

    with pytest.raises(genai_client.LLMClientError):
        genai_client.ModelsService().generate_content(
            model="unsupported-nonexistent-model", contents="prompt"
        )

    assert len(session.calls) == 0


def test_request_budget_reservation_blocks_until_a_slot_is_freed():
    with patch.object(genai_client.config, "GENERAL_COMPUTE_MAX_REQ_PER_WINDOW", 1):
        with genai_client._request_times_lock:
            previous_request_times = list(genai_client._request_times)
            genai_client._request_times.clear()
        try:
            genai_client._reserve_request_slot()
            sleeping = threading.Event()
            release_sleep = threading.Event()
            completed = threading.Event()

            def pause_until_released(_seconds):
                sleeping.set()
                release_sleep.wait(timeout=1)

            def reserve_second_slot():
                genai_client._reserve_request_slot()
                completed.set()

            with patch.object(genai_client.time, "sleep", side_effect=pause_until_released):
                worker = threading.Thread(target=reserve_second_slot)
                worker.start()
                assert sleeping.wait(timeout=1)
                with genai_client._request_times_lock:
                    assert len(genai_client._request_times) == 1
                assert not completed.is_set()
                with genai_client._request_times_lock:
                    genai_client._request_times.clear()
                release_sleep.set()
                worker.join(timeout=1)

            assert completed.is_set()
            assert not worker.is_alive()
        finally:
            with genai_client._request_times_lock:
                genai_client._request_times[:] = previous_request_times


def test_thinking_config_merges_template_options_and_preserves_precedence(monkeypatch):
    class DisabledThinking:
        type = "disabled"

    assert genai_client._is_thinking_enabled(DisabledThinking()) is False
    assert genai_client._is_thinking_enabled({"enabled": True}) is True

    session = FakeSession([
        FakeResponse(payload={"choices": [{"message": {"content": "ok"}}]})
    ])
    _configure(monkeypatch, session)
    genai_client.generate_content_with_retry(
        "gpt-oss-120b",
        "prompt",
        config_params={
            "thinking": {"type": "enabled"},
            "chat_template_kwargs": {"from_config": True},
        },
        thinking={"type": "disabled"},
        chat_template_kwargs={"from_call": True, "enable_thinking": True},
        retries=1,
    )

    payload = session.calls[0][1]["json"]
    assert payload["thinking"] == {"type": "disabled"}
    assert payload["chat_template_kwargs"] == {
        "from_config": True,
        "from_call": True,
        "enable_thinking": False,
    }
