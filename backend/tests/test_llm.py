import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import httpx
import pytest

from backend.config import Settings
from backend.llm import Generation, LLMError, generate


def test_ollama_sends_shared_prompt_and_uses_reported_model(monkeypatch):
    def respond(request):
        assert str(request.url) == "http://127.0.0.1:11434/api/generate"
        body = json.loads(request.content)
        assert body["model"] == "local-model"
        assert body["prompt"] == "shared prompt"
        assert body["stream"] is False
        return httpx.Response(200, json={"model": "resolved-model", "response": "analysis"})

    client = httpx.Client(transport=httpx.MockTransport(respond))
    monkeypatch.setattr("backend.llm.httpx.Client", lambda **_kwargs: client)
    assert generate(Settings(ollama_model="local-model"), "shared prompt") == Generation(
        "analysis", "resolved-model"
    )


def test_ollama_failure_does_not_fall_back_to_gemini(monkeypatch):
    def fail(request):
        raise httpx.ConnectError("private upstream error", request=request)

    client = httpx.Client(transport=httpx.MockTransport(fail))
    monkeypatch.setattr("backend.llm.httpx.Client", lambda **_kwargs: client)
    gemini = Mock()
    monkeypatch.setattr("backend.llm._gemini", gemini)
    settings = Settings(ollama_model="local-model", gemini_api_key="fake-key", gemini_model="model")
    with pytest.raises(LLMError, match="Ollama") as error:
        generate(settings, "shared prompt")
    assert "private upstream error" not in str(error.value)
    gemini.assert_not_called()


def test_gemini_sends_same_prompt_through_mock_sdk(monkeypatch):
    client = MagicMock()
    call = client.__enter__.return_value.models.generate_content
    call.return_value = SimpleNamespace(text="analysis", model_version="remote-model", usage_metadata=None)
    genai = SimpleNamespace(
        Client=Mock(return_value=client),
        errors=SimpleNamespace(APIError=RuntimeError),
        types=SimpleNamespace(HttpOptions=dict, HttpRetryOptions=dict, GenerateContentConfig=dict),
    )
    monkeypatch.setitem(sys.modules, "google", SimpleNamespace(genai=genai))
    monkeypatch.setitem(sys.modules, "google.genai", genai)
    ollama = Mock()
    monkeypatch.setattr("backend.llm._ollama", ollama)
    settings = Settings(llm_provider="gemini", gemini_api_key="fake-key", gemini_model="model")
    assert generate(settings, "shared prompt") == Generation("analysis", "remote-model")
    assert call.call_args.kwargs["contents"] == "shared prompt"
    assert call.call_args.kwargs["model"] == "model"
    ollama.assert_not_called()


def test_gemini_receives_the_requested_json_schema(monkeypatch):
    genai = pytest.importorskip("google.genai")

    client = MagicMock()
    call = client.__enter__.return_value.models.generate_content
    call.return_value = SimpleNamespace(
        text='{"cause_type":"unknown","points":[]}', model_version="mock-model",
        usage_metadata=None,
    )
    monkeypatch.setattr(genai, "Client", Mock(return_value=client))
    schema = {
        "type": "object", "properties": {"cause_type": {"type": "string"}},
        "required": ["cause_type"],
    }
    settings = Settings(llm_provider="gemini", gemini_api_key="fake-key", gemini_model="mock-model")
    generate(settings, "test prompt", schema=schema)
    config = call.call_args.kwargs["config"]
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == schema


@pytest.mark.parametrize("status,failures,expected_calls,succeeds", [
    (503, 1, 2, True),
    (503, 99, 3, False),
    (400, 99, 1, False),
])
def test_gemini_recovers_from_temporary_errors_with_bounded_retries(
    monkeypatch, status, failures, expected_calls, succeeds,
):
    genai = pytest.importorskip("google.genai")

    calls = []

    def respond(request):
        calls.append(request)
        if len(calls) <= failures:
            return httpx.Response(status, json={
                "error": {"code": status, "message": "test upstream failure",
                          "status": "UNAVAILABLE" if status == 503 else "INVALID_ARGUMENT"},
            })
        return httpx.Response(200, json={
            "candidates": [{"content": {"role": "model", "parts": [{"text": "analysis"}]},
                            "finishReason": "STOP"}],
            "modelVersion": "mock-model",
        })

    transport = httpx.Client(transport=httpx.MockTransport(respond))
    real_client = genai.Client

    def offline_client(**kwargs):
        options = kwargs["http_options"]
        options.httpx_client = transport
        if options.retry_options is not None:
            options.retry_options.initial_delay = 0.001
            options.retry_options.max_delay = 0.001
            options.retry_options.jitter = 0
        return real_client(**kwargs)

    monkeypatch.setattr(genai, "Client", offline_client)
    settings = Settings(llm_provider="gemini", gemini_api_key="fake-key", gemini_model="mock-model")
    if succeeds:
        assert generate(settings, "test prompt").text == "analysis"
    else:
        with pytest.raises(LLMError):
            generate(settings, "test prompt")
    assert len(calls) == expected_calls
