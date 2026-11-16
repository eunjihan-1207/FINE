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
        types=SimpleNamespace(HttpOptions=dict, GenerateContentConfig=dict),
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
