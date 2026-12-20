import io
import json

import pytest

from backend.app import gcc
from backend.app.llm import LMStudioProvider
from pipelines import cloud_llm
from tagging import llm as tag_llm


@pytest.fixture
def sent(monkeypatch):
    """攔截 HTTP:記錄送出的請求,回傳固定答案。"""
    for name in cloud_llm.PROVIDERS:
        monkeypatch.setenv(f"{name.upper()}_API_KEY", "test-key")
        monkeypatch.setenv(f"{name.upper()}_MODELS", "")
    cloud_llm._models_cache.clear()
    calls = []

    class Response(io.BytesIO):
        def __init__(self, data, ctype):
            super().__init__(data)
            self.headers = {"Content-Type": ctype}

    def fake(req, timeout=None):
        body = json.loads(req.data)
        calls.append((req.full_url, body, req.get_header("Authorization")))
        if body.get("stream"):
            events = [{"choices": [{"delta": {"content": "嗨"}}]},
                      {"choices": [{"delta": {}, "finish_reason": "stop"}]}]
            data = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
            return Response(data.encode(), "text/event-stream")
        return Response(json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode(), "application/json")

    monkeypatch.setattr(cloud_llm, "urlopen", fake)
    return calls


def provider():
    return LMStudioProvider("http://local/v1", "local-model", "emb", api_token="gcc-secret")


def test_openai_reasoning_model_payload(sent):
    assert provider().chat("s", "u", 100, model="openai:gpt-5-x", temperature=0.2, sla_class="realtime") == "ok"
    url, body, auth = sent[0]
    assert url == "https://api.openai.com/v1/chat/completions"
    assert auth == "Bearer test-key"
    assert body == {"model": "gpt-5-x", "max_completion_tokens": 8100,
                    "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]}


def test_openrouter_keeps_temperature_and_streams(sent):
    chunks = list(provider().chat_stream("s", "u", 100, model="openrouter:vendor/name"))
    assert chunks == ["嗨"]
    url, body, _ = sent[0]
    assert url == "https://openrouter.ai/api/v1/chat/completions"
    assert body["model"] == "vendor/name" and body["max_tokens"] == 100 and body["temperature"] == 0.0
    assert "num_ctx" not in body


def test_pipeline_calls_route_to_cloud(sent, monkeypatch):
    monkeypatch.setenv("TAG_GCC_SOURCE", "paper-atlas-notes")
    body = {"model": "gemini:gemini-x", "messages": [], "max_tokens": 10}
    assert tag_llm.gcc_chat("http://gcc/v1", body) == "ok"
    assert sent[0][0].startswith("https://generativelanguage.googleapis.com/")


def test_missing_key_is_reported(sent, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        provider().chat("s", "u", model="openai:gpt-5-x")
    assert not sent


def test_note_catalog_survives_gcc_outage(sent, monkeypatch):
    monkeypatch.setenv("OPENROUTER_MODELS", "vendor/name")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")

    def down(path):
        raise OSError("down")

    monkeypatch.setattr(gcc, "_get", down)
    catalog = gcc.note_models()
    assert [m["id"] for m in catalog["chat"]] == ["openrouter:vendor/name"]
    assert catalog["defaults"]["chat"] == "openrouter:vendor/name"
