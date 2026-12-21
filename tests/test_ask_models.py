import io
import json

from backend.app.routers import search


def test_ask_uses_inference_catalog(monkeypatch):
    monkeypatch.setattr(search.settings, "LLM_API_BASE", "http://localhost:1234/v1/")
    monkeypatch.setattr(search.settings, "CHAT_MODEL", "chat")

    def models(req, timeout):
        assert req.full_url == "http://localhost:1234/v1/models"
        return io.BytesIO(json.dumps({"data": [
            {"id": "chat"}, {"id": "text-embedding-nomic"},
            {"id": "offline", "available": False},
            {"id": "ollama:bge-m3:latest"}, {"id": "image", "model_type": "diffusion"},
        ]}).encode())

    monkeypatch.setattr(search, "urlopen", models)
    result = search.ask_models()
    assert result["default"] == "chat"
    assert [m["id"] for m in result["models"] if m["group"] == "本機模型"] == ["chat"]


def test_ask_timeout_keeps_chat_default(monkeypatch):
    def offline(*args, **kwargs):
        raise TimeoutError()

    monkeypatch.setattr(search, "urlopen", offline)
    monkeypatch.setattr(search.settings, "CHAT_MODEL", "chat")
    monkeypatch.setattr(search.settings, "NOTE_CHAT_MODEL", "notes")
    result = search.ask_models()
    assert result["default"] == result["models"][0]["id"] == "chat"


def test_gcc_catalog_preserves_runtime_and_auth(monkeypatch):
    monkeypatch.setattr(search.settings, "GCC_URL", "http://localhost:8088")
    monkeypatch.setattr(search.settings, "LLM_API_BASE", "http://localhost:8088/v1")
    monkeypatch.setattr(search.settings, "GCC_API_TOKEN", "test-token")
    monkeypatch.setattr(search.settings, "CHAT_MODEL", "lmstudio:chat")

    def models(req, timeout):
        assert req.full_url == "http://localhost:8088/v1/models"
        assert req.get_header("Authorization") == "Bearer test-token"
        return io.BytesIO(b'{"data":[{"id":"lmstudio:chat","model_type":"llm"}]}')

    monkeypatch.setattr(search, "urlopen", models)
    result = search.ask_models()
    assert result["default"] == result["models"][0]["id"] == "lmstudio:chat"
