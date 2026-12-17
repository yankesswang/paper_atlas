"""Run with ATLAS_TEST_MONGO=1 to use an isolated temporary MongoDB collection."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.deps import get_store
from app.routers import conversations, search


class FakeStore:
    def __init__(self):
        self.llm = self
        self.requests = []

    def prepare_ask(self, query, **options):
        self.requests.append((query, options["history"]))
        return dict(meta={"sources": [{"title": "Paper"}]}, model="test", messages=[], system="")

    def chat_stream(self, *args, **kwargs):
        yield "Answer "
        yield str(len(self.requests))


def make_app(store):
    app = FastAPI()
    app.include_router(conversations.router)
    app.include_router(search.router)
    app.dependency_overrides[get_store] = lambda: store
    return app


def test_missing_key():
    client = TestClient(make_app(FakeStore()))
    assert client.get("/api/conversations").status_code == 422
    assert client.post("/api/ask/stream", json=dict(query="q", conversation=dict(
        chat="my-chat-1", turn_id="first", position=0))).status_code == 400


@pytest.mark.skipif(not os.getenv("ATLAS_TEST_MONGO"), reason="requires MongoDB")
def test_conversation_history(monkeypatch):
    col = conversations.get_db()["test_chats_" + uuid4().hex]
    monkeypatch.setattr(conversations, "get_db", lambda: SimpleNamespace(chat_turns=col))
    store = FakeStore()
    client = TestClient(make_app(store), headers={"X-Chat-Key": "a" * 64})
    url = "/api/conversations"
    other = {"X-Chat-Key": "b" * 64}
    try:
        conversations.ensure_indexes()
        for i in range(8):
            for n in range(12 if i == 0 else 1):
                target = dict(chat=f"my-chat-{i}", turn_id=f"t-{n}", position=n)
                resp = client.post("/api/ask/stream", json=dict(query="same", conversation=target))
                assert '"type": "done"' in resp.text
        assert len(client.get(url).json()) == 8
        path = url + "/my-chat-0"
        turns = client.get(path).json()
        assert len(turns) == 12
        assert turns[-1]["answer"] == "Answer 12"
        assert turns[0]["sources"][0]["title"] == "Paper"
        assert client.get(url, headers=other).json() == []
        assert client.get(path, headers=other).status_code == 404
        assert client.delete(path, headers=other).json()["deleted"] == 0
        assert len(store.requests) == 19
        target = dict(chat="my-chat-0", turn_id="new", position=11, replace="t-11")
        assert '"type": "done"' in client.post("/api/ask/stream", json=dict(query="again", conversation=target)).text
        assert len(client.get(path).json()) == 12
        assert client.get(path).json()[-1]["id"] == "new"
        assert client.delete(path).json()["deleted"] == 12
        for _ in range(2):
            assert client.put(path + "/import", json=turns).status_code == 200
        assert len(client.get(path).json()) == 12
    finally:
        col.drop()


def test_note_questions_use_only_selected_paper():
    store = FakeStore()
    store.chat_model = "test"
    store.paper_detail = lambda conf, pid: (
        dict(conf=conf, id=pid, title="Selected", note_md="---\nprivate: hidden\n---\nMethod A")
        if (conf, pid) == ("icml", "1") else None
    )
    messages = []
    store.chat_stream = lambda *args, **kw: messages.extend(kw["messages"]) or ["OK"]
    client = TestClient(make_app(store))
    body = dict(query="說明方法", note=dict(conf="icml", id="1"),
                history=[dict(role="user", content="前一題"), dict(role="assistant", content="前一答")])
    response = client.post("/api/ask/stream", json=body)
    assert '"type": "done"' in response.text
    assert '"route": "筆記問答"' in response.text
    assert messages[:2] == body["history"]
    assert "Method A" in messages[-1]["content"]
    assert "hidden" not in messages[-1]["content"]
    body["note"]["id"] = "2"
    assert '"type": "error"' in client.post("/api/ask/stream", json=body).text
    assert not store.requests
