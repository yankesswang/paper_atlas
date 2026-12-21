import sys
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.deps import get_store
from app.routers import note_edit
from app.routers import search
from app import store

BASE = "/api/paper/note/edit/"


def make_editor(folder, llm, monkeypatch):
    monkeypatch.setattr(store, "NOTES_DIR", folder)
    monkeypatch.setattr(note_edit, "BACKUPS", folder / "backup")
    monkeypatch.setattr(note_edit, "KEY", folder / "secret")
    note_edit.KEY.write_text("test-key")
    fake = SimpleNamespace(llm=llm, by_key={"test:1": 0}, meta=[{"note_path": "note.md"}])
    app = FastAPI()
    app.include_router(note_edit.router)
    app.dependency_overrides[get_store] = lambda: fake
    client = TestClient(app, headers={"X-Note-Edit-Key": "test-key"})
    client.params = {"conf": "test", "id": "1"}
    return client


@pytest.fixture
def editor(tmp_path, monkeypatch):
    path = tmp_path / "note.md"
    path.write_bytes(b"---\r\ntitle: Test\r\n---\r\nhello\r\n" + b"a" * 81000)
    llm = SimpleNamespace(chat=lambda *a, **kw: '{"edits":[{"before":"hello","after":"world"}]}')
    return make_editor(tmp_path, llm, monkeypatch), path


def test_permissions_and_paths(editor):
    client, path = editor
    for action in ["read", "agent", "save"]:
        assert client.post(BASE + action, headers={"X-Note-Edit-Key": "wrong"}, json={}).status_code == 403
    assert client.post(BASE + "read", params={"version": "../secret"}).status_code == 404
    assert client.post(BASE + "read", params={"id": "other"}).status_code == 404
    path.unlink()
    path.symlink_to(path.parent / "secret")
    assert client.post(BASE + "read").status_code == 404


def test_full_note_preview_save_restore_conflict(editor):
    client, path = editor
    original = path.read_bytes()
    data = client.post(BASE + "read").json()
    assert len(data["text"]) > 80000
    proposal = client.post(BASE + "agent", json={**data, "selection": "hello", "instruction": "replace"})
    assert proposal.status_code == 200 and "world" in proposal.json()["diff"]
    assert path.read_bytes() == original
    new = client.post(BASE + "save", json={**data, "text": proposal.json()["text"]}).json()
    assert path.read_bytes() == original.replace(b"hello", b"world")
    assert client.post(BASE + "save", json=data).status_code == 409
    prev = client.post(BASE + "read", params={"version": new["versions"][0]}).json()
    assert client.post(BASE + "save", json=prev).status_code == 200
    assert path.read_bytes() == original
    path.write_text("external")
    assert client.post(BASE + "save", json=data).status_code == 409
    assert path.read_text() == "external"


def test_reject_ambiguous_changes(editor):
    client, path = editor
    data = client.post(BASE + "read").json()
    assert client.post(BASE + "agent", json={**data, "selection": "aaa", "instruction": "replace"}).status_code == 422
    assert client.post(BASE + "save", json={**data, "text": " "}).status_code == 422
    assert not data["versions"]


def chat_events(editor, monkeypatch, action="edit", edits=None, **options):
    client, path = editor
    client.app.include_router(search.router)
    if edits is None:
        edits = [{"before": "hello", "after": "world"}]
    def chat(system, payload, **kwargs):
        if "判斷使用者目前" in system:
            return json.dumps({"action": action})
        return json.dumps({"summary": "更新用語", "edits": edits})
    monkeypatch.setattr(client.app.dependency_overrides[get_store]().llm, "chat", chat)
    monkeypatch.setattr(search, "prepare_note", lambda *args: {
        "messages": [{"role": "user", "content": "hello [原文 p.1]"}], "model": "test-model",
        "meta": {"sources": [], "note": {"conf": "test", "id": "1"}},
    })
    monkeypatch.setattr(search, "stream_answer", lambda *args: iter(["一般回答"]))
    body = {"query": "請根據前面對話修正筆記並儲存", "note": {"conf": "test", "id": "1"},
            "allow_note_edit": True}
    body.update(options.pop("body", {}))
    response = client.post("/api/ask/stream", json=body, **options)
    assert response.status_code == 200
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def test_chat_edit_saves_and_backs_up_without_another_click(editor, monkeypatch):
    client, path = editor
    original = path.read_bytes()
    events = chat_events(editor, monkeypatch)
    saved = next(e for e in events if e["type"] == "note_saved")
    assert path.read_bytes() == original.replace(b"hello", b"world")
    assert (note_edit.versions(path) / saved["backup_version"]).read_bytes() == original
    assert saved["revision"] == note_edit.digest(path.read_bytes())
    assert events[-1] == {"type": "done"}
    assert "已依要求修改並儲存" in next(e["text"] for e in events if e["type"] == "delta")


@pytest.mark.parametrize("options", [{"action": "answer"}, {"body": {"allow_note_edit": False}}])
def test_ordinary_questions_and_clients_without_edit_capability_never_write(editor, monkeypatch, options):
    _, path = editor
    original = path.read_bytes()
    events = chat_events(editor, monkeypatch, **options)
    assert path.read_bytes() == original
    assert not list(note_edit.versions(path).glob("*.md"))
    assert not any(e["type"] == "note_saved" for e in events)
    assert next(e["text"] for e in events if e["type"] == "delta") == "一般回答"


def test_chat_edit_keeps_existing_permissions(editor, monkeypatch):
    _, path = editor
    original = path.read_bytes()
    events = chat_events(editor, monkeypatch, headers={"X-Note-Edit-Key": "wrong"})
    assert events[-1]["type"] == "error"
    assert path.read_bytes() == original
    assert not list(note_edit.versions(path).glob("*.md"))


@pytest.mark.parametrize("edits", [[], [{"before": "aaa", "after": "replacement"}]])
def test_empty_or_ambiguous_chat_edits_do_not_save_or_claim_success(editor, monkeypatch, edits):
    _, path = editor
    original = path.read_bytes()
    events = chat_events(editor, monkeypatch, edits=edits)
    assert path.read_bytes() == original
    assert not any(e["type"] == "note_saved" for e in events)
    assert not list(note_edit.versions(path).glob("*.md"))


def test_chat_save_does_not_overwrite_concurrent_changes(editor):
    client, path = editor
    def chat(*args, **kwargs):
        path.write_text("external update")
        return '{"edits":[{"before":"hello","after":"world"}]}'
    client.app.dependency_overrides[get_store]().llm.chat = chat
    with pytest.raises(note_edit.HTTPException) as error:
        note_edit.execute_chat_edit("修改筆記", [], {"model": "test", "messages": [{"content": "hello"}]},
                                    path, client.app.dependency_overrides[get_store]())
    assert error.value.status_code == 409
    assert path.read_text() == "external update"
    assert not list(note_edit.versions(path).glob("*.md"))


def test_saved_note_is_reported_even_if_conversation_storage_fails(editor, monkeypatch):
    def fail(*args):
        raise RuntimeError("database offline")
    monkeypatch.setattr(search, "save_turn", fail)
    events = chat_events(editor, monkeypatch, headers={"X-Chat-Key": "a" * 64}, body={
        "conversation": {"chat": "testchat1", "position": 0, "turn_id": "turn1"},
    })
    assert any(e["type"] == "note_saved" for e in events)
    assert "筆記已修改並備份" in events[-1]["text"]
    assert editor[1].read_bytes().startswith(b"---\r\ntitle: Test\r\n---\r\nworld")


def test_new_nested_list_does_not_leave_a_visible_hard_break():
    original = '4. **Training**\\\n   SFT then RL.\n\n   > Reason.\n'
    raw = json.dumps({"edits": [{"before": "   SFT then RL.",
                                 "after": "   - **SFT**: Learn.\n   - **RL**: Optimize."}]})
    result = note_edit.apply_changes(original, raw)
    assert result == '4. **Training**\n\n   - **SFT**: Learn.\n   - **RL**: Optimize.\n\n   > Reason.\n'
    # Existing unrelated formatting is not normalized by an edit elsewhere.
    original = result.replace('**Training**\n', '**Training**\\\n') + '\nhello'
    raw = json.dumps({"edits": [{"before": "hello", "after": "world"}]})
    assert note_edit.apply_changes(original, raw) == original.replace('hello', 'world')


def test_chat_edit_does_not_duplicate_note_in_evidence(editor):
    client, path = editor
    captured = {}
    def chat(system, payload, **kwargs):
        captured.update(json.loads(payload))
        return '{"summary":"already correct","edits":[]}'
    client.app.dependency_overrides[get_store]().llm.chat = chat
    note_edit.execute_chat_edit('檢查筆記', [], {'model': 'test', 'messages': [{
        'content': '<筆記>\nrelevant note excerpt\n</筆記>\n<PDF原文>\n[原文 p.1] evidence\n</PDF原文>'
    }]}, path, client.app.dependency_overrides[get_store]())
    assert captured['目前筆記'] == 'relevant note excerpt'
    assert captured['PDF原文依據'] == '[原文 p.1] evidence'
    assert 'relevant note excerpt' not in captured['PDF原文依據']
