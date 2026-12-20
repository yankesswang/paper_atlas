"""比較前的就緒檢查 POST /api/knowledge/readiness。"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.routers import knowledge  # noqa: E402

PAPERS = {
    "iclr2026:a1": {"_id": "iclr2026:a1", "conf": "iclr2026", "id": "a1", "title": "Ready paper",
                    "venue": "ICLR 2026", "note_path": "vault:notes/a1.md", "note_version": "v2"},
    "iclr2026:b2": {"_id": "iclr2026:b2", "conf": "iclr2026", "id": "b2", "title": "Abstract only",
                    "venue": "ICLR 2026", "abstract": "Only an abstract."},
    "acl2026:c3": {"_id": "acl2026:c3", "conf": "acl2026", "id": "c3", "title": "Stale note path",
                   "venue": "ACL 2026", "note_path": "notes/missing.md"},
}


class _Papers:
    def find(self, query, _projection):
        return [PAPERS[i] for i in query["_id"]["$in"] if i in PAPERS]


class _Claims:
    def distinct(self, _field, _query=None):
        return ["iclr2026:a1"]


class _DB:
    papers = _Papers()
    claims = _Claims()


class _Jobs:
    def latest_note(self, conf, pid):
        if (conf, pid) == ("iclr2026", "b2"):
            return {"_id": "job-b2", "status": "running", "error": "", "cancel_requested": False, "log": ["x"]}
        return None


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(knowledge, "get_db", lambda: _DB())
    monkeypatch.setattr(knowledge, "note_exists", lambda p: p == "vault:notes/a1.md")
    app = FastAPI()
    app.include_router(knowledge.router)
    app.state.jobs = _Jobs()
    return TestClient(app)


def test_reports_ready_missing_and_job_state_in_input_order(client):
    r = client.post("/api/knowledge/readiness", json={
        "paper_ids": ["iclr2026:b2", "iclr2026:a1", "iclr2026:b2", "acl2026:c3", "nope:0"],
    })
    assert r.status_code == 200
    body = r.json()
    assert [x["id"] for x in body["items"]] == ["iclr2026:b2", "iclr2026:a1", "acl2026:c3"]
    assert body["not_found"] == ["nope:0"]
    assert (body["ready"], body["missing"]) == (1, 2)

    b2, a1, c3 = body["items"]
    assert a1["ready"] is True and a1["note_job"] is None and a1["has_claims"] is True
    assert b2["ready"] is False
    assert b2["note_job"] == {"id": "job-b2", "status": "running", "error": "", "cancel_requested": False}
    # DB 有路徑但檔案不在，不算就緒
    assert c3["ready"] is False and c3["note_job"] is None


def test_rejects_empty_list(client):
    assert client.post("/api/knowledge/readiness", json={"paper_ids": []}).status_code == 422


# ───────── 回訪提醒與依需求補筆記 ─────────
class _SeqPapers:
    SEQ = {"iclr2026:a1": 10, "iclr2026:b2": 20, "acl2026:c3": 30, "acl2026:d4": 5}

    def find(self, query, _proj):
        return [{"_id": i, "seq": self.SEQ[i]} for i in query["_id"]["$in"] if i in self.SEQ]


class _UpdStore:
    def hybrid(self, *a, **k):
        return [{"conf": c, "id": i, "title": f"T{i}", "venue": "V"} for c, i in
                [("iclr2026", "a1"), ("acl2026", "c3"), ("acl2026", "d4")]]


def test_topic_updates_only_newer_than_topic_and_seen_mark():
    knowledge._updates_cache.clear()
    db = type("DB", (), {"papers": _SeqPapers()})()
    t = {"_id": "fusion:x", "question": "q", "papers": ["iclr2026:a1", "iclr2026:b2"]}
    ids = [x["id"] for x in knowledge.topic_updates(_UpdStore(), db, t)]
    assert ids == ["acl2026:c3"]  # d4 較舊（seq 5 < 20），a1 已在融合裡
    knowledge._updates_cache.clear()
    assert knowledge.topic_updates(_UpdStore(), db, {**t, "updates_seen_seq": 30}) == []


def test_cited_without_note_counts_each_answer_once():
    src = [{"conf": "iclr2026", "id": "a1", "title": "A"}, {"conf": "acl2026", "id": "c3", "title": "C"}]
    turns = [{"answer": "x [1][1, 2] y", "sources": src},
             {"answer": "only [2] and [9]", "sources": src},
             {"answer": "note qa [1]", "sources": src, "note": True}]
    rows = knowledge.cited_without_note(turns, has_note=lambda pid: pid == "iclr2026:a1")
    assert [(pid, c) for pid, _, c in rows] == [("acl2026:c3", 2)]
