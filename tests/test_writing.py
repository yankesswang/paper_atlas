"""寫作助手：純邏輯（app.writing、paper_text.best_page）與路由（fake store / db / LLM）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import paper_text  # noqa: E402
from app import writing as W  # noqa: E402
from app.deps import get_store  # noqa: E402
from app.routers import writing as R  # noqa: E402

CLAIM = {
    "id": "paper:iclr2026:a1|c0",
    "claim": "在 LongMemEval-S 上使用 GPT-4.1 時，準確率達 87.8%，比 SimpleMem (84.0%) 高 3.8 個百分點（2026 年）。",
    "metric_or_number": "87.8% vs 84.0% (+3.8 pts)",
    "conditions": {"model": "GPT-4.1", "dataset": "LongMemEval-S"},
    "location": {"section": "四、實驗結果", "quote": "accuracy reaches 87.8"},
}


# ───────── 純邏輯 ─────────
def test_claim_needles_keeps_decimals_and_names_but_drops_years():
    n = W.claim_needles(CLAIM)
    assert {"87.8", "84.0", "3.8", "LongMemEval-S", "GPT-4.1"} <= set(n)
    assert "2026" not in n


def test_best_page_prefers_number_hits_and_needs_evidence():
    pages = [(1, "Introduction about LongMemEval-S and GPT-4.1."),
             (2, "Table 2: our method 87.8 vs SimpleMem 84.0 on LongMemEval-S."),
             (3, "Appendix 187.8 tokens")]
    page, hits, snippet = paper_text.best_page(pages, ["87.8", "84.0", "LongMemEval-S", "GPT-4.1"])
    assert page == 2 and "87.8" in hits and "87.8" in snippet
    # 只有一個詞語命中、沒有數字 → 不算找到
    assert paper_text.best_page([(1, "we use GPT-4.1")], ["GPT-4.1", "99.9"]) is None
    # 187.8 不能被當成 87.8
    assert paper_text.best_page([(1, "Appendix 187.8 tokens")], ["87.8"]) is None


def test_bibtex_keys_are_stable_and_deduplicated():
    p = {"conf": "iclr2026", "id": "a1", "title": "Towards Looped Models Done Right", "venue": "ICLR 2026",
         "authors": "Benhao Huang; Xuezhe Ma", "url": "https://x.org/a1"}
    q = {**p, "id": "a2"}
    text, keys = W.bibtex([p, q])
    assert keys == {"iclr2026:a1": "huang2026looped", "iclr2026:a2": "huang2026loopedb"}
    assert "author = {Benhao Huang and Xuezhe Ma}" in text
    assert "booktitle = {ICLR}" in text and "year = {2026}" in text


def test_pick_checkable_only_keeps_cited_or_numeric_sentences():
    text = ("We study memory. Prior work \\cite{huang2026looped} improves accuracy by 10%. "
            "This is a general remark without numbers. 既有方法在 LongMemEval 上達到 87.8% 的準確率。")
    sents, skipped = W.pick_checkable(text)
    assert len(sents) == 2 and skipped == 0
    assert W.strip_cites(sents[0]) == "Prior work improves accuracy by 10%."


def test_parse_json_tolerates_fences_and_think_blocks():
    assert W.parse_json('<think>x</think>```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(ValueError):
        W.parse_json("no json here")


def test_condition_counts_merges_case():
    claims = [{"conditions": {"dataset": "GSM8K"}}, {"conditions": {"dataset": "gsm8k、MATH"}},
              {"conditions": {"dataset": "未說明"}}]
    assert W.condition_counts(claims, "dataset") == [{"name": "GSM8K", "count": 2}, {"name": "MATH", "count": 1}]


# ───────── 路由 ─────────
META = [
    {"conf": "iclr2026", "id": "a1", "title": "Looped memory", "venue": "ICLR 2026", "authors": "Ann Lee",
     "insight": "memory retrieval", "note_path": "x.md"},
    {"conf": "acl2026", "id": "b2", "title": "Reranking QA", "venue": "ACL 2026", "authors": "Bo Chen",
     "abstract": "reranking for QA", "note_path": ""},
]


class _Cursor(list):
    pass


class _Col:
    def __init__(self, docs):
        self.docs = {d["_id"]: d for d in docs}

    def find(self, q=None, proj=None):
        q = q or {}
        out = []
        for d in self.docs.values():
            ok = True
            for k, v in q.items():
                if isinstance(v, dict) and "$in" in v:
                    ok &= d.get(k) in v["$in"] if k != "_id" else d["_id"] in v["$in"]
                elif k != "found":
                    ok &= d.get(k) == v
            out.append(d) if ok else None
        return _Cursor(out)

    def find_one(self, q):
        return self.docs.get(q.get("_id"))

    def update_one(self, q, upd, upsert=False):
        self.docs.setdefault(q["_id"], {"_id": q["_id"]}).update(upd["$set"])


class _DB:
    def __init__(self):
        self.claims = _Col([{**CLAIM, "_id": CLAIM["id"], "paper_id": "iclr2026:a1", "evidence_type": "experiment",
                             "verified": True}])
        self.claim_locations = _Col([])
        self.topics = _Col([{"_id": "fusion:mem", "style": "synthesis-v2", "name": "Memory", "question": "如何做記憶?",
                             "papers": ["iclr2026:a1", "acl2026:b2"],
                             "synthesis": {"summary": "s", "hypotheses": [{"hypothesis": "H1"}]}}])


class _Store:
    def __init__(self, replies):
        self.meta = META
        self.by_key = {f"{m['conf']}:{m['id']}": i for i, m in enumerate(META)}
        self.replies = list(replies)
        self.prompts = []

    def hybrid(self, *a, **k):
        return [dict(m) for m in META]

    def chat(self, system, user, max_tokens=2500, *, model=None):
        self.prompts.append(user)
        return self.replies.pop(0)

    def paper_detail(self, conf, pid):
        return {"conf": conf, "id": pid}


def _client(monkeypatch, replies):
    db = _DB()
    store = _Store(replies)
    monkeypatch.setattr(R, "get_db", lambda: db)
    monkeypatch.setattr(R.paper_text, "locate", lambda paper, conf, pid, needles:
                        {"key": "k" * 64, "page": 6, "hits": needles[:1], "snippet": "87.8 vs 84.0"})
    app = FastAPI()
    app.include_router(R.router)
    app.dependency_overrides[get_store] = lambda: store
    return TestClient(app), store, db


def test_check_citations_flags_number_mismatch_with_pdf_page(monkeypatch):
    reply = json.dumps({"paper_id": "iclr2026:a1", "verdict": "number_mismatch", "evidence_claim_id": CLAIM["id"],
                        "explanation": "原文是 87.8%", "suggestion": "fixed"})
    client, _, db = _client(monkeypatch, [reply])
    r = client.post("/api/writing/check-citations", json={"text": "Prior work \\cite{x} reaches 90% accuracy on LongMemEval-S."})
    body = r.json()
    assert r.status_code == 200 and body["counts"]["number_mismatch"] == 1
    item = body["items"][0]
    assert item["paper"]["id"] == "iclr2026:a1"
    assert item["evidence"]["page"] == 6 and item["evidence"]["url"].endswith("#page=6")
    assert db.claim_locations.docs[CLAIM["id"]]["found"] is True  # 定位結果有快取


def test_check_citations_rejects_ids_outside_candidates(monkeypatch):
    reply = json.dumps({"paper_id": "evil:1", "verdict": "consistent", "evidence_claim_id": "zzz"})
    client, _, _ = _client(monkeypatch, [reply])
    item = client.post("/api/writing/check-citations",
                       json={"text": "Earlier work [3] reports 12.5% gains."}).json()["items"][0]
    assert item["paper"] is None and item["evidence"] is None


def test_related_work_keeps_only_known_cite_keys(monkeypatch):
    reply = json.dumps({"sections": [{"heading": "Memory",
                                      "paragraph": "Lee \\cite{lee2026looped,fake2020} studies memory."}],
                        "gap": "Open gap \\cite{chen2026reranking}."})
    client, store, _ = _client(monkeypatch, [reply])
    body = client.post("/api/writing/related-work", json={"topic_id": "fusion:mem"}).json()
    assert body["sections"][0]["paragraph"] == "Lee \\cite{lee2026looped} studies memory."
    assert body["removed_keys"] == ["fake2020"]
    assert body["cited"] == ["chen2026reranking", "lee2026looped"] and body["uncited"] == []
    assert "@inproceedings{lee2026looped" in body["bibtex"]
    assert "key=lee2026looped" in store.prompts[0]


def test_related_work_404(monkeypatch):
    client, _, _ = _client(monkeypatch, [])
    assert client.post("/api/writing/related-work", json={"topic_id": "nope"}).status_code == 404


def test_novelty_filters_unknown_papers_and_sorts(monkeypatch):
    reply = json.dumps({"overlap": "medium", "summary": "s", "suggestions": ["a"], "papers": [
        {"paper_id": "acl2026:b2", "similarity": "low", "overlap": "o", "difference": "d"},
        {"paper_id": "iclr2026:a1", "similarity": "high", "overlap": "o", "difference": "d"},
        {"paper_id": "ghost:9", "similarity": "high"}]})
    client, _, _ = _client(monkeypatch, [reply])
    body = client.post("/api/writing/novelty", json={"idea": "用代理控制的記憶檢索做長期對話問答"}).json()
    assert [p["id"] for p in body["papers"]] == ["iclr2026:a1", "acl2026:b2"]
    assert body["overlap"] == "medium"


def test_experiments_uses_topic_hypotheses_and_counts(monkeypatch):
    reply = json.dumps({"plans": [{"hypothesis": "H1", "setup": "s", "baselines": ["SimpleMem"],
                                   "datasets": ["LongMemEval-S"], "metrics": ["acc"], "ablations": [], "risks": "r"}]})
    client, store, _ = _client(monkeypatch, [reply])
    body = client.post("/api/writing/experiments", json={"topic_id": "fusion:mem"}).json()
    assert body["hypotheses"] == ["H1"]
    assert body["datasets"] == [{"name": "LongMemEval-S", "count": 1}]
    assert body["plans"][0]["baselines"] == ["SimpleMem"]
    assert "LongMemEval-S(1)" in store.prompts[0]


def test_venues_counts_families_and_attaches_deadline(monkeypatch):
    client, _, _ = _client(monkeypatch, [])
    from app.routers import calendar as cal
    monkeypatch.setattr(cal, "_load_raw", lambda: ([], "", False))
    monkeypatch.setattr(cal, "_build", lambda raw, store: [
        {"name": "ICLR", "year": 2027, "link": "l", "place": "p", "full": "Intl Conf", "rank": {}, "group": "ml",
         "milestones": [{"kind": "paper", "at": "2099-01-01T00:00:00+00:00"}]}])
    body = client.post("/api/writing/venues", json={"idea": "用代理控制的記憶檢索做長期對話問答"}).json()
    by = {x["venue"]: x for x in body["items"]}
    assert by["ICLR"]["next_deadline"]["at"].startswith("2099") and by["ACL"]["next_deadline"] is None
    assert by["ICLR"]["share"] == 0.5


def test_bibtex_endpoint(monkeypatch):
    client, _, _ = _client(monkeypatch, [])
    body = client.get("/api/writing/bibtex", params={"ids": "iclr2026:a1,nope:1"}).json()
    assert list(body["keys"]) == ["iclr2026:a1"]


# ───────── 產品指標 ─────────
def test_events_summary_funnel_and_median():
    from datetime import datetime, timedelta, timezone
    from app.routers.events import summarize
    t0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
    ev = [
        {"name": "compare_open", "session": "s1", "at": t0},
        {"name": "fusion_start", "session": "s1", "at": t0 + timedelta(minutes=3)},
        {"name": "fusion_done", "session": "s1", "at": t0 + timedelta(minutes=10)},
        {"name": "compare_open", "session": "s2", "at": t0},
        {"name": "compare_open", "session": "s2", "at": t0 + timedelta(minutes=1)},
        {"name": "writing_check", "session": "s3", "at": t0},
    ]
    out = summarize(ev)
    assert out["counts"]["compare_open"] == 3
    assert [f["sessions"] for f in out["funnel"]] == [2, 1, 1]
    assert out["median_minutes_to_result"] == 10.0 and out["completed_sessions"] == 1
