"""方法路線 → 跨主題概念:解析、判定結果清理、寫入。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
from pymongo import MongoClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipelines.knowledge import route_concepts as rc  # noqa: E402

MD = """## 一句話
略。
## 方法路線
### 路線 A
先查摘要再展開原文。
- [[Note-1|甲]]:做法一
- [[Note-2\\|乙]]:做法二
### 沒有論文的路線
只有說明。
## 主要發現
- [[Note-3]]
"""


def _route(topic: str, name: str, papers: list[str]) -> dict:
    return {"key": f"{topic}#{name}", "topic_id": topic, "topic": topic, "name": name, "intro": f"{name}的做法",
            "papers": papers, "titles": papers}


GROUP = [_route("t1", "a", ["p1", "p2"]), _route("t2", "b", ["p2", "p3"]), _route("t3", "c", ["p4"]), _route("t3", "d", ["p5"])]


def test_parse_routes_only_reads_the_route_section():
    got = rc.parse_routes(MD, {"Note-1": "p1", "Note-2": "p2", "Note-3": "p3"})
    assert got == [{"name": "路線 A", "intro": "先查摘要再展開原文。", "papers": ["p1", "p2"]}]
    assert rc.parse_routes("## 一句話\n沒有路線", {}) == []


def test_candidate_groups_must_span_topics():
    V = np.array([[1, 0], [0.99, 0.1], [0, 1], [0.1, 0.99]], dtype=np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    assert rc.candidate_groups(V, ["t1", "t2", "t3", "t3"], 0.3) == [[0, 1]]
    assert rc.candidate_groups(V[:1], ["t1"]) == []


def test_clean_judgement_drops_invalid_members():
    res = rc.clean_judgement({
        "concepts": [
            {"members": [1, "2", 99, None], "name_zh": "概念一", "confidence": "很高"},
            {"members": [2, 3], "name_zh": "重複使用路線 2"},       # 扣掉用過的只剩一條
            {"members": [3, 4], "name_zh": "同一主題的兩條路線"},
            {"members": [1, 2], "name_zh": ""},
        ],
        "broader": [{"child": 3, "parent": 1}, {"child": 1, "parent": 1}, {"child": 9, "parent": 1}],
    }, GROUP)
    assert [(c["name_zh"], c["members"], c["confidence"]) for c in res["concepts"]] == [("概念一", ["t1#a", "t2#b"], "medium")]
    assert res["broader"] == [{"child": "t3#c", "parent": "t1#a"}]


def test_concept_docs_cover_every_route_once():
    judged = rc.clean_judgement({"concepts": [{"members": [1, 2], "name_zh": "概念一", "confidence": "high"}],
                                 "broader": [{"child": 3, "parent": 2}]}, GROUP)
    stale = {"routes": ["t9#gone", "t1#a"], "concepts": [{"members": ["t9#gone", "t1#a"]}], "broader": []}
    docs = rc.concept_docs(GROUP, {"s1": {"routes": [r["key"] for r in GROUP], **judged}, "s2": stale}, "all")
    assert [(d["name_zh"], d["cross_topic"], d["n_topics"], d["paper_ids"]) for d in docs] == [
        ("概念一", True, 2, ["p1", "p2", "p3"]), ("c", False, 1, ["p4"]), ("d", False, 1, ["p5"])]
    assert docs[1]["broader_ids"] == [docs[0]["_id"]]


@pytest.fixture()
def db():
    client = MongoClient(os.environ.get("PAPER_PIPELINE_MONGO_URI", "mongodb://localhost:27017"))
    name = "paper_pipeline_test_route_concepts"
    client.drop_database(name)
    yield client[name]
    client.drop_database(name)


def test_build_replaces_its_own_scope_only(db, monkeypatch, tmp_path):
    monkeypatch.setattr(rc, "CACHE", tmp_path)
    db.papers.insert_many([{"_id": f"p{i}", "note_path": f"x/Note-{i}.md", "title": f"T{i}"} for i in (1, 2, 3)])
    db.topics.insert_one({"_id": "t1", "scope": "all", "name": "主題一", "papers": ["p1", "p2", "p3"], "md": MD})
    db.concept_pages.insert_one({"_id": "concept:x", "slug": "x"})
    db.route_concepts.insert_many([{"_id": "old", "scope": "all"}, {"_id": "other", "scope": "cvpr2026"}])
    rc.build(db, "all")
    rc.build(db, "all")
    assert db.route_concepts.count_documents({"scope": "all"}) == 1
    assert db.route_concepts.find_one({"scope": "all"})["paper_ids"] == ["p1", "p2"]
    assert db.route_concepts.find_one({"_id": "other"})
    assert db.concept_pages.count_documents({}) == 1
    with pytest.raises(SystemExit):
        rc.build(db, "empty-scope")
