"""Unit tests for topic_agent, fusion_engine, and synthesis_critic quality upgrades."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipelines.knowledge import fusion_engine, synthesis_critic, topic_agent  # noqa: E402


# ───────────────────────── synthesis_critic tests ─────────────────────────
def test_markdown_hygiene_hints_and_surgical_patch_guards():
    md = (
        "## 一句話\n"
        "總結 46.5% 提升。\n\n"
        "## 方法路線\n\n"
        "### 路線一\n"
        "路線說明\n"
        "- [[Paper-A|A]]: 在基準上達 46.5%。\n\n"
        "## 主要發現\n"
        "- **單篇重述**: A 達 46.5% [[Paper-A|A]]。\n"
        "- **跨篇結論**: A 與 B 達 46.5% [[Paper-A|A]]、[[Paper-B|B]]。\n\n"
        "## 合看才得到的洞見\n"
        "- **空話**: A 做 X、B 做 Y，兩者互補，達 46.5% [[Paper-A|A]]、[[Paper-B|B]]。\n"
    )
    hints = synthesis_critic.detect_markdown_hygiene_hints(md)
    assert any("兩者互補" in h for h in hints)
    assert any("主要發現" in h for h in hints)
    assert any("46.5" in h for h in hints)

    patches = [
        # 合法：修掉空洞洞見
        {
            "old": "- **空話**: A 做 X、B 做 Y，兩者互補，達 46.5% [[Paper-A|A]]、[[Paper-B|B]]。",
            "new": "- **機制結合**: A 的過濾可消除 B 在高雜訊下的退化 [[Paper-A|A]]、[[Paper-B|B]]。",
            "reason": "移除空話改寫具體機制",
        },
        # 非法：試圖修改方法路線區塊 → 必須被鎖擋下
        {
            "old": "- [[Paper-A|A]]: 在基準上達 46.5%。",
            "new": "- [[Paper-A|A]]: 被竄改。",
            "reason": "不應允許動方法路線",
        },
        # 非法：引入不存在的 [[Ghost]] 連結 → 必須被擋下
        {
            "old": "- **單篇重述**: A 達 46.5% [[Paper-A|A]]。",
            "new": "- **造假**: [[Ghost|G]]。",
            "reason": "造假連結",
        },
        # 合法：刪除冗餘單篇重述（該節仍保有另 1 條）
        {
            "old": "- **單篇重述**: A 達 46.5% [[Paper-A|A]]。",
            "new": "",
            "reason": "刪除單篇重述",
        },
    ]
    out, applied = synthesis_critic.apply_markdown_patches(md, patches, {"Paper-A", "Paper-B"})
    assert len(applied) == 2
    assert "兩者互補" not in out
    assert "機制結合" in out
    assert "被竄改" not in out
    assert "[[Ghost|G]]" not in out
    assert "單篇重述" not in out
    assert "跨篇結論" in out


def test_markdown_patch_refuses_to_empty_a_section():
    md = "## 合看才得到的洞見\n- **唯一一條**: 內容內容內容 [[Paper-A|A]]。\n"
    out, applied = synthesis_critic.apply_markdown_patches(
        md,
        [{"old": "- **唯一一條**: 內容內容內容 [[Paper-A|A]]。", "new": "", "reason": "刪除"}],
        {"Paper-A"},
    )
    assert applied == []
    assert "唯一一條" in out


def test_fusion_hygiene_hints_and_surgical_patches():
    relations = [
        {"id": "rel-1", "kind": "complementary", "plain_takeaway": "成本 4 倍且達 90.4%", "summary": "Soteria 達 90.4%，成本 4 倍。", "so_what": "選型注意預算", "source_ids": ["p1", "p2"]},
    ]
    synthesis = {
        "summary": "Soteria 達 90.4% 但成本 4 倍。",
        "decision_rules": [{"when": "高風險", "do": "用 Soteria", "why": "達 90.4% 但成本 4 倍", "source_ids": ["p1"]}],
        "current_understanding": [
            {"text": "單篇重抄 90.4%", "source_ids": ["p1"]},
            {"text": "跨篇共識：系統層控制優於模型層過濾", "source_ids": ["p1", "p2"]},
        ],
        "inferences": [
            {"text": "A 與 B 兩者互補", "basis_sources": ["p1", "p2"], "confidence": "medium"},
        ],
        "hypotheses": [
            {"hypothesis": "舊假說", "next_experiment": "實驗", "basis_sources": ["p1", "p2"]},
        ],
    }
    hints = synthesis_critic.detect_fusion_hygiene_hints(relations, synthesis)
    assert any("90.4" in h for h in hints)
    assert any("current_understanding" in h for h in hints)
    assert any("兩者互補" in h for h in hints)

    applied = synthesis_critic.apply_fusion_patches(
        relations,
        synthesis,
        [
            {"target": "understanding:0", "action": "drop", "new": "", "reason": "與矩陣重複的單篇摘要"},
            {"target": "inference:0", "action": "replace", "new": "高價值動作應先過系統標籤中介再觸發重驗證", "reason": "移除空話"},
            {"target": "inference:0", "action": "drop", "new": "", "reason": "不可刪掉最後一條"},
            {"target": "decision_rule:0:why", "action": "replace", "new": "合規率拉滿但多輪費用翻倍", "reason": "避免重複數字"},
        ],
    )
    assert len(applied) == 3
    assert len(synthesis["current_understanding"]) == 1
    assert synthesis["inferences"][0]["text"].startswith("高價值動作")
    assert synthesis["decision_rules"][0]["why"] == "合規率拉滿但多輪費用翻倍"


# ───────────────────────── topic_agent gate tests ─────────────────────────
def _make_agent(tmp_path: Path, n_papers: int = 5) -> topic_agent.TopicAgent:
    N = {}
    cards = {}
    pids = []
    for i in range(1, n_papers + 1):
        pid = f"c:p{i}"
        pids.append(pid)
        p = tmp_path / f"Paper-{i}.md"
        p.write_text(
            f"---\ntitle: Paper {i}\n---\n## TL;DR\n摘要 {i}\n"
            f"# 三、方法\n方法細節 {i}\n"
            f"# 四、實驗結果\n在 BenchX 上達 {70 + i}.5%。\n"
            f"# 七、侷限\n成本偏高 {i}x。\n",
            encoding="utf-8",
        )
        v = np.zeros(n_papers, dtype=np.float32)
        v[i - 1] = 1.0
        N[pid] = {"path": p, "stem": p.stem, "title": f"Paper {i}", "v": v}
        cards[pid] = {
            "one_line": f"論文 {i} 做法與 {70 + i}.5% 結果",
            "problem": f"問題 {i}",
            "approach": f"路線 {i % 2}",
            "mechanism": f"機制 {i}",
            "setup": "BenchX",
            "results": [{"claim": f"結論 {i}", "number": f"{70 + i}.5%", "condition": "7B"}],
            "limits": [f"限制 {i}"],
        }
    return topic_agent.TopicAgent({"name": "測試主題", "why": "測試", "papers": pids}, N, cards, [])


def test_topic_agent_enforces_reading_cross_paper_and_outlier_gates(tmp_path: Path):
    ag = _make_agent(tmp_path, n_papers=5)
    # 1. 開局不應預標為 seen
    assert ag.seen == set()

    # 2. set_routes 支援 outliers，並拒絕過多 outliers
    res_bad = ag.set_routes(
        routes=[{"name": "R1", "idea": "a", "papers": ["P1", "P2"]}],
        outliers=[{"paper": "P3", "reason": "x"}, {"paper": "P4", "reason": "y"}, {"paper": "P5", "reason": "z"}],
    )
    assert not ag.routes_ok and "outliers 過多" in res_bad

    res_ok = ag.set_routes(
        routes=[
            {"name": "路線甲", "idea": "做法甲", "papers": ["P1", "P2"]},
            {"name": "路線乙", "idea": "做法乙", "papers": ["P3", "P4"]},
        ],
        outliers=[{"paper": "P5", "reason": "其實是雲端根因分析，不屬 RL"}],
    )
    assert ag.routes_ok and "離群論文" in res_ok
    assert len(ag.outliers) == 1

    # 3. 調查階段硬性閘門
    ag.phase = "investigate"
    # 不可引用 outlier
    r_out = ag.record_finding("consensus", "硬扯離群論文", ["P1", "P5"])
    assert r_out.startswith("拒絕") and "outliers" in r_out

    # 跨論文種類不可只引用 1 篇
    r_one = ag.record_finding("consensus", "單篇冒充共識", ["P1"])
    assert r_one.startswith("拒絕") and "至少依據 2 篇" in r_one

    # 沒讀過卡片就被拒
    r_unread = ag.record_finding("consensus", "跨兩篇結論", ["P1", "P2"])
    assert r_unread.startswith("拒絕") and "還沒讀過" in r_unread

    # 讀完卡片後，consensus 通過，但 conflict 仍要求至少一篇 deep_read (read_section)
    ag.get_cards(["P1", "P2", "P3"])
    assert len(ag.cards_read) == 3
    r_cons = ag.record_finding("consensus", "P1 與 P2 在 BenchX 皆提升", ["P1", "P2"])
    assert r_cons.startswith("已記錄")

    r_conf_block = ag.record_finding("conflict", "P1 與 P3 結果相左", ["P1", "P3"])
    assert r_conf_block.startswith("拒絕") and "read_section" in r_conf_block

    ag.read_section("P1", "實驗")
    assert "c:p1" in ag.deep_read
    r_conf_ok = ag.record_finding("conflict", "P1 與 P3 在 BenchX 條件差異", ["P1", "P3"])
    assert r_conf_ok.startswith("已記錄")

    # finish 在未達必要發現前會攔截
    assert "還缺少必要發現" in ag.finish()
    assert not ag.done


# ───────────────────────── fusion_engine upgrade tests ─────────────────────────
def test_fusion_filters_single_source_cross_relations_and_backfills_sparse_cells():
    paper_metas = {
        "c:p1": {"_id": "c:p1", "title": "Paper 1", "title_zh": "論文一", "stem": "Paper-1", "venue": "ICLR", "full_text": "Paper 1 在 BenchA 上延遲降低 42%，小模型 1B 無效。"},
        "c:p2": {"_id": "c:p2", "title": "Paper 2", "title_zh": "論文二", "stem": "Paper-2", "venue": "ICLR", "full_text": "Paper 2 在 BenchB 上準確率提升 15%。"},
    }
    claims = {
        "c:p1": [{"_id": "c1", "claim": "降延遲", "conditions": {}, "evidence_type": "experiment", "metric_or_number": "-42%", "location": {"section": "四"}, "facets": {}}],
        "c:p2": [{"_id": "c2", "claim": "提準度", "conditions": {}, "evidence_type": "experiment", "metric_or_number": "+15%", "location": {"section": "四"}, "facets": {}}],
    }

    calls = []

    def fake_llm(system: str, user: str, max_tokens: int) -> dict:
        calls.append(system[:20])
        if "精準查證員" in system:
            return {"fills": [{"source_id": "c:p1", "dim_key": "limits", "value": "小模型 1B 無效"}]}
        return {
            "title": "測試融合",
            "slug": "test-fusion",
            "dimensions": [
                {"key": "mechanism", "label": "核心做法", "description": "做法"},
                {"key": "limits", "label": "代價與缺口", "description": "限制"},
            ],
            "matrix_rows": [
                {"source_id": "c:p1", "cells": {"mechanism": "剪枝加速", "limits": "—"}},
                {"source_id": "c:p2", "cells": {"mechanism": "重排提準", "limits": "需額外模型"}},
            ],
            "relations": [
                # 單篇假 conflict → 必須被濾掉
                {"id": "rel-bad", "kind": "conflict", "title": "單篇內部對照", "summary": "自己打自己", "source_ids": ["c:p1"]},
                # 跨兩篇真 complementary → 必須保留
                {"id": "rel-ok", "kind": "complementary", "title": "速度與準度互補", "summary": "P1 降延遲 42%，P2 提準度 15%", "source_ids": ["c:p1", "c:p2"]},
            ],
        }

    _, _, matrix, relations = fusion_engine.build_matrix_and_relations(
        "如何平衡速度與準度？", ["c:p1", "c:p2"], paper_metas, claims, [], [], fake_llm
    )
    assert [r["id"] for r in relations] == ["rel-ok"]
    # 稀疏格子應該觸發回查補齊（3a 矩陣 + 回查 + 3b 跨來源關係 = 3 次呼叫）
    p1_row = next(r for r in matrix["rows"] if r["source_id"] == "c:p1")
    assert p1_row["cells"]["limits"] == "小模型 1B 無效"
    assert len(calls) == 3


def test_concept_hybrid_recall_uses_embeddings_and_falls_back_cleanly(monkeypatch):
    pages = [
        {"slug": "abstention-policy", "canonical_zh": "何時不該行動", "canonical_en": "Abstention Policy", "aliases": [], "scope_note": "模糊時停止執行"},
        {"slug": "kv-cache", "canonical_zh": "快取壓縮", "canonical_en": "KV Cache Compression", "aliases": [], "scope_note": "壓縮記憶"},
    ]
    cand = {"canonical_zh": "代理中止決策", "canonical_en": "Agent Stop Decision", "aliases": set(), "scope_note": ""}

    # 1. 模擬 embedding 可用時，即使字面完全沒重疊也能把語意相近的 abstention-policy 排第一
    def fake_embed(texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            if "中止" in t or "Abstention" in t:
                out.append([1.0, 0.0])
            else:
                out.append([0.0, 1.0])
        return out

    monkeypatch.setattr(fusion_engine, "_embed_texts_safe", fake_embed)
    recalled = fusion_engine._recall_existing_concepts(cand, pages, {}, top_k=2)
    assert recalled[0]["slug"] == "abstention-policy"

    # 2. 模擬 embedding 不可用時，平滑降級不報錯
    monkeypatch.setattr(fusion_engine, "_embed_texts_safe", lambda _texts: None)
    cache: dict = {}
    recalled_fallback = fusion_engine._recall_existing_concepts(cand, pages, cache, top_k=2)
    assert len(recalled_fallback) == 2
    assert "__emb_disabled__" in cache


# ───────────────────────── topic_snapshots & API tests ─────────────────────────
class _MemCol:
    def __init__(self, docs=None):
        self.docs: dict[str, dict] = {d["_id"]: dict(d) for d in (docs or [])}

    def create_index(self, *_args, **_kwargs):
        return None

    def find_one(self, query, _proj=None):
        if "_id" in query:
            doc = self.docs.get(query["_id"])
            return dict(doc) if doc else None
        for d in self.docs.values():
            if all(d.get(k) == v for k, v in query.items()):
                return dict(d)
        return None

    def find(self, query=None, _proj=None):
        query = query or {}
        out = []
        for d in self.docs.values():
            if all(d.get(k) == v for k, v in query.items()):
                out.append(dict(d))

        class _Cursor(list):
            def sort(self, field, direction=1):
                super().sort(key=lambda x: x.get(field) or "", reverse=(direction < 0))
                return self

        return _Cursor(out)

    def replace_one(self, flt, doc, upsert=False):
        key = flt.get("_id") or doc["_id"]
        if key in self.docs or upsert:
            self.docs[key] = dict(doc)

    def count_documents(self, query=None):
        return len(self.find(query))


class _MemDB:
    def __init__(self, topics=None, snapshots=None):
        self.topics = _MemCol(topics)
        self.topic_snapshots = _MemCol(snapshots)
        self.topic_aliases = _MemCol([])


def test_save_topic_snapshot_dedupes_and_computes_metrics():
    from pipelines.knowledge.topic_snapshots import compute_topic_metrics, save_topic_snapshot

    db = _MemDB()
    old_doc = {
        "_id": "topic:all:測試主題",
        "name": "測試主題",
        "scope": "all",
        "style": "read",
        "papers": ["c:1", "c:2", "c:3"],
        "md": "---\ntitle: 測試\n---\n# 測試主題\n\n## 一句話\n舊版摘要 [[P1]]\n\n## 主要發現\n- 舊發現\n",
    }
    # 相同內容不封存
    assert save_topic_snapshot(db, old_doc, new_md=old_doc["md"]) is None
    assert db.topic_snapshots.count_documents({}) == 0

    # 新內容不同 → 封存舊版，並支援重複呼叫去重
    new_md = "# 測試主題\n\n## 一句話\n新版摘要 [[P1]] [[P2]]\n"
    sid1 = save_topic_snapshot(db, old_doc, new_md=new_md, reason="topic_agent_upgrade")
    sid2 = save_topic_snapshot(db, old_doc, new_md=new_md, reason="topic_agent_upgrade")
    assert sid1 is not None and sid1 == sid2
    assert db.topic_snapshots.count_documents({"topic_id": "topic:all:測試主題"}) == 1

    # 融合指標：正確計算單篇假關係與稀疏矩陣格
    fusion_doc = {
        "_id": "fusion:demo",
        "style": "synthesis-v2",
        "revision": 2,
        "papers": ["c:1", "c:2"],
        "md": "## 一句話\n測試\n",
        "matrix": {
            "dimensions": [{"key": "d1"}, {"key": "d2"}],
            "rows": [{"source_id": "c:1", "cells": {"d1": "有內容", "d2": "—"}}],
        },
        "relations": [
            {"kind": "conflict", "source_ids": ["c:1"]},
            {"kind": "consensus", "source_ids": ["c:1", "c:2"]},
        ],
        "verification": {"numbers_checked": 10, "unsupported_before": 2, "unsupported_after": 0},
    }
    m = compute_topic_metrics(fusion_doc)
    assert m["single_source_relations"] == 1
    assert m["sparse_cells"] == 1
    assert m["unsupported_after"] == 0


def test_topic_snapshots_api_route_matches_before_wildcard(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from backend.app.routers import knowledge
    from pipelines.knowledge.topic_snapshots import save_topic_snapshot

    tid = "topic:all:Agent 測試/斜線"
    old_doc = {
        "_id": tid,
        "name": "Agent 測試/斜線",
        "scope": "all",
        "style": "read",
        "papers": ["c:1", "c:2"],
        "md": "# Agent 測試\n\n## 一句話\n舊版內容\n",
    }
    new_doc = {
        "_id": tid,
        "name": "Agent 測試/斜線",
        "scope": "all",
        "style": "agent",
        "papers": ["c:1", "c:2"],
        "agent": {"papers_read": 2, "deep_read": 1, "outliers": 0, "findings": 5, "unsupported_after": 0},
        "md": "# Agent 測試\n\n## 一句話\n新版 Agent 精讀內容\n\n## 主要發現\n- 跨篇發現\n",
    }
    db = _MemDB(topics=[new_doc])
    save_topic_snapshot(db, old_doc, new_md=new_doc["md"], reason="topic_agent_upgrade")
    monkeypatch.setattr(knowledge, "get_db", lambda: db)

    app = FastAPI()
    app.include_router(knowledge.router)
    client = TestClient(app)

    from urllib.parse import quote
    resp = client.get(f"/api/knowledge/topic/{quote(tid, safe='')}/snapshots")
    assert resp.status_code == 200
    body = resp.json()
    assert body["topic_id"] == tid
    assert body["current"]["style"] == "agent"
    assert body["current"]["metrics"]["papers_read"] == 2
    assert len(body["snapshots"]) == 1
    assert body["snapshots"][0]["style"] == "read"
    assert "舊版內容" in body["snapshots"][0]["md"]
