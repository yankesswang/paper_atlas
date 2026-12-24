"""Unit and API integration tests for the four-layer fusion engine & endpoints."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pymongo import MongoClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from pipelines.knowledge import fusion_engine  # noqa: E402
from app.deps import get_store  # noqa: E402
from app.routers import knowledge as knowledge_router  # noqa: E402


TEST_DB_NAME = "paper_pipeline_test_fusion"


@pytest.fixture()
def isolated_env(tmp_path, monkeypatch):
    client = MongoClient(os.environ.get("PAPER_PIPELINE_MONGO_URI", "mongodb://localhost:27017"))
    client.drop_database(TEST_DB_NAME)
    db = client[TEST_DB_NAME]

    notes_dir = tmp_path / "notes"
    fusion_dir = notes_dir / "00_主題整合" / "融合"
    concept_dir = notes_dir / "00_主題整合" / "_概念"
    cache_dir = tmp_path / "cache" / "fusion_claims"
    notes_dir.mkdir(parents=True)

    monkeypatch.setattr(fusion_engine, "NOTES_DIR", notes_dir)
    monkeypatch.setattr(fusion_engine, "FUSION_DIR", fusion_dir)
    monkeypatch.setattr(fusion_engine, "CONCEPT_DIR", concept_dir)
    monkeypatch.setattr(fusion_engine, "CLAIMS_CACHE_DIR", cache_dir)
    monkeypatch.setattr(fusion_engine, "get_db", lambda: db)
    monkeypatch.setattr(knowledge_router, "get_db", lambda: db)

    # Create 3 fake notes on disk & in MongoDB
    samples = [
        (
            "emnlp2026:p1",
            "emnlp2026",
            "p1",
            "APDMem: Progressive Disclosure Memory",
            "APDMem：漸進式揭露記憶",
            "APDMem-Progressive-Disclosure",
            "## TL;DR\n- **核心主張**: 使用 L0-L3 漸進式揭露降低檢索成本。\n# 四、實驗結果\n在 LoCoMo 上 Qwen-7B 達成 74.2% F1，延遲降低 35%。\n",
        ),
        (
            "emnlp2026:p2",
            "emnlp2026",
            "p2",
            "PEC2F: Cognitive Graph Reconstruction",
            "PEC2F：認知圖譜主動重建",
            "PEC2F-Cognitive-Graph",
            "## TL;DR\n- **核心主張**: 分離事實與觀點以解決語義坍縮。\n# 四、實驗結果\n在 LongMemEval 上達成 81.5% 準確率，但圖譜構築延遲增加 2.1 秒。\n",
        ),
        (
            "emnlp2026:p3",
            "emnlp2026",
            "p3",
            "UTILMEM: Evidence Utilization Benchmark",
            "UTILMEM：證據利用基準測試",
            "UTILMEM-Evidence-Utilization",
            "## TL;DR\n- **核心主張**: 區分事實召回與證據利用。\n# 四、實驗結果\n當 Recall 達 80% 時，幹擾項仍使 14B 模型錯誤率上升 18%。\n",
        ),
    ]
    for full_id, conf, pid, title, title_zh, stem, body in samples:
        rel = f"00_頂會自動筆記/{stem}.md"
        fpath = notes_dir / rel
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(f"---\ntitle: \"{title_zh}\"\n---\n# {title_zh}\n\n{body}", encoding="utf-8")
        db.papers.insert_one({
            "_id": full_id,
            "conf": conf,
            "id": pid,
            "title": title,
            "title_zh": title_zh,
            "venue": "EMNLP 2026",
            "type": "poster",
            "topic": "Agent Memory",
            "note_path": rel,
            "note_version": "v2",
            "tech_tags": ["Agent Memory", "RAG"],
            "benchmarks": ["LoCoMo"],
        })

    monkeypatch.setattr(fusion_engine, "resolve_note_path", lambda rel: notes_dir / rel)
    monkeypatch.setattr(knowledge_router, "resolve_note", lambda rel: notes_dir / rel)

    try:
        yield db, notes_dir
    finally:
        client.drop_database(TEST_DB_NAME)


def _fake_llm_factory():
    def call(system: str, user: str, max_tokens: int = 3000) -> dict:
        if "帶條件的主張" in system:
            if "APDMem" in user:
                return {
                    "claims": [{
                        "claim": "L0-L3 漸進式揭露在 LoCoMo 上讓 Qwen-7B 達成 74.2% F1 並降低 35% 延遲",
                        "conditions": {"model": "Qwen-7B", "dataset": "LoCoMo", "task": "長對話記憶", "budget_or_setting": "L0-L3 階層"},
                        "evidence_type": "experiment",
                        "metric_or_number": "74.2% F1, -35% 延遲",
                        "location": {"section": "四、實驗結果", "quote": "在 LoCoMo 上 Qwen-7B 達成 74.2% F1"},
                    }],
                    "facets": {"problem": "檢索成本過高", "method_family": "漸進式揭露", "task": "長對話記憶", "models": ["Qwen-7B"], "benchmarks": ["LoCoMo"]},
                    "concepts": [{
                        "canonical_zh": "長期對話記憶",
                        "canonical_en": "Long-Term Conversational Memory",
                        "aliases": ["Long-Term Memory", "Agent Memory"],
                        "scope_note": "跨多輪互動保留並取回個人化事實的記憶機制",
                        "angle": "代理控制的漸進式檢索",
                        "location": "TL;DR",
                    }],
                }
            if "PEC2F" in user:
                return {
                    "claims": [{
                        "claim": "認知圖譜分離事實與觀點在 LongMemEval 達 81.5% 準確率，但增加 2.1 秒延遲",
                        "conditions": {"model": "GPT-4o-mini", "dataset": "LongMemEval", "task": "長對話記憶", "budget_or_setting": "離線圖譜重建"},
                        "evidence_type": "experiment",
                        "metric_or_number": "81.5% 準確率, +2.1 秒",
                        "location": {"section": "四、實驗結果", "quote": "在 LongMemEval 上達成 81.5% 準確率"},
                    }],
                    "facets": {"problem": "語義坍縮", "method_family": "圖譜重建", "task": "長對話記憶", "models": ["GPT-4o-mini"], "benchmarks": ["LongMemEval"]},
                    "concepts": [
                        {
                            "canonical_zh": "長期對話記憶",
                            "canonical_en": "Long-Term Conversational Memory",
                            "aliases": ["LTM"],
                            "scope_note": "跨多輪互動保留並取回事實",
                            "angle": "圖譜重建防止語義坍縮",
                            "location": "TL;DR",
                        },
                        {
                            "canonical_zh": "認知記憶圖譜",
                            "canonical_en": "Cognitive Memory Graph",
                            "aliases": ["PEC2F Graph"],
                            "scope_note": "分離事實與主觀觀點的記憶圖譜",
                            "angle": "事實與觀點節點分離",
                            "location": "TL;DR",
                        },
                    ],
                }
            return {
                "claims": [{
                    "claim": "即使 Recall 達 80%，干擾項仍使 14B 模型錯誤率上升 18%",
                    "conditions": {"model": "14B", "dataset": "UTILMEM", "task": "證據利用", "budget_or_setting": "注入干擾項"},
                    "evidence_type": "experiment",
                    "metric_or_number": "Recall 80%, 錯誤率 +18%",
                    "location": {"section": "四、實驗結果", "quote": "當 Recall 達 80% 時，幹擾項仍使 14B 模型錯誤率上升 18%"},
                }],
                "facets": {"problem": "證據利用失敗", "method_family": "干擾項基準", "task": "證據利用", "models": ["14B"], "benchmarks": ["UTILMEM"]},
                "concepts": [{
                    "canonical_zh": "證據利用",
                    "canonical_en": "Evidence Utilization",
                    "aliases": ["Memory Utilization"],
                    "scope_note": "模型檢索後實際正確使用證據的能力",
                    "angle": "區分召回與實際推論使用",
                    "location": "TL;DR",
                }],
            }

        if "SKOS" in system:
            import json
            p = json.loads(user)
            cand = p["candidate"]
            if "Cognitive Memory Graph" in cand["canonical_en"]:
                return {
                    "relation": "narrower",
                    "target_slug": "long-term-conversational-memory",
                    "slug": "cognitive-memory-graph",
                    "canonical_zh": "認知記憶圖譜",
                    "canonical_en": "Cognitive Memory Graph",
                    "aliases": ["認知記憶圖譜", "Cognitive Memory Graph", "PEC2F Graph"],
                    "plain_summary": "把「客觀發生過的事」和「AI 自己猜的評價」分開存成圖譜",
                    "why_it_matters": "混在一起存會導致日後回憶把猜測當成事實",
                    "concrete_example": "例如使用者只說吃過拉麵，不能和 AI 猜的「他討厭烏龍麵」存成同一種節點",
                    "scope_note": "包含：區分事實與觀點的圖譜記憶表示；不包含：純向量切片檢索",
                    "definition": "將事實與觀點分離儲存的結構化記憶圖譜。",
                    "mechanism": "拆解節點：區分事件與評價\n建立關聯邊：維持多跳推理脈絡",
                    "failure_modes": ["圖譜膨脹增加延遲"],
                    "open_questions": ["如何控制離線重建開銷？"],
                    "broader_slugs": ["long-term-conversational-memory"],
                    "narrower_slugs": [],
                    "related_slugs": [],
                }
            if "Evidence Utilization" in cand["canonical_en"]:
                return {
                    "relation": "related",
                    "target_slug": "long-term-conversational-memory",
                    "slug": "evidence-utilization",
                    "canonical_zh": "證據利用",
                    "canonical_en": "Evidence Utilization",
                    "aliases": ["證據利用", "Evidence Utilization"],
                    "plain_summary": "記憶有撈出來，但模型在吵雜上下文裡有沒有真正看懂並用對",
                    "why_it_matters": "很多系統檢索率很高，但混進干擾對話後模型還是答錯",
                    "concrete_example": "明明在 10 條紀錄裡翻到了正確日期，模型卻被另外 9 條閒聊分散注意力答錯",
                    "scope_note": "包含：撈到記憶後的抗干擾與推理運用；不包含：檢索召回階段本身",
                    "definition": "模型在長上下文中抗干擾並整合證據的能力。",
                    "mechanism": "注入干擾：測試真實推論穩定度",
                    "failure_modes": ["高召回低準確率"],
                    "open_questions": ["圖譜重建能否提升證據利用？"],
                    "broader_slugs": [],
                    "narrower_slugs": [],
                    "related_slugs": ["long-term-conversational-memory"],
                }
            return {
                "relation": "new",
                "target_slug": "",
                "slug": "long-term-conversational-memory",
                "canonical_zh": "長期對話記憶",
                "canonical_en": "Long-Term Conversational Memory",
                "aliases": ["長期對話記憶", "Long-Term Conversational Memory", "Agent Memory"],
                "plain_summary": "讓 AI 跨天、跨場對話還能記得你是誰、做過什麼與偏好什麼",
                "why_it_matters": "不存長期記憶就會每次重聊，全塞進提示詞又太貴太慢",
                "concrete_example": "上週提到對花生過敏，這個月點餐推薦時系統會自動避開花生料理",
                "scope_note": "包含：跨會話長期保存與取回使用者資訊；不包含：單輪對話內的注意力機制",
                "definition": "讓對話代理在多輪跨日互動中維持事實一致性的機制。",
                "mechanism": "寫入過濾：決定什麼值得存\n按需檢索：只取當前用得到的片段",
                "failure_modes": ["摘要遺失關鍵實體"],
                "open_questions": ["小模型如何平衡延遲與精確度？"],
                "broader_slugs": [],
                "narrower_slugs": [],
                "related_slugs": [],
            }

        if "主題閱讀" in system:
            import json
            p = json.loads(user)
            sids = [s["source_id"] for s in p["sources"]]
            rows = []
            for sid in sids:
                rows.append({
                    "source_id": sid,
                    "cells": {
                        "bottleneck": "檢索或重建瓶頸",
                        "mechanism": "分層揭露 / 圖譜 / 基準",
                        "conditions": "7B–14B 模型",
                        "evidence": "74.2% / 81.5% 實證",
                    },
                    "location_hint": "四、實驗結果",
                })
            return {
                "title": "長期對話記憶：檢索、重建與證據利用",
                "slug": "long-term-memory-tradeoffs",
                "dimensions": [
                    {"key": "bottleneck", "label": "處理瓶頸", "description": "針對哪個失敗環節"},
                    {"key": "mechanism", "label": "核心機制", "description": "採取的技術做法"},
                    {"key": "conditions", "label": "成立條件", "description": "模型與資料集"},
                    {"key": "evidence", "label": "證據與數字", "description": "主要實驗表現"},
                ],
                "matrix_rows": rows,
                "relations": [
                    {
                        "id": "rel-1",
                        "kind": "condition_diff",
                        "title": "74.2% 與 81.5% 不能直接比高低",
                        "plain_takeaway": "兩篇跑在不同的資料集與模型上，數字不能直接拿來排名",
                        "so_what": "選型時要看自己的任務比較像 LoCoMo 還是 LongMemEval，再參考對應數據",
                        "summary": "APDMem 在 LoCoMo 用 Qwen-7B 達 74.2% F1，PEC2F 在 LongMemEval 達 81.5% 準確率。",
                        "source_ids": sids[:2],
                        "claim_ids": [],
                        "conditions_compared": "LoCoMo vs LongMemEval",
                    },
                    {
                        "id": "rel-2",
                        "kind": "complementary",
                        "title": "分層讀取省延遲，圖譜重建修準度",
                        "plain_takeaway": "一個管怎麼省錢快讀，一個管怎麼把記憶整理乾淨，剛好各管一段",
                        "so_what": "可以先做分層索引降延遲，對高混淆對話再補離線圖譜整理",
                        "summary": "前者降低檢索延遲 35%，後者解決語義坍縮但增加 2.1 秒延遲。",
                        "source_ids": sids[:2],
                        "claim_ids": [],
                        "conditions_compared": "檢索階段 vs 重建階段",
                    },
                ],
            }

        if "事實校對" in system:
            return {"fixes": []}

        # Stage 4 synthesis
        import json
        p = json.loads(user)
        sids = [r["source_id"] for r in p["matrix"]["rows"]]
        inf_text = (
            "高召回率 80% 仍不足以保證最終推論正確，兩階段檢索與圖譜分離可能互補。"
            if "emnlp2026:p3" in sids
            else "漸進揭露與圖譜重建分別改善延遲與語義坍縮，兩者可能互補。"
        )
        return {
            "summary": "長期對話記憶須同時平衡檢索延遲、語義重建與證據抗干擾能力。",
            "decision_rules": [
                {
                    "when": "對話長、在意延遲與 token 成本",
                    "do": "用分層揭露先看摘要再展開原文",
                    "why": "可在 LoCoMo 維持 74.2% F1 同時減少 35% 延遲",
                    "source_ids": sids[:1],
                },
                {
                    "when": "記憶常把猜測當成事實",
                    "do": "改用認知圖譜分離事實與觀點",
                    "why": "在 LongMemEval 可達 81.5% 準確率",
                    "source_ids": sids[1:2] if len(sids) > 1 else sids[:1],
                },
            ],
            "current_understanding": [
                {"text": "漸進揭露降低 35% 延遲，圖譜重建在 LongMemEval 達 81.5%。", "source_ids": sids[:2]},
            ],
            "inferences": [
                {"text": inf_text, "basis_sources": sids, "confidence": "high"},
            ],
            "hypotheses": [
                {"hypothesis": "將認知圖譜與漸進揭露結合可在維持低延遲同時抗干擾", "next_experiment": "在 LoCoMo 與 UTILMEM 上同測 7B 模型", "basis_sources": sids},
            ],
            "reading_order": [{"source_id": sids[0], "why": "先建立階層檢索直覺"}],
            "change_summary": "增量加入新論文並補齊證據利用維度",
            "belief_shift": "原本只看檢索與重建，加入 UTILMEM 後確認 80% 召回下仍會受干擾項影響 18%。",
        }

    return call


def test_fusion_skos_incremental_and_lint(isolated_env, monkeypatch):
    db, _ = isolated_env
    fake_llm = _fake_llm_factory()
    monkeypatch.setattr(fusion_engine, "make_llm_caller", lambda **_: (fake_llm, "mock-qwen-27b"))

    # 1. Fuse first 2 papers
    doc1 = fusion_engine.run_fusion_job(
        question="長期對話記憶如何平衡檢索與重建？",
        paper_ids=["emnlp2026:p1", "emnlp2026:p2"],
    )
    assert doc1["style"] == "synthesis-v2"
    assert doc1["revision"] == 1
    assert len(doc1["papers"]) == 2
    assert db.claims.count_documents({}) == 2

    # Check SKOS authority concept & bidirectional BT/NT links
    ltm = db.concept_pages.find_one({"slug": "long-term-conversational-memory"})
    cmg = db.concept_pages.find_one({"slug": "cognitive-memory-graph"})
    assert ltm is not None and cmg is not None
    assert "cognitive-memory-graph" in ltm["narrower_slugs"]
    assert "long-term-conversational-memory" in cmg["broader_slugs"]
    assert ltm.get("plain_summary") and ltm.get("concrete_example")
    assert "[[認知記憶圖譜]]" in (ltm.get("md") or "")
    assert "[[長期對話記憶]]" in (cmg.get("md") or "")
    assert len(doc1["synthesis"].get("decision_rules") or []) >= 1
    assert doc1["relations"][0].get("plain_takeaway") and doc1["relations"][0].get("so_what")
    assert len(ltm["relative_index"]) == 2
    assert "| [[" in doc1["md"] or "\\|" in doc1["md"]

    # Check Obsidian escaped pipe in synthesis matrix table
    table_lines = [ln for ln in doc1["md"].splitlines() if ln.startswith("| [[")]
    assert len(table_lines) == 2
    assert all("\\|" in ln for ln in table_lines)

    # 2. Incremental augment with p3
    doc2 = fusion_engine.run_fusion_job(
        question="",
        paper_ids=["emnlp2026:p3"],
        existing_topic_id=doc1["_id"],
    )
    assert doc2["_id"] == doc1["_id"]
    assert doc2["revision"] == 2
    assert doc2["papers"] == ["emnlp2026:p1", "emnlp2026:p2", "emnlp2026:p3"]
    assert len(doc2["revisions"]) == 2
    assert "UTILMEM" in doc2["revisions"][1]["belief_shift"]

    # LTM should be reused (not duplicated) and RT edge synced with evidence-utilization
    ev = db.concept_pages.find_one({"slug": "evidence-utilization"})
    ltm_after = db.concept_pages.find_one({"slug": "long-term-conversational-memory"})
    assert ev is not None
    assert "evidence-utilization" in ltm_after["related_slugs"]

    # 3. Numeric verification catches hallucinated numbers
    checked, bad = fusion_engine._check_unsupported_items(
        [{"id": "r1", "summary": "幻覺數字 99.9% 準確率", "source_ids": ["emnlp2026:p1"]}],
        {"current_understanding": [], "inferences": []},
        fusion_engine._load_papers_with_notes(db, ["emnlp2026:p1"]),
    )
    assert checked >= 1 and len(bad) == 1 and "99.9" in bad[0]["bad"]

    # 4. Lint should pass with 0 problems
    report = fusion_engine.lint_knowledge_base(db)
    assert report["ok"], report["problems"]


def test_knowledge_api_endpoints(isolated_env, monkeypatch):
    db, _ = isolated_env
    fake_llm = _fake_llm_factory()
    monkeypatch.setattr(fusion_engine, "make_llm_caller", lambda **_: (fake_llm, "mock-qwen-27b"))

    fusion_engine.run_fusion_job(
        question="長期對話記憶如何平衡檢索與重建？",
        paper_ids=["emnlp2026:p1", "emnlp2026:p2"],
    )

    class StubStore:
        meta = list(db.papers.find({}, {"emb": 0}))
        def hybrid(self, q, kws, confs=None, topk=10, raw_query=""):
            return [m for m in self.meta if q.lower() in (m["title"] + m["title_zh"]).lower()]
        def browse(self, **kw):
            return {"results": [m for m in self.meta if m.get("note_path")]}

    class StubJobs:
        def recent_fusions(self, limit=10):
            return []
        def start_fusion(self, **kw):
            return {"_id": "job1", "venue": "synthesis", "label": kw["question"][:20], "status": "queued", "steps": [], "created": "2026-12-09", "started": None, "ended": None, "error": "", "resumed": False, "kind": "fusion", "result_topic_id": None}

    app = FastAPI()
    app.include_router(knowledge_router.router)
    app.state.store = StubStore()
    app.state.jobs = StubJobs()
    app.dependency_overrides[get_store] = lambda: app.state.store

    client = TestClient(app)

    # Candidates
    r = client.get("/api/knowledge/candidates", params={"q": "APDMem"})
    assert r.status_code == 200
    assert len(r.json()["items"]) >= 1

    # Fuse & Augment job creation
    r_fuse = client.post("/api/knowledge/fuse", json={"question": "test q", "paper_ids": ["emnlp2026:p1", "emnlp2026:p2"]})
    assert r_fuse.status_code == 200
    assert r_fuse.json()["job"]["id"] == "job1"

    tid = "fusion:long-term-memory-tradeoffs"
    r_aug = client.post(f"/api/knowledge/topic/{tid}/augment", json={"add_paper_ids": ["emnlp2026:p3"]})
    assert r_aug.status_code == 200

    # Topics & Topic detail
    ts = client.get("/api/knowledge/topics").json()
    assert any(t["id"] == tid and t["style"] == "synthesis-v2" for t in ts)
    td = client.get(f"/api/knowledge/topic/{tid}").json()
    assert td["style"] == "synthesis-v2"
    assert len(td["matrix"]["rows"]) == 2
    assert len(td["claims_by_source"]["emnlp2026:p1"]) == 1

    # Append note to relation
    r_note = client.post(f"/api/knowledge/topic/{tid}/notes", json={"text": "實測 7B 下確實省 30% 延遲", "relation_id": "rel-1"})
    assert r_note.status_code == 200
    assert len(r_note.json()["user_notes"]) == 1

    # Concepts list, detail, patch, note
    cs = client.get("/api/knowledge/concepts", params={"q": "LTM"}).json()
    assert cs["total"] >= 2
    c_detail = client.get("/api/knowledge/concepts/long-term-conversational-memory").json()
    assert len(c_detail["relative_index"]) == 2
    assert c_detail.get("plain_summary")
    assert c_detail.get("concrete_example")

    c_patch = client.patch("/api/knowledge/concepts/long-term-conversational-memory", json={
        "aliases": [*c_detail["aliases"], "記憶系統"],
        "plain_summary": "更新後的白話說明",
        "scope_note": "更新後的範圍界定",
    })
    assert c_patch.status_code == 200
    assert "記憶系統" in c_patch.json()["aliases"]
    assert c_patch.json()["plain_summary"] == "更新後的白話說明"

    c_note = client.post("/api/knowledge/concepts/long-term-conversational-memory/notes", json={"text": "概念備註"})
    assert c_note.status_code == 200

    # Note index includes concepts
    ni = client.get("/api/knowledge/note-index").json()
    assert ni.get("long-term-conversational-memory") == "/concepts/long-term-conversational-memory"

    # Paper sections & hypothesis tracking
    ps_r = client.get("/api/knowledge/paper-sections/emnlp2026/p1")
    assert ps_r.status_code == 200
    assert any("實驗結果" in s["title"] for s in ps_r.json()["sections"])

    hyp_r = client.patch(
        f"/api/knowledge/topic/{tid}/hypothesis/0",
        json={"status": "testing", "result_note": "已在 Qwen-7B 複現基線"},
    )
    assert hyp_r.status_code == 200
    assert hyp_r.json()["hypotheses"][0]["status"] == "testing"
    assert hyp_r.json()["hypotheses"][0]["result_note"] == "已在 Qwen-7B 複現基線"

    # Lint
    lint_r = client.get("/api/knowledge/lint").json()
    assert lint_r["ok"] is True, lint_r["problems"]


def _cand(source_id: str, angle: str, extracted_at: str) -> dict:
    return {
        "canonical_zh": "分層記憶檢索", "canonical_en": "Hierarchical Memory Retrieval", "aliases": {"按需下鑽"},
        "occurrences": [{"source_id": source_id, "source_title": source_id, "angle": angle, "extracted_at": extracted_at}],
    }


def test_merge_replaces_stale_entries_and_bumps_revision_only_for_new_sources(isolated_env):
    db, _ = isolated_env
    page = {
        "_id": "concept:hmr", "slug": "hmr", "canonical_zh": "分層記憶檢索", "revision": 4, "aliases": [],
        "source_ids": ["emnlp2026:p1"], "synthesis_ids": ["fusion:a"],
        # 沒有 extracted_at 的舊條目:同一篇論文、同一個意思的不同寫法
        "relative_index": [{"source_id": "emnlp2026:p1", "angle": "分四層讀取"}, {"source_id": "emnlp2026:p1", "angle": "分成 L0-L3"}],
    }
    db.concept_pages.insert_one(dict(page))

    fusion_engine._merge_into_page(db, page, _cand("emnlp2026:p1", "由粗到細讀取", "t2"), "fusion:a", {})
    fusion_engine._merge_into_page(db, page, _cand("emnlp2026:p1", "按需展開原文", "t2"), "fusion:a", {})
    saved = db.concept_pages.find_one({"slug": "hmr"})
    assert [r["angle"] for r in saved["relative_index"]] == ["由粗到細讀取", "按需展開原文"]
    assert saved["revision"] == 4

    fusion_engine._merge_into_page(db, page, _cand("emnlp2026:p2", "圖譜分層", "t3"), "fusion:b", {})
    saved = db.concept_pages.find_one({"slug": "hmr"})
    assert saved["revision"] == 5
    assert saved["source_ids"] == ["emnlp2026:p1", "emnlp2026:p2"]
    assert len(saved["relative_index"]) == 3
    assert saved["synthesis_ids"] == ["fusion:a", "fusion:b"]


def test_augment_keeps_concepts_that_were_not_realigned(isolated_env, monkeypatch):
    db, _ = isolated_env
    fake_llm = _fake_llm_factory()
    monkeypatch.setattr(fusion_engine, "make_llm_caller", lambda **_: (fake_llm, "mock-qwen-27b"))
    doc1 = fusion_engine.run_fusion_job(question="長期對話記憶？", paper_ids=["emnlp2026:p1", "emnlp2026:p2"])
    assert "cognitive-memory-graph" in doc1["concept_slugs"]
    # 之前的更新已經漏掉、只剩概念頁還記得的概念
    db.concept_pages.insert_one({"_id": "concept:lost", "slug": "lost", "canonical_zh": "漏掉的概念", "synthesis_ids": [doc1["_id"]]})

    real = fusion_engine.reconcile_concepts
    monkeypatch.setattr(fusion_engine, "reconcile_concepts",
                        lambda *a, **k: [c for c in real(*a, **k) if c["slug"] == "evidence-utilization"])
    doc2 = fusion_engine.run_fusion_job(question="", paper_ids=["emnlp2026:p3"], existing_topic_id=doc1["_id"])
    assert doc2["concept_slugs"] == [*doc1["concept_slugs"], "evidence-utilization", "lost"]
