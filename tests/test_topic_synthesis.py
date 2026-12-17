"""Unit tests for topic_synthesis digest parsing, coverage checks, and Map-Reduce synthesis."""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipelines.knowledge import topic_synthesis as ts


NEW_FORMAT_NOTE = """---
title: "Sample New Note"
---

## 30 秒看懂這篇論文
- **在做什麼**：用稀疏快取淘汰降低長上下文記憶體 48%。
- **最亮眼的結果**：在 RULER 32K 上維持 99.1% 準確率。

# 一、這篇想解決什麼痛點？

傳統 KV Cache 在 32K 以上會吃光顯存，既有固定滑動視窗又會遺失早期關鍵資訊。

| 維度 | 舊做法 | 本論文 |
| :--- | :--- | :--- |
| 記憶體 | O(N) | O(log N) |

# 二、怎麼做到的？

## 2.1 生活比喻秒懂核心思路
把長文章當成重點筆記本，只保留關鍵頁籤，其餘壓縮成索引。

## 2.2 運作流程
1. 計算注意力重要度。

# 三、實驗證明了什麼？（主要發現與圖表解讀）

## 3.1 記憶體減半且精度幾乎不降
**舊直覺**：砍掉一半 KV Cache 一定大掉點。
**論文發現**：在 RULER 32K 上顯存降 48%，準確率僅差 0.4%。

# 四、限制、風險與使用前要注意的事
- 需要額外 5% 的索引排序開銷。
- 目前僅在 Llama-3 8B 與 70B 驗證。

# 五、對研究與工程的啟發
- 適合長文 RAG 服務部署。
"""


def test_tldr_and_digest_support_new_note_format(tmp_path: Path):
    note = tmp_path / "sample.md"
    note.write_text(NEW_FORMAT_NOTE, encoding="utf-8")

    card = ts.tldr(note)
    assert "稀疏快取淘汰" in card
    assert "99.1%" in card

    d = ts.digest(note)
    assert len(d["problem"]) == 1
    assert "傳統 KV Cache" in d["problem"][0]
    assert "重點筆記本" in d["idea"]
    assert len(d["findings"]) == 1
    assert "記憶體減半" in d["findings"][0]["t"]
    assert "48%" in d["findings"][0]["after"]
    assert len(d["limits"]) == 2
    assert "索引排序開銷" in d["limits"][0]


def test_missing_route_papers_and_completeness_detection():
    N = {
        "c:1": {"stem": "Paper-One", "title": "Paper One: Alpha"},
        "c:2": {"stem": "Paper-Two", "title": "Paper Two: Beta"},
    }
    incomplete_md = """## 一句話
摘要。

## 核心問題
- 問題一。

## 方法路線
### 路線 A
- [[Paper-One|Paper One]]：做了甲。

## 主要發現
- 發現。
"""
    assert ts.missing_route_papers(incomplete_md, ["c:1", "c:2"], N) == ["c:2"]
    assert ts.is_complete_topic_md(incomplete_md) is False

    complete_md = incomplete_md + """
- [[Paper-Two|Paper Two]]：做了乙。

## 分歧與取捨
- 取捨。

## 合看才得到的洞見
- 洞見。

## 尚未解決
- 題目。

## 從哪讀起
- [[Paper-One|Paper One]]：入門必讀。
"""
    # Place Paper-Two inside 方法路線 to verify full coverage
    complete_md = complete_md.replace("- [[Paper-One|Paper One]]：做了甲。",
                                      "- [[Paper-One|Paper One]]：做了甲。\n- [[Paper-Two|Paper Two]]：做了乙。")
    assert ts.missing_route_papers(complete_md, ["c:1", "c:2"], N) == []
    assert ts.is_complete_topic_md(complete_md) is True


def test_map_reduce_guarantees_100_percent_paper_coverage(tmp_path: Path, monkeypatch):
    N = {}
    ps = []
    for i in range(1, 21):
        p = tmp_path / f"Paper-{i:02d}.md"
        p.write_text(NEW_FORMAT_NOTE.replace("Sample New Note", f"Paper {i}"), encoding="utf-8")
        pid = f"neurips2026:{i}"
        ps.append(pid)
        N[pid] = {"stem": p.stem, "title": f"Paper {i}: Topic Study", "path": p}

    def fake_chat_obj(sys_prompt, user_prompt, max_tokens=1000):
        if "方法路線" in sys_prompt and '"routes"' in sys_prompt:
            return {"routes": [{"name": "路線甲", "desc": "思路甲。"}, {"name": "路線乙", "desc": "思路乙。"}]}
        # Intentionally omit the last item in each batch to verify retry + deterministic fallback
        import re
        ids = re.findall(r"### id=([^\s|]+)", user_prompt)
        return {
            "items": [
                {"id": pid, "route": idx % 2, "summary": f"方法 {pid} 降低 48% 記憶體。"}
                for idx, pid in enumerate(ids[:-1])
            ]
        }

    def fake_chat(sys_prompt, user_prompt, max_tokens=5000):
        return (
            "## 一句話\n本主題聚焦長上下文記憶體壓縮。\n\n"
            "## 核心問題\n- 顯存隨長度線性膨脹。\n\n"
            "## 主要發現\n- 稀疏淘汰可省近半顯存 [[Paper-01|Paper 1]]。\n\n"
            "## 分歧與取捨\n- 壓縮率與精準度需權衡。\n\n"
            "## 合看才得到的洞見\n- 動態索引優於固定視窗。\n\n"
            "## 尚未解決\n- 多輪對話跨層壓縮仍有待研究。\n\n"
            "## 從哪讀起\n- [[Paper-01|Paper 1]]：最代表性的基線。\n"
        )

    monkeypatch.setattr(ts, "chat_obj", fake_chat_obj)
    monkeypatch.setattr(ts, "chat", fake_chat)

    md = ts._write_topic_map_reduce({"name": "測試主題", "why": "測試成組"}, ps, N, [])
    assert md is not None
    assert ts.missing_route_papers(md, ps, N) == []
    assert ts.is_complete_topic_md(md) is True


def test_edge_status_tightens_complementary_gate():
    from pipelines.notes import paper_notes_v2 as v2

    cmp_same = {"same_problem": True, "same_metric": False, "same_conditions": False}
    # Weak complementary (conf 0.80 or low cos 0.76) stays candidate
    assert v2.edge_status("complementary", 0.80, cmp_same, True, True, cos=0.88) == "candidate"
    assert v2.edge_status("complementary", 0.90, cmp_same, True, True, cos=0.76) == "candidate"
    # High-confidence + high-cosine complementary is accepted
    assert v2.edge_status("complementary", 0.85, cmp_same, True, True, cos=0.82) == "accepted"
    # Strong relations keep 0.75 threshold
    assert v2.edge_status("same_problem_diff_method", 0.78, cmp_same, True, True, cos=0.76) == "accepted"
    assert v2.edge_status("contradicts", 0.78, cmp_same, True, True, cos=0.76) == "accepted"


def test_extract_note_keywords_and_hybrid_clustering_filters_outliers(tmp_path: Path):
    import numpy as np

    note_a = tmp_path / "a.md"
    note_a.write_text("---\ntags:\n  - LLM\n  - KV-Cache\n  - Sparse-Attention\n---\nbody\n", encoding="utf-8")
    kws = ts.extract_note_keywords(note_a, tech_tags=["Inference Efficiency", "AI"])
    assert "LLM" not in kws and "AI" not in kws
    assert "KV Cache" in kws and "Inference Efficiency" in kws

    # Build 2 tight clusters of 7 papers each + 2 far-away outlier papers
    rng = np.random.default_rng(7)
    base_a = np.zeros(16, dtype=np.float32); base_a[0] = 1.0
    base_b = np.zeros(16, dtype=np.float32); base_b[1] = 1.0
    N = {}
    for i in range(7):
        v = base_a + rng.normal(0, 0.05, 16).astype(np.float32)
        v /= np.linalg.norm(v)
        N[f"c:a{i}"] = {"title": f"KV Cache {i}", "path": note_a, "stem": f"a{i}", "v": v, "keywords": ["KV Cache", "Quantization"]}
    for i in range(7):
        v = base_b + rng.normal(0, 0.05, 16).astype(np.float32)
        v /= np.linalg.norm(v)
        N[f"c:b{i}"] = {"title": f"Agent Safety {i}", "path": note_a, "stem": f"b{i}", "v": v, "keywords": ["Agent Safety", "Jailbreak"]}
    for idx, axis in enumerate((2, 3)):
        v = np.zeros(16, dtype=np.float32); v[axis] = 1.0
        N[f"c:out{idx}"] = {"title": f"Unrelated Biology {idx}", "path": note_a, "stem": f"out{idx}", "v": v, "keywords": ["Phylogenetics"]}

    groups, outliers = ts.cluster_hybrid(N, edges=[], outlier_min_cos=0.82)
    assert len(groups) == 2
    assert set(outliers) == {"c:out0", "c:out1"}
    assert {len(g) for g in groups} == {7}
