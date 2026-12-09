"""驗證精簡抽取(lean)相對完整抽取(full)的效果 —— 不寫 DB。

做法:從已有 full(extract-v3)的論文抽 N 篇,重跑 lean;另取 M 篇重跑 full 作為基準
(同一個 full prompt 重跑也不會 100% 一致,lean 只要接近這個基準就算合格)。
比較:
  - tag 召回 / 精確(以原 full 為參考;cos ≥ 0.85(qwen3-embedding)或正規化名稱相同即視為同一 tag)
    分 area / task / concept+entity 三組
  - area 一致率、domains Jaccard、kept 率、evidence 通過率
  - 下游:興趣 tagsim(對 vault 興趣 tag 的相似度)的 Spearman 相關 —— 這是挑論文實際用到的
  - 速度:每篇秒數
輸出:tagging/reports/validate_lean.md
"""
from __future__ import annotations

import random
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import config, store
from .extract import _domains, extract_one
from .interest import interest_tags, seed_notes
from .llm import embed
from .textnorm import normalize

MATCH_COS = 0.85


def _name(c: dict) -> str:
    return " / ".join(x for x in (c.get("surface_name"), c.get("english_name")) if x)


def _group(c: dict) -> str:
    if c["type"] == "task":
        return "area" if c.get("level") == "area" else "task"
    return "concept"


def _run(papers: list[dict], mode: str, workers: int = 4) -> tuple[dict, list[float]]:
    doms, th = _domains(), config.thresholds()

    def one(p):
        t = time.time()
        try:
            return p["_id"], extract_one(p, doms, th, mode), time.time() - t
        except Exception as e:  # noqa: BLE001
            print(f"  fail {p['_id']}: {e}")
            return p["_id"], None, time.time() - t

    out, secs = {}, []
    with ThreadPoolExecutor(workers) as ex:
        for pid, d, s in ex.map(one, papers):
            if d:
                out[pid] = d
                secs.append(s)
    return out, secs


def _compare(ref: dict, hyp: dict) -> dict:
    """ref/hyp: {paper_id: doc}。回傳各組 recall/precision 與其他指標。"""
    pids = [p for p in ref if p in hyp]
    items = [(pid, side, _group(c), _name(c)) for pid in pids for side, d in (("r", ref[pid]), ("h", hyp[pid]))
             for c in d["concepts"] if c.get("kept")]
    vecs = embed([x[3] for x in items]) if items else np.zeros((0, 1))
    by: dict = {}
    for (pid, side, g, name), v in zip(items, vecs):
        by.setdefault((pid, side), []).append((g, name, v))
    stats = {g: {"r_tot": 0, "r_hit": 0, "h_tot": 0, "h_hit": 0} for g in ("area", "task", "concept")}

    def same(a, b):
        return normalize(a[1]) == normalize(b[1]) or float(a[2] @ b[2]) >= MATCH_COS

    area_agree, dom_j = [], []
    for pid in pids:
        R, Hh = by.get((pid, "r"), []), by.get((pid, "h"), [])
        for g in stats:
            rg = [x for x in R if x[0] == g]
            # 召回:ref 的每個 tag 是否在 hyp 任一組出現(跨組也算 —— 名稱對了但 type 判不同仍屬同一 tag)
            stats[g]["r_tot"] += len(rg)
            stats[g]["r_hit"] += sum(any(same(a, b) for b in Hh) for a in rg)
            hg = [x for x in Hh if x[0] == g]
            stats[g]["h_tot"] += len(hg)
            stats[g]["h_hit"] += sum(any(same(a, b) for b in R) for a in hg)
        ra, ha = [x for x in R if x[0] == "area"], [x for x in Hh if x[0] == "area"]
        if ra and ha:
            area_agree.append(same(ra[0], ha[0]))
        a, b = set(ref[pid]["domains"]), set(hyp[pid]["domains"])
        dom_j.append(len(a & b) / max(len(a | b), 1))
    res = {g: {"recall": s["r_hit"] / max(s["r_tot"], 1), "precision": s["h_hit"] / max(s["h_tot"], 1),
               "n_ref": s["r_tot"], "n_hyp": s["h_tot"]} for g, s in stats.items()}
    res["area_agree"] = float(np.mean(area_agree)) if area_agree else float("nan")
    res["domains_jaccard"] = float(np.mean(dom_j)) if dom_j else float("nan")
    res["papers"] = len(pids)
    return res


def _tagsim(docs: dict, I: np.ndarray) -> dict:
    items = [(pid, _name(c)) for pid, d in docs.items() for c in d["concepts"]
             if c.get("kept") and c["type"] in ("task", "concept")]
    if not items:
        return {}
    V = embed([t for _, t in items])
    S = V @ I.T
    by: dict = {}
    for k, (pid, _) in enumerate(items):
        by.setdefault(pid, []).append(float(S[k].max()))
    return {pid: float(np.mean(sorted(v, reverse=True)[:2])) for pid, v in by.items()}


def _spearman(a: list[float], b: list[float]) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 else float("nan")


def _quality(docs: dict) -> dict:
    cs = [c for d in docs.values() for c in d["concepts"]]
    return {"tags/paper": len(cs) / max(len(docs), 1),
            "kept/paper": sum(c["kept"] for c in cs) / max(len(docs), 1),
            "evidence_ok": sum(c["evidence_ok"] for c in cs) / max(len(cs), 1),
            "has_area": sum(any(c.get("level") == "area" for c in d["concepts"]) for d in docs.values())
            / max(len(docs), 1)}


def run(conf: str, n: int = 40, n_base: int = 20, seed: int = 7) -> None:
    full_docs = {d["paper_id"]: d for d in store.db().tag_candidates.find(
        {"conf": conf, "extractor_version": config.EXTRACTOR_VERSION})}
    pids = random.Random(seed).sample(sorted(full_docs), min(n, len(full_docs)))
    papers = {p["_id"]: p for p in store.db().papers.find({"_id": {"$in": pids}}, {"emb": 0})}
    sample = [papers[p] for p in pids if p in papers]
    print(f"sample {len(sample)} papers; running lean ...", flush=True)
    lean, lean_s = _run(sample, "lean")
    print(f"running full baseline on {n_base} ...", flush=True)
    full2, full_s = _run(sample[:n_base], "full")
    ref = {p: full_docs[p] for p in pids}

    cmp_lean = _compare(ref, lean)
    cmp_base = _compare({p: ref[p] for p in full2}, full2)
    cmp_lean_sub = _compare({p: ref[p] for p in full2}, {p: lean[p] for p in full2 if p in lean})

    notes = seed_notes()
    itags = [t for t, _ in interest_tags(notes).most_common()]
    I = embed(itags)
    ts_ref, ts_lean, ts_full2 = _tagsim(ref, I), _tagsim(lean, I), _tagsim(full2, I)
    common = [p for p in ts_ref if p in ts_lean]
    rho_lean = _spearman([ts_ref[p] for p in common], [ts_lean[p] for p in common])
    common2 = [p for p in ts_ref if p in ts_full2]
    rho_base = _spearman([ts_ref[p] for p in common2], [ts_full2[p] for p in common2])
    q_full, q_lean = _quality(ref), _quality(lean)

    def row(name, c):
        return (f"| {name} | {c['papers']} | " + " | ".join(
            f"{c[g]['recall']:.0%} / {c[g]['precision']:.0%}" for g in ("area", "task", "concept"))
            + f" | {c['area_agree']:.0%} | {c['domains_jaccard']:.2f} |")

    lines = [
        f"# 精簡抽取(lean)驗證 — {conf}", "",
        f"樣本 {len(sample)} 篇(從已有完整版的 {len(full_docs)} 篇隨機抽),基準 = 同 prompt 重跑完整版 {len(full2)} 篇。",
        f"同一 tag 判定:正規化名稱相同,或 qwen3-embedding cos ≥ {MATCH_COS}。", "",
        "## 與原完整版的一致度(召回 / 精確)", "",
        "| 比較 | 篇數 | area | task | concept+entity | area 一致 | domains Jaccard |",
        "|---|---|---|---|---|---|---|",
        row("**基準**:完整版重跑 vs 原完整版", cmp_base),
        row("精簡版 vs 原完整版(同 20 篇)", cmp_lean_sub),
        row("精簡版 vs 原完整版(全部樣本)", cmp_lean), "",
        "## 下游影響:興趣 tag 分數的排名相關(Spearman)", "",
        f"- 基準(完整版重跑):ρ = {rho_base:.3f}",
        f"- 精簡版:ρ = {rho_lean:.3f}", "",
        "## 品質與速度", "",
        "| | tags/篇 | kept/篇 | evidence 通過 | 有 area | 秒/篇(4 並行) |", "|---|---|---|---|---|---|",
        f"| 完整版 | {q_full['tags/paper']:.1f} | {q_full['kept/paper']:.1f} | {q_full['evidence_ok']:.0%} | "
        f"{q_full['has_area']:.0%} | {np.mean(full_s):.1f} |",
        f"| 精簡版 | {q_lean['tags/paper']:.1f} | {q_lean['kept/paper']:.1f} | {q_lean['evidence_ok']:.0%} | "
        f"{q_lean['has_area']:.0%} | {np.mean(lean_s):.1f} |", "",
        "## 逐篇對照(前 8 篇)", ""]
    for p in sample[:8]:
        if p["_id"] not in lean:
            continue
        f_tags = [f"{_group(c)}:{c['surface_name']}" for c in ref[p["_id"]]["concepts"] if c.get("kept")]
        l_tags = [f"{_group(c)}:{c['surface_name']}" for c in lean[p["_id"]]["concepts"] if c.get("kept")]
        lines += [f"**{p['title'][:90]}**", f"- 完整:{', '.join(f_tags)}", f"- 精簡:{', '.join(l_tags)}", ""]
    from .extract import version as _ver
    out = config.HERE / "reports" / f"validate_{_ver('lean')}.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:22]))
    print(f"\n-> {out}")
