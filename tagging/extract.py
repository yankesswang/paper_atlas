"""① 從 title + abstract 抽候選概念(provisional)→ tag_candidates collection。

每篇 1–2 個 task(任務/應用場景)+ 0–6 個 concept/entity,各帶 surface_name / english_name / type / definition /
evidence_span(abstract 原句)/ centrality / confidence;另抽 domains(固定詞表)與 claims。
evidence_span 不在原文 → evidence_ok=False、confidence 減半(模型編造的支持句)。
kept = centrality ∈ extract_keep 且 confidence ≥ extract_min_conf 且 evidence_ok —— 只有 kept 才進 resolver。

冪等:_id = "<paper_id>|<EXTRACTOR_VERSION>",已有就跳過。
"""
from __future__ import annotations

import random
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import config, store
from .llm import chat_obj
from .textnorm import evidence_in, evidence_ok

sys.path.insert(0, str(config.PROJECT / "rag"))


def _domains() -> list[str]:
    import build_index
    return list(build_index.TECH_CATEGORIES)


SYS = """你是 AI/ML/NLP 論文的概念抽取器。只根據給定的標題與摘要,輸出 JSON:
{
 "domains": [<從 DOMAINS 清單選 0-3 個最相關的寬類別,照抄清單原文>],
 "tasks": [  // 必填,1-3 個:這篇論文「應用在什麼領域、在解什麼任務」
   {"level": "area",   // 第一個必須是 area:應用領域(短詞)
    "surface_name": "<如 旅遊、電商、醫療、金融、教育、法律、程式開發、科學研究;通用方法論文填研究問題,如 長文本推理>",
    "english_name": "<如 Travel、E-commerce、Healthcare>",
    "definition": "<一句繁中定義>",
    "evidence_span": "<標題或摘要中提到此領域的原文片段,逐字複製>"},
   {"level": "task",   // 0-2 個具體任務
    "surface_name": "<如 旅遊規劃、飯店預訂、醫療問答、程式碼修復>",
    "english_name": "<如 Travel Planning、Hotel Booking>",
    "definition": "<一句繁中定義>",
    "evidence_span": "<原文片段,逐字複製>"}
 ],
 "concepts": [  // 0-6 個;寧缺勿濫,摘要沒寫清楚就少給
   {"surface_name": "<繁體中文名;具名模型/資料集可用原名>",
    "english_name": "<英文標準名>",
    "type": "concept|entity",       // concept=技術概念/方法類別/問題;entity=具名的特定模型、演算法、資料集、指標、系統
    "definition": "<一句繁中定義,≤40字,具體到能與相近概念區分>",
    "evidence_span": "<摘要中支持此概念的原句片段,必須逐字複製>",
    "centrality": "core|supporting|mentioned",  // core=本篇的核心貢獻/研究問題;supporting=實作中真正用到;mentioned=只是提到/比較對象
    "confidence": <0-1>}
 ],
 "claims": [  // 0-3 個本篇的主要發現(帶條件的主張句,不是概念)
   {"text": "<繁中一句>", "evidence_span": "<摘要原句片段,逐字複製>", "conditions": ["<適用條件,如 資料集/模型規模>"]}
 ]
}
規則:
- tasks 是「應用領域 / 任務」層:area 用短而通用的領域名(同領域的論文要能共用,如 旅遊規劃 與 飯店預訂 都屬 area=旅遊),
  task 是該領域下的具體任務;不可寬到 NLP / LLM / AI。論文以某場景為研究或評測對象時一定要列出
  (例:旅遊規劃 benchmark → area=旅遊, task=旅遊規劃;LLM 訂房代理偏好 → area=旅遊, task=飯店預訂)
- 任務 / 場景放 tasks,不要放進 concepts
- concept 要細粒度(如「KV快取剔除」「過程獎勵模型」),不要寬泛詞(LLM、深度學習、benchmark);不要和 tasks 重複
- 「發現/結論」放 claims,不要當 concept
- 論文自己提出的新方法名(如 SGM)是 entity,但同時給出它所屬的 concept(如「神經元級去毒化」)
- 只輸出 JSON"""


def _derive_lean(full: str) -> str:
    """精簡 prompt 由完整 prompt 推導:規則逐字相同(兩者 tag 行為一致),只砍輸出 ——
    刪 definition 欄位、刪 claims 區塊、evidence 限 ≤10 詞。改完整 prompt 時精簡版自動同步。"""
    import re as _re
    out = _re.sub(r'\n\s*"definition": "[^"]*",', "", full)
    out = _re.sub(r',\n "claims": \[.*?\n \]', "", out, flags=_re.S)
    out = out.replace("- 「發現/結論」放 claims,不要當 concept", "- 「發現/結論」不要當 concept")
    out = _re.sub(r'"evidence_span": "<([^">]*)>"', r'"evidence_span": "<\1,≤10 個英文詞>"', out)
    out = out.replace("輸出 JSON:", "輸出精簡 JSON(不寫定義,evidence 只取 ≤10 詞的短片段):", 1)
    return out


LEAN_SYS = _derive_lean(SYS)

LEAN_SUFFIX = "-lean3"   # lean3:由完整 prompt 推導(規則逐字相同,只砍輸出);lean2 改了規則反而更差


def papers(conf: str, sample: int | None, seed: int, types: list[str] | None) -> list[dict]:
    q: dict = {"conf": conf, "abstract": {"$nin": ["", None]}}
    if types:
        q["type"] = {"$in": types}
    docs = list(store.db().papers.find(q, {"emb": 0}).sort("seq", 1))
    if sample and sample < len(docs):
        docs = random.Random(seed).sample(docs, sample)
    return docs


def version(mode: str = "full") -> str:
    return config.EXTRACTOR_VERSION + (LEAN_SUFFIX if mode == "lean" else "")


def _from_lean(j: dict) -> dict:
    """精簡輸出 → 與完整版同形狀(definition 空、無 claims;confidence 依 centrality 推定)。"""
    conf_of = {"core": 0.9, "supporting": 0.8, "mentioned": 0.5}
    tasks = [{"level": t.get("level"), "surface_name": t.get("zh", ""), "english_name": t.get("en", ""),
              "evidence_span": t.get("ev", "")} for t in (j.get("tasks") or []) if isinstance(t, dict)]
    cs = [{"surface_name": c.get("zh", ""), "english_name": c.get("en", ""), "type": c.get("type"),
           "centrality": c.get("c"), "confidence": conf_of.get(c.get("c"), 0.5), "evidence_span": c.get("ev", "")}
          for c in (j.get("concepts") or []) if isinstance(c, dict)]
    return {"domains": j.get("domains") or [], "tasks": tasks, "concepts": cs, "claims": []}


def extract_one(p: dict, domains: list[str], th: dict, mode: str = "full") -> dict:
    abstract = p.get("abstract") or ""
    user = f"DOMAINS: {', '.join(domains)}\n\n標題: {p['title']}\n\n摘要: {abstract}"
    if mode == "lean":
        j = chat_obj(LEAN_SYS, user, max_tokens=1200)
    else:
        j = chat_obj(SYS, user, max_tokens=2500)
    text = f"{p['title']}\n{abstract}"
    dom_ok = {d.lower(): d for d in domains}
    doms = [dom_ok[d.lower()] for d in (j.get("domains") or []) if isinstance(d, str) and d.lower() in dom_ok][:3]
    concepts = []
    tasks = [{**t, "type": "task", "level": t.get("level") if t.get("level") in ("area", "task") else "task",
              "centrality": "core", "confidence": t.get("confidence") or 0.9}
             for t in (j.get("tasks") or [])[:3] if isinstance(t, dict)]
    for c in tasks + [c for c in (j.get("concepts") or [])[:6] if isinstance(c, dict)]:
        if not (c.get("surface_name") or c.get("english_name")):
            continue
        ev = str(c.get("evidence_span") or "")
        ok = evidence_ok(ev, text, [c.get("english_name") or "", c.get("surface_name") or ""])
        conf = float(c.get("confidence") or 0) * (1 if ok else 0.5)
        cen = c.get("centrality") if c.get("centrality") in config.CENTRALITY else "mentioned"
        typ = c.get("type") if c.get("type") in ("task", "concept", "entity") else "concept"
        concepts.append({
            "surface_name": str(c.get("surface_name") or "").strip(),
            "english_name": str(c.get("english_name") or "").strip(),
            "type": typ, **({"level": c.get("level")} if typ == "task" else {}),
            "definition": str(c.get("definition") or "").strip(),
            "evidence_span": ev, "evidence_ok": ok, "centrality": cen, "confidence": round(conf, 3),
            "kept": ok and cen in th["extract_keep"] and conf >= th["extract_min_conf"]})
    claims = []
    for c in (j.get("claims") or [])[:3]:
        if isinstance(c, dict) and c.get("text"):
            ev = str(c.get("evidence_span") or "")
            claims.append({"text": str(c["text"]), "evidence_span": ev, "evidence_ok": evidence_in(ev, text),
                           "conditions": [str(x) for x in (c.get("conditions") or [])][:5]})
    return {"_id": f"{p['_id']}|{version(mode)}", "paper_id": p["_id"], "conf": p["conf"],
            "title": p["title"], "domains": doms, "concepts": concepts, "claims": claims,
            "extractor_version": version(mode), "mode": mode, "model": config.CHAT_MODEL,
            "created_at": store.now()}


def by_interest_rank(conf: str, docs: list[dict], rank_range: str) -> list[dict]:
    """依 reports/interest_<conf>.csv 的排名取區間(如 "1:400"、"401:"),並照排名排序。"""
    import csv
    path = config.HERE / "reports" / f"interest_{conf}.csv"
    rank = {r["paper_id"]: int(r["rank"]) for r in csv.DictReader(path.open())}
    a, _, b = rank_range.partition(":")
    lo, hi = int(a or 1), int(b) if b else 10 ** 9
    sel = [p for p in docs if lo <= rank.get(p["_id"], 10 ** 9) <= hi]
    return sorted(sel, key=lambda p: rank[p["_id"]])


def promote_ids(conf: str, top: int) -> list[str]:
    """晉級:興趣排名前 top 名中「只有精簡版、沒有完整版」的論文 → 需用完整版重抽。"""
    import csv
    path = config.HERE / "reports" / f"interest_{conf}.csv"
    top_ids = [r["paper_id"] for r in csv.DictReader(path.open()) if int(r["rank"]) <= top]
    have_full = {d["paper_id"] for d in store.db().tag_candidates.find(
        {"paper_id": {"$in": top_ids}, "extractor_version": version("full")}, {"paper_id": 1})}
    return [p for p in top_ids if p not in have_full]


def run(conf: str, sample: int | None = None, seed: int = 42, workers: int = 4,
        types: list[str] | None = None, mode: str = "full", rank_range: str | None = None,
        promote_top: int | None = None) -> None:
    domains, th = _domains(), config.thresholds()
    docs = papers(conf, sample, seed, types)
    if rank_range:
        docs = by_interest_rank(conf, docs, rank_range)
    if promote_top:
        want = set(promote_ids(conf, promote_top))
        docs = [p for p in docs if p["_id"] in want]
        print(f"promote: top {promote_top} 中有 {len(docs)} 篇只有精簡版 → 完整版重抽", flush=True)
    col = store.db().tag_candidates
    # 已有完整版的論文不必再跑精簡版;已有本版本的跳過
    skip_versions = [version(mode)] + ([version("full")] if mode == "lean" else [])
    done = {d["paper_id"] for d in col.find({"extractor_version": {"$in": skip_versions},
                                             "paper_id": {"$in": [p["_id"] for p in docs]}}, {"paper_id": 1})}
    todo = [p for p in docs if p["_id"] not in done]
    print(f"extract {conf} [{mode}{' ranks ' + rank_range if rank_range else ''}]: {len(docs)} papers "
          f"({len(done)} done, {len(todo)} todo), model={config.CHAT_MODEL}", flush=True)
    t0, n, fail, lock = time.time(), 0, 0, threading.Lock()
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(extract_one, p, domains, th, mode): p["_id"] for p in todo}
        for f in as_completed(futs):
            try:
                doc = f.result()
                col.replace_one({"_id": doc["_id"]}, doc, upsert=True)
            except Exception as e:  # noqa: BLE001
                with lock:
                    fail += 1
                print(f"  FAIL {futs[f]}: {str(e)[:150]}", flush=True)
            n += 1
            if n % 25 == 0 or n == len(todo):
                rate = n / max(time.time() - t0, 1)
                print(f"  {n}/{len(todo)} ({rate * 60:.0f}/min, fail {fail})", flush=True)
    stats(conf, [p["_id"] for p in docs], mode)


def stats(conf: str, ids: list[str] | None = None, mode: str = "full") -> dict:
    q: dict = {"conf": conf, "extractor_version": version(mode)}
    if ids:
        q["paper_id"] = {"$in": ids}
    docs = list(store.db().tag_candidates.find(q))
    cs = [c for d in docs for c in d["concepts"]]
    cl = [c for d in docs for c in d["claims"]]
    s = {
        "papers": len(docs),
        "concepts": len(cs),
        "concepts_per_paper": round(len(cs) / max(len(docs), 1), 2),
        "kept_per_paper": round(sum(c["kept"] for c in cs) / max(len(docs), 1), 2),
        "zero_concept_papers": sum(not d["concepts"] for d in docs),
        "evidence_ok_rate": round(sum(c["evidence_ok"] for c in cs) / max(len(cs), 1), 3),
        "centrality": dict(Counter(c["centrality"] for c in cs)),
        "type": dict(Counter(c["type"] for c in cs)),
        "claims_per_paper": round(len(cl) / max(len(docs), 1), 2),
        "claim_evidence_ok_rate": round(sum(c["evidence_ok"] for c in cl) / max(len(cl), 1), 3),
        "domains_top": Counter(x for d in docs for x in d["domains"]).most_common(8),
    }
    for k, v in s.items():
        print(f"  {k}: {v}")
    return s
