"""主題連線解讀:把「兩個子主題之間的論文關係」濃縮成讀得懂的結論,供主題關係網使用。

主題關係網的邊 = A 主題論文與 B 主題論文之間已驗證關係(paper_edges, accepted)的合計。
光有條數看不出意思,這裡讓 LLM 讀這些論文配對,為每條邊寫:
  label    10 字內短標籤(畫在線上)
  summary  2–3 句:A 主題帶來什麼、B 主題帶來什麼、合起來看的洞見
  groups   把論文配對依「共同問題」分成 1–3 組,每組一句結論

輸出:topic_links collection,_id = "<a>|<b>"(a < b)。
sig = 該邊所有論文配對的雜湊;配對沒變就跳過,主題或關係更新後重跑只會補算變動的邊。

用法:
  python -m pipelines.knowledge.topic_links [--scope emnlp2026] [--min-weight 2] [--workers 3] [--limit 5] [--force]
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from tagging.terms import TERM_RULE  # noqa: E402  技術術語保留英文,見 tagging/terms.py

MAX_PAIRS_TO_LLM = 20

LINK_SYS = """你是研究策展人,幫讀者看懂「兩個研究子主題為什麼相關」。
給你主題 A、主題 B(名稱與一句話說明),以及兩邊論文之間經驗證的關係配對
(每條含編號、關係類型、A 側論文、B 側論文、兩篇合看的說明)。
請寫出讀者一眼能懂的結論,繁體中文,具體(帶方法名、問題名),不得編造素材外的事實。
- label:這條連線的短標籤,4–12 字,直接寫出兩主題共同處理的東西(如「共用激活引導技術」「評審偏差的測量方法」「長對話的證據利用落差」)。
  不要寫關係類型,不要用「互補」「結合」「交集」「關聯」等字結尾。
- summary:2–3 句。第一句說交集是什麼;接著說 A 主題帶來什麼、B 主題帶來什麼;最後一句說合起來看的洞見。
- groups:把配對依「共同問題」分成 1–3 組。theme 4–14 字;takeaway 一句話結論;pairs 列出屬於該組的配對編號。
  每個編號至多出現在一組;太零散的配對可以不放。
只輸出 JSON:{"label":"...","summary":"...","groups":[{"theme":"...","takeaway":"...","pairs":[1,2]}]}"""
LINK_SYS += TERM_RULE


def now() -> datetime:
    return datetime.now(timezone.utc)


def default_scope(db) -> str:
    counts: dict[str, int] = {}
    for t in db.topics.find({"area": {"$nin": [None, ""]}}, {"scope": 1}):
        counts[t.get("scope") or ""] = counts.get(t.get("scope") or "", 0) + 1
    return max(counts, key=counts.get) if counts else ""


def aggregate(db, scope: str) -> dict:
    """主題層級的邊。回傳 topics / areas / pairs(未截斷,每個配對已轉成 A 側在前)。"""
    ts = list(db.topics.find({"scope": scope}, {"name": 1, "summary": 1, "scope": 1, "area": 1, "papers": 1}))
    area_docs = list(db.topic_areas.find({"scope": scope}, {"md": 0}).sort("order", 1))
    area_ids = {a["_id"] for a in area_docs}

    topic_of: dict[str, list[str]] = {}
    for t in ts:
        for pid in t.get("papers") or []:
            topic_of.setdefault(pid, []).append(t["_id"])

    intra: dict[str, int] = {}
    pairs: dict[tuple[str, str], dict] = {}
    for e in db.paper_edges.find({"status": "accepted"}, {"source_paper_id": 1, "target_paper_id": 1, "relation": 1,
                                                          "insight": 1, "confidence": 1}):
        s, d = e["source_paper_id"], e["target_paper_id"]
        for a in topic_of.get(s, ()):
            for b in topic_of.get(d, ()):
                if a == b:
                    intra[a] = intra.get(a, 0) + 1
                    continue
                key = (a, b) if a < b else (b, a)
                pa, pb = (s, d) if a < b else (d, s)  # pa 屬於 key[0]、pb 屬於 key[1]
                agg = pairs.setdefault(key, {"weight": 0, "relations": {}, "pairs": []})
                agg["weight"] += 1
                agg["relations"][e["relation"]] = agg["relations"].get(e["relation"], 0) + 1
                agg["pairs"].append({"pa": pa, "pb": pb, "source": s, "target": d, "relation": e["relation"],
                                     "insight": e.get("insight", ""), "confidence": e.get("confidence")})
    for agg in pairs.values():
        agg["pairs"].sort(key=lambda p: (-(p["confidence"] or 0), p["pa"], p["pb"]))
        agg["sig"] = hashlib.sha1("\n".join(sorted(f"{p['source']}>{p['target']}:{p['relation']}"
                                                   for p in agg["pairs"])).encode()).hexdigest()[:16]
    return {"topics": ts, "areas": area_docs, "area_ids": area_ids, "intra": intra, "pairs": pairs}


def link_id(a: str, b: str) -> str:
    return f"{a}|{b}"


def _prompt(ta: dict, tb: dict, agg: dict, titles: dict[str, str]) -> str:
    lines = [f"主題 A:{ta['name']}\n說明:{ta.get('summary', '')}",
             f"主題 B:{tb['name']}\n說明:{tb.get('summary', '')}",
             f"兩主題之間共 {agg['weight']} 條論文關係,以下是信心最高的 {min(len(agg['pairs']), MAX_PAIRS_TO_LLM)} 條:"]
    for i, p in enumerate(agg["pairs"][:MAX_PAIRS_TO_LLM], 1):
        lines.append(f"[{i}] 關係:{p['relation']}\n  A 側:{titles.get(p['pa'], p['pa'])}\n"
                     f"  B 側:{titles.get(p['pb'], p['pb'])}\n  合看:{p['insight'][:400]}")
    return "\n\n".join(lines)


def _clean(out: dict, n_pairs: int) -> dict:
    groups, used = [], set()
    for g in out.get("groups") or []:
        if not isinstance(g, dict):
            continue
        idx = []
        for x in g.get("pairs") or []:
            try:
                k = int(x)
            except (TypeError, ValueError):
                continue
            if 1 <= k <= n_pairs and k not in used:
                used.add(k)
                idx.append(k - 1)  # 存 0-based,對應 aggregate 排序後的 pairs
        theme = str(g.get("theme") or "").strip()
        if theme and idx:
            groups.append({"theme": theme, "takeaway": str(g.get("takeaway") or "").strip(), "pairs": idx})
    label = str(out.get("label") or "").strip()
    summary = str(out.get("summary") or "").strip()
    if not label or not summary:
        raise ValueError("缺 label 或 summary")
    return {"label": label[:20], "summary": summary, "groups": groups[:3]}


def run(scope: str = "", min_weight: int = 2, workers: int = 3, limit: int = 0, force: bool = False) -> None:
    from rag.db import get_db
    from tagging import config
    from tagging.llm import chat_obj

    db = get_db()
    scope = scope or default_scope(db)
    data = aggregate(db, scope)
    tmap = {t["_id"]: t for t in data["topics"]}
    have = {d["_id"]: d.get("sig") for d in db.topic_links.find({"scope": scope}, {"sig": 1})}
    todo = [(k, agg) for k, agg in sorted(data["pairs"].items(), key=lambda kv: -kv[1]["weight"])
            if agg["weight"] >= min_weight and (force or have.get(link_id(*k)) != agg["sig"])]
    if limit:
        todo = todo[:limit]
    print(f"scope={scope} 邊(≥{min_weight})={sum(a['weight'] >= min_weight for a in data['pairs'].values())} "
          f"待產生={len(todo)} 模型={config.CHAT_MODEL} @ {config.CHAT_API}", flush=True)
    if not todo:
        return

    need = {x for _, agg in todo for p in agg["pairs"][:MAX_PAIRS_TO_LLM] for x in (p["pa"], p["pb"])}
    titles = {p["_id"]: p.get("title_zh") or p.get("title") or p["_id"]
              for p in db.papers.find({"_id": {"$in": list(need)}}, {"title": 1, "title_zh": 1})}

    def one(key: tuple[str, str], agg: dict) -> str:
        ta, tb = tmap[key[0]], tmap[key[1]]
        n = min(len(agg["pairs"]), MAX_PAIRS_TO_LLM)
        out = _clean(chat_obj(LINK_SYS, _prompt(ta, tb, agg, titles), max_tokens=1200), n)
        db.topic_links.replace_one({"_id": link_id(*key)}, {
            "_id": link_id(*key), "scope": scope, "a": key[0], "b": key[1], "sig": agg["sig"],
            "weight": agg["weight"], **out, "model": config.CHAT_MODEL, "updated_at": now(),
        }, upsert=True)
        return out["label"]

    done = failed = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(one, k, agg): k for k, agg in todo}
        for f in as_completed(futs):
            k = futs[f]
            try:
                label = f.result()
                done += 1
                print(f"[{done + failed}/{len(todo)}] ✓ {tmap[k[0]]['name']} ↔ {tmap[k[1]]['name']}:{label}", flush=True)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"[{done + failed}/{len(todo)}] ✗ {tmap[k[0]]['name']} ↔ {tmap[k[1]]['name']}:{e}", flush=True)
    print(f"完成 {done},失敗 {failed}", flush=True)
    if failed:
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scope", default="")
    ap.add_argument("--min-weight", type=int, default=2)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    run(a.scope, a.min_weight, a.workers, a.limit, a.force)


if __name__ == "__main__":
    main()
