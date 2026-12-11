"""子主題去重:找出「其實是同一題目」被分群切成兩半的子主題,產生合併清單供人工審核。

topic_synthesis.py 用固定群數 KMeans 分群,同一題目的論文常被切成兩群、各取相近的名字
(如「LLM 推理效率優化與潛空間策略」與「LLM 潛空間推理與思維鏈壓縮策略」)。
向量相似度分不開(每個主題與最近鄰都在 0.93–0.97),所以交給 LLM 看名稱與摘要判斷,
再附上向量相似度與兩主題間的論文關係數當參考。

  plan   產生合併清單 → cache/topic_merge_plan_<scope>.json 與 .md(不改動任何主題資料)
  apply  依人工確認的 cache/topic_merge_decisions_<scope>.json 合併:
           先把主題、大主題、分群計畫與筆記檔備份到 cache/topic_merge_backup/<時間>/,
           再更新分群計畫(之後重跑 topic_synthesis 不會把兩半生回來)、重寫合併後主題的整合筆記、
           移除被併掉的主題並記錄舊 ID → 新 ID(topic_aliases,舊網址自動轉址)、
           更新大主題清單並重寫受影響大主題的總覽、清掉相關的主題連線解讀(之後重跑 topic_links)。

decisions 格式:{"groups":[{"name":"合併後名稱","topics":["子主題名",...]},
                          {"into":"保留的子主題名","topics":["要併入的子主題名",...]}]}

用法:
  python -m pipelines.knowledge.topic_merge plan  [--scope emnlp2026]
  python -m pipelines.knowledge.topic_merge apply [--scope emnlp2026] [--workers 2]
"""
from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np

from pipelines.paths import ROOT
from tagging.terms import TERM_RULE  # noqa: E402  技術術語保留英文,見 tagging/terms.py

MERGE_SYS = """你是研究領域策展人,負責整理一個會議的子主題清單。這些子主題是用自動分群產生的,
同一個研究題目常被切成兩三個子主題、各自取了相近的名字。請找出應該合併的子主題。

判斷標準(要嚴格):
- 合併:讀者會預期在同一個地方找到它們;研究的是同一個問題、同一類方法,只是分群切開、措辭不同。
  例:「置信度估計與驗證」與「置信度校準與不確定性處理」;「擴散語言模型架構與解碼」與「擴散語言模型解碼與推理加速」。
- 不合併:只是相關、互相引用,或同一大領域下的不同問題。
  例:「持續學習與遺忘」與「推理時激活引導」不合併;「後門攻擊」與「RAG 投毒」不合併。
- 名稱帶「試跑」「測試」等字樣的子主題,若內容與另一個子主題重疊,一律併入那個子主題。
- 一組可以有 2 個以上子主題,但每個子主題至多出現在一組。沒有重複的子主題不要列出。

每組輸出:
- topics:子主題編號
- name:合併後的名稱(繁體中文 8–20 字,涵蓋各子主題,不要只是把名稱接起來)
- reason:一句話說明為什麼是同一題目
- confidence:high(幾乎確定是同一件事)或 medium(大部分重疊,但各有一部分不同)
只輸出 JSON:{"groups":[{"topics":[1,2],"name":"...","reason":"...","confidence":"high"}]}"""
MERGE_SYS += TERM_RULE


def _centroids(db, topics: list[dict]) -> dict[str, np.ndarray]:
    ids = [p for t in topics for p in t.get("papers") or []]
    emb = {p["_id"]: np.frombuffer(p["emb"], dtype=np.float32)
           for p in db.papers.find({"_id": {"$in": ids}, "emb": {"$exists": True}}, {"emb": 1})}
    out = {}
    for t in topics:
        v = [emb[p] / np.linalg.norm(emb[p]) for p in t.get("papers") or [] if p in emb]
        if v:
            m = np.mean(v, 0)
            out[t["_id"]] = m / np.linalg.norm(m)
    return out


def plan(scope: str = "") -> dict:
    from rag.db import get_db
    from tagging import config
    from tagging.llm import chat_obj

    from pipelines.knowledge import topic_links

    db = get_db()
    scope = scope or topic_links.default_scope(db)
    data = topic_links.aggregate(db, scope)
    topics = sorted(data["topics"], key=lambda t: (t.get("area") or "~", t["name"]))
    area_name = {a["_id"]: a["name"] for a in data["areas"]}
    cen = _centroids(db, topics)

    lines = []
    for i, t in enumerate(topics, 1):
        lines.append(f"[{i}] {t['name']}(大主題:{area_name.get(t.get('area'), '未分')};{len(t.get('papers') or [])} 篇)\n"
                     f"    {t.get('summary', '')[:160]}")
    user = f"共 {len(topics)} 個子主題:\n\n" + "\n".join(lines)
    print(f"scope={scope} 子主題={len(topics)} 模型={config.CHAT_MODEL} @ {config.CHAT_API}", flush=True)
    out = chat_obj(MERGE_SYS, user, max_tokens=4000)

    groups, used = [], set()
    for g in out.get("groups") or []:
        idx = []
        for x in g.get("topics") or []:
            try:
                k = int(x)
            except (TypeError, ValueError):
                continue
            if 1 <= k <= len(topics) and k not in used:
                idx.append(k)
        if len(idx) < 2:
            continue
        used.update(idx)
        ts = [topics[k - 1] for k in idx]
        sims = [float(cen[a["_id"]] @ cen[b["_id"]]) for n, a in enumerate(ts) for b in ts[n + 1:]
                if a["_id"] in cen and b["_id"] in cen]
        links = 0
        for n, a in enumerate(ts):
            for b in ts[n + 1:]:
                key = (a["_id"], b["_id"]) if a["_id"] < b["_id"] else (b["_id"], a["_id"])
                links += data["pairs"].get(key, {}).get("weight", 0)
        groups.append({
            "topics": [{"id": t["_id"], "name": t["name"], "n_papers": len(t.get("papers") or []),
                        "area": area_name.get(t.get("area"), "未分大主題")} for t in ts],
            "name": str(g.get("name") or "").strip(), "reason": str(g.get("reason") or "").strip(),
            "confidence": g.get("confidence") if g.get("confidence") in ("high", "medium") else "medium",
            "similarity": round(min(sims), 3) if sims else None, "links_between": links,
        })
    groups.sort(key=lambda g: (g["confidence"] != "high", -(g["similarity"] or 0)))
    result = {"scope": scope, "model": config.CHAT_MODEL, "created_at": datetime.now(timezone.utc).isoformat(),
              "n_topics": len(topics), "groups": groups}

    cache = ROOT / "cache"
    cache.mkdir(exist_ok=True)
    (cache / f"topic_merge_plan_{scope}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    md = [f"# 子主題合併清單({scope})", "",
          f"{len(topics)} 個子主題 → 提議 {len(groups)} 組合併,"
          f"合併後剩 {len(topics) - sum(len(g['topics']) - 1 for g in groups)} 個。", ""]
    for n, g in enumerate(groups, 1):
        md.append(f"## {n}. {g['name']}  `{g['confidence']}`")
        md.append(f"相似度 {g['similarity']} · 彼此論文關係 {g['links_between']} 條 · {g['reason']}")
        md += [f"- {t['name']}({t['n_papers']} 篇,{t['area']})" for t in g["topics"]]
        md.append("")
    (cache / f"topic_merge_plan_{scope}.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return result


def apply(scope: str = "", workers: int = 2) -> None:
    from rag.db import get_db
    from tagging.llm import chat_obj

    from pipelines.knowledge import topic_links
    from pipelines.knowledge.topic_hierarchy import area_notes
    from pipelines.knowledge.topic_synthesis import NAME_SYS, NOTES_DIR, load, write_topic

    db = get_db()
    scope = scope or topic_links.default_scope(db)
    dec_file = ROOT / "cache" / f"topic_merge_decisions_{scope}.json"
    plan_file = ROOT / "cache" / f"topics_{scope}_plan.json"
    groups = json.loads(dec_file.read_text(encoding="utf-8"))["groups"]
    P = json.loads(plan_file.read_text(encoding="utf-8"))
    docs = {t["name"]: t for t in db.topics.find({"scope": scope})}

    # 檢查:每個名稱都存在、不重複
    seen: set[str] = set()
    for g in groups:
        names = list(g["topics"]) + ([g["into"]] if g.get("into") else [])
        for n in names:
            if n not in docs:
                raise SystemExit(f"找不到子主題:{n}")
            if n in seen:
                raise SystemExit(f"子主題出現在多組:{n}")
            seen.add(n)

    # 備份
    bk = ROOT / "cache" / "topic_merge_backup" / datetime.now().strftime("%Y%m%d_%H%M%S")
    (bk / "notes").mkdir(parents=True)
    (bk / "topics.json").write_text(json.dumps(list(docs.values()), ensure_ascii=False, default=str), encoding="utf-8")
    (bk / "topic_areas.json").write_text(json.dumps(list(db.topic_areas.find({"scope": scope})), ensure_ascii=False,
                                                    default=str), encoding="utf-8")
    shutil.copy2(plan_file, bk / plan_file.name)
    for n in seen:
        if (f := NOTES_DIR / (docs[n].get("note_path") or "")).is_file() and docs[n].get("note_path"):
            shutil.copy2(f, bk / "notes" / f.name)
    print(f"備份 → {bk}", flush=True)

    N = load(db, scope)
    titles = {p["_id"]: p["title"] for p in db.papers.find(
        {"_id": {"$in": [p for n in seen for p in docs[n]["papers"]]}}, {"title": 1})}
    edges = list(db.paper_edges.find({"status": "accepted"},
                                     {"source_paper_id": 1, "target_paper_id": 1, "relation": 1, "insight": 1}))

    def build(g: dict) -> dict:
        members = [docs[n] for n in ([g["into"]] if g.get("into") else []) + list(g["topics"])]
        papers = list(dict.fromkeys(p for m in members for p in m["papers"]))
        if g.get("into"):
            name, why = g["into"], docs[g["into"]].get("summary", "")
        else:
            name = g["name"]
            j = chat_obj(NAME_SYS, "\n".join(f"- {titles.get(p, p)}" for p in papers[:50]), max_tokens=300)
            why = str(j.get("why") or "").strip() or members[0].get("summary", "")
        biggest = max(members, key=lambda m: len(m["papers"]))
        t = {"name": name, "why": why, "papers": papers}
        res = write_topic(db, scope, t, N, edges)
        return {"t": t, "members": members, "area": biggest.get("area"), "res": res}

    with ThreadPoolExecutor(max(1, workers)) as ex:
        done = list(ex.map(build, groups))

    alias, affected_areas = {}, set()
    for d in done:
        print(d["res"], flush=True)
        if "!! failed" in d["res"]:
            raise SystemExit("有主題筆記寫入失敗,已停止;資料可從備份還原")
        new_id = f"topic:{scope}:{d['t']['name']}"
        db.topics.update_one({"_id": new_id}, {"$set": {"area": d["area"], "merged_from": [m["_id"] for m in d["members"]]}})
        for m in d["members"]:
            affected_areas.add(m.get("area"))
            if m["_id"] == new_id:
                continue
            alias[m["_id"]] = new_id
            db.topics.delete_one({"_id": m["_id"]})
            if m.get("note_path") and (f := NOTES_DIR / m["note_path"]).is_file():
                f.unlink()
        names = {m["name"] for m in d["members"]}
        P = [x for x in P if x["name"] not in names] + [d["t"]]
        # 大主題清單:第一個成員的位置換成新主題,其餘移除
        for a in db.topic_areas.find({"scope": scope, "topics": {"$in": [m["_id"] for m in d["members"]]}}):
            ids, out = {m["_id"] for m in d["members"]}, []
            for x in a["topics"]:
                y = new_id if x in ids else x
                if y not in out and (y != new_id or a["_id"] == d["area"]):
                    out.append(y)
            if d["area"] == a["_id"] and new_id not in out:
                out.append(new_id)
            db.topic_areas.update_one({"_id": a["_id"]}, {"$set": {"topics": out}})

    for old, new in alias.items():
        db.topic_aliases.replace_one({"_id": old}, {"_id": old, "to": new, "scope": scope,
                                                     "created_at": datetime.now(timezone.utc)}, upsert=True)
        db.topic_aliases.update_many({"to": old}, {"$set": {"to": new}})  # 先前的轉址也接到新主題
    plan_file.write_text(json.dumps(P, ensure_ascii=False, indent=1), encoding="utf-8")
    touched = list(alias) + [f"topic:{scope}:{d['t']['name']}" for d in done]
    n_links = db.topic_links.delete_many({"$or": [{"a": {"$in": touched}}, {"b": {"$in": touched}}]}).deleted_count
    print(f"合併 {len(done)} 組,移除 {len(alias)} 個子主題,清掉 {n_links} 條主題連線解讀", flush=True)

    affected_areas.discard(None)
    db.topic_areas.update_many({"_id": {"$in": list(affected_areas)}}, {"$unset": {"md": ""}})
    area_notes(db, scope, workers, force=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--scope", default="")
    p = sub.add_parser("apply")
    p.add_argument("--scope", default="")
    p.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "plan":
        plan(a.scope)
    else:
        apply(a.scope, a.workers)


if __name__ == "__main__":
    main()
