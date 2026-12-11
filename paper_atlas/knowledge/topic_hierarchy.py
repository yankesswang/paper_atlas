"""主題階層:大主題(area)→ 子主題(topic_synthesis.py 產生的主題)→ 個別論文筆記。

topic_synthesis.py 產出的是一層扁平的子主題(一個會議約百個);這裡在上面再加一層:
  areas      LLM 把子主題分成 10–16 個大主題 → topic_areas collection,topics.area 欄位
  area-notes 每個大主題寫一篇「領域總覽」整合各子主題(依子主題筆記的一句話 / 主要發現)
  cards      回填 topics.cards / digests(每篇論文的 TL;DR 與精讀摘要,主題頁「逐篇精讀」用;不呼叫 LLM)
  fix-links  修正子主題筆記裡對不到筆記的 [[連結]](模型只寫顯示名時);不呼叫 LLM

用法:
  python -m paper_atlas.knowledge.topic_hierarchy areas      --conf emnlp2026 [--regroup]
  python -m paper_atlas.knowledge.topic_hierarchy area-notes --conf emnlp2026 [--workers 2] [--force]
  python -m paper_atlas.knowledge.topic_hierarchy cards      --conf emnlp2026
  python -m paper_atlas.knowledge.topic_hierarchy fix-links  --conf emnlp2026
建議順序:cards → areas →(topic_synthesis.py 重寫子主題)→ area-notes
"""
from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
from pymongo import MongoClient

from paper_atlas.paths import ROOT
from tagging.llm import chat, chat_obj
from paper_atlas.knowledge.topic_synthesis import NOTES_DIR, TOPIC_ROOT, digest, fix_links, load, tldr

GROUP_SYS = """你是研究領域策展人。給你一個會議的研究子主題清單(編號、名稱、篇數、一句話說明),
把它們分成 10–16 個「大主題」,讓讀者先選大主題、再往下看子主題。
規則:
- 每個大主題含 3–12 個子主題,是同一研究領域或同一類問題(如「LLM 推理效率與壓縮」「多模態理解與生成」)。
- 每個子主題必須且只能放進 1 個大主題;所有編號都要出現。
- 大主題名用繁體中文 4–14 字,比子主題抽象一層,但不要空泛到「LLM 研究」。
- why:一句話說明這個大主題涵蓋什麼。
只輸出 JSON:{"areas":[{"name":"...","why":"...","topics":[編號,...]}]}"""

ASSIGN_SYS = """你是研究領域策展人。給你既有的大主題(編號、名稱、說明)與幾個還沒分配的子主題。
把每個子主題放進最合適的既有大主題(area 填大主題編號)。
只有在完全不屬於任何既有大主題時,area 才填一個新的大主題名稱(繁體中文 4–14 字),並附 why;
幾個性質相近的待分配子主題應放進同一個新大主題。
只輸出 JSON:{"assign":[{"topic":子主題編號,"area":大主題編號或新名稱,"why":"僅新大主題需要"}]}"""

AREA_SYS = """你是資深研究員,為一個大研究領域寫「領域總覽」(繁體中文、Obsidian markdown),
讓讀者先看懂全貌,再決定往哪個子主題深入。素材:這個領域底下每個子主題的名稱、篇數與整合摘要。
寫作規則:
- 不要用表格。用短段落與條列,每個條列最多兩句。
- 具體(帶方法名、數字、條件),不得編造素材外的事實。
- 提到子主題時一律用提供的 [[連結]] 原樣(含 | 後的顯示名)。
- 不要輸出 frontmatter,不要輸出 # 一級標題。
依序輸出以下章節(## 標題):
## 一句話
這個領域在解決什麼、整體走到哪(2 句內)。
## 子主題地圖
每個子主題一個條列:**[[連結]]**:它處理什麼問題、目前主流做法是什麼(1–2 句)。依邏輯順序排列(由基礎到應用)。
## 跨子主題的趨勢
3–5 個條列:在多個子主題同時出現的方向,句尾標出依據的 [[連結]]。
## 子主題之間的關係
2–4 個條列:哪些子主題互相依賴、互補或有張力。
## 尚未解決的大問題
3 個條列。
## 入門路徑
建議先看哪 3–4 個子主題、依什麼順序,各附一句理由。"""


def db_conn():
    return MongoClient(os.environ.get("PAPER_PIPELINE_MONGO_URI", "mongodb://localhost:27017"))[
        os.environ.get("PAPER_PIPELINE_DB", "paper_pipeline")]


def _safe(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|]', "", name)[:40] or "未命名"


# ───────────────────────── cards ─────────────────────────
def cards(db, conf: str) -> None:
    N = load(db, conf)
    n = 0
    for t in db.topics.find({"scope": conf}, {"papers": 1}):
        c = {p: tldr(N[p]["path"]) for p in t["papers"] if p in N}
        d = {p: digest(N[p]["path"]) for p in t["papers"] if p in N}
        db.topics.update_one({"_id": t["_id"]}, {"$set": {"cards": c, "digests": d}})
        n += len(c)
    print(f"cards: {n} paper cards", flush=True)


def fix_all_links(db, conf: str) -> None:
    N = load(db, conf)
    n = 0
    for t in db.topics.find({"scope": conf}, {"papers": 1, "md": 1, "note_path": 1}):
        new = fix_links(t["md"], [N[p] for p in t["papers"] if p in N])
        if new != t["md"]:
            db.topics.update_one({"_id": t["_id"]}, {"$set": {"md": new}})
            (NOTES_DIR / t["note_path"]).write_text(new)
            n += 1
    print(f"fix-links: {n} topics updated", flush=True)


# ───────────────────────── areas ─────────────────────────
def areas(db, conf: str, regroup: bool) -> None:
    f = ROOT / "cache" / f"areas_{conf}.json"
    plan = json.loads((ROOT / "cache" / f"topics_{conf}_plan.json").read_text())  # 含未寫完的子主題
    names = [t["name"] for t in plan]
    if f.exists() and not regroup:
        A = json.loads(f.read_text())
        print(f"areas: reuse {f.name} ({len(A)} areas)", flush=True)
    else:
        lines = "\n".join(f"{i}. {t['name']}({len(t['papers'])} 篇)— {t['why']}" for i, t in enumerate(plan))
        best: list[dict] = []
        for attempt in range(3):
            try:
                j = chat_obj(GROUP_SYS, lines, max_tokens=4000)
            except Exception as e:  # noqa: BLE001
                print(f"  group retry: {str(e)[:100]}", flush=True)
                continue
            got, seen = [], set()
            for a in j.get("areas") or []:
                ix = [int(x) for x in a.get("topics") or [] if str(x).isdigit() and int(x) < len(plan)]
                ix = [i for i in ix if i not in seen]
                seen.update(ix)
                if ix and a.get("name"):
                    got.append({"name": _safe(str(a["name"]).strip()), "why": str(a.get("why", "")).strip(),
                                "topics": ix})
            print(f"  attempt {attempt + 1}: {len(got)} areas, coverage {len(seen)}/{len(plan)}", flush=True)
            if len(seen) > sum(len(a["topics"]) for a in best):
                best = got
            if len(seen) == len(plan):
                break
        if not best:
            raise SystemExit("areas: LLM grouping failed")
        # 漏掉的子主題 → 依論文向量質心指派到最近的大主題
        N = load(db, conf)

        def cent(paper_ids: list[str]) -> np.ndarray:
            v = np.mean([N[p]["v"] for p in paper_ids if p in N], axis=0)
            return v / max(float(np.linalg.norm(v)), 1e-9)

        tc = [cent(t["papers"]) for t in plan]
        placed = {i for a in best for i in a["topics"]}
        left = [i for i in range(len(plan)) if i not in placed]
        if left:  # 先請 LLM 把漏掉的指派到既有大主題(或必要時新開)
            user = ("=== 既有大主題 ===\n" + "\n".join(f"{k}. {a['name']} — {a['why']}" for k, a in enumerate(best)) +
                    "\n\n=== 待分配子主題 ===\n" + "\n".join(f"{i}. {plan[i]['name']} — {plan[i]['why']}" for i in left))
            try:
                j = chat_obj(ASSIGN_SYS, user, max_tokens=2000)
                for x in j.get("assign") or []:
                    i, k = x.get("topic"), x.get("area")
                    if not (isinstance(i, int) and i in left and i not in placed):
                        continue
                    if isinstance(k, int) and 0 <= k < len(best):
                        best[k]["topics"].append(i)
                    elif isinstance(k, str) and k.strip():
                        nm = _safe(k.strip())
                        hit = next((a for a in best if a["name"] == nm), None)
                        if hit is None:
                            hit = {"name": nm, "why": str(x.get("why", "")).strip(), "topics": []}
                            best.append(hit)
                        hit["topics"].append(i)
                    else:
                        continue
                    placed.add(i)
                    print(f"  assigned: {names[i]} → {best[k]['name'] if isinstance(k, int) else k}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"  assign failed: {str(e)[:100]}", flush=True)
        ac = [cent([p for i in a["topics"] for p in plan[i]["papers"]]) for a in best]
        for i in range(len(plan)):
            if i not in placed:
                b = int(np.argmax([tc[i] @ c for c in ac]))
                best[b]["topics"].append(i)
                print(f"  placed by centroid: {names[i]} → {best[b]['name']}", flush=True)
        seen_n: dict[str, int] = {}
        for a in best:  # 同名去重
            seen_n[a["name"]] = seen_n.get(a["name"], 0) + 1
            if seen_n[a["name"]] > 1:
                a["name"] = f"{a['name']}({seen_n[a['name']]})"
        A = [{"name": a["name"], "why": a["why"], "topics": [names[i] for i in a["topics"]]}
             for a in sorted(best, key=lambda a: -sum(len(plan[i]["papers"]) for i in a["topics"]))]
        f.write_text(json.dumps(A, ensure_ascii=False, indent=1))
    now = datetime.now(timezone.utc)
    keep = set()
    for order, a in enumerate(A):
        aid = f"area:{conf}:{a['name']}"
        keep.add(aid)
        tids = [f"topic:{conf}:{n}" for n in a["topics"]]
        db.topic_areas.update_one({"_id": aid}, {"$set": {
            "name": a["name"], "summary": a["why"], "scope": conf, "order": order, "topics": tids,
            "updated_at": now}}, upsert=True)
        db.topics.update_many({"_id": {"$in": tids}}, {"$set": {"area": aid}})
    db.topic_areas.delete_many({"scope": conf, "_id": {"$nin": list(keep)}})
    print("areas: " + "; ".join(f"{a['name']}({len(a['topics'])})" for a in A), flush=True)


# ───────────────────────── area-notes ─────────────────────────
def _section(md: str, head: str, n: int) -> str:
    m = re.search(rf"^## {head}[^\n]*\n(.*?)(?=^## |\Z)", md, re.S | re.M)
    return m.group(1).strip()[:n] if m else ""


def area_notes(db, conf: str, workers: int, force: bool) -> None:
    todo = list(db.topic_areas.find({"scope": conf} if force else {"scope": conf, "md": {"$exists": False}}))
    print(f"area-notes: {len(todo)} to write", flush=True)
    N = load(db, conf)

    def write(a: dict) -> str:
        ts = {t["_id"]: t for t in db.topics.find({"_id": {"$in": a["topics"]}}, {"cards": 0})}
        mats = []
        for tid in a["topics"]:
            t = ts.get(tid)
            if not t:
                continue
            md = t.get("md", "")
            body = "\n".join(x for x in (_section(md, "一句話", 300), _section(md, "主要發現", 900),
                                         _section(md, "尚未解決", 400)) if x) or t.get("summary", "")
            mats.append(f"### [[{t['name']}|{t['name']}]]({len(t['papers'])} 篇)\n說明:{t.get('summary', '')}\n{body}")
        user = f"大主題:{a['name']}\n涵蓋:{a.get('summary', '')}\n\n=== 子主題 ===\n" + "\n\n".join(mats)
        md = ""
        for _ in range(2):
            try:
                md = chat(AREA_SYS, user[:24000], max_tokens=5000).strip()
                if md:
                    break
            except Exception as e:  # noqa: BLE001
                print(f"  retry {a['name']}: {str(e)[:100]}", flush=True)
        if not md:
            return f"  !! failed {a['name']}"
        md = re.sub(r"^```(?:markdown)?\s*|\s*```$", "", md)
        md = re.sub(r"^# [^\n]*\n+", "", md)
        md = fix_links(md, [{"stem": t["name"], "title": t["name"]} for t in ts.values()] +
                       [N[p] for t in ts.values() for p in t["papers"] if p in N])
        rel = f"{TOPIC_ROOT}/{conf}/_大主題/{a['name']}.md"
        n_papers = sum(len(ts[t]["papers"]) for t in a["topics"] if t in ts)
        fm = ("---\n" f'title: "{a["name"]}"\n' "type: topic-area\n" "generated: true\n" f"scope: {conf}\n"
              f"updated: {datetime.now():%Y-%m-%d}\n" "tags:\n  - 主題整合\n  - 大主題\n" "topics:\n" +
              "".join(f'  - "[[{ts[t]["name"]}]]"\n' for t in a["topics"] if t in ts) + "---\n")
        body = (fm + f"# {a['name']}\n\n> [!note] 系統生成的大主題總覽\n> {a.get('summary', '')}\n> "
                f"{len(ts)} 個子主題、{n_papers} 篇論文\n\n" + md + "\n")
        out = NOTES_DIR / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(body)
        db.topic_areas.update_one({"_id": a["_id"]}, {"$set": {"md": body, "note_path": rel,
                                                               "updated_at": datetime.now(timezone.utc)}})
        return f"  ok {a['name']} ({len(ts)} topics)"

    with ThreadPoolExecutor(workers) as ex:
        for r in ex.map(write, todo):
            print(r, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cards", "fix-links", "areas", "area-notes"])
    ap.add_argument("--conf", default="emnlp2026")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--regroup", action="store_true", help="重新請 LLM 分大主題(忽略 cache)")
    ap.add_argument("--force", action="store_true", help="area-notes:已寫過的也重寫")
    a = ap.parse_args()
    db = db_conn()
    if a.cmd == "cards":
        cards(db, a.conf)
    elif a.cmd == "fix-links":
        fix_all_links(db, a.conf)
    elif a.cmd == "areas":
        areas(db, a.conf, a.regroup)
    else:
        area_notes(db, a.conf, a.workers, a.force)


if __name__ == "__main__":
    main()
