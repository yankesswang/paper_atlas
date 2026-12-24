"""概念層(草稿):從主題筆記的「方法路線」長出跨主題的概念。

概念 = 在不同主題重複出現的做法。每個主題的整合筆記已經把論文依做法分成 2–5 條路線,
這裡把不同主題裡「其實是同一種做法」的路線併成一個概念,一開始就有多篇論文當證據
(fusion_engine 的概念頁是從單篇論文抽術語,幾乎都只有一篇來源)。

  judge   向量分群找出可能相同的路線 → LLM 把每組拆成真正相同的概念。
          結果存 cache/route_concepts/judgements_<scope>.json,判過的組會跳過,可中斷續跑。
  build   依判定結果寫入 route_concepts collection(整個 scope 重寫;不碰 concept_pages 與 topics)。
  sample  抽樣合併結果寫成 Markdown 供人工審核。

向量只負責召回:距離門檻放寬後會把「惡意注入攻擊」和「工具副作用審計」這類相關但不同的做法放在一起,
所以要不要合併一律由 LLM 決定。

用法:
  python -m pipelines.knowledge.route_concepts judge  [--scope all] [--limit 12] [--workers 4]
  python -m pipelines.knowledge.route_concepts build  [--scope all]
  python -m pipelines.knowledge.route_concepts sample [--scope all] [--n 100] [--out 檔案.md]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from pipelines.paths import ROOT
from tagging.terms import TERM_RULE

CACHE = ROOT / "cache" / "route_concepts"
MAX_DIST = 0.6  # 平均連結的 cosine 距離上限;寧可放寬,由 LLM 拆開
MAX_TOKENS = 8000  # 輸出本身很短,但 qwen 即使關掉推理仍常先想一大段;額度不夠時正文會是空的

JUDGE_SYS = """你是研究知識庫的概念編輯。下面是來自不同研究主題的「方法路線」,因為文字相近被放在一起,
但不一定是同一件事。請找出其中「其實是同一種做法」的路線,合併成一個概念。

合併的標準(要嚴格):
- 核心做法相同:用同一種機制解決同一類問題,只是出現在不同主題或應用。讀者會預期在同一頁讀到它們。
  例:「Speculative Decoding 與模型協同」和「Training-Free Speculative Decoding 加速」→ 同一個概念。
- 不合併:只是同領域、用詞相近、都在做評估或都用 RL。
  例:「惡意注入攻擊」和「工具使用副作用審計」、「醫療基準」和「法律基準」、「影像 Tokenizer」和「音訊 Tokenizer 壓縮」→ 不同。
- 同一個主題底下的兩條路線,筆記作者已經判斷為不同做法,原則上不要合併。
- 一條路線至多屬於一個概念。沒有相同對象的路線不要列出;整組都不同就輸出空陣列。

每個概念輸出:
- members:路線編號(至少 2 個)
- name_zh:概念名稱,繁體中文 4–14 字,說的是做法,不帶應用領域,不要把路線名接起來
- name_en:英文名稱
- summary:一句話(50 字內)說明這種做法怎麼運作
- reason:一句話說明這些路線為什麼是同一種做法
- confidence:high(核心機制相同)或 medium(大部分重疊,但各有一部分不同)
另外輸出 broader:概念之間或概念與未合併路線之間明確的上下位關係,child / parent 都填路線編號(取該概念任一成員),沒有就空陣列。
只輸出 JSON:{"concepts":[{"members":[1,2],"name_zh":"...","name_en":"...","summary":"...","reason":"...","confidence":"high"}],"broader":[{"child":3,"parent":1}]}"""
JUDGE_SYS += TERM_RULE


# ───────────────────────── 路線 ─────────────────────────
def parse_routes(md: str, pid_of: dict[str, str]) -> list[dict]:
    """整合筆記「## 方法路線」底下的 ### 路線 → [{name, intro, papers}](論文依 [[筆記檔名]] 對回 id)。"""
    m = re.search(r"^## 方法路線[^\n]*\n(.*?)(?=^## |\Z)", md or "", re.S | re.M)
    if not m:
        return []
    out = []
    for blk in re.split(r"^### ", m.group(1), flags=re.M)[1:]:
        name, _, body = blk.partition("\n")
        papers = list(dict.fromkeys(pid_of[s.strip()] for s in re.findall(r"\[\[([^\]|\\]+)", body) if s.strip() in pid_of))
        intro = " ".join(ln.strip() for ln in body.split("\n") if ln.strip() and not ln.lstrip().startswith(("-", "*")))
        if papers:
            out.append({"name": name.strip().strip("*# "), "intro": intro[:300], "papers": papers})
    return out


def load_routes(db, scope: str) -> list[dict]:
    topics = list(db.topics.find({"scope": scope}, {"name": 1, "papers": 1, "md": 1}).sort("_id", 1))
    ids = {p for t in topics for p in t.get("papers") or []}
    papers = {p["_id"]: p for p in db.papers.find({"_id": {"$in": list(ids)}, "note_path": {"$nin": [None, ""]}},
                                                  {"note_path": 1, "title": 1, "title_zh": 1})}
    routes = []
    for t in topics:
        pid_of = {Path(papers[p]["note_path"]).stem: p for p in t.get("papers") or [] if p in papers}
        for r in parse_routes(t.get("md", ""), pid_of):
            routes.append({**r, "key": f"{t['_id']}#{r['name']}", "topic_id": t["_id"], "topic": t["name"],
                           "titles": [papers[p].get("title_zh") or papers[p].get("title") or p for p in r["papers"][:3]]})
    return routes


# ───────────────────────── 召回 ─────────────────────────
def vectors(routes: list[dict]) -> np.ndarray:
    """路線向量(減去全體平均再正規化:路線都在談 LLM,不減平均時彼此相似度擠在一起)。依文字快取。"""
    from tagging import config
    from tagging.llm import embed

    texts = [f"{r['name']}：{r['intro']}" for r in routes]
    keys = [hashlib.sha1(f"{config.EMB_MODEL}\n{t}".encode()).hexdigest()[:20] for t in texts]
    CACHE.mkdir(parents=True, exist_ok=True)
    file = CACHE / "vectors.npz"
    have = dict(np.load(file)) if file.exists() else {}
    todo = {k: t for k, t in zip(keys, texts) if k not in have}
    if todo:
        ks = list(todo)
        chunks = [ks[i:i + 32] for i in range(0, len(ks), 32)]
        with ThreadPoolExecutor(4) as ex:
            for ch, vs in zip(chunks, ex.map(lambda c: embed([todo[k] for k in c]), chunks)):
                have.update(zip(ch, vs))
        np.savez(file, **have)
    V = np.stack([have[k] for k in keys])
    V = V - V.mean(0)
    return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)


def candidate_groups(V: np.ndarray, topic_ids: list[str], max_dist: float = MAX_DIST) -> list[list[int]]:
    """文字相近、而且橫跨 2 個以上主題的路線組。"""
    if len(V) < 2:
        return []
    groups: dict[int, list[int]] = {}
    for i, lab in enumerate(fcluster(linkage(V, method="average", metric="cosine"), max_dist, criterion="distance")):
        groups.setdefault(int(lab), []).append(i)
    return [g for g in groups.values() if len({topic_ids[i] for i in g}) >= 2]


# ───────────────────────── 判定 ─────────────────────────
def group_sig(group: list[dict]) -> str:
    return hashlib.sha1("\n".join(f"{r['key']}|{r['intro']}" for r in group).encode()).hexdigest()[:16]


def _prompt(group: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] {r['name']}\n  所屬主題:{r['topic']}\n  做法:{r['intro'][:220]}\n  代表論文:{' / '.join(t[:60] for t in r['titles'])}"
        for i, r in enumerate(group, 1))


def clean_judgement(out: dict, group: list[dict]) -> dict:
    """只留下合法結果:編號存在、每條路線至多一個概念、每個概念橫跨 2 個以上主題。成員改存路線 key。"""
    def idx(x) -> int | None:
        try:
            k = int(x)
        except (TypeError, ValueError):
            return None
        return k - 1 if 1 <= k <= len(group) else None

    used: set[int] = set()
    concepts = []
    for c in out.get("concepts") or []:
        if not isinstance(c, dict) or not str(c.get("name_zh") or "").strip():
            continue
        members = list(dict.fromkeys(k for k in map(idx, c.get("members") or []) if k is not None and k not in used))
        if len({group[k]["topic_id"] for k in members}) < 2:
            continue
        used.update(members)
        concepts.append({
            "members": [group[k]["key"] for k in members],
            **{f: str(c.get(f) or "").strip() for f in ("name_zh", "name_en", "summary", "reason")},
            "confidence": "high" if c.get("confidence") == "high" else "medium",
        })
    broader = []
    for b in out.get("broader") or []:
        if isinstance(b, dict) and None not in (pair := (idx(b.get("child")), idx(b.get("parent")))) and pair[0] != pair[1]:
            broader.append({"child": group[pair[0]]["key"], "parent": group[pair[1]]["key"]})
    return {"concepts": concepts, "broader": broader}


def _judgement_file(scope: str) -> Path:
    return CACHE / f"judgements_{scope}.json"


def load_judgements(scope: str) -> dict[str, dict]:
    f = _judgement_file(scope)
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def judge(db, scope: str, limit: int = 0, workers: int = 4) -> int:
    from tagging import config
    from tagging.llm import chat_obj

    routes = load_routes(db, scope)
    groups = [[routes[i] for i in g] for g in candidate_groups(vectors(routes), [r["topic_id"] for r in routes])]
    done = load_judgements(scope)
    todo = [g for g in groups if group_sig(g) not in done]
    if limit:
        todo = random.Random(0).sample(todo, min(limit, len(todo)))
    print(f"scope={scope} 路線={len(routes)} 候選組={len(groups)} 待判定={len(todo)} 模型={config.CHAT_MODEL} @ {config.CHAT_API}", flush=True)

    lock, failed = threading.Lock(), 0

    def one(g: list[dict]) -> dict:
        res = clean_judgement(chat_obj(JUDGE_SYS, _prompt(g), max_tokens=MAX_TOKENS), g)
        with lock:
            done[group_sig(g)] = {"routes": [r["key"] for r in g], **res}
            tmp = _judgement_file(scope).with_suffix(".tmp")
            tmp.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(_judgement_file(scope))
        return res

    with ThreadPoolExecutor(max(1, workers)) as ex:
        futs = {ex.submit(one, g): g for g in todo}
        for n, f in enumerate(as_completed(futs), 1):
            g = futs[f]
            try:
                res = f.result()
                print(f"[{n}/{len(todo)}] {len(g)} 條路線 → " + (" | ".join(f"{c['name_zh']}({len(c['members'])})" for c in res["concepts"]) or "都不同"), flush=True)
            except Exception as e:  # noqa: BLE001 — 單組失敗不影響其他組,重跑會補
                failed += 1
                print(f"[{n}/{len(todo)}] ✗ {g[0]['name']}…:{str(e)[:160]}", flush=True)
    print(f"完成 {len(todo) - failed},失敗 {failed}", flush=True)
    return failed


# ───────────────────────── 寫入 ─────────────────────────
def concept_docs(routes: list[dict], judgements: dict[str, dict], scope: str) -> list[dict]:
    """判定結果 + 沒被合併的路線 → 概念文件。單一主題的路線也保留(cross_topic=False),供論文查詢所屬概念。"""
    by_key = {r["key"]: r for r in routes}
    out, home = [], {}

    def add(members: list[dict], **fields) -> None:
        doc_id = "rc:" + hashlib.sha1("\n".join([scope, *sorted(r["key"] for r in members)]).encode()).hexdigest()[:12]
        topics = list(dict.fromkeys(r["topic_id"] for r in members))
        papers = list(dict.fromkeys(p for r in members for p in r["papers"]))
        out.append({
            "_id": doc_id, "scope": scope, "status": "draft", **fields, "cross_topic": len(topics) >= 2,
            "routes": [{k: r[k] for k in ("topic_id", "topic", "name", "intro", "papers")} for r in members],
            "topic_ids": topics, "paper_ids": papers, "n_topics": len(topics), "n_papers": len(papers), "broader_ids": [],
        })
        home.update((r["key"], out[-1]) for r in members)

    valid = [j for j in judgements.values() if all(k in by_key for k in j["routes"])]  # 主題重寫後,舊判定自動失效
    for j in valid:
        for c in j["concepts"]:
            add([by_key[k] for k in c["members"]], **{f: c[f] for f in ("name_zh", "name_en", "summary", "reason", "confidence")})
    for r in routes:
        if r["key"] not in home:
            add([r], name_zh=r["name"], name_en="", summary=r["intro"], reason="", confidence="")
    for j in valid:
        for b in j["broader"]:
            child, parent = home[b["child"]], home[b["parent"]]
            if child is not parent and parent["_id"] not in child["broader_ids"] and child["_id"] not in parent["broader_ids"]:
                child["broader_ids"].append(parent["_id"])
    return out


def build(db, scope: str) -> list[dict]:
    docs = concept_docs(load_routes(db, scope), load_judgements(scope), scope)
    if not docs:
        raise SystemExit(f"scope={scope} 沒有任何方法路線,未寫入")
    now = datetime.now(timezone.utc)
    for d in docs:
        d["updated_at"] = now
        db.route_concepts.replace_one({"_id": d["_id"]}, d, upsert=True)
    db.route_concepts.delete_many({"scope": scope, "_id": {"$nin": [d["_id"] for d in docs]}})
    db.route_concepts.create_index([("scope", 1), ("cross_topic", 1)])
    db.route_concepts.create_index([("paper_ids", 1)])
    cross = [d for d in docs if d["cross_topic"]]
    print(f"route_concepts 寫入 {len(docs)} 個:跨主題 {len(cross)},單一主題 {len(docs) - len(cross)};"
          f"涵蓋論文 {len({p for d in docs for p in d['paper_ids']})}", flush=True)
    return docs


# ───────────────────────── 抽樣 ─────────────────────────
def sample_md(concepts: list[dict], total: int) -> str:
    lines = ["# 概念合併抽樣", "",
             f"從 {total} 個跨主題概念中隨機抽 {len(concepts)} 個。每個概念列出被併在一起的方法路線,"
             "覺得不該併在一起的,把該行的 `[ ]` 改成 `[x]`。", ""]
    for n, c in enumerate(concepts, 1):
        lines += [f"## {n}. {c['name_zh']}", "", f"{c['summary']}", "",
                  f"{c['n_topics']} 個主題 · {c['n_papers']} 篇 · 把握度{'高' if c['confidence'] == 'high' else '中'} · 合併理由:{c['reason']}", ""]
        lines += [f"- [ ] **{r['name']}**({r['topic']},{len(r['papers'])} 篇):{r['intro'][:110]}" for r in c["routes"]]
        lines.append("")
    return "\n".join(lines)


def sample(db, scope: str, n: int, out: Path) -> None:
    cross = list(db.route_concepts.find({"scope": scope, "cross_topic": True}).sort("_id", 1))
    pick = random.Random(20261222).sample(cross, min(n, len(cross)))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(sample_md(pick, len(cross)), encoding="utf-8")
    print(f"抽 {len(pick)} / {len(cross)} → {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("judge", "build", "sample"):
        p = sub.add_parser(cmd)
        p.add_argument("--scope", default="all")
        if cmd == "judge":
            p.add_argument("--limit", type=int, default=0)
            p.add_argument("--workers", type=int, default=4)
        elif cmd == "sample":
            p.add_argument("--n", type=int, default=100)
            p.add_argument("--out", type=Path, default=CACHE / "sample.md")
    a = ap.parse_args()

    from rag.db import get_db

    db = get_db()
    if a.cmd == "judge":
        sys.exit(1 if judge(db, a.scope, a.limit, a.workers) else 0)
    elif a.cmd == "build":
        build(db, a.scope)
    else:
        sample(db, a.scope, a.n, a.out)


if __name__ == "__main__":
    main()
