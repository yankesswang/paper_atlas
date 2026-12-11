"""主題樹:由資料自動決定子主題怎麼往上歸類、分幾層,供主題關係網「從中心往外擴散」。

不預設任何類別名稱。流程:
  1. 每個子主題的特徵 = 內容(論文 embedding 平均,減去全體平均以放大差異)
     + 關係(和其他子主題已驗證的論文關係數),權重 0.7 / 0.3。
  2. 由上往下遞迴切分:一組超過 LEAF_MAX 個子主題就用 Ward 階層分群切開,
     切幾群由 silhouette 自動挑(3–8 群);切出來還太大的再往下切,不到 MIN_GROUP 個的小群直接掛在上一層。
     分支深淺由資料決定。
  3. 由下往上請 LLM 依成員內容替每個群組命名(提示詞不給任何預設類別)。

輸出:topic_tree collection,_id = scope,{root, nodes: {id: {name, summary, children, topics, depth}}};
另存 cache/topic_tree_<scope>.json。不改動 topics / topic_areas。

用法:
  python -m pipelines.knowledge.topic_tree [--scope emnlp2026] [--dry-run] [--workers 3]
  --dry-run 只分群、印出樹的形狀,不呼叫 LLM、不寫入資料庫。
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score

from pipelines.paths import ROOT
from tagging.terms import TERM_RULE  # noqa: E402  技術術語保留英文,見 tagging/terms.py

LEAF_MAX = 7          # 一組不超過這麼多子主題就不再往下切
MIN_GROUP = 3         # 切出來不到這麼多的小群不另外成組,直接掛在上一層
K_MIN, K_MAX = 3, 8   # 每次切分的群數範圍(由 silhouette 在範圍內挑)
MAX_DEPTH = 4
W_CONTENT, W_LINK = 0.7, 0.3

NAME_SYS = """你是研究領域策展人。下面是一組被自動分在一起的研究方向(可能是子主題,也可能是更小的群組),
請替這一整組取一個名稱,並用一句話說明它涵蓋什麼。

規則:
- 名稱要能涵蓋所有成員,比成員抽象一層,但仍具體到研究者一看就懂(避免「LLM 研究」「AI 技術」這種空泛名稱)。
- 名稱 2–12 字,繁體中文;常見英文術語可保留(如 RAG、Agent、KV Cache)。
- 不要把成員名稱直接接起來。
- summary:一句話,說明這組研究共同在處理什麼問題。
只輸出 JSON:{"name":"...","summary":"..."}"""
NAME_SYS += TERM_RULE


def features(db, topics: list[dict], pairs: dict) -> np.ndarray:
    """每個子主題一列特徵:內容(論文 embedding 平均,先減去全體平均以放大差異)+ 關係(和其他子主題的論文關係數)。"""
    ids = [p for t in topics for p in t.get("papers") or []]
    emb = {p["_id"]: np.frombuffer(p["emb"], dtype=np.float32)
           for p in db.papers.find({"_id": {"$in": ids}, "emb": {"$exists": True}}, {"emb": 1})}
    dim = len(next(iter(emb.values())))
    vecs = []
    for t in topics:
        v = [emb[p] / np.linalg.norm(emb[p]) for p in t.get("papers") or [] if p in emb]
        vecs.append(np.mean(v, 0) if v else np.zeros(dim, dtype=np.float32))
    C = np.stack(vecs)
    C = C - C.mean(0)
    C = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-9)
    idx = {t["_id"]: i for i, t in enumerate(topics)}
    L = np.zeros((len(topics), len(topics)), dtype=np.float32)
    for (a, b), agg in pairs.items():
        if a in idx and b in idx:
            L[idx[a], idx[b]] = L[idx[b], idx[a]] = np.log1p(agg["weight"])
    np.fill_diagonal(L, L.max() if L.size else 0)  # 自己和自己最相關,讓關係相近的子主題特徵也相近
    L = L / np.maximum(np.linalg.norm(L, axis=1, keepdims=True), 1e-9)
    return np.hstack([np.sqrt(W_CONTENT) * C, np.sqrt(W_LINK) * L])


def split(X: np.ndarray, members: list[int]) -> list[list[int]]:
    """把一組子主題用 Ward 階層分群切成 K_MIN–K_MAX 群,群數由 silhouette 決定。"""
    sub = X[members]
    Z = linkage(sub, method="ward")
    best, best_lab = -2.0, None
    for k in range(K_MIN, min(K_MAX, len(members) - 1) + 1):
        lab = fcluster(Z, k, criterion="maxclust")
        if len(set(lab)) < 2:
            continue
        sc = silhouette_score(sub, lab)
        if sc > best:
            best, best_lab = sc, lab
    if best_lab is None:
        return [members]
    groups: dict[int, list[int]] = {}
    for m, l in zip(members, best_lab):
        groups.setdefault(int(l), []).append(m)
    return sorted(groups.values(), key=len, reverse=True)


def build(X: np.ndarray, topics: list[dict], scope: str) -> dict:
    nodes: dict[str, dict] = {}

    def make(members: list[int], path: str, depth: int) -> str:
        nid = f"tn:{scope}:{path}" if path else f"tn:{scope}:root"
        node = {"id": nid, "depth": depth, "topics": [topics[i]["_id"] for i in members], "children": [], "leaf_topics": []}
        nodes[nid] = node
        if len(members) <= LEAF_MAX or depth >= MAX_DEPTH:
            node["leaf_topics"] = node["topics"][:]
            return nid
        groups = split(X, members)
        for j, g in enumerate(groups):
            if len(g) < MIN_GROUP:
                node["leaf_topics"] += [topics[i]["_id"] for i in g]  # 太小的群不另外命名,直接掛在這層
            else:
                node["children"].append(make(g, f"{path}.{j}" if path else str(j), depth + 1))
        return nid

    root = make(list(range(len(topics))), "", 0)
    return {"root": root, "nodes": nodes}


def show(tree: dict, tname: dict[str, str]) -> None:
    def rec(nid: str, ind: int) -> None:
        n = tree["nodes"][nid]
        print("  " * ind + f"● {n.get('name') or nid}({len(n['topics'])} 個子主題)")
        for c in n["children"]:
            rec(c, ind + 1)
        for t in n["leaf_topics"]:
            print("  " * (ind + 1) + f"- {tname[t]}")
    rec(tree["root"], 0)


def run(scope: str = "", dry_run: bool = False, workers: int = 3) -> dict:
    from rag.db import get_db

    from pipelines.knowledge import topic_links

    db = get_db()
    scope = scope or topic_links.default_scope(db)
    data = topic_links.aggregate(db, scope)
    topics = sorted(data["topics"], key=lambda t: t["_id"])
    tname = {t["_id"]: t["name"] for t in topics}
    tsum = {t["_id"]: t.get("summary", "") for t in topics}
    X = features(db, topics, data["pairs"])
    tree = build(X, topics, scope)
    tree["nodes"][tree["root"]]["name"] = scope.upper() if not scope[-4:].isdigit() else f"{scope[:-4].upper()} {scope[-4:]}"
    n_internal = len(tree["nodes"]) - 1
    print(f"scope={scope} 子主題={len(topics)} 群組={n_internal}", flush=True)
    if dry_run:
        show(tree, tname)
        return tree

    from tagging import config
    from tagging.llm import chat_obj

    # 由下往上命名:同一深度平行處理,深的先做(上層命名時能看到下層的名稱)
    by_depth: dict[int, list[str]] = {}
    for nid, n in tree["nodes"].items():
        if nid != tree["root"]:
            by_depth.setdefault(n["depth"], []).append(nid)

    def name(nid: str) -> None:
        n = tree["nodes"][nid]
        lines = [f"- 群組「{tree['nodes'][c]['name']}」:{tree['nodes'][c]['summary']}" for c in n["children"]]
        lines += [f"- {tname[t]}:{tsum[t][:100]}" for t in n["leaf_topics"]]
        out = chat_obj(NAME_SYS, "\n".join(lines), max_tokens=400)
        n["name"] = str(out.get("name") or "").strip() or tname[n["topics"][0]]
        n["summary"] = str(out.get("summary") or "").strip()
        print(f"  ✓ {n['name']}({len(n['topics'])})", flush=True)

    for depth in sorted(by_depth, reverse=True):
        with ThreadPoolExecutor(max(1, workers)) as ex:
            list(ex.map(name, by_depth[depth]))

    now = datetime.now(timezone.utc)
    db.topic_tree.replace_one({"_id": scope}, {"_id": scope, "root": tree["root"], "nodes": tree["nodes"],
                                               "model": config.CHAT_MODEL, "updated_at": now}, upsert=True)
    cache = ROOT / "cache"
    cache.mkdir(exist_ok=True)
    (cache / f"topic_tree_{scope}.json").write_text(json.dumps(tree, ensure_ascii=False, indent=1), encoding="utf-8")
    show(tree, tname)
    return tree


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scope", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    run(a.scope, a.dry_run, a.workers)


if __name__ == "__main__":
    main()
