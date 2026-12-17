"""PageIndex 式論文分類樹:官方類別為上層,embedding 遞迴聚類細分,LLM 命名節點。

樹結構:L1 = topic_top(官方)→ L2 = topic_sub(官方,缺為 general)→
L3+ = k-means 子簇(>SPLIT_N 遞迴再分,LLM 依成員標題+洞見命名,同層去重)。

輸出(MongoDB,見 rag/db.py):
  blob "taxonomy"   樹(node: {id, name, count, children | papers[papers seq 序行號]})
  papers 每篇加 path 欄("L1 / L2 / L3 ...")

用法:
  python -m pipelines.knowledge.taxonomy_tree [--smoke]   # smoke = 只跑最大的一個 L1xL2 組
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.request import Request, urlopen

import numpy as np
from sklearn.cluster import KMeans

from rag import db
from tagging.terms import TERM_RULE  # noqa: E402  技術術語保留英文,見 tagging/terms.py
SPLIT_N = 40      # 節點超過此數才細分
TARGET = 25       # 每簇目標大小
MAX_K = 12
MAX_DEPTH = 2     # L2 之下最多再分兩層

NAME_SYS = """你是分類樹節點命名器。給同一簇論文的標題(與部分洞見),輸出一個
4-14 字的繁體中文子類別名,要具體到技術方向(如「KV-cache壓縮」「擴散模型加速」
「圖神經網路預訓練」),不要寬泛詞(如「深度學習方法」)。只輸出名稱。"""
NAME_SYS += TERM_RULE


def chat(api: str, model: str, user: str) -> str:
    body = json.dumps({"model": model, "temperature": 0.0, "max_tokens": 900,
                       "reasoning_effort": "off",
                       "messages": [{"role": "system", "content": NAME_SYS},
                                    {"role": "user", "content": user}]}).encode()
    req = Request(f"{api}/chat/completions", data=body,
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as r:
        return (json.load(r)["choices"][0]["message"]["content"] or "").strip()


def resolve_model(api: str, want: str) -> str:
    try:
        with urlopen(Request(f"{api}/models"), timeout=10) as r:
            ids = [m["id"] for m in json.load(r).get("data", [])]
        tail = want.split("/")[-1]
        return next((i for i in ids if i == want), None) or \
               next((i for i in ids if i.split("/")[-1] == tail), want)
    except Exception:  # noqa: BLE001
        return want


_node_seq = [0]


def make_node(name: str, idxs: list[int]) -> dict:
    _node_seq[0] += 1
    return {"id": f"n{_node_seq[0]}", "name": name, "count": len(idxs),
            "papers": idxs, "children": []}


def split_node(node: dict, emb: np.ndarray, depth: int) -> list[dict]:
    """回傳需要命名的新子節點(遞迴)。"""
    idxs = node["papers"]
    if len(idxs) <= SPLIT_N or depth >= MAX_DEPTH:
        return []
    k = min(MAX_K, max(2, round(len(idxs) / TARGET)))
    X = emb[idxs]
    km = KMeans(n_clusters=k, n_init=4, random_state=42).fit(X)
    to_name = []
    for c in range(k):
        sub = [idxs[i] for i in range(len(idxs)) if km.labels_[i] == c]
        if not sub:
            continue
        child = make_node("", sub)
        node["children"].append(child)
        to_name.append(child)
        to_name += split_node(child, emb, depth + 1)
    if node["children"]:
        node["papers"] = []  # 內部節點不直掛論文
    return to_name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--apis", default="http://10.8.22.34:1234/v1,http://10.8.22.76:1234/v1")
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    apis = [a.strip() for a in args.apis.split(",") if a.strip()]
    model_by_api = {a: resolve_model(a, args.model) for a in apis}
    print("endpoints:", model_by_api, flush=True)

    meta, emb = db.load_meta(with_emb=True)
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)

    # L1/L2 分組
    groups: dict[tuple, list[int]] = {}
    for i, m in enumerate(meta):
        t = m["topic"]
        l1 = t.split("->")[0].strip() or "(未分類)"
        l2 = t.split("->", 1)[1].strip() if "->" in t else "(general)"
        groups.setdefault((l1, l2), []).append(i)

    if args.smoke:
        key = max(groups, key=lambda k: len(groups[k]))
        groups = {key: groups[key]}
        print("smoke on:", key, len(groups[key]))

    roots: dict[str, dict] = {}
    to_name: list[dict] = []
    for (l1, l2), idxs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        r1 = roots.setdefault(l1, make_node(l1, []))
        n2 = make_node(l2, idxs)
        r1["children"].append(n2)
        to_name += split_node(n2, emb, 0)
    print(f"{len(to_name)} cluster nodes to name", flush=True)

    lock = threading.Lock()
    used_names: set[str] = set()

    GENERIC = {"可調節", "科學", "方法", "技術", "研究", "模型", "學習", "優化",
               "深度學習", "機器學習", "其他", "綜合", "應用"}

    def _samples(node) -> list[int]:
        if node["papers"]:
            return node["papers"][:14]
        # 父節點:輪替各子簇取樣,避免被第一個子簇綁架
        out, r = [], 0
        while len(out) < 14:
            added = False
            for ch in node["children"]:
                pool = ch["papers"] or [c for g in ch["children"] for c in (g["papers"] or [])]
                if r < len(pool):
                    out.append(pool[r]); added = True
                if len(out) >= 14:
                    break
            if not added:
                break
            r += 1
        return out

    def name_one(k_node):
        k, node = k_node
        lines = []
        for i in _samples(node):
            m = meta[i]
            ins = (m.get("insight") or "")[:60]
            lines.append(f"- {m['title'][:90]}" + (f"({ins})" if ins else ""))
        for attempt in range(3):
            try:
                api = apis[(k + attempt) % len(apis)]
                raw = chat(api, model_by_api[api], "\n".join(lines))
                name = re.sub(r"[\s\"'「」*#]+", "", raw.splitlines()[-1])[:16]
                if len(name) >= 4 and name not in GENERIC:
                    return node, name
            except Exception:  # noqa: BLE001
                time.sleep(2)
        return node, f"子類{node['id']}"

    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers * len(apis)) as ex:
        futs = {ex.submit(name_one, (k, n)): n for k, n in enumerate(to_name)}
        for fut in as_completed(futs):
            node, name = fut.result()
            with lock:
                base, suffix = name, 2
                while name in used_names:
                    name = f"{base}·{suffix}"; suffix += 1
                used_names.add(name)
            node["name"] = name
            done += 1
            if done % 50 == 0 or done == len(to_name):
                rate = done / max(time.time() - t0, 1)
                print(f"  named {done}/{len(to_name)} "
                      f"(ETA {(len(to_name)-done)/max(rate,.01)/60:.0f}m)", flush=True)

    # path 回寫 papers
    path_updates: dict[str, dict] = {}

    def walk(node, path):
        p = path + [node["name"]]
        for i in node["papers"]:
            meta[i]["path"] = " / ".join(p)
            path_updates[db.key_of(meta[i]["conf"], meta[i]["id"])] = {
                "path": meta[i]["path"]}
        for ch in node["children"]:
            walk(ch, p)
    tree = sorted(roots.values(), key=lambda n: -sum(1 for _ in json.dumps(n)))
    for r in roots.values():
        walk(r, [])

    if not args.smoke:
        db.update_papers(path_updates)
    blob = "taxonomy_smoke" if args.smoke else "taxonomy"
    db.save_blob(blob, {"tree": list(roots.values())})
    n_named = len(used_names)
    print(f"done: {n_named} named nodes -> blob \"{blob}\""
          + ("" if args.smoke else f" + papers path 欄({len(path_updates)})"))


if __name__ == "__main__":
    main()
