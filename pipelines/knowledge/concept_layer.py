"""概念整合層:把 23,696 篇論文從孤島變成概念知識網。

兩階段:
  synth   分類樹每個葉簇(~1095)= 一個概念節點,萃取:
          consensus(共識,≥2 篇的共通結論)/ divergence(路線之爭)/
          evolution(時間演進)/ key_insight(上位洞見一句)。素材=該簇論文的
          title+insight+method+year。並行雙端點。
  relate  概念質心 embedding 近鄰 → LLM 判關係類型
          (builds_on / competes / refutes / applies / subtopic)。

輸出(MongoDB,見 rag/db.py):blob "concepts" {concepts:[{node_id,name,path,papers,
     size,consensus,divergence,evolution,key_insight}], edges:[{a,b,type,note}]}

用法:
  python -m pipelines.knowledge.concept_layer synth [--smoke]
  python -m pipelines.knowledge.concept_layer relate
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from rag import db
from tagging.terms import TERM_RULE  # noqa: E402  技術術語保留英文,見 tagging/terms.py

SYNTH_SYS = """你是研究綜述員。下面是同一個細分主題(概念簇)裡的多篇論文
(標題+核心洞見+方法+年份)。請跨論文整合,輸出一個 JSON(繁體中文):
{"key_insight": "這群論文合起來揭示的一句上位結論(不是複述單篇)",
 "consensus": "≥2 篇共通的做法/發現(有就寫,沒有寫『尚無明顯共識』)",
 "divergence": "路線之爭/不同技術取向的對比(A 派 vs B 派;沒有寫『方向一致』)",
 "evolution": "若年份跨度可見演進趨勢,一句描述(否則空字串)"}
只輸出 JSON。只根據給定素材,不得引入外部知識。"""
SYNTH_SYS += TERM_RULE

RELATE_SYS = """判斷概念 A 與概念 B 的關係。給兩個概念的名稱與 key_insight。
輸出 JSON:{"type": "builds_on|competes|refutes|applies|subtopic|unrelated",
"note": "一句話說明(繁體中文)"}
- builds_on: A 以 B 為基礎/前提
- competes: A 與 B 是解決同問題的競爭路線
- refutes: A 的發現挑戰/推翻 B 的假設
- applies: A 是 B 的應用場景
- subtopic: A 是 B 的子主題
- unrelated: 無實質關係
只輸出 JSON。"""


def chat(api, model, system, user, mt=1200):
    body = json.dumps({"model": model, "temperature": 0.0, "max_tokens": mt,
                       "reasoning_effort": "off",
                       "messages": [{"role": "system", "content": system},
                                    {"role": "user", "content": user}]}).encode()
    req = Request(f"{api}/chat/completions", data=body,
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=180) as r:
        return (json.load(r)["choices"][0]["message"]["content"] or "").strip()


def parse_json(txt):
    m = re.search(r"\{.*\}", txt, re.S)
    return json.loads(m.group(0)) if m else {}


def resolve_model(api, want):
    try:
        with urlopen(Request(f"{api}/models"), timeout=10) as r:
            ids = [m["id"] for m in json.load(r).get("data", [])]
        tail = want.split("/")[-1]
        return next((i for i in ids if i == want), None) or \
               next((i for i in ids if i.split("/")[-1] == tail), want)
    except Exception:  # noqa: BLE001
        return want


def load():
    meta = db.load_meta()
    tree = db.load_blob("taxonomy")["tree"]
    ins = {}
    for conf in ["ICML2026", "NeurIPS2025", "NeurIPS2026", "ICLR2026", "CVPR2026", "EMNLP2026"]:
        p = Path.home() / f"Documents/{conf}/raw/insights.jsonl"
        if p.exists():
            for line in p.open():
                d = json.loads(line)
                ins[str(d["id"])] = d
    return meta, tree, ins


def leaf_nodes(tree):
    """回傳 [(node_id, name, path, [paper idx])] — 只取葉簇。"""
    out = []

    def walk(n, path):
        p = path + [n["name"]]
        kids = n.get("children", [])
        if not kids:
            out.append((n["id"], n["name"], " / ".join(p), n.get("papers", [])))
        else:
            for c in kids:
                walk(c, p)
    for r in tree:
        walk(r, [])
    return out


def synth(args):
    apis = [a.strip() for a in args.apis.split(",") if a.strip()]
    mba = {a: resolve_model(a, args.model) for a in apis}
    print("endpoints:", mba, flush=True)
    meta, tree, ins = load()
    leaves = [lf for lf in leaf_nodes(tree) if len(lf[3]) >= 3]  # 太小的簇跳過
    if args.smoke:
        leaves = sorted(leaves, key=lambda x: -len(x[3]))[:5]
    print(f"{len(leaves)} concept clusters (≥3 papers)", flush=True)

    def one(k, lf):
        nid, name, path, idxs = lf
        lines = []
        for i in idxs[:20]:
            m = meta[i]
            d = ins.get(str(m["id"]), {})
            yr = "2026" if m["conf"] != "neurips2025" else "2025"
            lines.append(f"- [{yr}] {m['title'][:90]}"
                         + (f" | 洞見:{d.get('insight','')[:70]}" if d.get("insight") else "")
                         + (f" | 方法:{d.get('method','')[:50]}" if d.get("method") else ""))
        for att in range(3):
            api = apis[(k + att) % len(apis)]
            try:
                r = parse_json(chat(api, mba[api], SYNTH_SYS,
                                    f"概念簇:{name}\n\n{chr(10).join(lines)}"))
                if r.get("key_insight"):
                    return {"node_id": nid, "name": name, "path": path,
                            "papers": [meta[i]["id"] for i in idxs],
                            "confs": list({meta[i]["conf"] for i in idxs}),
                            "size": len(idxs),
                            **{k2: str(r.get(k2, ""))[:500] for k2 in
                               ("key_insight", "consensus", "divergence", "evolution")}}
            except Exception:  # noqa: BLE001
                time.sleep(2)
        return {"node_id": nid, "name": name, "path": path,
                "papers": [meta[i]["id"] for i in idxs], "size": len(idxs),
                "key_insight": "", "consensus": "", "divergence": "", "evolution": ""}

    out, t0 = [], time.time()
    lock = threading.Lock()
    blob = "concepts_smoke" if args.smoke else "concepts"
    with ThreadPoolExecutor(max_workers=args.workers * len(apis)) as ex:
        futs = {ex.submit(one, k, lf): lf for k, lf in enumerate(leaves)}
        done = 0
        for fut in as_completed(futs):
            done += 1
            with lock:
                out.append(fut.result())
            if done % 50 == 0 or done == len(leaves):
                rate = done / max(time.time() - t0, 1)
                print(f"  {done}/{len(leaves)} (ETA {(len(leaves)-done)/max(rate,.01)/60:.0f}m)",
                      flush=True)
    db.save_blob(blob, {"concepts": out})
    print(f'done: {len(out)} concepts -> blob "{blob}"')


def relate(args):
    apis = [a.strip() for a in args.apis.split(",") if a.strip()]
    mba = {a: resolve_model(a, args.model) for a in apis}
    concepts = db.load_blob("concepts")["concepts"]
    concepts = [c for c in concepts if c.get("key_insight")]
    meta, emb = db.load_meta(with_emb=True)
    id2row = {str(m["id"]): i for i, m in enumerate(meta)}
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)

    # 概念質心
    cvec = []
    for c in concepts:
        idxs = [id2row[str(p)] for p in c["papers"] if str(p) in id2row]
        cvec.append(emb[idxs].mean(0) if idxs else np.zeros(emb.shape[1]))
    cvec = np.asarray(cvec)
    cvec = cvec / np.maximum(np.linalg.norm(cvec, axis=1, keepdims=True), 1e-9)

    # 每概念取 top-4 近鄰候選(排自身)
    pairs = []
    seen = set()
    for i in range(len(concepts)):
        sims = cvec @ cvec[i]
        for j in np.argsort(-sims)[1:5]:
            j = int(j)
            key = tuple(sorted((i, j)))
            if key in seen or sims[j] < 0.55:
                continue
            seen.add(key)
            pairs.append((i, j))
    print(f"{len(pairs)} candidate concept pairs", flush=True)

    def one(k, ij):
        i, j = ij
        a, b = concepts[i], concepts[j]
        u = (f"A: {a['name']} — {a['key_insight'][:200]}\n"
             f"B: {b['name']} — {b['key_insight'][:200]}")
        for att in range(3):
            api = apis[(k + att) % len(apis)]
            try:
                r = parse_json(chat(api, mba[api], RELATE_SYS, u, 500))
                t = r.get("type", "unrelated")
                if t and t != "unrelated":
                    return {"a": a["node_id"], "b": b["node_id"],
                            "a_name": a["name"], "b_name": b["name"],
                            "type": t, "note": str(r.get("note", ""))[:200]}
                return None
            except Exception:  # noqa: BLE001
                time.sleep(2)
        return None

    edges, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=args.workers * len(apis)) as ex:
        futs = {ex.submit(one, k, ij): ij for k, ij in enumerate(pairs)}
        done = 0
        for fut in as_completed(futs):
            done += 1
            r = fut.result()
            if r:
                edges.append(r)
            if done % 100 == 0 or done == len(pairs):
                print(f"  {done}/{len(pairs)} edges={len(edges)}", flush=True)
    data = db.load_blob("concepts")
    data["edges"] = edges
    db.save_blob("concepts", data)
    from collections import Counter
    print(f"done: {len(edges)} edges, types={dict(Counter(e['type'] for e in edges))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["synth", "relate"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--apis", default="http://10.8.22.34:1234/v1,http://10.8.22.76:1234/v1,http://10.8.22.92:1234/v1")
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    (synth if args.cmd == "synth" else relate)(args)
