"""把 ① 抽出的候選(kept)拿去對「遷移 dry run 提議的 pool」跑 resolver —— 全程不寫 DB。

用途:校準期檢查 ② 在真實新論文上的行為(多少沿用 / 新增 / review,哪些新增其實是同義)。
輸出:<report>/resolve_<conf>.csv + 終端摘要。
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import config, store
from .llm import embed, tag_embed_text
from .resolver import Candidate, Pool


def load_pool(report: Path) -> Pool:
    tags = [json.loads(ln) for ln in (report / "proposed_tags.jsonl").open()]
    dom = {t["_id"]: t for t in store.live_tags(types=["domain"])}
    pool, need, need_tags = Pool(), [], []
    for t in tags:
        if t["_id"] in dom:
            pool.add(dom[t["_id"]], store.emb_of(dom[t["_id"]]))
        else:
            need.append(tag_embed_text(t.get("canonical_zh", ""), t.get("canonical_en", ""), t.get("definition", "")))
            need_tags.append(t)
    for t, v in zip(need_tags, embed(need) if need else []):
        pool.add(t, v)
    return pool


def run(report: Path, conf: str, limit: int | None = None) -> Path:
    pool = load_pool(report)
    docs = list(store.db().tag_candidates.find({"conf": conf, "extractor_version": config.EXTRACTOR_VERSION}))
    cands = [(d["paper_id"], c) for d in docs for c in d["concepts"] if c["kept"]][:limit]
    vecs = embed([tag_embed_text(c["surface_name"], c["english_name"], c["definition"]) for _, c in cands]) \
        if cands else np.zeros((0, 1))
    th = config.thresholds()
    out = report / f"resolve_{conf}.csv"
    acts = Counter()
    cols = ["paper_id", "surface_name", "english_name", "type", "definition", "action", "method", "relation",
            "confidence", "target_name", "reason", "top1", "top1_cos"]
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for n, ((pid, c), v) in enumerate(zip(cands, vecs), 1):
            cand = Candidate(c["surface_name"], c["english_name"], c["type"], c["definition"],
                             c["evidence_span"], c["confidence"], c["centrality"], v)
            d = pool.resolve(cand, th)
            if d.action == "new":   # 同批後續論文要能沿用剛新增的
                pool.add(store.new_tag(canonical_zh=c["surface_name"], canonical_en=c["english_name"],
                                       definition=c["definition"], type_=c["type"], status="candidate",
                                       created_by="resolve-dryrun", parents=d.parents), v)
            acts[(d.action, d.method)] += 1
            tn = pool.tags[pool.by_id[d.target]] if d.target in pool.by_id else {}
            w.writerow({"paper_id": pid, "surface_name": c["surface_name"], "english_name": c["english_name"],
                        "type": c["type"], "definition": c["definition"], "action": d.action, "method": d.method,
                        "relation": d.relation, "confidence": round(d.confidence, 3),
                        "target_name": " / ".join(x for x in (tn.get("canonical_zh"), tn.get("canonical_en")) if x),
                        "reason": d.reason, "top1": d.shortlist[0]["name"] if d.shortlist else "",
                        "top1_cos": d.shortlist[0]["cos"] if d.shortlist else ""})
            if n % 100 == 0:
                print(f"  {n}/{len(cands)}", flush=True)
    print(f"{len(cands)} kept candidates from {len(docs)} papers")
    for (a, m), k in acts.most_common():
        print(f"  {a:7s} {m:18s} {k}")
    print(f"-> {out}")
    return out
