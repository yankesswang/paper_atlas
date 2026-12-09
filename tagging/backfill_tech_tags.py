"""把新標籤流程抽出的 domains 回填到 papers.tech_tags(前端分類篩選讀這個欄位)。

python -m tagging.backfill_tech_tags --conf emnlp2026 [--dry]

- 每篇取「最好」的一筆 tag_candidates:full 模式優先於 lean,同模式取最新
- 只保留固定詞表(seed:TECH_CATEGORIES 的 domain tags)內的名稱
- 不覆蓋舊流程已有的 tech_tags(只填空的),除非 --overwrite
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tagging import store  # noqa: E402


def vocab() -> set[str]:
    db = store.db()
    names = {t.get("canonical_en") or t.get("name") for t in db.tags.find({"type": "domain"})}
    names.discard(None)
    names.discard("")
    if not names:  # tags collection 沒有 canonical_en 時退回舊論文實際用過的詞表
        names = set(db.papers.distinct("tech_tags"))
    return names


def run(conf: str, dry: bool, overwrite: bool) -> None:
    db = store.db()
    V = vocab()
    best: dict[str, dict] = {}
    for c in db.tag_candidates.find({"conf": conf}, {"paper_id": 1, "domains": 1, "mode": 1, "created_at": 1}):
        k = (c.get("mode") == "full", c.get("created_at") or 0)
        cur = best.get(c["paper_id"])
        if cur is None or k > cur["_k"]:
            best[c["paper_id"]] = {**c, "_k": k}
    n_set = n_empty = n_skip = 0
    unknown: dict[str, int] = {}
    for pid, c in best.items():
        doms = []
        for d in c.get("domains") or []:
            if d in V:
                if d not in doms:
                    doms.append(d)
            else:
                unknown[d] = unknown.get(d, 0) + 1
        p = db.papers.find_one({"_id": pid}, {"tech_tags": 1})
        if not p:
            continue
        if p.get("tech_tags") and not overwrite:
            n_skip += 1
            continue
        if not doms:
            n_empty += 1
        if not dry:
            db.papers.update_one({"_id": pid}, {"$set": {"tech_tags": doms}})
        n_set += 1
    print(f"vocab {len(V)}; candidates for {len(best)} papers; set {n_set} (empty {n_empty}); "
          f"kept existing {n_skip}{' [dry]' if dry else ''}")
    if unknown:
        print("not in vocab:", ", ".join(f"{k}:{v}" for k, v in sorted(unknown.items(), key=lambda x: -x[1])[:15]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", default="emnlp2026")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    run(a.conf, a.dry, a.overwrite)
