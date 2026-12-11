"""依興趣排名批次生成 v2 筆記:python -m tagging.batch_notes --conf emnlp2026 --top 50 --pool-report DIR
- 跳過已有 v2 筆記的論文;跳過已有手寫筆記的論文(標題與 vault 手寫筆記相符)
- 單篇失敗不中斷,最後列出失敗清單"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paper_atlas.notes import paper_notes_v2 as v2  # noqa: E402
from tagging import config, dryrun, store  # noqa: E402
from tagging.interest import seed_notes  # noqa: E402
from tagging.resolver import Pool  # noqa: E402


def _key(s: str) -> str:
    """英文主標題(遇到冒號/破折號/中文即截斷)正規化,取前 30 字元。"""
    head = re.split(r"[:：—–]|\s-\s|[\u4e00-\u9fff]", s)[0]
    return re.sub(r"[^a-z0-9]", "", head.lower())[:30]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", default="emnlp2026")
    ap.add_argument("--top", type=int, default=50, help="取興趣排名前 N(0 = 全部)")
    ap.add_argument("--shard", default="0/1", help="i/n:只做排名序第 i、i+n、i+2n… 篇(多台機器分工,各自設 TAG_CHAT_API)")
    ap.add_argument("--pool-report", type=Path)
    ap.add_argument("--reverse", action="store_true", help="從排名尾端往前做(支援另一台從頭做同一 shard,在中間會合)")
    a = ap.parse_args()
    v2.pn.REASONING_EFFORT = config.REASONING_EFFORT
    rows = list(csv.DictReader((config.HERE / "reports" / f"interest_{a.conf}.csv").open()))
    rows = rows[:a.top] if a.top else rows
    si, sn = map(int, a.shard.split("/"))
    rows = rows[si::sn]
    if a.reverse:
        rows = rows[::-1]
    print(f"shard {si}/{sn}: {len(rows)} rows; chat {config.CHAT_API} {config.CHAT_MODEL}", flush=True)
    seeds = {_key(n["title"]) for n in seed_notes()} | {_key(n["path"].stem) for n in seed_notes()}
    if a.pool_report:
        pool = dryrun.load_pool(a.pool_report)
        pool._label = str(a.pool_report)
    else:
        pool = Pool.from_db()
        pool._label = "db"
    todo = []
    for r in rows:
        p = store.db().papers.find_one({"_id": r["paper_id"]}, {"note_version": 1, "title": 1})
        if p.get("note_version") == "v2":
            continue
        elif len(_key(p["title"])) >= 12 and _key(p["title"]) in seeds:
            print(f"skip (handwritten) #{r['rank']} {r['title'][:70]}")
        else:
            todo.append(r)
    print(f"pool {len(pool.tags)} tags; generating {len(todo)} notes", flush=True)
    fails, t0 = [], time.time()
    for k, r in enumerate(todo, 1):
        t = time.time()
        if (store.db().papers.find_one({"_id": r["paper_id"]}, {"note_version": 1}) or {}).get("note_version") == "v2":
            print(f"[{k}/{len(todo)}] skip #{r['rank']} (v2 已存在)", flush=True)
            continue
        try:
            out = v2.make(r["paper_id"], pool, ("http://10.8.22.92:1234/v1", "unsloth/qwen3.5-4b"))
            print(f"[{k}/{len(todo)}] OK #{r['rank']} {time.time() - t:.0f}s -> {out}", flush=True)
        except Exception as e:  # noqa: BLE001
            fails.append((r["rank"], r["paper_id"], str(e)[:200]))
            print(f"[{k}/{len(todo)}] FAIL #{r['rank']} {r['paper_id']}: {e}", flush=True)
            traceback.print_exc()
        el = time.time() - t0
        print(f"  elapsed {el / 60:.0f}m, eta {el / k * (len(todo) - k) / 60:.0f}m", flush=True)
    print(f"\nBATCH_DONE ok={len(todo) - len(fails)} fail={len(fails)}")
    for f in fails:
        print("  FAIL", *f)


if __name__ == "__main__":
    main()
