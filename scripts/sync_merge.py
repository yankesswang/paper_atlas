#!/usr/bin/env python3
"""雙向同步用的三方合併工具。

diff : 比對 base DB（上次從公司拿到的快照）和 live DB（家裡現況），
       把家裡改過的文件寫成 changeset（gzip 的 BSON 串流，型別不失真）。
apply: 把 changeset 套到目標 DB（公司正式 DB，或家裡剛還原好的 live DB）。

合併規則（以目標 DB 為「公司版本」）：
- 目標文件和 base 一樣 → 公司沒動，直接採用家裡版本（含新增／刪除）。
- 兩邊都改了 → 逐欄位合併：只有一邊改的欄位直接採用；
  兩邊改了同一欄位 → 比文件時間戳（updated_at / updated / modified_at），較新的勝；
  沒有時間戳、無法判斷 → 保留公司版本。
- 家裡刪除、但公司也改過 → 保留公司版本。
- 家裡改過、但公司已刪除 → 以家裡版本重建。
套用是冪等的：同一份 changeset 重複套用不會造成額外變更。
"""
from __future__ import annotations

import argparse
import gzip
import sys
from datetime import datetime, timezone

import bson
from bson.raw_bson import RawBSONDocument
from pymongo import MongoClient

EXCLUDE = {"jobs", "runner_locks"}  # 各機器自己的工作狀態與後端鎖，不同步
TS_FIELDS = ("updated_at", "updated", "modified_at")
_MISSING = object()


def _raw(v) -> bytes:
    return bson.encode({"v": v})


def same(a, b) -> bool:
    if a is _MISSING or b is _MISSING:
        return a is b
    if a is None or b is None:
        return a is b
    return _raw(a) == _raw(b)


def doc_ts(doc) -> datetime | None:
    best = None
    for f in TS_FIELDS:
        v = doc.get(f) if doc else None
        if isinstance(v, str):
            try:
                v = datetime.fromisoformat(v.replace("Z", "+00:00"))
            except ValueError:
                v = None
        if isinstance(v, datetime):
            if v.tzinfo is None:
                v = v.replace(tzinfo=timezone.utc)
            best = v if best is None or v > best else best
    return best


def collections(db) -> list[str]:
    return sorted(c for c in db.list_collection_names()
                  if c not in EXCLUDE and not c.startswith("system."))


def cmd_diff(args) -> int:
    cli = MongoClient(args.uri)
    base, live = cli[args.base_db], cli[args.live_db]
    raw = bson.CodecOptions(document_class=RawBSONDocument)
    now = datetime.now(timezone.utc)
    n = 0
    with gzip.open(args.out, "wb") as fh:
        for c in sorted(set(collections(base)) | set(collections(live))):
            old = {d["_id"]: d for d in base.get_collection(c, codec_options=raw).find()}
            for d in live.get_collection(c, codec_options=raw).find():
                b = old.pop(d["_id"], None)
                if b is not None and b.raw == d.raw:
                    continue
                fh.write(bson.encode({"coll": c, "_id": d["_id"], "detected_at": now,
                                      "base": bson.decode(b.raw) if b is not None else None,
                                      "new": bson.decode(d.raw)}))
                n += 1
            for _id, b in old.items():  # live 裡不見了 → 家裡刪除
                fh.write(bson.encode({"coll": c, "_id": _id, "detected_at": now,
                                      "base": bson.decode(b.raw), "new": None}))
                n += 1
    print(n)
    return 0


def merge(base, new, cur):
    """回傳 (結果文件或 None 表示刪除, 是否有欄位衝突以公司為準)。"""
    if same(cur, base):
        return new, False
    if same(cur, new):
        return cur, False
    if new is None:  # 家裡刪、公司改 → 留公司
        return cur, True
    if cur is None:  # 公司刪、家裡改 → 以家裡重建
        return new, False
    base = base or {}
    tn, tc = doc_ts(new), doc_ts(cur)
    home_newer = tn is not None and tc is not None and tn > tc
    out, conflict = {}, False
    for k in list(cur.keys()) + [k for k in new.keys() if k not in cur]:
        b, n, c = base.get(k, _MISSING), new.get(k, _MISSING), cur.get(k, _MISSING)
        if same(n, b) or same(n, c):
            v = c
        elif same(c, b):
            v = n
        else:
            v = n if home_newer else c
            conflict = conflict or not home_newer
        if v is not _MISSING:
            out[k] = v
    return out, conflict


def cmd_apply(args) -> int:
    db = MongoClient(args.uri)[args.db]
    stats = {"applied": 0, "noop": 0, "kept_target": 0}
    for path in args.files:
        with gzip.open(path, "rb") as fh:
            for e in bson.decode_file_iter(fh):
                col = db[e["coll"]]
                cur = col.find_one({"_id": e["_id"]})
                result, conflict = merge(e["base"], e["new"], cur)
                if conflict:
                    stats["kept_target"] += 1
                if same(result, cur):
                    stats["noop"] += 1
                    continue
                if result is None:
                    col.delete_one({"_id": e["_id"]})
                else:
                    col.replace_one({"_id": e["_id"]}, result, upsert=True)
                stats["applied"] += 1
    print(" ".join(f"{k}={v}" for k, v in stats.items()))
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--uri", default="mongodb://localhost:27017")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("diff")
    d.add_argument("--base-db", required=True)
    d.add_argument("--live-db", required=True)
    d.add_argument("--out", required=True)
    a = sub.add_parser("apply")
    a.add_argument("--db", required=True)
    a.add_argument("files", nargs="+")
    args = p.parse_args()
    return cmd_diff(args) if args.cmd == "diff" else cmd_apply(args)


if __name__ == "__main__":
    sys.exit(main())
