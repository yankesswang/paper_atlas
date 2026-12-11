"""一次性遷移:rag/data/ 檔案儲存 → MongoDB(paper_pipeline)。

匯入:
  meta.jsonl + emb.npy → papers(每篇一 doc,_id="conf:id",seq=行序,emb=float32 bytes)
  taxonomy.json        → blobs._id="taxonomy"
  concepts.json        → blobs._id="concepts"
  manual_tags.json     → blobs._id="manual_tags"
  xy.npy               → blobs._id="xy"(投影快取,長度不符會被 server 自動重算)

用法:
  python3 archive/maintenance/migrate_to_mongo.py           # papers 已有資料時拒絕執行
  python3 archive/maintenance/migrate_to_mongo.py --drop    # 先清空 papers/blobs 再匯入

原檔案不動(留作備份),遷移後可自行歸檔 rag/data/。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[2]
DATA = HERE / "rag/data"
sys.path.insert(0, str(HERE))
from rag import db  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drop", action="store_true", help="先清空 papers/blobs 再匯入")
    ap.add_argument("--batch", type=int, default=1000)
    args = ap.parse_args()

    d = db.get_db()
    existing = db.papers_count()
    if existing and not args.drop:
        sys.exit(f"papers 已有 {existing} 筆,重新匯入請加 --drop")
    if args.drop:
        d.papers.drop()
        d.blobs.drop()
        print("dropped papers + blobs")

    # papers:meta.jsonl 行序 = seq,與 emb.npy 對齊
    meta_path = DATA / "meta.jsonl"
    emb_path = DATA / "emb.npy"
    if not meta_path.exists() or not emb_path.exists():
        sys.exit("meta.jsonl / emb.npy 不存在,無可遷移")
    meta = [json.loads(l) for l in meta_path.open()]
    emb = np.load(emb_path)
    if len(meta) != len(emb):
        sys.exit(f"meta({len(meta)}) 與 emb({len(emb)}) 行數不一致,先修復再遷移")

    t0 = time.time()
    for i in range(0, len(meta), args.batch):
        db.upsert_papers(meta[i:i + args.batch], emb[i:i + args.batch], start_seq=i)
        print(f"  papers {min(i + args.batch, len(meta))}/{len(meta)}", flush=True)
    db.ensure_indexes()
    print(f"papers: {db.papers_count()} docs ({time.time() - t0:.0f}s)")

    # blobs
    for name, fname in [("taxonomy", "taxonomy.json"), ("concepts", "concepts.json"),
                        ("manual_tags", "manual_tags.json")]:
        p = DATA / fname
        if p.exists():
            db.save_blob(name, json.loads(p.read_text()))
            print(f"blob {name}: <- {fname}")
        else:
            print(f"blob {name}: {fname} 不存在,略過")
    xy_p = DATA / "xy.npy"
    if xy_p.exists():
        db.save_array("xy", np.load(xy_p))
        print("blob xy: <- xy.npy")

    # 驗證:行序與向量往返一致
    docs, vecs = db.load_meta(with_emb=True)
    assert len(docs) == len(meta), f"count mismatch {len(docs)} != {len(meta)}"
    assert vecs.shape == emb.shape, f"emb shape mismatch {vecs.shape} != {emb.shape}"
    assert all(docs[i]["id"] == meta[i]["id"] and docs[i]["conf"] == meta[i]["conf"]
               for i in (0, len(meta) // 2, len(meta) - 1)), "seq 順序錯亂"
    assert np.allclose(vecs[0], emb[0]) and np.allclose(vecs[-1], emb[-1]), "向量不一致"
    tax = db.load_blob("taxonomy")
    con = db.load_blob("concepts")
    print(f"驗證 OK:{len(docs)} papers, emb {vecs.shape}, "
          f"taxonomy tree={'有' if tax else '無'}, "
          f"concepts={len((con or {}).get('concepts', []))} / "
          f"edges={len((con or {}).get('edges', []))}")


if __name__ == "__main__":
    main()
