"""Resumable batch embedding re-indexer into MongoDB ``paper_embeddings``."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from bson.binary import Binary
from pymongo import ReplaceOne

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from rag.db import get_db


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _set_status(db, doc: dict) -> None:
    db.blobs.replace_one({"_id": "embedding_reindex_status"}, {"_id": "embedding_reindex_status", "data": doc}, upsert=True)


def _embed_batch(api: str, model: str, texts: list[str], *, send_task: bool, titles: list[str] | None = None) -> np.ndarray:
    payload: dict = {"model": model, "input": texts}
    if send_task:
        payload["task"] = "document"
        if titles is not None:
            payload["titles"] = titles
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(4):
        try:
            req = Request(f"{api.rstrip('/')}/embeddings", data=data, headers={"Content-Type": "application/json"})
            with urlopen(req, timeout=180) as r:
                res = json.load(r)
            rows = sorted(res["data"], key=lambda x: x["index"])
            arr = np.asarray([row["embedding"] for row in rows], dtype=np.float32)
            arr /= np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-9)
            return arr
        except Exception:  # noqa: BLE001
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--api", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--send-task", action="store_true")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--activate", action="store_true")
    ap.add_argument("--atlas-api", default="http://127.0.0.1:8777")
    args = ap.parse_args()

    db = get_db()
    col = db.paper_embeddings
    col.create_index("profile")

    if args.force:
        col.delete_many({"profile": args.profile})

    papers = list(db.papers.find({}, {"title": 1, "abstract": 1}).sort("seq", 1))
    total = len(papers)
    existing = {d["paper_id"] for d in col.find({"profile": args.profile}, {"paper_id": 1})}
    todo = [p for p in papers if p["_id"] not in existing]
    done = len(existing)
    started_at = _now()
    t0 = time.time()

    _set_status(db, {
        "running": True, "profile": args.profile, "model": args.model,
        "done": done, "total": total, "started_at": started_at,
        "updated_at": started_at, "error": None, "rate": 0.0,
    })

    try:
        bs = max(1, args.batch_size)
        for i in range(0, len(todo), bs):
            batch = todo[i : i + bs]
            titles = [str(p.get("title") or "")[:400] for p in batch]
            if args.send_task:
                texts = [str(p.get("abstract") or p.get("title") or "")[:1800] for p in batch]
                vecs = _embed_batch(args.api, args.model, texts, send_task=True, titles=titles)
            else:
                texts = [f"{p.get('title') or ''}\n{p.get('abstract') or ''}"[:1800] for p in batch]
                vecs = _embed_batch(args.api, args.model, texts, send_task=False)
            ops = [
                ReplaceOne(
                    {"_id": f"{args.profile}:{p['_id']}"},
                    {"_id": f"{args.profile}:{p['_id']}", "profile": args.profile,
                     "model": args.model, "paper_id": p["_id"],
                     "vec": Binary(np.ascontiguousarray(vecs[k], dtype=np.float32).tobytes())},
                    upsert=True,
                )
                for k, p in enumerate(batch)
            ]
            if ops:
                col.bulk_write(ops, ordered=False)
            done += len(batch)
            if (i // bs) % 5 == 0 or done >= total:
                elapsed = max(time.time() - t0, 1e-3)
                rate = (done - len(existing)) / elapsed
                _set_status(db, {
                    "running": True, "profile": args.profile, "model": args.model,
                    "done": done, "total": total, "started_at": started_at,
                    "updated_at": _now(), "error": None, "rate": round(rate, 1),
                })

        # Clear cached 2D projection for this profile so it's recomputed on switch
        db.blobs.delete_one({"_id": f"xy:{args.profile}"})

        if args.activate:
            db.blobs.replace_one(
                {"_id": "embedding_settings"},
                {"_id": "embedding_settings", "data": {"active_id": args.profile}},
                upsert=True,
            )
            try:
                req = Request(
                    f"{args.atlas_api.rstrip('/')}/api/settings/embeddings",
                    data=json.dumps({"active_id": args.profile}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(req, timeout=30) as r:
                    r.read()
            except Exception:  # noqa: BLE001
                pass

        elapsed = max(time.time() - t0, 1e-3)
        rate = (done - len(existing)) / elapsed
        _set_status(db, {
            "running": False, "profile": args.profile, "model": args.model,
            "done": done, "total": total, "started_at": started_at,
            "finished_at": _now(), "updated_at": _now(), "error": None,
            "rate": round(rate, 1),
        })
        print(f"done: {done}/{total} ({rate:.1f} papers/s)")
    except Exception as exc:  # noqa: BLE001
        _set_status(db, {
            "running": False, "profile": args.profile, "model": args.model,
            "done": done, "total": total, "started_at": started_at,
            "finished_at": _now(), "updated_at": _now(), "error": str(exc)[:400],
        })
        raise


if __name__ == "__main__":
    main()
