#!/usr/bin/env python
"""合併會議中的重複論文，保留原本的行序。

預設乾跑。停下會寫入論文庫的服務與管線後，再加 --apply。
中斷時用相同設定重新執行 --apply，沿用已保存的遷移計畫。
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from datetime import datetime
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
from pathlib import Path

import numpy as np
from bson import BSON, json_util
from bson.binary import Binary
from pymongo import ReplaceOne, UpdateOne

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.store import resolve_note  # noqa: E402
from paper_atlas.paper_dedupe import group_duplicates, merge_into, title_key  # noqa: E402
from rag import db  # noqa: E402

NOTE_FIELDS = ("note_path", "note_version", "note_generator", "title_zh", "title_zh_src")


def plan(docs: list[dict]) -> tuple[dict[str, str], dict[str, dict]]:
    """→ (被刪 _id → 保留 _id, 保留 _id → 合併後要 $set 的欄位)。docs 依 seq 排序。"""
    remap: dict[str, str] = {}
    sets: dict[str, dict] = {}
    for g in group_duplicates(docs):
        members = [docs[i] for i in g]
        keep = dict(members[0])
        # 筆記整組搬:優先檔案真的存在的,其次有填路徑的;中文標題跟著筆記走(筆記標題=中文標題)
        src = (next((m for m in members if (path := resolve_note(m.get("note_path") or "")) and path.is_file()), None)
               or next((m for m in members if m.get("note_path")), members[0]))
        for f in NOTE_FIELDS:
            if src.get(f):
                keep[f] = src[f]
        for m in members[1:]:
            merge_into(keep, m)
            remap[m["_id"]] = keep["_id"]
        changed = {k: v for k, v in keep.items() if k not in ("_id", "seq") and members[0].get(k) != v}
        changed["title_key"] = title_key(keep["conf"], keep["title"])
        sets[keep["_id"]] = changed
    return remap, sets



def plan_references(database, remap):
    changes = {}
    if not remap:
        return changes

    for name in ("paper_edges", "claims", "tag_candidates", "tag_assignments", "library_items"):
        col = database[name]
        sources = {"$in": list(remap)}
        field = "key" if name == "library_items" else "paper_id"
        query = ({"$or": [{"source_paper_id": sources}, {"target_paper_id": sources}]}
                 if name == "paper_edges" else {field: sources})
        planned = changes[name] = {}
        for doc in col.find(query).sort("_id", 1):
            old_id = doc["_id"]
            planned[old_id] = None
            if name == "paper_edges":
                source, target = doc["source_paper_id"], doc["target_paper_id"]
                new_source, new_target = remap.get(source, source), remap.get(target, target)
                if new_source == new_target:
                    continue
                prefix = f"{source}|{target}|"
                if not old_id.startswith(prefix):
                    raise ValueError(f"Unknown paper edge ID format: {old_id}")
                new_id = f"{new_source}|{new_target}|{old_id[len(prefix):]}"
                changed = {**doc, "_id": new_id, "source_paper_id": new_source, "target_paper_id": new_target}
            elif name == "library_items":
                keep = remap[doc["key"]]
                conf, pid = keep.split(":", 1)
                new_id = f"{doc['user']}|{keep}"
                changed = {**doc, "_id": new_id, "key": keep, "conf": conf, "id": pid}
            else:
                paper = doc["paper_id"]
                keep = remap[paper]
                prefix = f"{paper}|" if old_id.startswith(f"{paper}|") else f"paper:{paper}|"
                if not old_id.startswith(prefix):
                    raise ValueError(f"Unknown {name} ID format: {old_id}")
                new_id = prefix.replace(paper, keep, 1) + old_id[len(prefix):]
                changed = {**doc, "_id": new_id, "paper_id": keep}
                if doc.get("source_id") == paper:
                    changed["source_id"] = keep
                if name == "tag_candidates":
                    changed["conf"] = keep.split(":", 1)[0]

            current = planned.get(new_id) or col.find_one({"_id": new_id})
            if current and name == "library_items":
                changed = {**current}
                for key in ("tags", "collections"):
                    changed[key] = list(dict.fromkeys((current.get(key) or []) + (doc.get(key) or [])))
                changed["note"] = "\n\n".join(x for x in (current.get("note"), doc.get("note")) if x)
            elif current and name in ("paper_edges", "tag_assignments"):
                if (current.get("confidence") or 0) >= (changed.get("confidence") or 0):
                    continue
            elif current:
                continue
            planned[new_id] = changed

    for name, field in (("topics", "papers"), ("concept_pages", "source_ids")):
        changes[name] = {
            doc["_id"]: {**doc, field: list(dict.fromkeys(remap.get(pid, pid) for pid in doc[field]))}
            for doc in database[name].find({field: {"$in": list(remap)}})
        }
    return changes


def plan_blobs(database, docs, remap):
    if not remap:
        return {}

    def remap_list(values, mapping):
        return list(dict.fromkeys(mapping.get(value, value) for value in values))

    positions = {paper["_id"]: index for index, paper in enumerate(docs)}
    kept = [paper for paper in positions if paper not in remap]
    new_pos = {paper: index for index, paper in enumerate(kept)}
    old_to_new = {index: new_pos[remap.get(paper, paper)] for paper, index in positions.items()}
    bare_counts = Counter(str(paper["id"]) for paper in docs)
    bare_ids = {}
    for old, keep in remap.items():
        _, bare = old.split(":", 1)
        if bare_counts[bare] == 1:
            bare_ids[bare] = keep.split(":", 1)[1]

    def remap_tree(node):
        if node.get("papers"):
            node["papers"] = list(dict.fromkeys(old_to_new[index] for index in node["papers"]
                                               if index in old_to_new))
        for child in node.get("children", []):
            remap_tree(child)

    changes = {}
    position_blobs = {"taxonomy", "xy"}
    has_unique_order = len({paper.get("seq") for paper in docs}) == len(docs)
    for blob in database.blobs.find({"_id": {"$in": ["manual_tags", "concepts", "taxonomy", "xy"]}}):
        name = blob["_id"]
        if name in position_blobs and not has_unique_order:
            raise ValueError("Duplicate paper seq values make taxonomy and map positions ambiguous")
        if name == "manual_tags":
            blob["data"] = {tag: remap_list(papers, remap) for tag, papers in blob["data"].items()}
        elif name == "concepts":
            for concept in blob["data"].get("concepts", []):
                concept["papers"] = remap_list([str(pid) for pid in concept.get("papers", [])], bare_ids)
        elif name == "taxonomy":
            for node in blob["data"]["tree"]:
                remap_tree(node)
        else:
            xy = np.frombuffer(blob["bin"], dtype=blob["dtype"]).reshape(blob["shape"])
            if len(xy) != len(docs):
                continue
            xy = xy[[positions[paper] for paper in kept]]
            blob.update(bin=Binary(xy.tobytes()), shape=list(xy.shape))
        changes[name] = blob
    return changes


def build_plan(database):
    docs = list(database.papers.find({}, {"emb": 0}).sort("seq", 1))
    remap, fields = plan(docs)
    changes = plan_references(database, remap)
    changes["blobs"] = plan_blobs(database, docs, remap)
    for doc in docs:
        key = doc["_id"]
        if key in remap:
            fields[key] = None
        elif key not in fields:
            value = title_key(doc["conf"], doc["title"])
            if value != doc.get("title_key"):
                fields[key] = {"title_key": value}
    changes["papers"] = fields
    return {name: items for name, items in changes.items() if items}


def apply_plan(database, changes):
    db.ensure_indexes(database)
    for name, items in changes.items():
        writes = []
        for key, doc in items.items():
            if doc is not None:
                if name == "papers":
                    writes.append(UpdateOne({"_id": key}, {"$set": doc}))
                else:
                    writes.append(ReplaceOne({"_id": key}, doc, upsert=True))
        for start in range(0, len(writes), 1000):
            database[name].bulk_write(writes[start:start + 1000], ordered=True)

    # Remapped references must exist before originals are removed. Delete papers last.
    for name, items in changes.items():
        ids = [key for key, doc in items.items() if doc is None]
        for start in range(0, len(ids), 1000):
            database[name].delete_many({"_id": {"$in": ids[start:start + 1000]}})


def sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path: Path, content) -> None:
    pending = path.with_suffix(".tmp")
    with pending.open("w", encoding="utf-8") as output:
        output.write(json_util.dumps(content, json_options=json_util.CANONICAL_JSON_OPTIONS))
        output.flush()
        os.fsync(output.fileno())
    pending.replace(path)
    sync_directory(path.parent)


def run_migration(database, backup_dir: Path, *, apply: bool):
    fingerprint = sha256(f"{db.MONGO_URI}\n{database.name}".encode()).hexdigest()
    journal = backup_dir / f"dedupe-{fingerprint}.pending.json"
    if not apply:
        if journal.exists():
            print("An interrupted migration is pending. Re-run with --apply to resume it.")
        else:
            changes = build_plan(database)
            for name, items in changes.items():
                deleted = sum(doc is None for doc in items.values())
                print(f"{name}: {len(items) - deleted} writes, {deleted} deletions")
            print("dry run; pass --apply to write")
        return

    backup_dir.mkdir(parents=True, exist_ok=True)
    with journal.with_suffix(".lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        if journal.exists():
            print("Resuming the saved migration plan.")
            changes = json_util.loads(journal.read_text(encoding="utf-8"))
        else:
            changes = build_plan(database)
            # Validate the whole plan and save originals before making any MongoDB changes.
            for items in changes.values():
                for key, doc in items.items():
                    BSON.encode({"_id": key, "data": doc})
            backup = backup_dir / f"dedupe-{fingerprint[:12]}-{datetime.now():%Y%m%d-%H%M%S-%f}"
            backup.mkdir()
            for name, items in changes.items():
                keys = list(items)
                originals = [
                    doc
                    for start in range(0, len(keys), 1000)
                    for doc in database[name].find({"_id": {"$in": keys[start:start + 1000]}})
                ]
                write_json(backup / f"{name}.json", originals)
            write_json(journal, changes)
            print(f"backup → {backup}")

        apply_plan(database, changes)
        journal.unlink()
        sync_directory(journal.parent)
    print("Deduplication complete. Restart the backend to reload its index.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    run_migration(db.get_db(), ROOT / ".backup", apply=args.apply)


if __name__ == "__main__":
    main()
