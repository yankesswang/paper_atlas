"""共享收藏：收藏論文、閱讀狀態、自訂標籤、分類與閱讀筆記。

以 LIBRARY_OWNER 對應既有收藏資料，存在 MongoDB：
  library_items        {_id: "<user>|<conf>:<id>", user, key, conf, id, title, venue,
                        saved, status, tags[], collections[], note, created, updated}
  library_collections  {_id: uuid, user, name, created}
title / venue 存一份快照，論文日後從庫中移除時收藏仍看得到標題。
"""
from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from pymongo import ASCENDING, DESCENDING

from ..db import get_db
from ..deps import get_store, library_owner
from ..jobs import public
from ..paper_import import parse_source
from ..store import Store

router = APIRouter(prefix="/api/library", tags=["library"])

Status = Literal["todo", "reading", "done"]
MAX_TAGS = 30
_indexed = False


def _cols():
    global _indexed
    db = get_db()
    if not _indexed:
        db.library_items.create_index([("user", ASCENDING), ("updated", DESCENDING)])
        db.library_collections.create_index([("user", ASCENDING), ("created", ASCENDING)])
        _indexed = True
    return db.library_items, db.library_collections


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clean_tag(t: str) -> str:
    return re.sub(r"\s+", " ", t.strip().lstrip("#")).strip()[:32]


def _norm_tags(tags: list[str]) -> list[str]:
    out, seen = [], set()
    for t in tags:
        t = _clean_tag(t)
        if t and t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out[:MAX_TAGS]


def _public(doc: dict, store: Store) -> dict:
    i = store.by_key.get(doc["key"])
    m = store.meta[i] if i is not None else {}
    return {
        "key": doc["key"], "conf": doc["conf"], "id": doc["id"],
        "title": m.get("title") or doc.get("title", ""),
        "title_zh": m.get("title_zh", ""),
        "venue": m.get("venue") or doc.get("venue", ""),
        "type": m.get("type", ""), "topic": m.get("topic", ""),
        "category": m.get("category", ""), "subcategory": m.get("subcategory", ""),
        "insight": m.get("insight", ""),
        "llm_related": m.get("llm_related", ""), "has_note": bool(m.get("note_path")),
        "missing": i is None,
        "saved": doc.get("saved", True),
        "status": doc.get("status", "todo"), "tags": doc.get("tags", []),
        "collections": doc.get("collections", []), "note": doc.get("note", ""),
        "created": doc.get("created"), "updated": doc.get("updated"),
    }


@router.get("")
def library(user: str = Depends(library_owner), store: Store = Depends(get_store)) -> dict:
    items_c, cols_c = _cols()
    docs = list(items_c.find({"user": user}).sort("updated", DESCENDING))
    saved = [d for d in docs if d.get("saved", True)]
    tag_count: dict[str, int] = {}
    col_count: dict[str, int] = {}
    for d in saved:
        for t in d.get("tags", []):
            tag_count[t] = tag_count.get(t, 0) + 1
        for c in d.get("collections", []):
            col_count[c] = col_count.get(c, 0) + 1
    cols = [{"id": c["_id"], "name": c["name"], "count": col_count.get(c["_id"], 0)}
            for c in cols_c.find({"user": user}).sort("created", ASCENDING)]
    return {
        "items": [_public(d, store) for d in saved],
        "read_keys": [d["key"] for d in docs if d.get("saved") is False and d.get("status") == "done"],
        "collections": cols,
        "tags": [{"name": k, "count": v} for k, v in sorted(tag_count.items(), key=lambda kv: (-kv[1], kv[0].lower()))],
    }


# ── 收藏項目 ──
class PaperImportIn(BaseModel):
    url: str = Field(min_length=1, max_length=2048)


@router.get("/import")
def paper_import_status(request: Request, user: str = Depends(library_owner)) -> dict:
    return {"job": public(request.app.state.jobs.latest_paper_import(user))}


@router.post("/import", status_code=202)
def start_paper_import(body: PaperImportIn, request: Request, user: str = Depends(library_owner)) -> dict:
    try:
        source = parse_source(body.url)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    try:
        job = request.app.state.jobs.start_paper_import(source, user)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"job": public(job)}


class ItemIn(BaseModel):
    status: Status | None = None
    tags: list[str] | None = Field(None, max_length=100)
    collections: list[str] | None = Field(None, max_length=100)
    note: str | None = Field(None, max_length=50_000)


@router.put("/item")
def save_item(body: ItemIn, conf: str, id: str, user: str = Depends(library_owner),
              store: Store = Depends(get_store), read_only: bool = False) -> dict:
    """收藏（不存在就建立）並更新給定的欄位；沒給的欄位維持原樣。"""
    items_c, cols_c = _cols()
    key = f"{conf}:{id}"
    i = store.by_key.get(key)
    _id = f"{user}|{key}"
    if i is None and not items_c.find_one({"_id": _id}, {"_id": 1}):
        raise HTTPException(404, "找不到這篇論文。")
    sets: dict = {"updated": now()}
    if read_only:
        sets["status"] = "done"
    else:
        sets["saved"] = True
        if body.status is not None:
            sets["status"] = body.status
        if body.tags is not None:
            sets["tags"] = _norm_tags(body.tags)
        if body.collections is not None:
            mine = {c["_id"] for c in cols_c.find({"user": user, "_id": {"$in": body.collections}}, {"_id": 1})}
            sets["collections"] = [c for c in dict.fromkeys(body.collections) if c in mine]
        if body.note is not None:
            sets["note"] = body.note
    m = store.meta[i] if i is not None else {}
    defaults = {"user": user, "key": key, "conf": conf, "id": id, "created": now(),
                "title": m.get("title", ""), "venue": m.get("venue", ""),
                "saved": False, "status": "todo", "tags": [], "collections": [], "note": ""}
    on_insert = {k: v for k, v in defaults.items() if k not in sets}
    doc = items_c.find_one_and_update(
        {"_id": _id}, {"$set": sets, "$setOnInsert": on_insert}, upsert=True, return_document=True)
    return _public(doc, store)


@router.delete("/item")
def remove_item(conf: str, id: str, user: str = Depends(library_owner)) -> dict:
    items_c, _ = _cols()
    items_c.update_one(
        {"_id": f"{user}|{conf}:{id}", "saved": {"$ne": False}},
        {"$set": {"saved": False}, "$unset": {"tags": "", "collections": "", "note": ""}},
    )
    return {"ok": True}


# ── 分類 ──
class CollectionIn(BaseModel):
    name: str = Field(min_length=1, max_length=40)


def _check_name(cols_c, user: str, name: str, skip: str | None = None) -> str:
    name = re.sub(r"\s+", " ", name).strip()
    if not name:
        raise HTTPException(422, "分類名稱不能是空白。")
    q = {"user": user, "name": {"$regex": f"^{re.escape(name)}$", "$options": "i"}}
    if skip:
        q["_id"] = {"$ne": skip}
    if cols_c.find_one(q):
        raise HTTPException(409, f"已經有叫「{name}」的分類了。")
    return name


def ensure_collection(user: str, name: str) -> str:
    """依名稱取得或建立使用者的收藏分類（不分大小寫），回傳分類 _id。"""
    _, cols_c = _cols()
    clean = re.sub(r"\s+", " ", name).strip()[:40]
    if not clean:
        raise ValueError("分類名稱不能是空白。")
    existing = cols_c.find_one({"user": user, "name": {"$regex": f"^{re.escape(clean)}$", "$options": "i"}}, {"_id": 1})
    if existing:
        return existing["_id"]
    doc = {"_id": uuid.uuid4().hex[:12], "user": user, "name": clean, "created": now()}
    cols_c.insert_one(doc)
    return doc["_id"]


@router.post("/collections")
def create_collection(body: CollectionIn, user: str = Depends(library_owner)) -> dict:
    _, cols_c = _cols()
    name = _check_name(cols_c, user, body.name)
    doc = {"_id": uuid.uuid4().hex[:12], "user": user, "name": name, "created": now()}
    cols_c.insert_one(doc)
    return {"id": doc["_id"], "name": name, "count": 0}


@router.patch("/collections/{cid}")
def rename_collection(cid: str, body: CollectionIn, user: str = Depends(library_owner)) -> dict:
    _, cols_c = _cols()
    name = _check_name(cols_c, user, body.name, skip=cid)
    r = cols_c.update_one({"_id": cid, "user": user}, {"$set": {"name": name}})
    if not r.matched_count:
        raise HTTPException(404, "找不到這個分類。")
    return {"ok": True}


@router.delete("/collections/{cid}")
def delete_collection(cid: str, user: str = Depends(library_owner)) -> dict:
    """刪除分類；裡面的論文仍保留在收藏中，只是不再屬於這個分類。"""
    items_c, cols_c = _cols()
    cols_c.delete_one({"_id": cid, "user": user})
    items_c.update_many({"user": user, "collections": cid}, {"$pull": {"collections": cid}})
    return {"ok": True}


# ── 標籤 ──
class TagRename(BaseModel):
    old: str = Field(min_length=1, max_length=64)
    new: str = Field(min_length=1, max_length=64)


@router.post("/tags/rename")
def rename_tag(body: TagRename, user: str = Depends(library_owner)) -> dict:
    """改名；新名稱已存在時等於合併兩個標籤。"""
    items_c, _ = _cols()
    new = _clean_tag(body.new)
    if not new:
        raise HTTPException(422, "標籤名稱不能是空白。")
    n = 0
    for d in items_c.find({"user": user, "tags": body.old}, {"tags": 1}):
        tags = _norm_tags([new if t == body.old else t for t in d["tags"]])
        items_c.update_one({"_id": d["_id"]}, {"$set": {"tags": tags}})
        n += 1
    return {"ok": True, "items": n}


@router.delete("/tags")
def delete_tag(name: str, user: str = Depends(library_owner)) -> dict:
    items_c, _ = _cols()
    r = items_c.update_many({"user": user, "tags": name}, {"$pull": {"tags": name}})
    return {"ok": True, "items": r.modified_count}
