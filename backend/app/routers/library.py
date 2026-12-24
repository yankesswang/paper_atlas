"""共享收藏：收藏論文、閱讀狀態、自訂標籤、分類與閱讀筆記。

以 LIBRARY_OWNER 對應既有收藏資料，存在 MongoDB：
  library_items        {_id: "<user>|<conf>:<id>", user, key, conf, id, title, venue,
                        saved, status, tags[], collections[], note, created, updated}
  library_collections  {_id: uuid, user, name, created}
title / venue 存一份快照，論文日後從庫中移除時收藏仍看得到標題。
"""
from __future__ import annotations

import json
from pathlib import Path
import re
from urllib.parse import urlencode, urlsplit
from urllib.request import Request as HTTPRequest, urlopen
import uuid
from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from pymongo import ASCENDING, DESCENDING

from ..db import get_db
from .. import digest_library
from fastapi.responses import FileResponse, Response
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
        "llm_related": m.get("llm_related", ""), "has_note": bool(m.get("note_path") or doc.get("digest_note")),
        "digest_cover": doc.get("digest_cover", ""),
        "digest_url": doc.get("digest_url", ""), "digest_kind": doc.get("digest_kind", ""), "digest_note": bool(doc.get("digest_note")),
        "missing": i is None and not doc.get("digest_note"),
        "saved": doc.get("saved", True),
        "status": doc.get("status", "todo"), "tags": doc.get("tags", []),
        "collections": doc.get("collections", []), "note": doc.get("note", ""),
        "created": doc.get("created"), "updated": doc.get("updated"),
    }


@router.get("")
def library(user: str = Depends(library_owner), store: Store = Depends(get_store)) -> dict:
    items_c, cols_c = _cols()
    docs = list(items_c.find({"user": user}, {"digest_body": 0}).sort("updated", DESCENDING))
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
@router.get("/digest")
def digest_note(key: str, user: str = Depends(library_owner)) -> dict:
    items, _ = _cols()
    doc = items.find_one({"_id": f"{user}|{key}", "saved": True, "digest_note": True})
    if not doc:
        raise HTTPException(404, "找不到這篇 AI Digest 筆記。")
    url = doc["digest_url"]
    src = digest_library.original(url)
    images = []
    for image in src.get('figures', []):
        link = image['src']
        if image.get('file'):
            link = "/api/library/digest/image?" + urlencode(dict(key=key, name=image['file']))
        images.append(dict(src=link, caption=image.get('caption', '')))
    return {"body": doc["digest_body"], "url": url, "original": src.get("text", ""),
            "figures": images, "day": digest_library.digest_day(url) if url else ""}


@router.get("/digest/image")
def digest_image(key: str, name: str, user: str = Depends(library_owner)):
    items, _ = _cols()
    doc = items.find_one({"_id": f"{user}|{key}", "saved": True, "digest_note": True})
    if not doc or not re.fullmatch(r"[^/\\]+\.(?:png|gif|webp|jpe?g|avif|svg|bmp|pdf)", name, re.I):
        raise HTTPException(404)
    headers = {"Cache-Control": "private, max-age=86400", "X-Content-Type-Options": "nosniff",
               "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; sandbox"}
    src = digest_library.original(doc['digest_url'])
    if any(i.get("file") == name for i in src.get("figures", [])):
        for base in (digest_library.DATA, digest_library.MIRROR):
            path = digest_library.asset(base, "note_sources/images", name)
            if path:
                return FileResponse(path, headers=headers)
    refs = re.findall(r"!\[\[([^\]|#]+)(?:[#|][^\]]*)?\]\]", doc["digest_body"])
    if name not in {Path(ref.strip()).name for ref in refs}:
        raise HTTPException(404)
    path = digest_library.asset(digest_library.MIRROR, "attachments", name)
    if path:
        return FileResponse(path, headers=headers)
    try:
        with urlopen("http://127.0.0.1:1700/api/note/asset?" + urlencode({"name": name}), timeout=12) as res:
            mime = res.headers.get_content_type()
            if mime.startswith("image/"):
                return Response(res.read(), media_type=mime, headers=headers)
    except OSError:
        pass
    raise HTTPException(404, "找不到筆記附件")


class PaperImportIn(BaseModel):
    url: str = Field(min_length=1, max_length=2048)


def _digest_job(url: str, user: str, submit: bool) -> dict:
    url = url.strip()
    try:
        parsed = urlsplit(url)
        valid = (parsed.scheme in ("http", "https") and parsed.hostname and "." in parsed.hostname
                 and not parsed.username and not parsed.password and not re.search(r"[\s,]", url))
    except ValueError:
        valid = False
    if not valid:
        raise HTTPException(422, "請輸入一個完整的公開網頁網址。")
    # Only call the local queue. The supplied URL is data, never the API host.
    endpoint = "http://127.0.0.1:1700/api/notes/"
    try:
        req = (HTTPRequest(endpoint + "submit", data=json.dumps({"urls": url}).encode(),
                           headers={"Content-Type": "application/json"}) if submit else
               HTTPRequest(endpoint + "status?" + urlencode({"u": url})))
        with urlopen(req, timeout=12) as response:
            data = json.load(response)
        job = data["results"][0] if submit else data[url]
        result = {k: job.get(k) for k in ("status", "title", "kind", "error")}
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise HTTPException(503, "無法連線至筆記生成服務，請稍後重試。") from exc
    if result["status"] == "done" and result["kind"] != "paper":
        items, _ = _cols()
        doc = items.find_one({"user": user, "digest_url": job.get("url") or url, "digest_note": True},
                             {"key": 1, "saved": 1})
        if doc and doc.get("saved"):
            result["key"] = doc["key"]
        elif doc:
            result["status"] = "removed"
        else:
            result["status"] = "syncing"
    return result


@router.post("/digest/import")
def submit_digest_note(body: PaperImportIn, user: str = Depends(library_owner)) -> dict:
    return _digest_job(body.url, user, True)


@router.get("/digest/import")
def digest_progress(url: str, user: str = Depends(library_owner)) -> dict:
    return _digest_job(url, user, False)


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
