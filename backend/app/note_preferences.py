"""Versioned note preferences, kept separate from pipeline prompts."""
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import HTTPException
from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError

from .db import get_db

DEFAULT_RULES = [
    {"id": "display-math", "title": "公式獨立呈現", "text": "主要計算式獨立成行，解釋另起段落；文中變數保留行內。", "enabled": True},
    {"id": "natural-prose", "title": "自然說明", "text": "不強制每點使用「白話說就是／為什麼」；保留有用的解釋與設計理由。", "enabled": True},
    {"id": "step-hierarchy", "title": "步驟與理由有層級", "text": "流程步驟的標題獨立一行，做法放下方；設計理由以次要引文呈現，避免懸空句與過大留白。", "enabled": True},
    {"id": "preserve-evidence", "title": "保留內容依據", "text": "修改時保留無關段落、數據、公式、圖片、引用及 YAML；補充整合到相關段落，不把整段問答附到文末。不杜撰數據與論斷。", "enabled": True},
    {"id": "backup-first", "title": "修改前備份", "text": "在問答明確要求修改筆記時直接執行並儲存；寫入前備份原版，成功後回報差異，一般提問不改檔。", "enabled": True},
]


def now():
    return datetime.now(timezone.utc).isoformat()


def collection():
    return get_db().note_preferences


def read_preferences():
    doc = collection().find_one({"_id": "current"})
    if not doc:
        initial = {"_id": "current", "revision": 1, "rules": DEFAULT_RULES, "notes": "",
                   "updated": now(), "history": [{"id": uuid4().hex, "revision": 1, "at": now(),
                   "reason": "收錄本次對話已確認的筆記偏好", "before": None,
                   "after": {"rules": DEFAULT_RULES, "notes": ""}}]}
        try:
            collection().insert_one(initial)
            doc = initial
        except DuplicateKeyError:
            doc = collection().find_one({"_id": "current"})
    return {key: value for key, value in doc.items() if key != "_id"}


def update_preferences(revision, rules, notes, reason):
    old = read_preferences()
    if old["revision"] != revision:
        raise HTTPException(409, "偏好已在其他分頁更新，請重新載入後再儲存。")
    after = {"rules": rules, "notes": notes}
    before = {"rules": old["rules"], "notes": old["notes"]}
    if before == after:
        return old
    at = now()
    entry = {"id": uuid4().hex, "revision": revision + 1, "at": at,
             "reason": reason, "before": before, "after": after}
    doc = collection().find_one_and_update({"_id": "current", "revision": revision}, {
        "$set": {**after, "updated": at}, "$inc": {"revision": 1}, "$push": {"history": entry},
    }, return_document=ReturnDocument.AFTER)
    if doc is None:
        raise HTTPException(409, "偏好已更新，請重新載入後再儲存。")
    return {key: value for key, value in doc.items() if key != "_id"}
