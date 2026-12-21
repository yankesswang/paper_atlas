"""Private conversation history. Each completed turn is a separate MongoDB document."""
from datetime import datetime, timezone
from hashlib import sha256
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Path, Request
from pydantic import BaseModel, Field
from pymongo.errors import DuplicateKeyError

from ..db import get_db

router = APIRouter(prefix="/api/conversations", tags=["conversations"])
ChatId = Annotated[str, Path(pattern=r"^[a-zA-Z0-9_-]{8,100}$")]


def owner(x_chat_key: str = Header(pattern=r"^[0-9a-f]{64}$")) -> str:
    return sha256(x_chat_key.encode()).hexdigest()


def ensure_indexes():
    col = get_db().chat_turns
    col.create_index([("owner", 1), ("chat", 1), ("position", 1)], unique=True)


def save_turn(user: str, chat: str, position: int, turn: dict, replace: str | None = None):
    col = get_db().chat_turns
    key = dict(owner=user, chat=chat, position=position)
    doc = dict(**key, updated=datetime.now(timezone.utc), turn=turn)
    if replace:
        if not col.replace_one({**key, "turn.id": replace}, doc).matched_count:
            raise HTTPException(409, "這輪已被修改，請重新開啟對話")
        return
    if position and not col.find_one({**key, "position": position - 1}, {"_id": 1}):
        raise HTTPException(409, "找不到上一輪，請重新開啟對話")
    try:
        col.insert_one(doc)
    except DuplicateKeyError:
        if not col.find_one({**key, "turn.id": turn["id"]}, {"_id": 1}):
            raise HTTPException(409, "其他分頁已更新對話，請重新開啟")


@router.get("")
def conversations(request: Request, user: str = Depends(owner)):
    chats = list(get_db().chat_turns.aggregate([
        {"$match": {"owner": user}},
        {"$sort": {"chat": 1, "position": 1}},
        {"$group": {"_id": "$chat", "title": {"$first": "$turn.query"},
                    "note": {"$first": "$turn.note"}, "latest": {"$last": "$turn.query"}, "count": {"$sum": 1},
                    "updated": {"$max": "$updated"}}},
        {"$sort": {"updated": -1, "_id": 1}},
        {"$project": {"_id": 0, "id": "$_id", "title": 1, "note": 1, "latest": 1, "count": 1, "updated": 1}},
    ], allowDiskUse=True))
    store = getattr(request.app.state, "store", None)
    if store is not None:
        for c in chats:
            note = c.get("note")
            if not isinstance(note, dict):
                continue
            i = store.by_key.get(f"{note.get('conf')}:{note.get('id')}")
            if i is not None:
                m = store.meta[i]
                note.update(title=m.get("title", ""), title_zh=m.get("title_zh", ""), venue=m.get("venue", ""))
    return chats


@router.get("/{chat}")
def read_chat(chat: ChatId, user: str = Depends(owner)):
    rows = get_db().chat_turns.find({"owner": user, "chat": chat}, {"turn": 1}).sort("position", 1)
    turns = [row["turn"] for row in rows]
    if not turns:
        raise HTTPException(404, "找不到對話")
    return turns


class LegacyTurn(BaseModel):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,100}$")
    query: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    sources: list[dict] = []
    figures: list[dict] = []
    route: str | None = None
    model: str | None = None
    total: int | None = None
    keywords: list[str] | None = None
    edges_used: int | None = None
    topics_used: list[str] | None = None
    embed_warning: str | None = None


@router.put("/{chat}/import")
def import_chat(chat: ChatId, turns: list[LegacyTurn], user: str = Depends(owner)):
    for i, turn in enumerate(turns):
        save_turn(user, chat, i, dict(**turn.model_dump(exclude_none=True), streaming=False, error="", status=""))
    return {"count": len(turns)}


@router.delete("/{chat}")
def delete_chat(chat: ChatId, user: str = Depends(owner)):
    result = get_db().chat_turns.delete_many({"owner": user, "chat": chat})
    return {"deleted": result.deleted_count}
