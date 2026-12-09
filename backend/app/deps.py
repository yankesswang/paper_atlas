"""依賴注入:Store 取得與共享收藏設定。"""
from __future__ import annotations

from fastapi import HTTPException, Request

from .config import settings
from .store import Store


def get_store(request: Request) -> Store:
    store = getattr(request.app.state, "store", None)
    if store is None:
        raise HTTPException(status_code=503, detail="store not ready")
    return store


def library_owner() -> str:
    return settings.LIBRARY_OWNER
