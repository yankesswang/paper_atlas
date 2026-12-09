"""API 請求/回應 Pydantic 模型。

檢索結果(sources / results / paper detail)欄位是動態拼裝的 dict(Store 直接回
metadata + score),為保留與舊前端完全一致的欄位,回應體多用 dict[str, Any] /
list[dict],不強制窄化;僅對請求做嚴格 schema。
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


# ── 檢索/問答(POST body,對映舊 do_POST 解析)──
class SearchReq(BaseModel):
    query: str = Field(..., min_length=1)
    confs: list[str] | None = None
    types: list[str] | None = None
    llm_only: bool = False
    topk: int = 10


# AskReq 與 SearchReq 同形
AskReq = SearchReq


# ── 回應(寬鬆:保留 Store 原始欄位)──
class SearchResp(BaseModel):
    results: list[dict[str, Any]]
    route: dict[str, Any]


class AskResp(BaseModel):
    answer: str
    sources: list[dict[str, Any]] = []
    route: str
    keywords: list[str] | None = None
    total: int | None = None
    tree_paths: list[str] | None = None
    concept_names: list[str] | None = None
    mode: str | None = None
