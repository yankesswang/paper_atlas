"""產品指標：前端送來的操作事件，以及競品分析裡驗證門檻要用的彙總。

  POST /api/events          記一筆事件（名稱、少量數值屬性、瀏覽階段 id）
  GET  /api/events/summary  最近 N 天各事件次數，以及「比較」漏斗與耗時中位數
"""
from __future__ import annotations

import statistics
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from ..db import get_db

router = APIRouter(prefix="/api/events", tags=["events"])

# 比較漏斗：從問答帶入 → 看到就緒狀態 → 開始比較 → 比較完成
FUNNEL = ["compare_open", "fusion_start", "fusion_done"]


class EventIn(BaseModel):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{1,40}$")
    props: dict[str, str | int | float | bool | None] = Field(default_factory=dict)
    session: str = Field(default="anon", pattern=r"^[A-Za-z0-9_-]{1,40}$")


@router.post("", status_code=204)
def record(ev: EventIn) -> None:
    props = {str(k)[:40]: (v[:200] if isinstance(v, str) else v) for k, v in list(ev.props.items())[:12]}
    get_db().events.insert_one({"name": ev.name, "props": props, "session": ev.session,
                                "at": datetime.now(timezone.utc)})


def summarize(events: list[dict]) -> dict:
    counts: dict[str, int] = {}
    by_session: dict[str, dict[str, datetime]] = {}
    for e in sorted(events, key=lambda e: e["at"]):
        counts[e["name"]] = counts.get(e["name"], 0) + 1
        if e["name"] in FUNNEL:
            by_session.setdefault(e["session"], {}).setdefault(e["name"], e["at"])  # 每個階段只取第一次
    funnel = [{"step": s, "sessions": sum(1 for v in by_session.values() if s in v)} for s in FUNNEL]
    waits = [(v["fusion_done"] - v["compare_open"]).total_seconds() / 60 for v in by_session.values()
             if "compare_open" in v and "fusion_done" in v and v["fusion_done"] >= v["compare_open"]]
    return {"counts": dict(sorted(counts.items(), key=lambda kv: -kv[1])), "funnel": funnel,
            "median_minutes_to_result": round(statistics.median(waits), 1) if waits else None,
            "completed_sessions": len(waits)}


@router.get("/summary")
def summary(days: int = Query(30, ge=1, le=365)) -> dict:
    since = datetime.now(timezone.utc) - timedelta(days=days)
    events = list(get_db().events.find({"at": {"$gte": since}}, {"_id": 0, "name": 1, "session": 1, "at": 1}))
    return {"days": days, "total": len(events), **summarize(events)}
