"""檢索與問答:/api/search(hybrid)、/api/ask(路由後作答)。

端點用同步 def:Store 檢索為 CPU-bound numpy + 阻塞式 LLM HTTP,Starlette 會把
sync 端點丟進 threadpool,不阻塞事件迴圈,同時保留原本逐請求的執行語意。
"""
from __future__ import annotations

from fastapi import APIRouter, Depends

from ..deps import get_store
from ..models import AskReq, AskResp, SearchReq, SearchResp
from ..store import Store

router = APIRouter(prefix="/api", tags=["search"])


@router.post("/search", response_model=SearchResp)
def search(req: SearchReq, store: Store = Depends(get_store)) -> SearchResp:
    r = store.route(req.query)
    hits = store.hybrid(
        r["query_en"], r.get("keywords") or [],
        req.confs or r["confs"] or None,
        req.types or r["types"] or None,
        req.llm_only or bool(r["llm_only"]), req.topk,
        raw_query=req.query,
    )
    return SearchResp(results=hits, route=r)


@router.post("/ask", response_model=AskResp)
def ask(req: AskReq, store: Store = Depends(get_store)) -> AskResp:
    result = store.ask(
        req.query,
        confs=req.confs or None,
        types=req.types or None,
        llm_only=req.llm_only,
        topk=req.topk,
    )
    return AskResp(**result)
