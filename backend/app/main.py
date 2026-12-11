"""Paper Atlas FastAPI 服務。

啟動時(lifespan)建立 LLM provider 與 Store(載入 MongoDB 論文 + embedding),
掛到 app.state.store 供各路由注入。取代舊 rag/server.py 的全域 STORE + 手寫 http.server。

啟動:uvicorn app.main:app --host 0.0.0.0 --port 8777
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .db import ensure_indexes
from .llm import build_provider
from .jobs import JobRunner
from .routers import browse, calendar, graph, knowledge, library, papers, recommend, search, venues
from .store import Store


@asynccontextmanager
async def lifespan(app: FastAPI):
    provider = build_provider(settings)
    ensure_indexes()
    app.state.store = Store(provider)  # 載入論文 + embedding(數秒)
    app.state.jobs = JobRunner(app)    # 會議匯入背景工作
    app.state.jobs.recover()
    yield
    app.state.store = None


app = FastAPI(title="Paper Atlas API", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_list(),
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(search.router)
app.include_router(browse.router)
app.include_router(graph.router)
app.include_router(papers.router)
app.include_router(papers.fig_router)
app.include_router(venues.router)
app.include_router(calendar.router)
app.include_router(library.router)
app.include_router(recommend.router)
app.include_router(knowledge.router)


@app.get("/api/health", tags=["meta"])
def health() -> dict:
    store = getattr(app.state, "store", None)
    return {"ok": store is not None,
            "papers": len(store.meta) if store else 0}
