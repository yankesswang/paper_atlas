"""Paper Atlas FastAPI 服務。

啟動時(lifespan)建立 LLM provider 與 Store(載入 MongoDB 論文 + embedding),
掛到 app.state.store 供各路由注入。取代舊 rag/server.py 的全域 STORE + 手寫 http.server。

啟動:uvicorn app.main:app --host 0.0.0.0 --port 8777
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress

from . import digest_library

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .db import ensure_indexes, get_db
from .llm import build_provider
from .jobs import REPO, JobRunner
from .routers import browse, calendar, conversations, events, graph, knowledge, library, news, note_edit, papers, recommend, repos, search, settings as settings_router, venues, writing
from .runner_lock import runner_lock
from .store import Store


@asynccontextmanager
async def lifespan(app: FastAPI):
    with runner_lock(get_db(), REPO) as lock_fd:
        provider = build_provider(settings)
        ensure_indexes()
        conversations.ensure_indexes()
        app.state.store = Store(provider)  # 載入論文 + embedding(數秒)
        settings_router.apply_saved_embedding(app.state.store)
        runner = JobRunner(app, lock_fd=lock_fd)
        app.state.jobs = runner
        runner.recover()
        digest_task = asyncio.create_task(digest_library.watch(app.state.store))
        try:
            yield
        finally:
            digest_task.cancel()
            with suppress(asyncio.CancelledError):
                await digest_task
            runner.shutdown()
            app.state.store = None


app = FastAPI(title="Paper Atlas API", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_list(),
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(search.router)
app.include_router(conversations.router)
app.include_router(browse.router)
app.include_router(graph.router)
app.include_router(papers.router)
app.include_router(note_edit.router)
app.include_router(papers.fig_router)
app.include_router(venues.router)
app.include_router(calendar.router)
app.include_router(library.router)
app.include_router(recommend.router)
app.include_router(knowledge.router)
app.include_router(writing.router)
app.include_router(events.router)
try:
    from .routers import x_articles
except ModuleNotFoundError as exc:
    if exc.name != "arthur_x_article":
        raise
    import logging
    logging.getLogger(__name__).warning("未安裝 arthur_x_article，略過 X Articles")
else:
    app.include_router(x_articles.router)
app.include_router(repos.router)
app.include_router(news.router)
app.include_router(settings_router.router)


@app.get("/api/health", tags=["meta"])
def health() -> dict:
    store = getattr(app.state, "store", None)
    return {"ok": store is not None,
            "papers": len(store.meta) if store else 0}
