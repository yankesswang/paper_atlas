"""結構化瀏覽:/api/browse、/api/facets、/api/stats(純 metadata,不呼叫 LLM)。"""
from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from ..deps import get_store
from ..store import Store

router = APIRouter(prefix="/api", tags=["browse"])


def _ml(v: str | None) -> list[str] | None:
    """逗號分隔字串 → list(對映舊 do_GET 的 _ml)。"""
    return [x for x in v.split(",") if x] if v else None


@router.get("/facets")
def facets(
    store: Store = Depends(get_store),
    confs: str | None = None,
    types: str | None = None,
    topics: str | None = None,
    subtopics: str | None = None,
    tech_tags: str | None = None,
    benchmarks: str | None = None,
    llm_only: bool = False,
    note_only: bool = False,
    note_status: str = "",
    kw: str = "",
) -> dict:
    """篩選面板;帶入目前篩選條件時,各選項計數會反映「在其他條件下」的篇數。"""
    return store.facets(
        confs=_ml(confs), types=_ml(types), topics=_ml(topics), subtopics=_ml(subtopics),
        tech_tags=_ml(tech_tags), benchmarks=_ml(benchmarks),
        llm_only=llm_only, note_only=note_only, note_status=note_status, kw=kw.strip(),
    )


@router.get("/stats")
def stats(store: Store = Depends(get_store)) -> dict:
    return store.stats()


@router.get("/browse")
def browse(
    store: Store = Depends(get_store),
    confs: str | None = None,
    types: str | None = None,
    topics: str | None = None,
    subtopics: str | None = None,
    tech_tags: str | None = None,
    benchmarks: str | None = None,
    llm_only: bool = False,
    note_only: bool = False,
    note_status: str = "",
    kw: str = "",
    sort: str = "conf",
    offset: int = 0,
    limit: int = Query(40, le=200),
) -> dict:
    return store.browse(
        confs=_ml(confs), types=_ml(types), topics=_ml(topics), subtopics=_ml(subtopics),
        tech_tags=_ml(tech_tags), benchmarks=_ml(benchmarks),
        llm_only=llm_only, note_only=note_only, note_status=note_status,
        kw=kw.strip(), sort=sort, offset=offset, limit=limit,
    )
