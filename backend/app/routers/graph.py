"""知識圖層:研究地圖、分類樹、概念整合、爭論邊。"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from ..deps import get_store
from ..store import Store

router = APIRouter(prefix="/api", tags=["graph"])


@router.get("/map")
def research_map(store: Store = Depends(get_store)) -> dict:
    return {"points": store.map_points()}


@router.get("/tree")
def tree(store: Store = Depends(get_store)) -> dict:
    return {"tree": store.tax or []}


@router.get("/node")
def node(id: str = "", store: Store = Depends(get_store)) -> dict:
    return {"papers": store.node_papers(id)}


@router.get("/debates")
def debates(store: Store = Depends(get_store)) -> dict:
    # 領域活躍爭論點:competes/refutes 邊(研究選題金礦)
    deb = [e for e in store.edges if e["type"] in ("competes", "refutes")]
    return {"debates": deb}


@router.get("/concepts")
def concepts(store: Store = Depends(get_store)) -> dict:
    return {"concepts": [
        {k: c[k] for k in ("node_id", "name", "path", "size", "key_insight")}
        for c in sorted(store.concepts.values(), key=lambda x: -x["size"])]}


@router.get("/concept")
def concept(id: str = "", store: Store = Depends(get_store)) -> dict:
    c = store.concepts.get(id)
    if not c:
        raise HTTPException(status_code=404, detail="not found")
    nid = c["node_id"]
    rel = [e for e in store.edges if e["a"] == nid or e["b"] == nid]
    return {**c, "relations": rel,
            "papers_detail": store.node_papers(nid, limit=100)}
