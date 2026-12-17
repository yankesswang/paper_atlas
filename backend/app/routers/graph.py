"""知識圖層:研究地圖、分類樹、概念整合、爭論邊。"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from ..db import get_db
from ..deps import get_store
from ..store import Store, category_of

router = APIRouter(prefix="/api", tags=["graph"])


@router.get("/map")
def research_map(store: Store = Depends(get_store)) -> dict:
    return {"points": store.map_points()}


@router.get("/tree")
def tree() -> dict:
    """統一兩層分類樹(論文 category → subcategory),附即時筆記覆蓋數。"""
    db = get_db()
    cats: dict[str, dict] = {}
    venue_cnt: dict[str, int] = {}
    total = 0
    total_notes = 0
    for p in db.papers.find({}, {"category": 1, "subcategory": 1, "venue": 1, "note_path": 1}):
        total += 1
        has_note = bool(p.get("note_path"))
        if has_note:
            total_notes += 1
        v = p.get("venue") or ""
        if v:
            venue_cnt[v] = venue_cnt.get(v, 0) + 1
        cat = category_of(p) or "其他"
        sub = p.get("subcategory") or "其他 / 綜合"
        cnode = cats.setdefault(cat, {"count": 0, "note_count": 0, "subs": {}})
        cnode["count"] += 1
        if has_note:
            cnode["note_count"] += 1
        snode = cnode["subs"].setdefault(sub, {"count": 0, "note_count": 0})
        snode["count"] += 1
        if has_note:
            snode["note_count"] += 1

    out = []
    for cat, cdata in sorted(cats.items(), key=lambda x: (x[0] == "其他", -x[1]["count"], x[0])):
        children = [
            {
                "id": f"sub:{cat}::{sub}",
                "name": sub,
                "kind": "subcategory",
                "category": cat,
                "subcategory": sub,
                "count": sdata["count"],
                "note_count": sdata["note_count"],
            }
            for sub, sdata in sorted(cdata["subs"].items(), key=lambda x: (x[0] == "其他 / 綜合", -x[1]["count"], x[0]))
        ]
        out.append({
            "id": f"cat:{cat}",
            "name": cat,
            "kind": "category",
            "category": cat,
            "count": cdata["count"],
            "note_count": cdata["note_count"],
            "children": children,
        })
    venues = [v for v, _ in sorted(venue_cnt.items(), key=lambda x: -x[1])]
    return {"tree": out, "venues": venues, "total": total, "total_notes": total_notes}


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
