"""興趣推薦:讀 tagging/reports/interest_<conf>.csv(tagging.interest 產生),
附上即時的筆記狀態(papers.note_path / note_version)。"""
from __future__ import annotations

import csv
from pathlib import Path

from fastapi import APIRouter, HTTPException

from ..db import get_db

router = APIRouter(prefix="/api/recommend", tags=["recommend"])
REPORTS = Path(__file__).resolve().parents[3] / "tagging" / "reports"


@router.get("/confs")
def confs() -> list[dict]:
    out = []
    for f in sorted(REPORTS.glob("interest_*.csv")):
        c = f.stem.removeprefix("interest_")
        p = get_db().papers.find_one({"conf": c}, {"venue": 1}) or {}
        out.append({"conf": c, "venue": p.get("venue") or c, "mtime": f.stat().st_mtime})
    return out


@router.get("")
def recommend(conf: str = "emnlp2026", limit: int = 5000) -> dict:
    f = REPORTS / f"interest_{conf}.csv"
    if not f.exists():
        raise HTTPException(404, f"no interest report for {conf}")
    with f.open() as fh:
        rows = list(csv.DictReader(fh))[:limit]
    ids = [r["paper_id"] for r in rows]
    notes = {p["_id"]: p for p in get_db().papers.find(
        {"_id": {"$in": ids}}, {"note_path": 1, "note_version": 1, "venue": 1, "tech_tags": 1, "title_zh": 1})}
    out = []
    for r in rows:
        p = notes.get(r["paper_id"], {})
        c, _, i = r["paper_id"].partition(":")
        out.append({
            "rank": int(r["rank"]), "paper_id": r["paper_id"], "conf": c, "id": i,
            "venue": p.get("venue") or c, "type": r["type"], "title": r["title"], "title_zh": p.get("title_zh") or "", "score": float(r["score"]),
            "knn": float(r["knn"]), "tagsim": float(r["tagsim"]) if r["tagsim"] else None,
            "nearest_note": r["nearest_note"], "nearest_folder": r["nearest_folder"],
            "matched": [t for t in r["matched_interest_tags"].split("|") if t],
            "tags": [t for t in r["paper_tags"].split("|") if t],
            "tech_tags": p.get("tech_tags") or [],
            "note": "v2" if p.get("note_version") == "v2" else ("v1" if p.get("note_path") else None),
        })
    total = sum(1 for _ in f.open()) - 1
    return {"conf": conf, "total": total, "mtime": f.stat().st_mtime, "items": out}
