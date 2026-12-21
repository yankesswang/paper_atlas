"""新聞庫：AI Digest 每天 7 分以上的新聞，一篇一份結構化筆記。

資料來源是 horizon 的 summaries/<date>/_news.json，由 digest 的 news_export.py 送進來。
以正規化後的網址當 key：同一篇隔天再出現只更新內容、補收錄日期，不會重複。
每次寫入同時產生 Obsidian 筆記：NEWS_NOTES_DIR/<主題>/<日期>-<標題>.md。

POST /api/news/ingest   {items: [...]}  只收本機呼叫
GET  /api/news          ?q=&topic=&type=&entity=&min_score=&limit=&offset=  清單＋篩選面板計數
GET  /api/news/{nid}    單篇
"""
from __future__ import annotations

import hashlib
import logging
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from pymongo import DESCENDING

from ..config import settings
from ..db import get_db

router = APIRouter(prefix="/api/news", tags=["news"])
log = logging.getLogger(__name__)

# 與論文庫 pipelines/notes/paper_notes.py 的 FOLDERS 同一份主題，再加一個非研究類
TOPICS = [
    "Long-Horizon Agent 與自主研究", "Multi-Agent 系統與評估", "Agent Memory 與 Skill Learning",
    "Context 壓縮與推理效率", "Agent 系統架構與工程實踐", "理論與基礎", "模型研究",
    "金融與量化 AI", "產業與應用",
]
TYPES = ["發布", "研究", "教學", "觀點", "商業", "事件", "開源"]
MIN_SCORE = 7.0
LOCAL = {"127.0.0.1", "::1", "localhost"}

_indexed = False


def _col():
    global _indexed
    col = get_db().news
    if not _indexed:
        col.create_index([("first_seen", DESCENDING)])
        col.create_index("topic")
        col.create_index("entities")
        _indexed = True
    return col


# ── 網址正規化：去追蹤參數、www、結尾斜線與錨點 ──
_TRACK = re.compile(r"^(utm_|ref$|ref_src$|source$|fbclid$|gclid$|mc_)")


def canonical_url(url: str) -> str:
    p = urlsplit(url.strip())
    host = p.netloc.lower().removeprefix("www.")
    query = urlencode([(k, v) for k, v in parse_qsl(p.query) if not _TRACK.match(k)])
    path = p.path.rstrip("/") or "/"
    return urlunsplit(((p.scheme or "https").lower(), host, path, query, ""))


def news_id(url: str) -> str:
    return hashlib.sha1(canonical_url(url).encode()).hexdigest()[:16]


# ── 寫入 ──
class Point(BaseModel):
    label: str = ""
    text: str


class Figure(BaseModel):
    src: str
    explain: str = ""
    caption: str = ""
    w: int | None = None
    h: int | None = None


class NewsIn(BaseModel):
    url: str
    title: str = ""
    title_zh: str = ""
    title_en: str = ""
    lead: str = ""
    points: list[Point] = []
    why: str = ""
    background: str = ""
    community: str = ""
    topic: str = ""
    news_type: str = ""
    entities: list[str] = []
    tags: list[str] = []
    score: float | None = None
    section: str = ""
    source: str = ""
    source_type: str = ""
    published: str | None = None
    image: str = ""
    full_zh: str = ""
    merged_sources: list[str] = []
    figures: list[Figure] = []
    digest_date: str = ""


class IngestReq(BaseModel):
    items: list[NewsIn]


def _clean(n: NewsIn) -> dict[str, Any]:
    d = n.model_dump()
    d["topic"] = d["topic"] if d["topic"] in TOPICS else "產業與應用"
    d["news_type"] = d["news_type"] if d["news_type"] in TYPES else ""
    d["entities"] = list(dict.fromkeys(e.strip() for e in d["entities"] if e.strip()))[:6]
    d["title_zh"] = d["title_zh"] or d["title"]
    return d


@router.post("/ingest")
def ingest(body: IngestReq, request: Request) -> dict[str, Any]:
    if (request.client.host if request.client else "") not in LOCAL:
        raise HTTPException(403, "只接受本機寫入")
    col, now = _col(), time.time()
    added = updated = skipped = 0
    for n in body.items:
        if (n.score or 0) < MIN_SCORE or not (n.lead or n.points):
            skipped += 1
            continue
        d = _clean(n)
        nid = news_id(n.url)
        old = col.find_one({"_id": nid}, {"first_seen": 1, "digest_dates": 1, "note_path": 1, "figures": 1})
        dates = sorted(set((old or {}).get("digest_dates", [])) | ({d["digest_date"]} if d["digest_date"] else set()))
        # 沒帶圖時保留舊的圖（圖是 figures.py 後補的，重送摘要不該把它洗掉）
        if not d["figures"] and old and old.get("figures"):
            d["figures"] = old["figures"]
        d.pop("digest_date")
        doc = {**d, "_id": nid, "canonical_url": canonical_url(n.url), "digest_dates": dates,
               "first_seen": (old or {}).get("first_seen", now), "updated": now}
        doc["note_path"] = _write_note(doc, (old or {}).get("note_path"))
        col.replace_one({"_id": nid}, doc, upsert=True)
        updated += bool(old)
        added += not old
    return {"added": added, "updated": updated, "skipped": skipped}


# ── 讀取 ──
_LIST_FIELDS = {"full_zh": 0, "community": 0, "background": 0, "figures": 0}


def _public(doc: dict[str, Any]) -> dict[str, Any]:
    doc = dict(doc)
    doc["id"] = doc.pop("_id")
    return doc


@router.get("")
def list_news(q: str = "", topic: str = "", type: str = "", entity: str = "",
              min_score: float = 0, limit: int = 50, offset: int = 0) -> dict[str, Any]:
    flt: dict[str, Any] = {}
    if topic:
        flt["topic"] = topic
    if type:
        flt["news_type"] = type
    if entity:
        flt["entities"] = entity
    if min_score:
        flt["score"] = {"$gte": min_score}
    if q.strip():
        rx = {"$regex": re.escape(q.strip()), "$options": "i"}
        flt["$or"] = [{"title_zh": rx}, {"title": rx}, {"lead": rx}, {"points.text": rx}, {"entities": rx}]
    col = _col()
    total = col.count_documents(flt)
    rows = col.find(flt, _LIST_FIELDS).sort([("first_seen", DESCENDING), ("score", DESCENDING)]) \
        .skip(max(offset, 0)).limit(min(max(limit, 1), 200))
    # 篩選面板：主題／類型／公司計數（依全部新聞，不受目前篩選影響）
    facets = {
        "topics": {r["_id"]: r["n"] for r in col.aggregate([{"$group": {"_id": "$topic", "n": {"$sum": 1}}}])},
        "types": {r["_id"]: r["n"] for r in col.aggregate([{"$group": {"_id": "$news_type", "n": {"$sum": 1}}}]) if r["_id"]},
        "entities": [{"name": r["_id"], "n": r["n"]} for r in col.aggregate([
            {"$unwind": "$entities"}, {"$group": {"_id": "$entities", "n": {"$sum": 1}}},
            {"$sort": {"n": -1, "_id": 1}}, {"$limit": 30}])],
    }
    return {"total": total, "items": [_public(r) for r in rows], "facets": facets}


@router.get("/{nid}")
def get_news(nid: str) -> dict[str, Any]:
    doc = _col().find_one({"_id": nid})
    if not doc:
        raise HTTPException(404, "找不到這則新聞")
    return _public(doc)


# ── Obsidian 筆記 ──
def _slug(s: str, n: int = 60) -> str:
    s = re.sub(r'[\\/:*?"<>|#\[\]\n\r\t]', " ", s)
    return re.sub(r"\s+", " ", s).strip()[:n].rstrip()


def _yaml(v: Any) -> str:
    if isinstance(v, list):
        return "[" + ", ".join(_yaml(x) for x in v) + "]"
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return str(v)
    return '"' + str(v).replace("\\", "\\\\").replace('"', '\\"') + '"'


def render_note(d: dict[str, Any]) -> str:
    date = (d.get("digest_dates") or [""])[0]
    front = {
        "title": d.get("title_zh") or d.get("title"),
        "title_en": d.get("title_en") if d.get("title_en") not in ("", d.get("title_zh")) else "",
        "url": d.get("url"), "source": d.get("source"), "published": d.get("published") or "",
        "digest_date": date, "score": d.get("score") or 0, "topic": d.get("topic"),
        "type": d.get("news_type") or "", "entities": d.get("entities") or [],
        "tags": ["新聞庫", *[t.lstrip("#").replace(" ", "-") for t in d.get("tags") or []]],
    }
    out = ["---", *(f"{k}: {_yaml(v)}" for k, v in front.items()), "---", "",
           f"# {front['title']}", ""]
    if d.get("lead"):
        out += [f"> [!abstract] 一句話", f"> {d['lead']}", ""]
    if d.get("background"):  # 結論後面、預設收合（「-」＝Obsidian 可收合 callout）
        out += ["> [!info]- 背景", f"> {d['background']}", ""]
    if d.get("points"):
        out += ["## 重點", ""]
        out += [f"- **{p['label']}**：{p['text']}" if p.get("label") else f"- {p['text']}" for p in d["points"]]
        out.append("")
    if d.get("why"):
        out += ["## 為什麼重要", "", d["why"], ""]
    figs = d.get("figures") or []
    if figs:
        out += ["## 重點圖", ""]
        for f in figs:
            out += [f"![]({f['src']})", ""]
            if f.get("explain"):
                out += [f"> {line}" for line in f["explain"].split("\n") if line.strip()] + [""]
    if d.get("community"):
        out += ["## 社群討論", "", d["community"], ""]
    src = f"[{d.get('source') or '原文'}]({d.get('url')})"
    out += ["---", f"來源：{src} · 收錄：{', '.join(d.get('digest_dates') or [])}", ""]
    if d.get("full_zh"):
        out += ["<details><summary>📖 原文全文（繁中）</summary>", "", d["full_zh"].strip(), "", "</details>", ""]
    return "\n".join(out)


def _write_note(d: dict[str, Any], old_path: str | None) -> str:
    """寫 Obsidian 筆記，回傳路徑。主題或標題改了就搬家（刪舊檔）。寫不了只記 log。"""
    root = Path(settings.NEWS_NOTES_DIR).expanduser()
    date = (d.get("digest_dates") or ["undated"])[0]
    path = root / d["topic"] / f"{date} {_slug(d.get('title_zh') or d.get('title') or d['_id'])}.md"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_note(d), encoding="utf-8")
        if old_path and old_path != str(path):
            Path(old_path).unlink(missing_ok=True)
    except OSError as e:
        log.warning("新聞筆記寫入失敗 %s: %s", path, e)
        return old_path or ""
    return str(path)
