"""論文詳情 + 筆記內嵌圖檔服務。"""
from __future__ import annotations

import re

from pathlib import Path
from urllib.parse import unquote

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ..deps import get_store
from .. import paper_text
from ..gcc import note_models
from ..jobs import public
from ..store import NOTE_ROOTS, Store

router = APIRouter(tags=["papers"])

_FIG_CACHE: dict[str, Path] = {}  # 檔名 → 實際路徑(rglob 結果快取)
_FIG_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
              ".gif": "image/gif", ".webp": "image/webp"}


@router.get("/api/paper")
def paper(conf: str = "", id: str = "", store: Store = Depends(get_store)) -> dict:
    d = store.paper_detail(conf, id)
    if not d:
        raise HTTPException(status_code=404, detail="not found")
    return d


@router.get("/api/paper/note/models")
def available_note_models() -> dict:
    try:
        return note_models()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(502, "無法取得 GCC 模型清單，請稍後重試。") from exc


class NoteModelsIn(BaseModel):
    chat: str | None = None
    vision: str | None = None


def resolve_note_models(body: NoteModelsIn) -> dict[str, str]:
    catalog = available_note_models()
    chat = body.chat if body.chat is not None else catalog["defaults"]["chat"]
    vision = body.vision if body.vision is not None else catalog["defaults"]["vision"]
    if chat not in {m["id"] for m in catalog["chat"]} or vision not in {m["id"] for m in catalog["vision"]}:
        raise HTTPException(409, "所選模型目前無法使用，請更新模型清單。")
    return {"chat": chat, "vision": vision}


@router.get("/api/paper/note")
def note_status(conf: str, id: str, request: Request) -> dict:
    return {"job": public(request.app.state.jobs.latest_note(conf, id))}


@router.post("/api/paper/note", status_code=202)
def start_note(conf: str, id: str, body: NoteModelsIn, request: Request,
               store: Store = Depends(get_store)) -> dict:
    idx = store.by_key.get(f"{conf}:{id}")
    if idx is None or "," in f"{conf}:{id}":
        raise HTTPException(404, "找不到這篇論文。")
    models = resolve_note_models(body)
    try:
        job = request.app.state.jobs.start_note(conf, id, store.meta[idx]["title"], **models)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"job": public(job)}


fig_router = APIRouter(tags=["papers"])


@fig_router.get("/figs/{name}")
def fig(name: str) -> FileResponse:
    """筆記內嵌圖檔:依檔名在論文筆記樹(專案 notes/ 與 vault)的 figs/ 下找(結果快取,basename 防穿越)。"""
    name = Path(unquote(name)).name  # 取 basename,防路徑穿越
    p = _FIG_CACHE.get(name)
    if p is None or not p.exists():
        p = next((q for root in NOTE_ROOTS if root.exists() for q in root.rglob(f"figs/{name}")), None)
        if p:
            _FIG_CACHE[name] = p
    if p is None or p.suffix.lower() not in _FIG_TYPES:
        raise HTTPException(status_code=404, detail="not found")
    return FileResponse(p, media_type=_FIG_TYPES[p.suffix.lower()],
                        headers={"Cache-Control": "no-cache"})


# ── 原文 PDF:ACL Anthology 官方 PDF,抓一次快取在本機──
_PDF_DIR = Path(__file__).resolve().parents[2] / "cache" / "pdf"
_ANTH_ID = re.compile(r"^\d{4}\.[a-z0-9-]+\.\d+$|^[A-Z]\d{2}-\d{4}$")


@fig_router.get("/api/pdf/{conf}/{pid}")
def paper_pdf(conf: str, pid: str) -> FileResponse:
    if not _ANTH_ID.match(pid):
        raise HTTPException(status_code=404, detail="no PDF source for this paper")
    _PDF_DIR.mkdir(parents=True, exist_ok=True)
    fp = _PDF_DIR / f"{pid}.pdf"
    if not fp.exists():
        import urllib.request
        req = urllib.request.Request(f"https://aclanthology.org/{pid}.pdf", headers={"User-Agent": "paper-atlas/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=502, detail=f"fetch failed: {e}") from e
        if not data.startswith(b"%PDF"):
            raise HTTPException(status_code=404, detail="PDF not available")
        tmp = fp.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(fp)
    return FileResponse(fp, media_type="application/pdf",
                        headers={"Content-Disposition": f'inline; filename="{pid}.pdf"',
                                 "Cache-Control": "private, max-age=86400"})

@fig_router.get("/api/original/{key}.pdf")
def indexed_pdf(key: str) -> FileResponse:
    if not re.fullmatch(r"[a-f0-9]{64}", key):
        raise HTTPException(404, "無效的原文識別碼")
    path = paper_text.ROOT / key / "source.pdf"
    if not path.is_file():
        raise HTTPException(404, "原文快取已不存在，請重新查詢")
    return FileResponse(path, media_type="application/pdf", headers={
        "Content-Disposition": "inline", "Cache-Control": "private, max-age=86400",
        "X-Content-Type-Options": "nosniff",
    })
