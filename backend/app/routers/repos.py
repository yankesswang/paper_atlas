"""Repo 解析：GitHub repo → DeepWiki 深度解析（運作流程、架構圖、關鍵檔案）。

POST   /api/repos                 {repo, refresh?}  開始（或重新）解析，背景執行
GET    /api/repos                 已解析清單
GET    /api/repos/candidates      既有 GitHub 筆記中的 repo（標示是否已解析）
GET    /api/repos/{owner}/{name}  單一 repo 結果（前端輪詢進度）
DELETE /api/repos/{owner}/{name}
POST   /api/repos/{owner}/{name}/resolve  {texts}  文中的路徑片段 → repo 內實際檔案
GET    /api/repos/{owner}/{name}/file?path=     檔案內容（只限 repo 檔案清單內的檔案）
"""
from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
from pymongo import DESCENDING

from .. import repo_atlas as ra
from .. import repo_files as rf
from .. import repo_lesson
from ..config import settings
from ..db import get_db

router = APIRouter(prefix="/api/repos", tags=["repos"])
log = logging.getLogger(__name__)

_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="repo-atlas")
_inflight: set[str] = set()
_lock = threading.Lock()
_indexed = False
ACTIVE = ("queued", "running")


def _col():
    global _indexed
    col = get_db().repo_atlas
    if not _indexed:
        col.create_index([("updated", DESCENDING)])
        _indexed = True
    return col


def _public(doc: dict[str, Any]) -> dict[str, Any]:
    doc = dict(doc)
    doc.pop("_id", None)
    # 服務重啟後，資料庫裡殘留的 running 狀態已沒有執行緒在跑
    if doc.get("status") in ACTIVE and ra.repo_key(doc.get("repo", "")) not in _inflight:
        doc["status"] = "error"
        doc["error"] = doc.get("error") or "解析在服務重啟時中斷，請重新解析。"
    return doc


def _summary(doc: dict[str, Any]) -> dict[str, Any]:
    d = _public(doc)
    meta = d.get("meta") or {}
    return {
        "repo": d.get("repo"),
        "status": d.get("status"),
        "description": meta.get("description", ""),
        "stars": meta.get("stars"),
        "language": meta.get("language", ""),
        "sections": len(d.get("sections") or []),
        "progress": d.get("progress"),
        "updated": d.get("updated"),
        "error": d.get("error", ""),
    }


def _local_chat(llm):
    """DeepWiki 沒索引時的本地 LLM；回傳 None 代表停用備案。"""
    if llm is None or not settings.REPO_FALLBACK:
        return None
    model = settings.REPO_FALLBACK_MODEL.strip() or None

    def chat(system: str, user: str) -> str:
        # 使用者在頁面上等結果：比照 X 長文工作台用 realtime，避免排在背景批次後面
        return llm.chat(system, user, max_tokens=5000, model=model, timeout_seconds=900, temperature=0.2,
                        sla_class="realtime", priority=10)
    return chat


def _generate_lesson(doc, llm):
    chat = _local_chat(llm)
    if chat is None:
        def chat(system, user):
            # Ask DeepWiki about the repo it indexed, without forwarding local notes.
            raw = ra._mcp_call("ask_wiki_question", {"repoName": doc["repo"], "question": system})
            return ra.split_answer(raw)[0]
    return repo_lesson.generate(doc, chat)


def _run(key: str, repo: str, llm=None, lesson_only=False) -> None:
    col = _col()

    def save(update: dict[str, Any]) -> None:
        col.update_one({"_id": key}, {"$set": {**update, "updated": ra.now()}})

    try:
        save({"status": "running"})
        if not lesson_only:
            ra.analyze(
                repo, save, token=settings.GITHUB_TOKEN,
                local_chat=_local_chat(llm),
                local_budget=settings.REPO_FALLBACK_CONTEXT_CHARS,
                local_workers=settings.REPO_FALLBACK_WORKERS,
                local_model=settings.REPO_FALLBACK_MODEL.strip() or settings.CHAT_MODEL,
            )
        save({"lesson_status": "running"})
        try:
            lesson = _generate_lesson(col.find_one({"_id": key}), llm)
            save({"lesson": lesson, "lesson_status": "done"})
        except Exception:
            log.exception("repo lesson %s failed", repo)
            # A lesson can be retried separately, without losing the notes.
            save({"lesson_status": "error"})
        save({"status": "done", "error": ""})
    except ra.RepoAtlasError as e:
        save({"status": "error", "error": str(e)})
    except Exception as e:  # noqa: BLE001
        log.exception("repo atlas %s failed", repo)
        save({"status": "error", "error": f"未預期錯誤：{e}"})
    finally:
        with _lock:
            _inflight.discard(key)


class AnalyzeReq(BaseModel):
    repo: str = Field(..., min_length=3, max_length=300)
    refresh: bool = False


@router.post("")
def start(body: AnalyzeReq, request: Request) -> dict[str, Any]:
    try:
        repo = ra.parse_repo(body.repo)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    key = ra.repo_key(repo)
    col = _col()
    with _lock:
        existing = col.find_one({"_id": key})
        if key in _inflight:
            return _public(existing) if existing else {"repo": repo, "status": "queued"}
        if existing and existing.get("status") == "done" and not body.refresh:
            return _public(existing)
        ts = ra.now()
        doc = {
            "repo": (existing or {}).get("repo") or repo,
            "status": "queued", "error": "",
            "progress": {"done": 0, "total": len(ra.QUESTIONS)},
            "engine": None, "lesson_status": "pending",
            "updated": ts,
        }
        # 重新解析時保留舊段落，跑完才覆蓋，失敗時仍看得到上一版
        col.update_one({"_id": key}, {"$set": doc, "$setOnInsert": {"created": ts}}, upsert=True)
        _inflight.add(key)
    store = getattr(request.app.state, "store", None)
    _pool.submit(_run, key, doc["repo"], getattr(store, "llm", None))
    return _public(col.find_one({"_id": key}) or doc)


@router.get("")
def list_repos() -> dict[str, Any]:
    items = [_summary(d) for d in _col().find({}, {"toc": 0}).sort("updated", DESCENDING).limit(500)]
    return {"items": items}


@router.get("/candidates")
def candidates() -> dict[str, Any]:
    items = ra.note_candidates(Path(settings.REPO_NOTES_DIR).expanduser())
    status = {d["_id"]: d.get("status") for d in _col().find({}, {"status": 1})}
    for it in items:
        it["status"] = status.get(ra.repo_key(it["repo"]))
    return {"items": items}


def _key(owner: str, name: str) -> str:
    try:
        return ra.repo_key(ra.parse_repo(f"{owner}/{name}"))
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/{owner}/{name}")
def get_repo(owner: str, name: str) -> dict[str, Any]:
    doc = _col().find_one({"_id": _key(owner, name)})
    if not doc:
        raise HTTPException(404, "尚未解析這個 repo")
    return _public(doc)


@router.get("/{owner}/{name}/papers")
def repo_papers(owner: str, name: str) -> dict[str, Any]:
    """論文對照程式碼：論文庫中 code_url 指向這個 repo 的論文。"""
    import re

    key = _key(owner, name)
    pat = re.compile(rf"github\.com/{re.escape(key)}(?:\.git)?/?(?:[#?].*)?$", re.I)
    rows = get_db().papers.find({"code_url": {"$regex": re.escape(key.split("/")[1]), "$options": "i"}},
                                {"conf": 1, "id": 1, "title": 1, "title_zh": 1, "venue": 1, "code_url": 1, "note_path": 1})
    items = [{"conf": d["conf"], "id": str(d["id"]), "title": d.get("title", ""), "title_zh": d.get("title_zh") or "",
              "venue": d.get("venue") or "", "has_note": bool(d.get("note_path"))}
             for d in rows if pat.search(str(d.get("code_url") or "").strip())]
    return {"items": items[:20]}


@router.post("/{owner}/{name}/lesson")
def lesson_only(owner: str, name: str, request: Request):
    key = _key(owner, name)
    col = _col()
    with _lock:
        doc = col.find_one({"_id": key})
        if not doc or not doc.get("sections"):
            raise HTTPException(404, "尚無可用的解析筆記")
        if key in _inflight:
            return _public(doc)
        col.update_one({"_id": key}, {"$set": {"status": "queued", "lesson_status": "running"}})
        _inflight.add(key)
    llm = getattr(getattr(request.app.state, "store", None), "llm", None)
    _pool.submit(_run, key, doc["repo"], llm, True)
    return _public(col.find_one({"_id": key}))


@router.delete("/{owner}/{name}")
def delete_repo(owner: str, name: str) -> dict[str, Any]:
    key = _key(owner, name)
    if key in _inflight:
        raise HTTPException(409, "解析進行中，完成後才能刪除")
    res = _col().delete_one({"_id": key})
    _tree_col().delete_one({"_id": key})
    with _tree_lock:
        _trees.pop(key, None)
    return {"deleted": res.deleted_count}


# ── 點檔名看原始碼 ──

TREE_TTL = 24 * 3600


def _tree_col():
    return get_db().repo_trees
_trees: dict[str, tuple[float, rf.TreeIndex, str]] = {}
_tree_lock = threading.Lock()


def _tree(key: str) -> tuple[rf.TreeIndex, str, str]:
    """回傳（檔案索引, ref, repo 正式名稱）；先用記憶體，其次 MongoDB，最後才打 GitHub API。"""
    import time

    doc = _col().find_one({"_id": key}, {"repo": 1, "meta": 1})
    if not doc:
        raise HTTPException(404, "尚未解析這個 repo")
    repo = doc.get("repo") or key
    ref = (doc.get("meta") or {}).get("default_branch") or "HEAD"
    now = time.time()
    with _tree_lock:
        hit = _trees.get(key)
        if hit and now - hit[0] < TREE_TTL and hit[2] == ref:
            return hit[1], ref, repo
    trees = _tree_col()
    cached = trees.find_one({"_id": key})
    if cached and cached.get("ref") == ref and now - cached.get("fetched", 0) < TREE_TTL:
        data = cached
    else:
        try:
            data = rf.fetch_tree(repo, ref, settings.GITHUB_TOKEN)
        except rf.RepoFileError as e:
            raise HTTPException(e.status, str(e)) from e
        data = {**data, "fetched": now}
        trees.update_one({"_id": key}, {"$set": data}, upsert=True)
    idx = rf.TreeIndex(data.get("paths") or [], data.get("dirs") or [])
    with _tree_lock:
        _trees[key] = (now, idx, ref)
    return idx, ref, repo


class ResolveReq(BaseModel):
    texts: list[str] = Field(default_factory=list, max_length=600)


@router.post("/{owner}/{name}/resolve")
def resolve_paths(owner: str, name: str, body: ResolveReq) -> dict[str, Any]:
    idx, ref, repo = _tree(_key(owner, name))
    items: dict[str, Any] = {}
    for t in dict.fromkeys(body.texts):
        r = idx.resolve(t[:400])
        if r:
            items[t] = r
    return {"repo": repo, "ref": ref, "items": items}


@router.get("/{owner}/{name}/file")
def get_file(owner: str, name: str, path: str) -> dict[str, Any]:
    idx, ref, repo = _tree(_key(owner, name))
    if path not in idx.set:  # 只允許清單內的檔案，避免被拿來代抓任意網址
        raise HTTPException(404, f"repo 內沒有這個檔案：{path}")
    try:
        return rf.fetch_file(repo, ref, path)
    except rf.RepoFileError as e:
        raise HTTPException(e.status, str(e)) from e
