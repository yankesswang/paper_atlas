"""系統設定 API：Embedding 模型管理、建置索引與熱切換。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.request import urlopen

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, model_validator

from ..config import settings
from ..db import get_db, load_blob, save_blob
from ..deps import get_store
from ..store import Store
from .. import note_preferences
from . import note_edit
import json
import re

REPO = Path(__file__).resolve().parents[3]
REINDEX_SCRIPT = REPO / "scripts" / "reindex_embeddings.py"
REINDEX_LOG = REPO / "logs" / "embedding_reindex.log"

router = APIRouter(prefix="/api/settings", tags=["settings"])


class NoteRule(BaseModel):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    title: str = Field(min_length=1, max_length=120)
    text: str = Field(min_length=1, max_length=4000)
    enabled: bool = True


class NotePreferencesIn(BaseModel):
    revision: int = Field(ge=1)
    rules: list[NoteRule] = Field(max_length=60)
    notes: str = Field(default="", max_length=12000)
    reason: str = Field(min_length=1, max_length=1000)

    @model_validator(mode="after")
    def unique_rules(self):
        if len({rule.id for rule in self.rules}) != len(self.rules):
            raise ValueError("偏好 ID 不可重複")
        if not self.reason.strip() or any(not r.title.strip() or not r.text.strip() for r in self.rules):
            raise ValueError("偏好與修改原因不可為空白")
        return self


@router.get("/note-preferences", dependencies=[Depends(note_edit.authorize)])
@router.post("/note-preferences/read", dependencies=[Depends(note_edit.authorize)])
def get_note_preferences():
    return {**note_preferences.read_preferences(), "pipeline_applied": False}


@router.put("/note-preferences", dependencies=[Depends(note_edit.authorize)])
def put_note_preferences(body: NotePreferencesIn):
    return {**note_preferences.update_preferences(body.revision, [r.model_dump() for r in body.rules],
                                                 body.notes, body.reason), "pipeline_applied": False}


@router.get("/note-preferences/changes", dependencies=[Depends(note_edit.authorize)])
@router.post("/note-preferences/changes", dependencies=[Depends(note_edit.authorize)])
def note_changes(offset: int = Query(0, ge=0), limit: int = Query(20, ge=1, le=100)):
    paths = sorted(note_edit.BACKUPS.glob("*/*.md.json"), key=lambda p: p.name, reverse=True)
    items = []
    for path in paths[offset:offset + limit]:
        try:
            event = json.loads(path.read_text(encoding="utf-8"))
            items.append({k: v for k, v in event.items() if k != "diff"})
        except (OSError, ValueError):
            continue
    return {"items": items, "total": len(paths), "offset": offset}


@router.get("/note-preferences/changes/{change_id}", dependencies=[Depends(note_edit.authorize)])
@router.post("/note-preferences/changes/{change_id}", dependencies=[Depends(note_edit.authorize)])
def note_change(change_id: str):
    if not re.fullmatch(r"[0-9a-f]{64}:\d{8}T\d{6}\.\d{6}Z\.md", change_id):
        raise HTTPException(404, "找不到改動紀錄")
    folder, version = change_id.split(":")
    path = note_edit.BACKUPS / folder / (version + ".json")
    if not path.is_file():
        raise HTTPException(404, "找不到改動紀錄")
    return json.loads(path.read_text(encoding="utf-8"))

_PROC_LOCK = threading.Lock()
_REINDEX_PROC: subprocess.Popen | None = None


def embedding_profiles() -> list[dict[str, Any]]:
    nomic_api = (settings.EMB_API_BASE or settings.LLM_API_BASE).rstrip("/")
    gemma_api = os.environ.get("EMBED_GEMMA_API", "http://127.0.0.1:8778/v1").rstrip("/")
    return [
        {
            "id": "embeddinggemma-2",
            "label": "EmbeddingGemma 2",
            "model": "google/embeddinggemma-2",
            "api": gemma_api,
            "dim": 768,
            "send_task": True,
            "batch_size": 32,
            "note": "本機 RTX 4090（bf16，閒置 2 分鐘自動釋放 VRAM）；支援中英雙語與 query/document 非對稱編碼。",
        },
        {
            "id": "nomic-v1.5",
            "label": "Nomic Embed Text v1.5（舊索引）",
            "model": "text-embedding-nomic-embed-text-v1.5",
            "api": nomic_api,
            "dim": 768,
            "send_task": False,
            "batch_size": 64,
            "note": "原本的內建向量索引（直接存於 papers.emb），可隨時切回。",
        },
        {
            "id": "bge-m3",
            "label": "BGE-M3",
            "model": "text-embedding-bge-m3-embeddings",
            "api": nomic_api,
            "dim": 1024,
            "send_task": False,
            "batch_size": 32,
            "note": "多語言 1024 維 dense 向量（透過區網 LM Studio 提供）。",
        },
        {
            "id": "qwen3-embed-0.6b",
            "label": "Qwen3 Embedding 0.6B",
            "model": "text-embedding-qwen3-embedding-0.6b",
            "api": nomic_api,
            "dim": 1024,
            "send_task": False,
            "batch_size": 32,
            "note": "Qwen3 1024 維多語言向量（透過區網 LM Studio 提供）。",
        },
    ]


def profile_by_id(pid: str) -> dict[str, Any] | None:
    return next((p for p in embedding_profiles() if p["id"] == pid), None)


def _served_models(api: str) -> set[str] | None:
    """端點 /models 實際列出的模型 ID；連不上回傳 None。"""
    try:
        with urlopen(f"{api.rstrip('/')}/models", timeout=1.5) as r:
            rows = json.load(r).get("data") or []
        return {str(row.get("id")) for row in rows if isinstance(row, dict)}
    except Exception:  # noqa: BLE001
        return None


def _is_proc_running() -> bool:
    global _REINDEX_PROC
    with _PROC_LOCK:
        if _REINDEX_PROC is None:
            return False
        if _REINDEX_PROC.poll() is None:
            return True
        _REINDEX_PROC = None
        return False


def apply_saved_embedding(store: Store) -> None:
    saved = load_blob("embedding_settings") or {}
    active_id = saved.get("active_id")
    if not active_id or active_id == store.emb_profile:
        return
    prof = profile_by_id(active_id)
    if not prof:
        return
    try:
        store.switch_embedding(prof["id"], prof["api"], prof["model"], send_task=prof["send_task"])
        print(f"switched embedding to saved profile: {prof['id']} ({prof['model']})")
    except Exception as exc:  # noqa: BLE001
        print(f"warning: could not load saved embedding {active_id}: {exc}; staying on {store.emb_profile}")


def _build_status(store: Store) -> dict[str, Any]:
    db = get_db()
    total_papers = len(store.meta)
    profiles = []
    served_cache: dict[str, set[str] | None] = {}
    for p in embedding_profiles():
        api = p["api"]
        if api not in served_cache:
            served_cache[api] = _served_models(api)
        online = p["model"] in (served_cache[api] or ())
        # 只列端點真的有提供的模型；目前使用中的即使離線也保留，才看得到狀態。
        if not online and store.emb_profile != p["id"]:
            continue
        if p["id"] == "nomic-v1.5":
            indexed = total_papers
        else:
            indexed = db.paper_embeddings.count_documents({"profile": p["id"]})
        profiles.append({
            "id": p["id"],
            "label": p["label"],
            "model": p["model"],
            "api": p["api"],
            "dim": p["dim"],
            "note": p["note"],
            "indexed": indexed,
            "total": total_papers,
            "ready": indexed >= total_papers and total_papers > 0,
            "online": online,
            "active": store.emb_profile == p["id"],
        })

    reindex = load_blob("embedding_reindex_status") or {"running": False}
    if reindex.get("running") and not _is_proc_running():
        # Check if an externally started reindex updated within the last 60s
        upd = reindex.get("updated_at") or ""
        fresh = False
        if upd:
            try:
                dt = datetime.fromisoformat(upd.replace("Z", "+00:00"))
                fresh = (datetime.now(timezone.utc) - dt).total_seconds() < 60
            except ValueError:
                pass
        if not fresh:
            reindex = {**reindex, "running": False}

    return {
        "active_id": store.emb_profile,
        "total_papers": total_papers,
        "profiles": profiles,
        "reindex": reindex,
    }


@router.get("/embeddings")
def get_embedding_settings(store: Store = Depends(get_store)) -> dict[str, Any]:
    return _build_status(store)


class SwitchEmbeddingIn(BaseModel):
    active_id: str


@router.post("/embeddings")
def set_embedding_settings(req: SwitchEmbeddingIn, store: Store = Depends(get_store)) -> dict[str, Any]:
    prof = profile_by_id(req.active_id)
    if not prof:
        raise HTTPException(404, f"未知的 embedding 模型：{req.active_id}")
    if store.emb_profile != prof["id"]:
        try:
            store.switch_embedding(prof["id"], prof["api"], prof["model"], send_task=prof["send_task"])
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
    save_blob("embedding_settings", {"active_id": prof["id"]})
    return _build_status(store)


class ReindexIn(BaseModel):
    profile_id: str
    force: bool = False
    activate_on_done: bool = True


@router.post("/embeddings/reindex")
def start_reindex(req: ReindexIn, store: Store = Depends(get_store)) -> dict[str, Any]:
    global _REINDEX_PROC
    prof = profile_by_id(req.profile_id)
    if not prof:
        raise HTTPException(404, f"未知的 embedding 模型：{req.profile_id}")
    if prof["id"] == "nomic-v1.5":
        raise HTTPException(400, "nomic-v1.5 為內建舊索引，不需透過此按鈕重建。")
    if prof["model"] not in (_served_models(prof["api"]) or ()):
        raise HTTPException(502, f"Embedding 端點 {prof['api']} 目前沒有提供 {prof['model']}，請先確認服務與模型已啟動。")
    with _PROC_LOCK:
        if _REINDEX_PROC is not None and _REINDEX_PROC.poll() is None:
            raise HTTPException(409, "已有另一個索引建置任務正在執行中，請稍候完成。")
        REINDEX_LOG.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, "-u", str(REINDEX_SCRIPT),
            "--profile", prof["id"],
            "--api", prof["api"],
            "--model", prof["model"],
            "--batch-size", str(prof["batch_size"]),
        ]
        if prof["send_task"]:
            cmd.append("--send-task")
        if req.force:
            cmd.append("--force")
        if req.activate_on_done:
            cmd.append("--activate")
        log_fh = open(REINDEX_LOG, "ab")
        _REINDEX_PROC = subprocess.Popen(cmd, cwd=str(REPO), stdout=log_fh, stderr=subprocess.STDOUT)
    return _build_status(store)
