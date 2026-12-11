"""會議匯入背景工作。

一次只跑一個匯入工作（管線腳本會寫同一個 MongoDB 與共用 CSV，並行不安全）。
每個步驟是一個子行程，呼叫 Paper Atlas 管線模組;stdout 尾段與步驟狀態
存在 MongoDB jobs collection，前端輪詢顯示進度。

所有步驟本身可 resume(快取 jsonl / 依已入庫筆數續算），所以失敗或中斷後
「續跑」會沿用已完成的步驟，從失敗處接著做。
"""
from __future__ import annotations

import collections
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from urllib.request import Request, urlopen

from .config import settings
from .db import get_db, key_of

REPO = (Path(settings.PIPELINE_ROOT).expanduser() if settings.PIPELINE_ROOT
        else Path(__file__).resolve().parents[2])
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from paper_atlas.ingest import venue_registry  # noqa: E402
from paper_atlas.notes import note_progress  # noqa: E402

PY = settings.PIPELINE_PYTHON or sys.executable
CHAT_API = settings.PIPELINE_CHAT_API.rstrip("/")
CHAT_MODEL = settings.PIPELINE_CHAT_MODEL
EMB_API = (settings.PIPELINE_EMB_API or settings.LLM_API_BASE).rstrip("/")
UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")

STEP_LABELS = {
    "check": "檢查 LLM 服務",
    "download": "下載論文清單",
    "fetch": "抓取論文清單",
    "abstracts": "補抓摘要",
    "classify": "主題分類",
    "build": "建立論文總表",
    "llm_filter": "標記 LLM 相關",
    "index": "建立向量索引",
    "tag": "技術標籤",
    "reload": "更新線上資料",
    "note": "生成深度筆記",
    "paper_import": "收錄論文並生成筆記",
    "fusion_claims": "精讀抽主張與分面",
    "fusion_concepts": "SKOS 概念詞表對齊",
    "fusion_matrix": "建立綜合矩陣與論證關係",
    "fusion_verify": "假說整合、核對與寫入",
}
# 每次都要重跑的步驟（不沿用上次結果）
ALWAYS_RERUN = {"check", "reload"}


class Cancelled(Exception):
    pass


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def plan(entry: dict) -> list[str]:
    head = ["download", "abstracts"] if entry["kind"] == "virtual" else ["fetch"]
    return ["check", *head, "classify", "build", "llm_filter", "index", "tag", "reload"]


def public(doc: dict | None, with_log: bool = False) -> dict | None:
    if not doc:
        return None
    out = {k: v for k, v in doc.items() if k not in ("_id", "log", "import_user", "gcc_submissions")}
    out["id"] = doc["_id"]
    if with_log:
        out["log"] = doc.get("log", [])
    return out


class JobRunner:
    def __init__(self, app):
        self.app = app
        self.col = get_db().jobs
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._note_cancel_file: Path | None = None
        self._cancel = threading.Event()
        self._active_id: str | None = None

    # ── 查詢 ──
    def recover(self) -> None:
        """服務重啟時，把殘留的進行中工作標成中斷（可續跑）。"""
        for d in self.col.find({"status": {"$in": ["queued", "running"]}}):
            steps = [{**s, "status": "failed"} if s["status"] == "running" else s
                     for s in d["steps"]]
            err_msg = (
                "服務重啟，請重新送出論文網址。" if d.get("kind") == "paper_import"
                else "服務重啟，請重新生成筆記。" if d.get("paper")
                else "服務重啟，請重新啟動筆記融合。" if d.get("kind") == "fusion"
                else "服務重啟，工作被中斷。可以從中斷的步驟續跑。"
            )
            self.col.update_one({"_id": d["_id"]}, {"$set": {
                "status": "failed", "steps": steps, "ended": now(),
                "error": err_msg}})

    def get(self, job_id: str) -> dict | None:
        return self.col.find_one({"_id": job_id})

    def active(self) -> dict | None:
        return self.col.find_one({"status": {"$in": ["queued", "running"]}})

    def recent_jobs(self, user: str) -> list[dict]:
        visible = {"$or": [{"kind": {"$ne": "paper_import"}}, {"import_user": user}]}
        return [
            public(doc) for doc in self.col.find(visible, {"log": 0})
            .sort([("created", -1), ("_id", -1)]).limit(40)
        ]

    def latest_by_venue(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for d in self.col.find({"paper": {"$exists": False}, "kind": {"$nin": ["fusion", "paper_import"]}}, {"log": 0}).sort("created", -1):
            out.setdefault(d["venue"], d)
        return out

    def recent_fusions(self, limit: int = 10) -> list[dict]:
        return [
            public(d) for d in self.col.find({"kind": "fusion"}, {"log": 0}).sort("created", -1).limit(limit)
        ]

    def latest_note(self, conf: str, pid: str) -> dict | None:
        return self.col.find_one({"paper": key_of(conf, pid)}, {"log": 0}, sort=[("created", -1)])

    def latest_paper_import(self, user: str) -> dict | None:
        return self.col.find_one({"kind": "paper_import", "import_user": user}, sort=[("created", -1)])

    # ── 控制 ──
    def start(self, key: str, entry: dict, resume: bool = True) -> dict:
        with self._lock:
            cur = self.active()
            if cur:
                raise RuntimeError(f"「{cur['label']}」的工作還在進行，請等它完成後再開始。")
            keys = plan(entry)
            carried: set[str] = set()
            if resume:
                last = self.col.find_one({"venue": key, "paper": {"$exists": False}}, sort=[("created", -1)])
                if last and last["status"] in ("failed", "cancelled"):
                    carried = {s["key"] for s in last["steps"]
                               if s["status"] in ("done", "skipped") and s["key"] not in ALWAYS_RERUN}
            return self._start(key, entry["label"], keys, carried, entry=entry)

    def start_note(self, conf: str, pid: str, title: str, chat: str, vision: str) -> dict:
        from .store import resolve_note

        paper = key_of(conf, pid)
        with self._lock:
            cur = self.active()
            if cur:
                if cur.get("paper") == paper:
                    return cur
                raise RuntimeError(f"「{cur['label']}」的工作還在進行，請等它完成後再開始。")
            record = get_db().papers.find_one({"_id": paper}, {"note_path": 1})
            if record is None:
                raise RuntimeError("找不到這篇論文。")
            note_path = resolve_note(record["note_path"]) if record.get("note_path") else None
            if note_path and note_path.is_file():
                raise RuntimeError("這篇論文已有深度筆記。")
            return self._start(conf, title, ["note"], set(), paper=paper,
                               models={"chat": chat, "vision": vision})

    def start_paper_import(self, source, user: str) -> dict:
        from .paper_import import CONF

        with self._lock:
            cur = self.active()
            if cur:
                if cur.get("import_user") == user and cur.get("source_url") == source.page:
                    return cur
                raise RuntimeError(f"「{cur['label']}」的工作還在進行，請等它完成後再開始。")
            return self._start(CONF, "單篇論文收錄", ["paper_import"], set(),
                               kind="paper_import", import_user=user, source_url=source.page)

    def start_fusion(
        self,
        question: str,
        paper_ids: list[str],
        title: str | None = None,
        model: str | None = None,
        existing_topic_id: str | None = None,
    ) -> dict:
        with self._lock:
            cur = self.active()
            if cur:
                raise RuntimeError(f"「{cur['label']}」的工作還在進行，請等它完成後再開始。")
            label = (title or question).strip()[:60] or "問題導向筆記融合"
            keys = ["fusion_claims", "fusion_concepts", "fusion_matrix", "fusion_verify"]
            return self._start(
                "synthesis",
                label,
                keys,
                set(),
                kind="fusion",
                question=question.strip(),
                paper_ids=paper_ids,
                existing_topic_id=existing_topic_id,
                model=model or settings.NOTE_CHAT_MODEL,
                result_topic_id=None,
            )

    def _start(self, key: str, label: str, keys: list[str], carried: set[str],
               entry: dict | None = None, **fields) -> dict:
        doc = {
            "_id": uuid.uuid4().hex, "venue": key, "label": label,
            "status": "queued", "created": datetime.now(timezone.utc).isoformat(),
            "started": None, "ended": None, "error": "", "resumed": bool(carried),
            "steps": [{"key": k, "label": STEP_LABELS[k],
                       "status": "skipped" if k in carried else "pending",
                       "started": None, "ended": None} for k in keys],
            "log": [], **fields,
        }
        self.col.insert_one(doc)
        self._cancel.clear()
        self._active_id = doc["_id"]
        threading.Thread(target=self._run, args=(doc, entry), daemon=True,
                         name=f"pipeline-{key}").start()
        return doc

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            if self._active_id != job_id:
                return False
            if self._note_cancel_file is not None:
                self._note_cancel_file.touch()
            elif self._proc and self._proc.poll() is None:
                self._proc.terminate()
            self._cancel.set()
            self.col.update_one({"_id": job_id}, {"$set": {"cancel_requested": True}})
            return True

    # ── 執行 ──
    def _run(self, doc: dict, entry: dict | None) -> None:
        jid, key = doc["_id"], doc["venue"]
        log: collections.deque[str] = collections.deque(doc["log"], maxlen=400)
        last_flush = [0.0]

        def flush(force: bool = False) -> None:
            if force or time.time() - last_flush[0] > 1.0:
                self.col.update_one({"_id": jid}, {"$set": {"log": list(log)}})
                last_flush[0] = time.time()

        def emit(line: str) -> None:
            line = line.rstrip()
            if line:
                log.append(f"{datetime.now().strftime('%H:%M:%S')}  {line}")
                flush()

        def set_step(i: int, **kw) -> None:
            self.col.update_one({"_id": jid}, {"$set": {f"steps.{i}.{k}": v for k, v in kw.items()}})

        self.col.update_one({"_id": jid}, {"$set": {"status": "running", "started": now()}})
        status, error = "done", ""
        try:
            if doc.get("kind") == "fusion":
                self._run_fusion(doc, emit)
            else:
                for i, step in enumerate(doc["steps"]):
                    if step["status"] == "skipped":
                        continue
                    if self._cancel.is_set():
                        raise Cancelled()
                    set_step(i, status="running", started=now())
                    emit(f"── {step['label']} ──")
                    try:
                        if doc.get("kind") == "paper_import":
                            self._import_paper(doc, emit)
                        elif entry is None:
                            self._generate_note(doc, emit)
                        else:
                            self._exec(step["key"], key, entry, emit)
                    except BaseException:
                        set_step(i, status="failed", ended=now())
                        raise
                    set_step(i, status="done", ended=now())
        except Cancelled:
            status, error = "cancelled", "已取消。可以稍後從中斷的步驟續跑。"
            emit("已取消")
        except Exception as e:  # noqa: BLE001
            status, error = "failed", str(e)
            emit(f"失敗：{e}")
        finally:
            with self._lock:
                flush(force=True)
                self.col.update_one({"_id": jid}, {"$set": {
                    "status": status, "error": error, "ended": now(), "cancel_requested": False}})
                self._proc = None
                self._active_id = None

    def _exec(self, step: str, key: str, entry: dict, emit: Callable[[str], None]) -> None:
        root = venue_registry.root_of(entry)
        if step == "check":
            for api in dict.fromkeys([CHAT_API, EMB_API]):
                try:
                    with urlopen(Request(f"{api}/models"), timeout=8) as r:
                        r.read()
                    emit(f"{api} 正常")
                except Exception as e:  # noqa: BLE001
                    raise RuntimeError(
                        f"無法連線到 LLM 服務 {api}({e})。請確認 LM Studio 已啟動，"
                        "或在 backend 設定 PIPELINE_CHAT_API / PIPELINE_EMB_API。") from None
        elif step == "download":
            out = root / "raw/orals-posters.json"
            if out.exists():
                emit(f"已有 {out}，沿用")
                return
            url = venue_registry.virtual_json_url(entry)
            emit(f"GET {url}")
            with urlopen(Request(url, headers={"User-Agent": UA}), timeout=120) as r:
                raw = r.read()
            n = len(json.loads(raw).get("results", []))
            if not n:
                raise RuntimeError("論文清單是空的，請確認網站、代號與年份。")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(raw)
            emit(f"{n} 篇 → {out}")
        elif step == "fetch":
            self._cmd(["-m", "paper_atlas.ingest.fetch_nlp_ai", "--conf", key], emit)
        elif step == "abstracts":
            self._cmd(["-m", "paper_atlas.ingest.venue_pipeline", "--conf", key, "--step", "abstracts"], emit)
        elif step == "classify":
            self._cmd(["-m", "paper_atlas.ingest.venue_pipeline", "--conf", key, "--step", "classify",
                       "--api", CHAT_API, "--model", CHAT_MODEL], emit)
        elif step == "build":
            self._cmd(["-m", "paper_atlas.ingest.venue_pipeline", "--conf", key, "--step", "build"], emit)
        elif step == "llm_filter":
            self._cmd(["-m", "paper_atlas.ingest.llm_filter", "--conf", key, "--adjudicate",
                       "--api", CHAT_API, "--model", CHAT_MODEL], emit)
        elif step == "index":
            self._cmd(["rag/build_index.py", "--api", EMB_API], emit)
        elif step == "tag":
            self._cmd(["rag/build_index.py", "--tag-only", "--api", EMB_API], emit)
            # 統一大類(規則 + tag + embedding kNN,全庫重算約 2 秒)
            self._cmd(["-m", "tagging.categorize", "--write"], emit)
        elif step == "reload":
            from .store import Store
            old = self.app.state.store
            emit("重新載入論文與向量…")
            self.app.state.store = Store(old.llm)
            n = sum(1 for m in self.app.state.store.meta if m["conf"] == key)
            emit(f"完成：{entry['label']} 共 {n} 篇已上線")

    def _generate_note(self, doc: dict, emit: Callable[[str], None]) -> None:
        paper = doc["paper"]
        record = self._run_deep_note(doc["_id"], paper, doc["models"], emit)
        store = self.app.state.store
        store.meta[store.by_key[paper]].update(note_path=record["note_path"], note_version=record["note_version"])

    def _run_deep_note(self, job_id: str, paper: str, models: dict, emit: Callable[[str], None],
                       compose_model: str = "", extract_model: str = "") -> dict:
        chat_api = f"{settings.GCC_URL.rstrip('/')}/v1"
        args = ["-m", "paper_atlas.notes.paper_notes_v2", f"--ids={paper}", f"--vlm-api={chat_api}",
                f"--vlm-model={models['vision']}"]
        if compose_model:
            args.append(f"--compose-model={compose_model}")
        if extract_model:
            args.append(f"--extract-model={extract_model}")
        self._note_cmd(job_id, args, emit, env={
            "TAG_CHAT_API": chat_api,
            "TAG_CHAT_MODEL": models["chat"],
            "TAG_GCC_SOURCE": "paper-atlas-notes",
            "TAG_CHAT_API_TOKEN": settings.GCC_API_TOKEN,
            "TAG_REASONING_EFFORT": settings.REASONING_EFFORT or "off",
            "NOTE_VLM_API_TOKEN": settings.GCC_API_TOKEN,
        })
        record = get_db().papers.find_one({"_id": paper}, {"note_path": 1, "note_version": 1, "topic": 1})
        if not record or not record.get("note_path") or record.get("note_version") != "v2":
            raise RuntimeError("找不到生成完成的深度筆記。")
        return record

    def _import_paper(self, doc: dict, emit: Callable[[str], None]) -> None:
        from .paper_import import has_deep_note, parse_source, register_paper
        from .routers.library import ItemIn, save_item
        from .store import Store

        def checkpoint() -> None:
            if self._cancel.is_set():
                raise Cancelled()

        store = self.app.state.store
        record = register_paper(parse_source(doc["source_url"]), store, emit, checkpoint)
        paper = record["_id"]
        if not has_deep_note(record):
            checkpoint()
            emit("啟動深度筆記流程，包含原文圖表與跨文獻分析…")
            note = self._run_deep_note(doc["_id"], paper, {
                "chat": settings.NOTE_CHAT_MODEL, "vision": settings.NOTE_VISION_MODEL,
            }, emit, compose_model=settings.PAPER_IMPORT_COMPOSE_MODEL,
                extract_model=settings.PAPER_IMPORT_EXTRACT_MODEL)
            record.update(note)
        else:
            emit("沿用已收錄的論文筆記。")
        idx = store.by_key.get(paper)
        if idx is None:
            store = Store(store.llm)
            self.app.state.store = store
        else:
            store.meta[idx].update({k: record[k] for k in ("note_path", "note_version", "topic") if k in record})
        conf, pid = record["conf"], record["id"]
        save_item(ItemIn(), conf, pid, doc["import_user"], store)
        emit(f"筆記已儲存至 {record['note_path']}")
        self.col.update_one({"_id": doc["_id"]}, {"$set": {"result_paper": {
            "conf": conf, "id": pid, "title": record["title"], "note_path": record["note_path"],
        }}})

    def _run_fusion(self, doc: dict, emit: Callable[[str], None]) -> None:
        from paper_atlas.knowledge import fusion_engine

        jid = doc["_id"]
        step_index = {s["key"]: i for i, s in enumerate(doc["steps"])}

        def on_stage(step_key: str, step_status: str) -> None:
            idx = step_index.get(step_key)
            if idx is None:
                return
            fields: dict[str, str] = {"status": step_status}
            if step_status == "running":
                fields["started"] = now()
            elif step_status in ("done", "failed"):
                fields["ended"] = now()
            self.col.update_one({"_id": jid}, {"$set": {f"steps.{idx}.{k}": v for k, v in fields.items()}})

        os.environ.setdefault("GCC_URL", settings.GCC_URL)
        if settings.GCC_API_TOKEN:
            os.environ.setdefault("GCC_API_TOKEN", settings.GCC_API_TOKEN)

        try:
            result = fusion_engine.run_fusion_job(
                question=doc.get("question") or "",
                paper_ids=doc.get("paper_ids") or [],
                title=doc.get("label") if doc.get("label") != (doc.get("question") or "")[:60] else None,
                model=doc.get("model"),
                existing_topic_id=doc.get("existing_topic_id"),
                on_stage=on_stage,
                emit=emit,
                cancel_event=self._cancel,
            )
        except Exception:
            if self._cancel.is_set():
                raise Cancelled() from None
            for idx, s in enumerate(self.col.find_one({"_id": jid}, {"steps": 1})["steps"]):
                if s["status"] == "running":
                    self.col.update_one({"_id": jid}, {"$set": {f"steps.{idx}.status": "failed", f"steps.{idx}.ended": now()}})
            raise

        self.col.update_one({"_id": jid}, {"$set": {"result_topic_id": result["_id"]}})

    def _note_cmd(self, job_id: str, args: list[str], emit: Callable[[str], None],
                  env: dict[str, str]) -> None:
        progress = {"stage": "prepare", "figures_done": 0, "figures_total": 0}
        jobs: dict[str, dict] = {}
        submissions: set[str] = set()
        tracking_error = ""
        prefix = ""

        def on_line(line: str) -> None:
            nonlocal tracking_error
            if not line.startswith(prefix):
                emit(line)
                return
            data = json.loads(line.removeprefix(prefix))
            event = data.pop("event")
            if event == "tracking_error":
                tracking_error = data["message"]
                return
            if event in ("submission", "submission_rejected"):
                if event == "submission":
                    submissions.add(data["key"])
                else:
                    submissions.discard(data["key"])
                self.col.update_one({"_id": job_id}, {"$set": {"gcc_submissions": sorted(submissions)}})
                return
            if event == "gcc":
                submissions.discard(data.pop("key"))
                if data["status"] in ("completed", "failed", "cancelled"):
                    jobs.pop(data["id"], None)
                else:
                    jobs[data["id"]] = data
            else:
                progress.update(data)
            self.col.update_one({"_id": job_id}, {"$set": {
                "note_progress": {**progress, "gcc_jobs": list(jobs.values())},
                "gcc_submissions": sorted(submissions),
            }})

        with tempfile.TemporaryDirectory(prefix="paper-atlas-note-") as directory:
            cancel_file = Path(directory) / "cancel"
            prefix = note_progress.event_prefix(cancel_file)
            with self._lock:
                if self._cancel.is_set():
                    raise Cancelled()
                self._note_cancel_file = cancel_file
            try:
                rc = self._process(args, on_line, {**env, "PAPER_NOTE_CANCEL_FILE": str(cancel_file)})
            finally:
                with self._lock:
                    self._note_cancel_file = None

        if tracking_error:
            raise RuntimeError(tracking_error)
        refs = ", ".join([*jobs, *sorted(submissions)])
        if refs:
            raise RuntimeError(f"深度筆記已中斷，無法確認 GCC 工作狀態（{refs}）。")
        if rc == note_progress.CANCEL_EXIT:
            raise Cancelled()
        if rc != 0:
            raise RuntimeError(f"{args[1] if args[0] == '-m' else args[0]} 結束碼 {rc}，詳見執行記錄。")

    def _process(self, args: list[str], emit: Callable[[str], None],
                 env: dict[str, str] | None) -> int:
        emit("$ python " + " ".join(args))
        with self._lock:
            if self._cancel.is_set():
                raise Cancelled()
            p = subprocess.Popen(
                [PY, "-u", *args], cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                env={
                    **os.environ, "PYTHONUNBUFFERED": "1", **(env or {}),
                    "PAPER_PIPELINE_MONGO_URI": settings.PAPER_PIPELINE_MONGO_URI,
                    "PAPER_PIPELINE_DB": settings.PAPER_PIPELINE_DB,
                })
            self._proc = p
        assert p.stdout is not None
        with p.stdout:
            for line in p.stdout:
                emit(line)
        return p.wait()

    def _cmd(self, args: list[str], emit: Callable[[str], None], env: dict[str, str] | None = None) -> None:
        rc = self._process(args, emit, env)
        if self._cancel.is_set():
            raise Cancelled()
        if rc != 0:
            raise RuntimeError(f"{args[1] if args[0] == '-m' else args[0]} 結束碼 {rc}，詳見執行記錄。")
