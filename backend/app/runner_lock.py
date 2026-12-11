"""One job runner per database, with local recovery after an interrupted process."""
from __future__ import annotations

import os
from contextlib import contextmanager
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from uuid import uuid4

from pymongo.errors import DuplicateKeyError

RUNNER_ID = "paper-atlas-runner"


@contextmanager
def runner_lock(database, root: Path):
    path = root / ".cache" / "job-runner.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="ascii") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("這個工作目錄已有 Paper Atlas 後端或背景子程序在執行。") from exc
        lock.seek(0)
        installation = lock.read().strip()
        if not installation:
            installation = uuid4().hex
            lock.write(installation + "\n")
            lock.flush()
            os.fsync(lock.fileno())

        # A different checkout or host cannot recover this database's live jobs.
        selector = {"_id": RUNNER_ID, "installation": installation}
        try:
            database.runner_locks.update_one(
                selector, {"$setOnInsert": selector}, upsert=True,
            )
        except DuplicateKeyError as exc:
            raise RuntimeError("此資料庫已由另一個 Paper Atlas 工作目錄管理。") from exc
        try:
            # Children inherit this descriptor so a killed backend cannot be recovered
            # until its subprocesses stop writing.
            yield lock.fileno()
        finally:
            database.runner_locks.delete_one(selector)
