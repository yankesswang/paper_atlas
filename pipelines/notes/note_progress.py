"""Progress and cooperative cancellation for the deep-note subprocess."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

CANCEL_EXIT = 20
TRACKING_ERROR_EXIT = 21
BATCH_PARTIAL_EXIT = 22
BATCH_FAILED_EXIT = 23
BATCH_PROGRESS_PREFIX = "PAPER_BATCH_PROGRESS "
MAX_BATCH_SIZE = 64

_STAGE_LOCK = threading.Lock()
_figures_done = 0


class NoteCancelled(Exception):
    pass


class NoteTrackingError(RuntimeError):
    pass


def cancelled() -> bool:
    path = os.environ.get("PAPER_NOTE_CANCEL_FILE")
    return bool(path and Path(path).exists())


def checkpoint() -> None:
    if cancelled():
        raise NoteCancelled()


def event_prefix(cancel_file: Path) -> str:
    return f"NOTE_PROGRESS {cancel_file.parent.name} "


def emit(event: str, **fields: object) -> None:
    if path := os.environ.get("PAPER_NOTE_CANCEL_FILE"):
        line = event_prefix(Path(path)) + json.dumps({"event": event, **fields}, ensure_ascii=False)
        os.write(1, f"\n{line}\n".encode())


def stage(name: str, figure_total: int = 0) -> None:
    global _figures_done
    checkpoint()
    _figures_done = 0
    emit("stage", stage=name, figures_done=0, figures_total=figure_total)


def figure_finished() -> None:
    global _figures_done
    with _STAGE_LOCK:
        _figures_done += 1
        emit("figure", figures_done=_figures_done)
