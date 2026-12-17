"""Persistent Hook candidates. Each source/settings pair keeps its last successful batch."""
from __future__ import annotations

import hashlib
import json
import logging
import threading
from pathlib import Path
from tempfile import NamedTemporaryFile

from .config import settings

CACHE_DIR = Path(__file__).resolve().parents[1] / "cache" / "x-hooks"
_locks = [threading.Lock() for _ in range(64)]
log = logging.getLogger(__name__)


def digest(*values: str) -> str:
    return hashlib.sha256(json.dumps(values, ensure_ascii=False).encode()).hexdigest()


def location(kind: str, source: str, pipeline: str, style: str, audience: str) -> Path:
    key = digest("v1", settings.LIBRARY_OWNER, kind, source, pipeline,
                 style if pipeline == "short" else "", audience.strip())
    return CACHE_DIR / f"{key}.json"


def lock_for(path: Path):
    # The API runs a single process with multiple request threads.
    return _locks[int(path.stem[:8], 16) % len(_locks)]


def read(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        options = data["options"]
        if (isinstance(data["revision"], str) and isinstance(options, list) and options
                and all(isinstance(row, dict) and all(isinstance(row.get(k), str)
                        for k in ("angle", "title", "hook_idea")) for row in options)):
            return data
    except FileNotFoundError:
        pass
    except (ValueError, TypeError, KeyError, OSError):
        log.warning("Could not read Hook cache %s", path.name)
    return None


def write(path: Path, revision: str, options: list[dict]) -> bool:
    tmp = None
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
            tmp = Path(stream.name)
            json.dump({"revision": revision, "options": options}, stream, ensure_ascii=False)
        tmp.replace(path)
        return True
    except OSError:
        log.warning("Could not save Hook cache %s", path.name, exc_info=True)
        if tmp:
            tmp.unlink(missing_ok=True)
        return False
