"""Import completed AI Digest jobs into the shared library without changing the vault."""
import asyncio
import json
import logging
import os
import re
from urllib.parse import urlencode
from datetime import datetime, timezone
from pathlib import Path

from .db import get_db
from .deps import library_owner

DATA = Path(os.getenv("AI_DIGEST_DATA", Path.home() / "Project/arthur_knowledge_assistant/digest/ai/horizon/data"))
ROOT = Path(os.getenv("AI_DIGEST_VAULT", Path.home() / "Documents/arthurwang_DB/AI Knowledge"))
MIRROR = Path(os.getenv("AI_DIGEST_MIRROR", Path.home() / ".local/share/paper_atlas/digest"))
LABELS = {"article": "文章", "github": "GitHub", "model": "模型", "paper": "論文"}
log = logging.getLogger(__name__)


def sync(items, owner, papers, seen):
    for folder in ("link_notes", "paper_notes"):
        for job in (DATA / folder).glob("*.json"):
            try:
                stamp = job.stat().st_mtime_ns
                if seen.get(job) == stamp:
                    continue
                state = json.loads(job.read_text(encoding="utf-8"))
                if not isinstance(state, dict) or state.get("status") != "done":
                    seen[job] = stamp
                    continue
                kind = "paper" if folder == "paper_notes" else state.get("kind")
                if kind not in LABELS:
                    continue
                url = state.get("url") or (f"https://arxiv.org/abs/{job.stem}" if kind == "paper" else "")
                atlas = state.get("atlas") or {}
                native = f"{atlas['conf']}:{atlas['id']}" if atlas else papers.get(url)
                key = native or f"ai-digest:{folder}-{job.stem}"
                conf, pid = key.split(":", 1)
                label = LABELS["model" if state.get("model_id") else kind]
                fields = {"digest_kind": label}
                if not atlas:
                    path = Path(state["note_path"]).resolve()
                    if path.suffix != ".md" or not path.is_relative_to(ROOT.resolve()):
                        continue
                    body = path.read_text(encoding="utf-8")
                    if not body.strip() or len(body.encode()) > 12_000_000:
                        continue
                    fields.update(digest_note=True, digest_body=body, digest_url=url if url.startswith(("https://", "http://")) else "")
                    image = re.search(r"!\[\[([^\]|]+)", body)
                    figures = original(url).get("figures") or []
                    name = figures[0].get("file") if figures else image.group(1) if image else None
                    fields["digest_cover"] = ("/api/library/digest/image?" + urlencode(dict(key=key, name=name))
                                              if name else figures[0]["src"] if figures else "")
                date = datetime.fromtimestamp(state.get("finished_at") or job.stat().st_mtime, timezone.utc).isoformat()
                defaults = dict(user=owner, key=key, conf=conf, id=pid, saved=True,
                                title=state.get("title") or job.stem, venue=f"AI Digest · {label}",
                                created=date, updated=date, status="todo", tags=[], collections=[], note="")
                # Never undo removal or overwrite user annotations on replay.
                items.update_one({"_id": f"{owner}|{key}"}, {"$set": fields, "$setOnInsert": defaults}, upsert=True)
                seen[job] = stamp
            except (OSError, ValueError, KeyError, TypeError, OverflowError):
                log.warning("Cannot import Digest job %s", job, exc_info=True)


async def watch(store):
    seen = {}
    papers = {m["url"]: key for key, i in store.by_key.items()
              if key.startswith("single-paper:") and (m := store.meta[i]).get("url")}
    while True:
        try:
            await asyncio.to_thread(sync, get_db().library_items, library_owner(), papers, seen)
        except Exception:
            log.exception("Digest sync failed, will retry")
        await asyncio.sleep(30)


def original(url):
    import hashlib
    filename = hashlib.sha1(url.encode()).hexdigest() + '.json'
    for base in (DATA, MIRROR):
        try:
            data = json.loads((base / "note_sources" / filename).read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("url") == url:
                return data
        except (OSError, ValueError):
            continue
    return {}


def asset(base, folder, name):
    root = (base / folder).resolve()
    path = (root / name).resolve()
    if root.is_relative_to(base.resolve()) and path.parent == root and path.is_file():
        return path
    return None


def digest_day(url):
    days = [p for base in (DATA, MIRROR) for p in (base / "summaries").glob("*/_all_items.json")]
    for path in sorted(days, key=lambda p: p.parent.name, reverse=True):
        try:
            text = path.read_text(encoding='utf-8')
            if url in text and any(it.get('url') == url for it in json.loads(text)['items']):
                return path.parent.name
        except (OSError, ValueError, KeyError):
            continue
    return ''
