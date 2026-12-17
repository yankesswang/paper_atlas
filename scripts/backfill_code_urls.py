"""Backfill ``code_url`` (GitHub repo) into MongoDB ``papers`` and existing note frontmatter."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from pymongo import UpdateOne

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from backend.app.store import resolve_note
from rag.db import get_db

_GH_RE = re.compile(r"https?://(?:www\.)?github\.com/([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+)", re.I)
_SKIP_OWNERS = frozenset({
    "sponsors", "features", "settings", "topics", "orgs", "marketplace",
    "explore", "login", "signup", "pricing", "about", "blog", "site",
    "security", "contact", "events", "collections", "issues", "pulls",
    "notifications", "search", "trending", "anonymous", "anon", "user",
    "username", "your-username", "author", "authors", "xxx", "example",
})
_SKIP_REPOS = frozenset({"repo", "repository", "project", "your-repo", "xxx", "yyy", "anonymous"})


def extract_github_url(text: str | None) -> str:
    if not text:
        return ""
    for m in _GH_RE.finditer(text):
        owner = m.group(1).strip(".")
        repo = m.group(2).rstrip(".,;:)]}>'\"`")
        if repo.lower().endswith(".git"):
            repo = repo[:-4]
        if not owner or not repo:
            continue
        if owner.lower() in _SKIP_OWNERS or repo.lower() in _SKIP_REPOS:
            continue
        return f"https://github.com/{owner}/{repo}"
    return ""


def inject_frontmatter_code_url(md: str, code_url: str) -> str | None:
    """Return updated markdown with ``code_url`` in YAML frontmatter, or None if unchanged."""
    if not md.startswith("---"):
        return None
    end = md.find("\n---", 3)
    if end == -1:
        return None
    fm = md[:end]
    if re.search(r"^code_url\s*:", fm, re.M):
        return None
    return f'{fm}\ncode_url: "{code_url}"{md[end:]}'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    db = get_db()
    ops: list[UpdateOne] = []
    found_db = 0
    already_db = 0
    notes_updated = 0
    notes_skipped = 0

    for p in db.papers.find({}, {"abstract": 1, "note_path": 1, "code_url": 1}):
        existing = (p.get("code_url") or "").strip()
        url = existing or extract_github_url(p.get("abstract"))
        note_file = resolve_note(p.get("note_path") or "") if p.get("note_path") else None
        md_text = None
        if not url and note_file and note_file.is_file():
            try:
                md_text = note_file.read_text(encoding="utf-8", errors="ignore")
                url = extract_github_url(md_text)
            except OSError:
                md_text = None
        if not url:
            continue
        if existing:
            already_db += 1
        else:
            found_db += 1
            ops.append(UpdateOne({"_id": p["_id"]}, {"$set": {"code_url": url}}))

        if note_file and note_file.is_file():
            try:
                if md_text is None:
                    md_text = note_file.read_text(encoding="utf-8", errors="ignore")
                updated = inject_frontmatter_code_url(md_text, url)
                if updated is not None:
                    if not args.dry_run:
                        tmp = note_file.with_suffix(".tmp")
                        tmp.write_text(updated, encoding="utf-8")
                        tmp.replace(note_file)
                    notes_updated += 1
                else:
                    notes_skipped += 1
            except OSError:
                pass

    if ops and not args.dry_run:
        for i in range(0, len(ops), 1000):
            db.papers.bulk_write(ops[i : i + 1000], ordered=False)

    print(f"dry_run={args.dry_run} | db_already={already_db}, db_updated={found_db}, notes_updated={notes_updated}, notes_already_or_nofm={notes_skipped}")


if __name__ == "__main__":
    main()
