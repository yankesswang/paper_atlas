import hashlib
import json
import shutil
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi import HTTPException

from backend.app import digest_library as digest
from backend.app.routers import library
from scripts import sync_digest as sync


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_digest_roundtrip(tmp_path, monkeypatch):
    rclone = shutil.which("rclone")
    if not rclone:
        pytest.skip("rclone required for local transfer test")
    data, vault, mirror, remote = [tmp_path / d for d in ("data", "vault", "mirror", "remote")]
    root = vault / "AI Knowledge"
    monkeypatch.setenv("VAULT", str(vault))
    monkeypatch.setattr(sync, "DATA", data)
    monkeypatch.setattr(sync, "ROOT", root)
    monkeypatch.setattr(sync, "MIRROR", mirror)
    monkeypatch.setattr(digest, "DATA", tmp_path / "no-service")
    monkeypatch.setattr(digest, "MIRROR", mirror)
    url = "https://example.org/story"
    body = "![[pic.png|400]] ![[docs/file.pdf#page=2]]"
    note = root / "topic/test.md"
    write(note, body)
    write(vault / "附件/pic.png", "image")
    write(root / "topic/docs/file.pdf", "PDF")
    write(vault / "private.png", "private")
    write(data / "config.json", "private")
    write(data / "link_notes/example.json", json.dumps(dict(status="done", note_path=str(note))))
    write(data / "paper_notes/id.json", '{"status":"queued"}')
    write(data / "paper_notes/id.log", "queued")
    write(data / "summaries/2026-12-01/_all_items.json", json.dumps(dict(items=[dict(url=url)])))
    filename = hashlib.sha1(url.encode()).hexdigest() + ".json"
    write(data / "note_sources" / filename, json.dumps(dict(url=url, text="source",
          figures=[dict(src="https://example.org/img", file="fig.jpg")])))
    write(data / "note_sources/images/fig.jpg", "figure")
    sync.transfer("export", str(remote), rclone)
    sync.transfer("import", str(remote), rclone)
    assert not list(mirror.rglob("private.png")) and not (mirror / "config.json").exists()
    assert (mirror / "notes/link_notes/example.md").read_text() == body
    assert (mirror / "paper_notes/id.log").read_text() == "queued"
    assert (mirror / "paper_notes/id.json").read_text() == '{"status":"queued"}'
    items = Mock()
    items.find_one.return_value = dict(digest_url=url, digest_body=body)
    monkeypatch.setattr(library, "_cols", lambda: (items, None))
    monkeypatch.setattr(library, "urlopen", Mock(side_effect=AssertionError))
    result = library.digest_note("key", "owner")
    assert result["day"] == "2026-12-01" and result["original"] == "source"
    for name in ("pic.png", "fig.jpg", "file.pdf"):
        assert Path(library.digest_image("key", name, "owner").path).is_file()
    write(mirror / "attachments/other.png", "other")
    with pytest.raises(HTTPException):
        library.digest_image("key", "other.png", "owner")
    write(vault / "附件/pic.png", "newer")
    sync.transfer("export", str(remote), rclone)
    sync.transfer("import", str(remote), rclone)
    assert (mirror / "attachments/pic.png").read_text() == "newer"


def test_reject_external_note(tmp_path):
    data = tmp_path / "data"
    root = tmp_path / "vault"
    root.mkdir()
    note = root / "note.md"
    write(tmp_path / "secret.md", "private")
    note.symlink_to(tmp_path / "secret.md")
    write(data / "link_notes/test.json", json.dumps(dict(status="done", note_path=str(note))))
    with pytest.raises(ValueError):
        sync.stage(data, root, tmp_path / "out")


def test_incomplete_jobs_do_not_block_valid_records(tmp_path):
    data, dest = tmp_path / "data", tmp_path / "out"
    write(data / "link_notes/incomplete.json", "{")
    write(data / "link_notes/deleted.json", '{"status":"done","note_path":""}')
    write(data / "paper_notes/other.json", '{"status":"failed"}')
    assert len(sync.stage(data, tmp_path / "vault", dest)) == 2
    assert not (dest / "link_notes/incomplete.json").exists()
    assert (dest / "paper_notes/other.json").is_file()
