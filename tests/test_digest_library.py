import json
from unittest.mock import Mock

from backend.app import digest_library as digest


def test_digest_import(tmp_path, monkeypatch):
    monkeypatch.setattr(digest, "DATA", tmp_path)
    monkeypatch.setattr(digest, "ROOT", tmp_path / "vault")
    digest.ROOT.mkdir()
    folder = tmp_path / "link_notes"
    folder.mkdir()
    job = folder / "abc.json"
    path = digest.ROOT / "demo.md"
    path.write_text("# hello")
    state = dict(kind="article", status="running", url="https://example.org", note_path=str(path))
    job.write_text(json.dumps(state))
    db = Mock()
    seen = {}
    digest.sync(db, "owner", {}, seen)
    db.update_one.assert_not_called()
    state["status"] = "done"
    job.write_text(json.dumps(state))
    seen[job] = -1
    digest.sync(db, "owner", {}, seen)
    digest.sync(db, "owner", {}, seen)
    db.update_one.assert_called_once()
    key, patch = db.update_one.call_args.args
    assert key == {"_id": "owner|ai-digest:link_notes-abc"}
    assert patch["$set"]["digest_body"] == "# hello"
    assert {"saved", "tags", "note", "status", "collections"}.isdisjoint(patch["$set"])
    digest.sync(db, "owner", {state["url"]: "single-paper:existing"}, {})
    assert db.update_one.call_args.args[0] == {"_id": "owner|single-paper:existing"}
    db.reset_mock()
    outside = tmp_path / "private.md"
    outside.write_text("private")
    path.unlink()
    path.symlink_to(outside)
    digest.sync(db, "owner", {}, {})
    db.update_one.assert_not_called()


def test_note_queue(monkeypatch):
    import io
    import pytest
    from fastapi import HTTPException
    from backend.app.routers import library

    url = "https://example.org/story?a=1&b=2"
    job = {"status": "done", "url": url, "kind": "article", "log": "private"}
    request = Mock(side_effect=[io.BytesIO(json.dumps(d).encode()) for d in
                               ({"results": [{"status": "queued"}]}, {url: job}, {url: job})])
    monkeypatch.setattr(library, "urlopen", request)
    items = Mock()
    items.find_one.side_effect = [None, {"key": "ai-digest:test", "saved": True}]
    monkeypatch.setattr(library, "_cols", lambda: (items, None))
    with pytest.raises(HTTPException):
        library._digest_job("file:///tmp/note", "owner", True)
    assert library._digest_job(url, "owner", True)["status"] == "queued"
    assert json.loads(request.call_args.args[0].data) == {"urls": url}
    assert library._digest_job(url, "owner", False)["status"] == "syncing"
    result = library._digest_job(url, "owner", False)
    assert result["key"] == "ai-digest:test" and "log" not in result


def test_source_and_scoped_image(tmp_path, monkeypatch):
    import hashlib
    import pytest
    from fastapi import HTTPException
    from backend.app.routers import library

    monkeypatch.setattr(digest, 'DATA', tmp_path)
    url = 'https://example.org/story'
    folder = tmp_path / 'note_sources'
    (folder / 'images').mkdir(parents=True)
    filename = hashlib.sha1(url.encode()).hexdigest() + '.json'
    (folder / filename).write_text(json.dumps(dict(url=url, text='Original', figures=[
        dict(file='diagram.png', src='https://example.org/diagram.png')
    ])))
    (folder / 'images' / 'diagram.png').write_bytes(b'fixture')
    day = tmp_path / 'summaries' / '2026-12-12'
    day.mkdir(parents=True)
    (day / '_all_items.json').write_text(json.dumps(dict(items=[dict(url=url)])))
    items = Mock()
    items.find_one.return_value = dict(digest_body='Note', digest_url=url)
    monkeypatch.setattr(library, '_cols', lambda: (items, None))
    result = library.digest_note('key', 'owner')
    assert result['day'] == day.name and result['original'] == 'Original'
    assert library.digest_image('key', 'diagram.png', 'owner').path.name == 'diagram.png'
    for name in ('../diagram.png', 'other.png'):
        with pytest.raises(HTTPException):
            library.digest_image('key', name, 'owner')
