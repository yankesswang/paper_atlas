import copy
import json
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from app import note_preferences
from app.routers import settings, note_edit


class Collection:
    def __init__(self):
        self.doc = None

    def find_one(self, query):
        return copy.deepcopy(self.doc)

    def insert_one(self, doc):
        self.doc = copy.deepcopy(doc)

    def find_one_and_update(self, query, change, **kwargs):
        if self.doc['revision'] != query['revision']:
            return None
        self.doc.update(copy.deepcopy(change['$set']))
        self.doc['revision'] += change['$inc']['revision']
        self.doc['history'].append(copy.deepcopy(change['$push']['history']))
        return copy.deepcopy(self.doc)


@pytest.fixture
def client(tmp_path, monkeypatch):
    col = Collection()
    monkeypatch.setattr(note_preferences, 'collection', lambda: col)
    monkeypatch.setattr(note_edit, 'KEY', tmp_path / 'secret')
    note_edit.KEY.write_text('test-key')
    monkeypatch.setattr(note_edit, 'BACKUPS', tmp_path / 'backups')
    app = FastAPI()
    app.include_router(settings.router)
    return TestClient(app, headers={'X-Note-Edit-Key': 'test-key'})


BASE = '/api/settings/note-preferences'


def test_preferences_versions_conflicts_and_noop(client):
    first = client.get(BASE).json()
    assert len(first['rules']) == 5
    assert not first['pipeline_applied']
    assert first['revision'] == 1
    rules = copy.deepcopy(first['rules'])
    rules[0]['text'] += ' 公式後可附簡短例子。'
    body = {'revision': first['revision'], 'rules': rules, 'notes': '觀察閱讀效果', 'reason': '增加可理解性'}
    result = client.put(BASE, json=body)
    assert result.status_code == 200
    updated = result.json()
    assert updated['revision'] == 2
    assert updated['history'][-1]['before']['rules'] == first['rules']
    assert updated['history'][-1]['after']['rules'] == rules
    assert updated['history'][-1]['reason'] == body['reason']
    assert client.put(BASE, json=body).status_code == 409
    assert client.put(BASE, json={**body, 'revision': 2}).json()['revision'] == 2
    assert len(client.get(BASE).json()['history']) == 2


def test_permission_validation_and_history_traversal(client):
    for path in [BASE, BASE + '/changes']:
        assert client.get(path, headers={'X-Note-Edit-Key': 'wrong'}).status_code == 403
    assert client.put(BASE, headers={'X-Note-Edit-Key': 'wrong'}, json={}).status_code == 403
    prefs = client.get(BASE).json()
    assert client.put(BASE, json={'revision': 1, 'rules': prefs['rules'] * 2, 'reason': 'duplicate'}).status_code == 422
    assert client.put(BASE, json={'revision': 1, 'rules': [], 'reason': ' '}).status_code == 422
    assert client.get(BASE + '/changes/not-a-backup').status_code == 404


def test_successful_saves_produce_durable_diff_history(client, tmp_path):
    path = tmp_path / 'note.md'
    path.write_text('# Heading\nOld content.\n')
    original = path.read_bytes()
    note_edit.persist_note(note_edit.Draft(revision=note_edit.digest(original), text='# Heading\nNew content.\n'),
                           path, source='chat', instruction='把 Old 改成 New', paper={'conf': 'test', 'id': '1'})
    page = client.get(BASE + '/changes').json()
    assert page['total'] == 1
    event = page['items'][0]
    assert 'diff' not in event
    assert event['instruction'] == '把 Old 改成 New'
    assert event['paper'] == {'conf': 'test', 'id': '1'}
    detail = client.get(BASE + '/changes/' + event['id']).json()
    assert '-Old content.' in detail['diff'] and '+New content.' in detail['diff']
    assert (note_edit.versions(path) / event['backup_version']).read_bytes() == original
    # A failed optimistic write and a no-op do not create spurious records.
    with pytest.raises(note_edit.HTTPException):
        note_edit.persist_note(note_edit.Draft(revision=note_edit.digest(original), text='stale'), path)
    note_edit.persist_note(note_edit.Draft(revision=note_edit.digest(path.read_bytes()), text=path.read_text()), path)
    assert client.get(BASE + '/changes').json()['total'] == 1
    pending = note_edit.versions(path) / '20990101T000000.000001Z.md.pending.json'
    pending.write_text(json.dumps({'source': 'not committed'}))
    assert client.get(BASE + '/changes').json()['total'] == 1
    assert client.get(BASE + '/changes', params={'offset': 20}).json()['items'] == []
