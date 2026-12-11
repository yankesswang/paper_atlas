import io
import json
import sys
from unittest.mock import MagicMock

import pytest

from rag import build_index, db


@pytest.mark.parametrize("entries", [
    [{"index": 0, "embedding": [1, 2]}],
    [{"index": 0, "embedding": [1, 2]}, {"index": 0, "embedding": [3, 4]}],
    [{"index": 0, "embedding": [1, 2]}, {"index": 2, "embedding": [3, 4]}],
    [{"embedding": [1, 2]}, {"index": 1, "embedding": [3, 4]}],
])
def test_incomplete_or_invalid_embedding_indices_are_rejected(monkeypatch, entries):
    monkeypatch.setattr(build_index, "urlopen",
                        lambda *_args, **_kwargs: io.BytesIO(json.dumps({"data": entries}).encode()))
    with pytest.raises(ValueError, match="embedding"):
        build_index.embed("http://test.invalid", ["first", "second"])


def test_reordered_embeddings_follow_the_input_indices(monkeypatch):
    data = [{"index": 1, "embedding": [3, 4]}, {"index": 0, "embedding": [1, 2]}]
    monkeypatch.setattr(build_index, "urlopen",
                        lambda *_args, **_kwargs: io.BytesIO(json.dumps({"data": data}).encode()))
    assert build_index.embed("http://test.invalid", ["first", "second"]) == [[1, 2], [3, 4]]


@pytest.mark.parametrize("vectors", [
    [[1, 2]],
    [[1, 2], [3]],
    [[1, 2], [float("nan"), 4]],
    [[1, 2], [1e40, 4]],
    [[1, 2], ["3", "4"]],
])
def test_invalid_batch_never_reaches_mongo(monkeypatch, vectors):
    connect = MagicMock()
    monkeypatch.setattr(db, "get_db", connect)
    rows = [{"id": "1", "conf": "demo", "title": "First"}, {"id": "2", "conf": "demo", "title": "Second"}]
    with pytest.raises(ValueError):
        db.upsert_papers(rows, vectors, start_seq=0)
    connect.assert_not_called()


def test_resume_rejects_embedding_dimension_changes_before_writing(monkeypatch):
    database = MagicMock()
    database.papers.find.return_value.sort.return_value = [{"_id": "demo:1"}]
    database.papers.find_one.return_value = {"seq": 0, "emb": db.emb_to_bin([1, 2])}
    upsert = MagicMock()
    monkeypatch.setattr(sys, "argv", ["build_index.py"])
    monkeypatch.setattr(db, "get_db", lambda: database)
    monkeypatch.setattr(db, "ensure_indexes", lambda: None)
    monkeypatch.setattr(db, "upsert_papers", upsert)
    monkeypatch.setattr(build_index.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(build_index, "load_rows", lambda: [
        {"conf": "demo", "id": pid, "title": title, "abstract": "Text", "note_path": ""}
        for pid, title in [("1", "First"), ("2", "Second")]
    ])
    monkeypatch.setattr(build_index, "embed", lambda *_args: [[1, 2, 3]])
    with pytest.raises(ValueError, match="dimension 2"):
        build_index.main()
    upsert.assert_not_called()
