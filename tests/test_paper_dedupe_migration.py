from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
from bson.binary import Binary
from pymongo import MongoClient

from backend.app import paper_import
from paper_atlas.paper_dedupe import title_key
from rag import db
from scripts import dedupe_papers


@pytest.fixture
def database():
    with MongoClient("mongodb://localhost:27017", serverSelectionTimeoutMS=2000) as client:
        name = f"paper_pipeline_test_dedupe_{uuid4().hex}"
        try:
            yield client[name]
        finally:
            client.drop_database(name)


def paper(pid, title, authors="Ada Example", conf="demo"):
    return {"_id": f"{conf}:{pid}", "conf": conf, "id": pid, "title": title, "authors": authors}


def test_legacy_index_is_replaced_and_distinct_same_title_papers_coexist(database, monkeypatch):
    monkeypatch.setattr(db, "get_db", lambda: database)
    database.papers.create_index("title_key", name="title_key_unique", unique=True,
                                 partialFilterExpression={"title_key": {"$type": "string"}})
    rows = [paper("1", "Same title"), paper("2", "Same title", "Bob Example")]
    db.ensure_indexes(database)
    db.ensure_indexes(database)
    db.upsert_papers(rows, [[1, 2], [3, 4]], start_seq=0)

    indexes = database.papers.index_information()
    assert "title_key_unique" not in indexes
    assert not indexes["title_key_lookup"].get("unique", False)
    assert database.papers.count_documents({"title_key": title_key("demo", "Same title")}) == 2


@pytest.mark.parametrize(("authors", "ambiguous", "reuse"), [
    ("Ada Example", False, True),
    ("Bob Example", False, False),
    ("Ada Example", True, False),
])
def test_register_paper_requires_unambiguous_author_match(database, monkeypatch, authors, ambiguous, reuse):
    monkeypatch.setattr(paper_import.db, "get_db", lambda: database)
    existing = paper("1", "Same title")
    database.papers.insert_one({**existing, "seq": 0, "title_key": title_key("demo", "Same title")})
    if ambiguous:
        database.papers.insert_one({**paper("1", "Same title", conf="alternate"), "seq": 1,
                                    "title_key": title_key("alternate", "Same title")})
    monkeypatch.setattr(paper_import, "read_metadata", lambda _source: {
        "title": "Same title", "authors": authors, "abstract": "Abstract", "date": "",
    })
    store = SimpleNamespace(meta=[], llm=SimpleNamespace(embed=lambda _text: np.array([1.0, 2.0])))
    source = paper_import.parse_source("https://arxiv.org/abs/2401.12345")
    record = paper_import.register_paper(source, store, lambda _line: None, lambda: None)

    if reuse:
        assert record["_id"] == existing["_id"]
        assert database.papers.find_one({"_id": existing["_id"]})["import_source_url"] == source.page
    else:
        assert record["conf"] == paper_import.CONF
        assert database.papers.find_one({"_id": record["_id"]})["authors"] == authors


def seed_migration(database):
    rows = [paper("1", "Duplicated"), paper("2", "Duplicated"), paper("3", "Unrelated")]
    database.papers.insert_many([{**doc, "seq": index, "emb": db.emb_to_bin([1, 2])}
                                 for index, doc in enumerate(rows)])
    database.claims.insert_many([
        {"_id": f"paper:demo:2|c{index}", "source_id": "demo:2", "paper_id": "demo:2"}
        for index in range(2)
    ])
    database.library_items.insert_many([
        {"_id": "reader|demo:1", "key": "demo:1", "user": "reader", "note": "first"},
        {"_id": "reader|demo:2", "key": "demo:2", "user": "reader", "note": "second"},
    ])
    database.paper_edges.insert_one({
        "_id": "demo:2|demo:3|v1", "source_paper_id": "demo:2", "target_paper_id": "demo:3",
    })
    xy = np.array([[0., 1.], [2., 3.], [4., 5.]], dtype=np.float32)
    database.blobs.insert_many([
        {"_id": "taxonomy", "data": {"tree": [{"papers": [1, 2]}]}},
        {"_id": "xy", "bin": Binary(xy.tobytes()), "shape": [3, 2], "dtype": "float32"},
    ])


@pytest.mark.parametrize("interrupt_after_deletion", [False, True])
def test_interrupted_migration_replays_saved_changes(database, tmp_path, monkeypatch, interrupt_after_deletion):
    seed_migration(database)
    dedupe_papers.run_migration(database, tmp_path, apply=False)
    assert database.papers.count_documents({}) == 3
    assert list(tmp_path.iterdir()) == []

    apply_plan = dedupe_papers.apply_plan

    def interrupt(database, changes):
        partial = changes if interrupt_after_deletion else {
            name: {key: doc for key, doc in items.items() if doc is not None}
            for name, items in changes.items()
        }
        apply_plan(database, partial)
        raise RuntimeError("test interruption")

    with monkeypatch.context() as patch:
        patch.setattr(dedupe_papers, "apply_plan", interrupt)
        with pytest.raises(RuntimeError, match="test interruption"):
            dedupe_papers.run_migration(database, tmp_path, apply=True)
    assert len(list(tmp_path.glob("*.pending.json"))) == 1
    assert len(list(tmp_path.glob("dedupe-*/papers.json"))) == 1

    dedupe_papers.run_migration(database, tmp_path, apply=True)
    assert list(tmp_path.glob("*.pending.json")) == []
    assert len(list(tmp_path.glob("dedupe-*/papers.json"))) == 1
    papers = list(database.papers.find({}).sort("seq", 1))
    assert [doc["_id"] for doc in papers] == ["demo:1", "demo:3"]
    assert all(doc["title_key"] and doc["emb"] for doc in papers)
    assert database.blobs.find_one({"_id": "taxonomy"})["data"]["tree"][0]["papers"] == [0, 1]
    xy = database.blobs.find_one({"_id": "xy"})
    assert xy["shape"] == [2, 2]
    assert list(np.frombuffer(xy["bin"], dtype=xy["dtype"])) == [0., 1., 4., 5.]
    assert database.library_items.find_one({"_id": "reader|demo:1"})["note"] == "first\n\nsecond"
    assert {doc["_id"] for doc in database.claims.find({})} == {"paper:demo:1|c0", "paper:demo:1|c1"}
    assert database.paper_edges.find_one({"_id": "demo:1|demo:3|v1"})["source_paper_id"] == "demo:1"


def test_invalid_reference_fails_before_writes(database, tmp_path):
    seed_migration(database)
    database.paper_edges.insert_one({
        "_id": "invalid", "source_paper_id": "demo:2", "target_paper_id": "demo:3",
    })
    with pytest.raises(ValueError, match="edge ID format"):
        dedupe_papers.run_migration(database, tmp_path, apply=True)

    assert database.papers.count_documents({}) == 3
    assert database.papers.count_documents({"title_key": {"$exists": True}}) == 0
    assert database.blobs.find_one({"_id": "taxonomy"})["data"]["tree"][0]["papers"] == [1, 2]
    assert list(tmp_path.glob("*.pending.json")) == []
