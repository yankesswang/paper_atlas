import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.routers import news


class FakeCursor(list):
    def sort(self, *_):
        return self

    def skip(self, n):
        return FakeCursor(self[n:])

    def limit(self, n):
        return FakeCursor(self[:n])


class FakeCol:
    def __init__(self):
        self.docs = {}

    def create_index(self, *_, **__):
        pass

    def find_one(self, flt, proj=None):
        d = self.docs.get(flt["_id"])
        return dict(d) if d else None

    def replace_one(self, flt, doc, upsert=False):
        self.docs[flt["_id"]] = dict(doc)

    def count_documents(self, flt):
        return len(self.docs)

    def find(self, flt, proj=None):
        return FakeCursor(dict(d) for d in self.docs.values())

    def aggregate(self, _):
        return []


@pytest.fixture
def client(tmp_path, monkeypatch):
    col = FakeCol()
    monkeypatch.setattr(news, "_col", lambda: col)
    monkeypatch.setattr(news.settings, "NEWS_NOTES_DIR", str(tmp_path / "news"))
    app = FastAPI()
    app.include_router(news.router)
    c = TestClient(app, client=("127.0.0.1", 50000))
    c.col = col
    c.root = tmp_path / "news"
    return c


ITEM = {
    "url": "https://www.example.com/post/?utm_source=x&id=3#top",
    "title": "Cut latency", "title_zh": "延遲降低 3.3 倍",
    "lead": "比 eager 快 3.30 倍。",
    "points": [{"label": "結果", "text": "1.73 秒生成。"}, {"label": "", "text": "沒有標籤的一點。"}],
    "why": "不用改管線。", "topic": "模型研究", "news_type": "發布",
    "entities": ["NVIDIA", " NVIDIA ", "FLUX 3"], "score": 7.5, "digest_date": "2026-12-18",
}


def test_canonical_url_drops_tracking_and_www():
    assert news.canonical_url("https://WWW.Example.com/a/?utm_source=x&id=3#frag") == "https://example.com/a?id=3"
    assert news.news_id("https://example.com/a/") == news.news_id("https://www.example.com/a")


def test_ingest_writes_doc_and_note(client):
    r = client.post("/api/news/ingest", json={"items": [ITEM]})
    assert r.json() == {"added": 1, "updated": 0, "skipped": 0}
    doc = next(iter(client.col.docs.values()))
    assert doc["entities"] == ["NVIDIA", "FLUX 3"]
    note = Path(doc["note_path"])
    assert note.parent == client.root / "模型研究"
    text = note.read_text()
    assert 'title: "延遲降低 3.3 倍"' in text
    assert "- **結果**：1.73 秒生成。" in text
    assert "- 沒有標籤的一點。" in text

    got = client.get(f"/api/news/{doc['_id']}").json()
    assert got["id"] == doc["_id"] and got["lead"] == ITEM["lead"]


def test_reingest_keeps_first_seen_figures_and_merges_dates(client):
    client.post("/api/news/ingest", json={"items": [{**ITEM, "figures": [{"src": "https://x/1.png"}]}]})
    first = dict(next(iter(client.col.docs.values())))
    r = client.post("/api/news/ingest", json={"items": [{**ITEM, "topic": "不存在的主題", "digest_date": "2026-12-19"}]})
    assert r.json()["updated"] == 1
    doc = next(iter(client.col.docs.values()))
    assert doc["first_seen"] == first["first_seen"]
    assert doc["digest_dates"] == ["2026-12-18", "2026-12-19"]
    assert doc["figures"] == first["figures"]
    assert doc["topic"] == "產業與應用"  # 不在清單內的主題歸到非研究類
    assert not Path(first["note_path"]).exists()  # 換主題就搬家
    assert Path(doc["note_path"]).exists()


def test_ingest_skips_low_score_and_remote(client):
    r = client.post("/api/news/ingest", json={"items": [{**ITEM, "score": 6.9}]})
    assert r.json()["skipped"] == 1 and not client.col.docs
    remote = TestClient(client.app, client=("192.168.1.20", 50000))
    assert remote.post("/api/news/ingest", json={"items": [ITEM]}).status_code == 403
