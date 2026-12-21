"""MongoDB 儲存層:papers(metadata + embedding)與 blobs(taxonomy/concepts/manual_tags/xy)。

取代 rag/data/ 的 meta.jsonl + emb.npy + *.json 檔案儲存。

  papers 每篇一個 doc:
    _id="conf:id", seq=原 meta.jsonl 行序(taxonomy papers 索引依賴此序),
    emb=float32 bytes(Binary), 其餘欄位同 meta.jsonl 一列
  blobs 整份 JSON 一個 doc:{_id: name, data: ...};numpy 陣列存 {_id, bin, dtype, shape}

連線:mongodb://localhost:27017 / db "paper_pipeline"
     (環境變數 PAPER_PIPELINE_MONGO_URI / PAPER_PIPELINE_DB 可覆寫)
"""
from __future__ import annotations

import numpy as np
from bson.binary import Binary
from pymongo import ASCENDING, MongoClient, ReplaceOne, UpdateOne
from pymongo.errors import OperationFailure

from pipelines.config import MongoSettings
from pipelines.paper_dedupe import title_key

_settings = MongoSettings()
MONGO_URI = _settings.PAPER_PIPELINE_MONGO_URI
DB_NAME = _settings.PAPER_PIPELINE_DB

_client: MongoClient | None = None


def get_db():
    global _client
    if _client is None:
        _client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    return _client[DB_NAME]


def key_of(conf: str, pid) -> str:
    return f"{conf}:{pid}"


def emb_to_bin(vec) -> Binary:
    return Binary(np.asarray(vec, dtype=np.float32).tobytes())


def ensure_indexes(database=None) -> None:
    papers = (get_db() if database is None else database).papers
    papers.create_index([("seq", ASCENDING)])
    # 舊索引禁止同名論文，但不同作者可以發表同名作品。
    if "title_key_unique" in papers.index_information():
        try:
            papers.drop_index("title_key_unique")
        except OperationFailure as exc:
            if exc.code != 27:  # another writer already dropped the old index
                raise
    papers.create_index("title_key", name="title_key_lookup")
    database = get_db() if database is None else database
    database.events.create_index([("at", ASCENDING)])          # 產品指標依時間彙總
    database.claim_locations.create_index([("paper_id", ASCENDING)])  # 主張的原文頁碼快取


def papers_count() -> int:
    return get_db().papers.count_documents({})


def load_meta(with_emb: bool = False):
    """依 seq 序回傳論文 list(dict 同舊 meta.jsonl 一列,不含 _id/seq/emb)。
    with_emb=True 時另回傳 float32 (N, D) 矩陣,行序與 list 對齊。"""
    proj = None if with_emb else {"emb": 0}
    docs = list(get_db().papers.find({}, proj).sort("seq", ASCENDING))
    vecs = []
    for d in docs:
        d.pop("_id", None)
        d.pop("seq", None)
        if with_emb:
            vecs.append(np.frombuffer(bytes(d.pop("emb")), dtype=np.float32))
    if with_emb:
        return docs, np.asarray(vecs, dtype=np.float32)
    return docs


def validate_embeddings(vecs, count: int, dimension: int | None = None) -> np.ndarray:
    if len(vecs) != count:
        raise ValueError(f"Expected {count} embeddings, received {len(vecs)}")
    if count == 0:
        return np.empty((0, 0), dtype=np.float32)
    try:
        vectors = np.asarray(vecs)
    except (TypeError, ValueError) as exc:
        raise ValueError("Embeddings must all have the same dimension") from exc
    if vectors.ndim != 2 or not vectors.shape[1] or vectors.dtype.kind not in "fiu":
        raise ValueError("Embeddings must be non-empty numeric vectors")
    if dimension is not None and vectors.shape[1] != dimension:
        raise ValueError(f"Expected embedding dimension {dimension}, received {vectors.shape[1]}")
    with np.errstate(over="ignore", invalid="ignore"):
        vectors = vectors.astype(np.float32, copy=False)
    if not np.isfinite(vectors).all():
        raise ValueError("Embeddings contain non-finite values")
    return vectors


def upsert_papers(rows: list[dict], vecs, start_seq: int) -> None:
    """一批論文(含 embedding)寫入,seq 從 start_seq 起連號。冪等(依 _id replace)。"""
    vectors = validate_embeddings(vecs, len(rows))
    ops = [ReplaceOne({"_id": key_of(r["conf"], r["id"])},
                      {**r, "title_key": title_key(r["conf"], r["title"]),
                       "seq": start_seq + k, "emb": emb_to_bin(v)},
                      upsert=True)
           for k, (r, v) in enumerate(zip(rows, vectors, strict=True))]
    if ops:
        get_db().papers.bulk_write(ops, ordered=True)


def update_papers(updates: dict[str, dict]) -> None:
    """{_id: {欄位: 值}} 批次 $set。"""
    ops = [UpdateOne({"_id": k}, {"$set": fields}) for k, fields in updates.items()]
    if ops:
        get_db().papers.bulk_write(ops, ordered=False)


def save_blob(name: str, data) -> None:
    get_db().blobs.replace_one({"_id": name}, {"_id": name, "data": data}, upsert=True)


def load_blob(name: str, default=None):
    doc = get_db().blobs.find_one({"_id": name})
    return doc["data"] if doc else default


def save_array(name: str, arr: np.ndarray) -> None:
    arr = np.ascontiguousarray(arr)
    get_db().blobs.replace_one(
        {"_id": name},
        {"_id": name, "bin": Binary(arr.tobytes()),
         "dtype": str(arr.dtype), "shape": list(arr.shape)},
        upsert=True)


def load_array(name: str) -> np.ndarray | None:
    doc = get_db().blobs.find_one({"_id": name})
    if not doc or "bin" not in doc:
        return None
    return np.frombuffer(bytes(doc["bin"]),
                         dtype=doc["dtype"]).reshape(doc["shape"]).copy()
