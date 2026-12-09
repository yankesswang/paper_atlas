"""MongoDB schema / 索引 / 存取。tag 的唯一真實來源。

tags:
  {_id: "tag_<ULID>", canonical_zh, canonical_en, aliases: [{text, lang, normalized, source}],
   definition, type: domain|concept|entity, parents: [tag_id](DAG,可多 parent), related: [tag_id],
   status: candidate|accepted|merged|rejected, merged_into, embedding(Binary f32), embedding_model,
   embedding_version, paper_count(快取,可由 assignments 重算), created_by, created_at, updated_at}
tag_assignments:
  {_id: "<paper_id>|<tag_id>", paper_id, tag_id, confidence, centrality, source, evidence,
   status: provisional|accepted|rejected, extractor_version, resolver_version, created_at}
tag_candidates:   ① 每篇一筆 {_id: "<paper_id>|<extractor_version>", paper_id, domains, concepts, claims, ...}
tag_review:       {_id, kind, payload, status: open|done, created_at}
claims:           {_id: "<paper_id>|<n>", paper_id, text, evidence_span, evidence_ok, conditions}
paper_edges:      見 knowledge fusion(階段④);此處只建 schema 與索引。
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone

import numpy as np
from bson.binary import Binary
from pymongo import ASCENDING, UpdateOne
from pymongo.errors import CollectionInvalid

from . import config
from .textnorm import lang_of, new_id, normalize

sys.path.insert(0, str(config.PROJECT / "rag"))
import db as _db  # noqa: E402  rag/db.py:共用連線與 DB 名稱

_TAG_VALIDATOR = {"$jsonSchema": {
    "bsonType": "object",
    "required": ["type", "status", "aliases", "created_at"],
    "properties": {
        "type": {"enum": list(config.TAG_TYPES)},
        "status": {"enum": list(config.TAG_STATUS)},
        "aliases": {"bsonType": "array", "items": {
            "bsonType": "object", "required": ["text", "normalized"]}},
        "parents": {"bsonType": "array"},
        "merged_into": {"bsonType": ["string", "null"]},
    }}}
_ASSIGN_VALIDATOR = {"$jsonSchema": {
    "bsonType": "object",
    "required": ["paper_id", "tag_id", "confidence", "source", "status"],
    "properties": {
        "confidence": {"bsonType": ["double", "int"], "minimum": 0, "maximum": 1},
        "status": {"enum": ["provisional", "accepted", "rejected"]},
    }}}
_EDGE_VALIDATOR = {"$jsonSchema": {
    "bsonType": "object",
    "required": ["source_paper_id", "target_paper_id", "relation", "confidence",
                 "evidence_a", "evidence_b", "model_version", "prompt_version", "status"],
    "properties": {
        "relation": {"enum": ["builds_on", "contradicts", "complementary",
                              "same_problem_diff_method", "applies"]},
        "status": {"enum": ["candidate", "accepted", "rejected"]},
    }}}


def now() -> datetime:
    return datetime.now(timezone.utc)


def db():
    return _db.get_db()


def ensure_schema() -> None:
    d = db()
    for name, validator in (("tags", _TAG_VALIDATOR), ("tag_assignments", _ASSIGN_VALIDATOR),
                            ("paper_edges", _EDGE_VALIDATOR)):
        try:
            d.create_collection(name, validator=validator, validationLevel="moderate")
        except CollectionInvalid:
            d.command("collMod", name, validator=validator, validationLevel="moderate")
    d.tags.create_index([("aliases.normalized", ASCENDING)])
    d.tags.create_index([("status", ASCENDING), ("type", ASCENDING)])
    d.tag_assignments.create_index([("paper_id", ASCENDING)])
    d.tag_assignments.create_index([("tag_id", ASCENDING), ("status", ASCENDING)])
    d.tag_candidates.create_index([("paper_id", ASCENDING)])
    d.tag_review.create_index([("status", ASCENDING), ("kind", ASCENDING)])
    d.claims.create_index([("paper_id", ASCENDING)])
    d.paper_edges.create_index([("source_paper_id", ASCENDING)])
    d.paper_edges.create_index([("target_paper_id", ASCENDING)])


def alias(text: str, source: str) -> dict:
    return {"text": text, "lang": lang_of(text), "normalized": normalize(text), "source": source}


def new_tag(*, canonical_zh: str, canonical_en: str, definition: str, type_: str,
            status: str, created_by: str, aliases: list[dict] | None = None,
            embedding: np.ndarray | None = None, parents: list[str] | None = None) -> dict:
    names = [n for n in (canonical_zh, canonical_en) if n]
    al = {a["normalized"]: a for a in (aliases or [])}
    for n in names:
        al.setdefault(normalize(n), alias(n, "canonical"))
    t = now()
    doc = {"_id": new_id("tag"), "canonical_zh": canonical_zh, "canonical_en": canonical_en,
           "aliases": list(al.values()), "definition": definition, "type": type_,
           "parents": parents or [], "related": [], "status": status, "merged_into": None,
           "paper_count": 0, "created_by": created_by, "created_at": t, "updated_at": t}
    if embedding is not None:
        doc.update(embedding=Binary(np.asarray(embedding, np.float32).tobytes()),
                   embedding_model=config.EMB_MODEL, embedding_version=config.EMB_VERSION)
    return doc


def seed_domains() -> int:
    """domain 層 = rag/build_index.py 的 TECH_CATEGORIES(固定詞表,status=accepted)。冪等。"""
    import build_index  # rag/build_index.py
    from .llm import embed, tag_embed_text
    have = {a["normalized"] for t in db().tags.find({"type": "domain"}, {"aliases": 1})
            for a in t["aliases"]}
    todo = [c for c in build_index.TECH_CATEGORIES if normalize(c) not in have]
    if not todo:
        return 0
    vecs = embed([tag_embed_text("", c, "") for c in todo])
    docs = [new_tag(canonical_zh="", canonical_en=c, definition="", type_="domain",
                    status="accepted", created_by="seed:TECH_CATEGORIES", embedding=v)
            for c, v in zip(todo, vecs)]
    db().tags.insert_many(docs)
    return len(docs)


def live_tags(types=None, statuses=("accepted", "candidate")) -> list[dict]:
    q: dict = {"status": {"$in": list(statuses)}}
    if types:
        q["type"] = {"$in": list(types)}
    return list(db().tags.find(q))


def emb_of(tag: dict) -> np.ndarray | None:
    if tag.get("embedding") is None or tag.get("embedding_version") != config.EMB_VERSION \
            or tag.get("embedding_model") != config.EMB_MODEL:
        return None
    return np.frombuffer(bytes(tag["embedding"]), dtype=np.float32)


def recount_papers() -> None:
    """paper_count 是快取:一律從 accepted/provisional assignments 重算。"""
    counts = {r["_id"]: r["n"] for r in db().tag_assignments.aggregate([
        {"$match": {"status": {"$in": ["accepted", "provisional"]}}},
        {"$group": {"_id": "$tag_id", "papers": {"$addToSet": "$paper_id"}}},
        {"$project": {"n": {"$size": "$papers"}}}])}
    ops = [UpdateOne({"_id": t["_id"]}, {"$set": {"paper_count": counts.get(t["_id"], 0)}})
           for t in db().tags.find({}, {"_id": 1})]
    if ops:
        db().tags.bulk_write(ops, ordered=False)


def open_review(kind: str, payload: dict) -> None:
    db().tag_review.insert_one({"_id": new_id("rev"), "kind": kind, "payload": payload,
                                "status": "open", "created_at": now()})
