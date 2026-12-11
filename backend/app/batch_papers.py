"""Select paper-library records for conference note batches."""
from __future__ import annotations

import csv
import re
from pathlib import Path

from pymongo.errors import PyMongoError

from .db import get_db, key_of

_INDEXED = {
    "conf": {"$type": "string", "$nin": ["", "single-paper"]},
    "title": {"$type": "string", "$ne": ""},
    "id": {"$exists": True, "$nin": ["", None]},
}
_PAPER_FIELDS = ("conf", "id", "venue", "type", "title", "authors", "topic", "url", "pdf_url")


def batch_conferences() -> list[dict]:
    missing = {"$eq": [{"$ifNull": ["$note_path", ""]}, ""]}
    return list(get_db().papers.aggregate([
        {"$match": _INDEXED},
        {"$group": {
            "_id": "$conf",
            "label": {"$first": "$venue"},
            "total": {"$sum": 1},
            "pending": {"$sum": {"$cond": [missing, 1, 0]}},
            "pending_ai": {"$sum": {"$cond": [
                {"$and": [missing, {"$eq": ["$llm_related", "yes"]}]}, 1, 0,
            ]}},
        }},
        {"$project": {"_id": 0, "key": "$_id", "label": {"$ifNull": ["$label", "$_id"]},
                      "total": 1, "pending": 1, "pending_ai": 1}},
        {"$sort": {"label": 1, "key": 1}},
    ]))


def available_papers(
    conf: str, ai_only: bool, paper_type: str = "", topic: str = "", tech_tags: list[str] | None = None,
) -> dict:
    query = batch_conference_query(conf)
    query["note_path"] = {"$in": [None, ""]}
    if ai_only:
        query["llm_related"] = "yes"
    if paper_type:
        query["type"] = paper_type
    if topic:
        query["topic"] = {"$regex": rf"^{re.escape(topic)}(?:->|$)"}
    if tech_tags:
        query["tech_tags"] = {"$all": tech_tags}
    return query


def batch_conference_query(conf: str) -> dict:
    return {"$and": [_INDEXED, {"conf": conf}]}


def conference_scope(
    conf: str, ai_only: bool, paper_type: str, topic: str, tech_tags: list[str] | None = None,
) -> dict:
    papers = get_db().papers
    base = batch_conference_query(conf)
    types = sorted(value for value in papers.distinct("type", base) if isinstance(value, str) and value)
    topics = sorted({value.partition("->")[0] for value in papers.distinct("topic", base)
                     if isinstance(value, str) and value and not value.startswith("_Unclassified")})
    tags = {value for value in papers.distinct("tech_tags", base) if isinstance(value, str) and value}
    matched = next(iter(papers.aggregate([
        {"$match": available_papers(conf, ai_only, paper_type, topic, tech_tags)},
        {"$facet": {
            "pending": [{"$count": "n"}],
            "tag_counts": [
                {"$project": {"tags": {"$cond": [
                    {"$isArray": "$tech_tags"}, {"$setUnion": ["$tech_tags", []]}, [],
                ]}}},
                {"$unwind": "$tags"},
                {"$group": {"_id": "$tags", "n": {"$sum": 1}}},
            ],
        }},
    ])), {"pending": [], "tag_counts": []})
    counts = {row["_id"]: row["n"] for row in matched["tag_counts"] if isinstance(row["_id"], str)}
    return {
        "types": types,
        "topics": topics,
        "tech_tags": sorted(
            ({"v": tag, "n": counts.get(tag, 0)} for tag in tags), key=lambda item: (-item["n"], item["v"]),
        ),
        "pending": next((row["n"] for row in matched["pending"]), 0),
    }


def conference_papers(
    conf: str, ai_only: bool, limit: int | None, paper_type: str = "", topic: str = "",
    tech_tags: list[str] | None = None,
) -> list[dict]:
    cursor = get_db().papers.find(available_papers(conf, ai_only, paper_type, topic, tech_tags),
                                 {"_id": 0, **dict.fromkeys(_PAPER_FIELDS, 1)})
    cursor = cursor.sort([("seq", 1), ("_id", 1)])
    if limit is not None:
        cursor = cursor.limit(limit)
    return list(cursor)


def standalone_conferences(batches: list[dict]) -> set[str]:
    conferences = set()
    for batch in batches:
        try:
            path: Path = batch["list_path"]
            with path.open(encoding="utf-8-sig", newline="") as picks:
                conferences.update(row["conf"].strip() for row in csv.DictReader(picks) if row.get("conf"))
        except (OSError, csv.Error, UnicodeError):
            continue
    return conferences


_PICKS_CACHE: dict[Path, tuple[float, list[str]]] = {}


def _cached_csv(cache: dict, path: Path, load):
    mtime = path.stat().st_mtime
    hit = cache.get(path)
    if hit is None or hit[0] != mtime:
        hit = cache[path] = (mtime, load(path))
    return hit[1]


def picks_records(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return [
            {"conf": conf, "id": pid}
            for row in csv.DictReader(file)
            if (conf := (row.get("conf") or "").strip()) and (pid := (row.get("id") or "").strip())
        ]


def standalone_progress(path: Path) -> dict | None:
    """Count registered notes for the papers in a CLI batch."""
    from pipelines.notes.paper_notes import registered_note_ids

    try:
        records = _cached_csv(_PICKS_CACHE, path, picks_records)
        keys = {key_of(record["conf"], record["id"]) for record in records}
        completed = registered_note_ids(keys)
    except (OSError, csv.Error, UnicodeError, PyMongoError):
        return None
    return {"total": len(keys), "completed": len(completed)}
