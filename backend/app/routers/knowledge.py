"""知識網 API:paper_edges(已驗證關係)+ topics(主題整合筆記)。

  GET /api/knowledge/graph            節點(有筆記的論文 + 主題 + 可選的無筆記論文)與邊
  GET /api/knowledge/paper/{conf}/{id} 單篇論文的所有關係(雙向)與所屬主題
  GET /api/knowledge/topics           主題清單(子主題;帶所屬大主題 area)
  GET /api/knowledge/topic/{tid}      子主題整合筆記全文 + 每篇論文 TL;DR 卡片(依方法路線分組)
  GET /api/knowledge/areas            大主題清單(topic_hierarchy.py 產生)
  GET /api/knowledge/area/{aid}       大主題總覽筆記 + 子主題清單
  GET /api/knowledge/topic-graph      主題層級知識網(子主題為節點,邊=跨主題論文關係合計 + LLM 解讀)
  GET /api/knowledge/topic-link       一條主題連線的明細(依共同問題分組的論文配對)
  GET /api/knowledge/note-index       筆記檔名(stem)→ 站內路由,供 [[wikilink]] 解析
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np

from fastapi import APIRouter, Depends, HTTPException, Query, Request as FRequest
from pydantic import BaseModel, Field

from ..db import get_db
from ..deps import get_store
from ..jobs import JobRunner, public
from ..store import Store, note_exists, resolve_note

router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])


def _stem(note_path: str) -> str:
    return note_path.rsplit("/", 1)[-1].removesuffix(".md")


def _folder(note_path: str) -> str:
    parts = note_path.removeprefix("vault:").split("/")
    if parts[0] == "00_頂會自動筆記" and len(parts) > 2:
        return parts[1]
    return parts[0] if len(parts) > 1 else ""


def _split(pid: str) -> tuple[str, str]:
    c, _, i = pid.partition(":")
    return c, i


def _edge_out(e: dict) -> dict:
    return {"source": e["source_paper_id"], "target": e["target_paper_id"], "relation": e["relation"],
            "status": e.get("status"), "confidence": e.get("confidence"), "insight": e.get("insight", ""),
            "conditions": e.get("conditions") or [],
            "evidence_a": (e.get("evidence_a") or {}).get("text", ""),
            "evidence_b": (e.get("evidence_b") or {}).get("text", ""),
            "page_a": (e.get("evidence_a") or {}).get("page"),
            "page_b": (e.get("evidence_b") or {}).get("page"),
            "section_a": (e.get("evidence_a") or {}).get("section") or "",
            "section_b": (e.get("evidence_b") or {}).get("section") or ""}


@router.get("/graph")
def graph(
    include_ext: bool = True,
    include_candidate: bool = False,
    scope: str | None = None,
    venue: str | None = None,
    q: str | None = None,
    max_nodes: int = Query(500, ge=0, le=5000),
) -> dict:
    db = get_db()
    all_noted = {p["_id"]: p for p in db.papers.find({"note_path": {"$nin": [None, ""]}},
                                                       {"title": 1, "title_zh": 1, "venue": 1, "type": 1, "note_path": 1})}
    venue_cnt: dict[str, int] = {}
    for p in all_noted.values():
        v = p.get("venue")
        if v:
            venue_cnt[v] = venue_cnt.get(v, 0) + 1
    venues = [v for v, _ in sorted(venue_cnt.items(), key=lambda x: -x[1])]
    noted = {pid: p for pid, p in all_noted.items() if p.get("venue") == venue} if venue else all_noted

    eq = {"status": {"$in": ["accepted", "candidate"]} if include_candidate else "accepted"}
    edges = [e for e in db.paper_edges.find(eq)
             if e["source_paper_id"] in noted or e["target_paper_id"] in noted]
    if not include_ext:
        edges = [e for e in edges if e["source_paper_id"] in noted and e["target_paper_id"] in noted]
    ext_ids = {x for e in edges for x in (e["source_paper_id"], e["target_paper_id"])} - set(noted)
    ext = ({p["_id"]: p for p in db.papers.find({"_id": {"$in": list(ext_ids)}},
                                                {"title": 1, "title_zh": 1, "venue": 1, "type": 1})}
           if ext_ids else {})
    if scope is None:
        scope = "all" if db.topics.count_documents({"scope": "all"}, limit=1) else None
    tq = {"scope": scope} if scope else {}
    topics = list(db.topics.find(tq, {"md": 0, "cards": 0, "digests": 0}))

    total_notes, total_edges, total_ext = len(noted), len(edges), len(ext_ids)
    kw = (q or "").strip().lower()
    if kw:
        matched: set[str] = set()
        for pid, p in (*noted.items(), *ext.items()):
            if kw in f"{p.get('title', '')} {p.get('title_zh') or ''}".lower():
                matched.add(pid)
        for t in topics:
            hay = f"{t.get('name', '')} {t.get('summary', '')} {' '.join(t.get('keywords') or [])}".lower()
            if kw in hay:
                matched.update(pid for pid in t.get("papers", []) if pid in noted or pid in ext)
        keep_ids = set(matched)
        for e in edges:
            s, tg = e["source_paper_id"], e["target_paper_id"]
            if s in matched:
                keep_ids.add(tg)
            if tg in matched:
                keep_ids.add(s)
        edges = [e for e in edges if e["source_paper_id"] in keep_ids and e["target_paper_id"] in keep_ids]
        cap = max(max_nodes, 800) if max_nodes else 0
        if cap and len(keep_ids) > cap:
            deg: dict[str, int] = {}
            for e in edges:
                deg[e["source_paper_id"]] = deg.get(e["source_paper_id"], 0) + 1
                deg[e["target_paper_id"]] = deg.get(e["target_paper_id"], 0) + 1
            keep_ids = set(sorted(keep_ids, key=lambda pid: (pid not in matched, -(deg.get(pid, 0)), pid))[:cap])
            edges = [e for e in edges if e["source_paper_id"] in keep_ids and e["target_paper_id"] in keep_ids]
    elif max_nodes > 0:
        deg = {}
        for e in edges:
            deg[e["source_paper_id"]] = deg.get(e["source_paper_id"], 0) + 1
            deg[e["target_paper_id"]] = deg.get(e["target_paper_id"], 0) + 1
        keep_ids = set(sorted(deg, key=lambda pid: (-(deg[pid]), pid not in noted, pid))[:max_nodes])
        edges = [e for e in edges if e["source_paper_id"] in keep_ids and e["target_paper_id"] in keep_ids]
    else:
        keep_ids = set(noted) | set(ext)

    kept_topics = [t for t in topics if any(pid in keep_ids for pid in t.get("papers", []))]
    topic_of: dict[str, list[str]] = {}
    for t in kept_topics:
        for pid in t["papers"]:
            if pid in keep_ids:
                topic_of.setdefault(pid, []).append(t["_id"])
    nodes = []
    shown_notes = 0
    for pid, p in noted.items():
        if pid not in keep_ids:
            continue
        shown_notes += 1
        c, i = _split(pid)
        nodes.append({"id": pid, "kind": "note", "conf": c, "pid": i, "title": p["title"], "title_zh": p.get("title_zh") or "", "venue": p.get("venue"),
                      "folder": _folder(p.get("note_path", "")), "topics": topic_of.get(pid, [])})
    for pid, p in ext.items():
        if pid not in keep_ids:
            continue
        c, i = _split(pid)
        nodes.append({"id": pid, "kind": "ext", "conf": c, "pid": i, "title": p["title"], "title_zh": p.get("title_zh") or "", "venue": p.get("venue"),
                      "folder": "", "topics": []})
    for t in kept_topics:
        nodes.append({"id": t["_id"], "kind": "topic", "title": t["name"], "summary": t.get("summary", ""),
                      "scope": t.get("scope", ""), "keywords": t.get("keywords") or [],
                      "papers": [pid for pid in t["papers"] if pid in keep_ids]})
    return {"nodes": nodes, "edges": [_edge_out(e) for e in edges], "venues": venues,
            "counts": {"notes": total_notes, "ext": total_ext, "topics": len(topics), "edges": total_edges,
                       "shown_notes": shown_notes, "shown_edges": len(edges)}}


_REL_RANK = {
    "contradicts": 0,
    "builds_on": 1,
    "same_problem_diff_method": 2,
    "applies": 3,
    "complementary": 4,
}


def _paper_brief(pid: str, m: dict | None) -> dict:
    c, i = _split(pid)
    m = m or {}
    return {
        "id": pid, "conf": c, "pid": i,
        "title": m.get("title", pid), "title_zh": m.get("title_zh") or "",
        "venue": m.get("venue") or "",
        "category": m.get("category") or "",
        "subcategory": m.get("subcategory") or "",
        "has_note": bool(m.get("note_path")),
    }


@router.get("/edges")
def list_edges(
    relation: str | None = None,
    category: str | None = None,
    subcategory: str | None = None,
    q: str | None = None,
    venue: str | None = None,
    cross_venue: bool = False,
    include_ext: bool = False,
    sort: Literal["priority", "confidence", "recent"] = "priority",
    offset: int = Query(0, ge=0),
    limit: int = Query(24, ge=1, le=100),
) -> dict:
    db = get_db()
    noted = {p["_id"]: p for p in db.papers.find(
        {"note_path": {"$nin": [None, ""]}},
        {"title": 1, "title_zh": 1, "venue": 1, "note_path": 1, "category": 1, "subcategory": 1},
    )}
    venue_cnt: dict[str, int] = {}
    for p in noted.values():
        v = p.get("venue")
        if v:
            venue_cnt[v] = venue_cnt.get(v, 0) + 1
    venues = [v for v, _ in sorted(venue_cnt.items(), key=lambda x: -x[1])]

    edges = list(db.paper_edges.find(
        {"status": "accepted"},
        {"source_paper_id": 1, "target_paper_id": 1, "relation": 1, "status": 1,
         "confidence": 1, "insight": 1, "conditions": 1, "created_at": 1,
         "evidence_a": 1, "evidence_b": 1},
    ))
    if include_ext:
        edges = [e for e in edges if e["source_paper_id"] in noted or e["target_paper_id"] in noted]
    else:
        edges = [e for e in edges if e["source_paper_id"] in noted and e["target_paper_id"] in noted]

    ext_ids = ({x for e in edges for x in (e["source_paper_id"], e["target_paper_id"])} - set(noted)) if include_ext else set()
    ext = ({p["_id"]: p for p in db.papers.find(
        {"_id": {"$in": list(ext_ids)}}, {"title": 1, "title_zh": 1, "venue": 1, "category": 1, "subcategory": 1},
    )} if ext_ids else {})
    meta = {**noted, **ext}

    if venue:
        edges = [e for e in edges
                 if (meta.get(e["source_paper_id"]) or {}).get("venue") == venue
                 or (meta.get(e["target_paper_id"]) or {}).get("venue") == venue]
    if cross_venue:
        filtered = []
        for e in edges:
            va = (meta.get(e["source_paper_id"]) or {}).get("venue") or ""
            vb = (meta.get(e["target_paper_id"]) or {}).get("venue") or ""
            if va and vb and va != vb:
                filtered.append(e)
        edges = filtered

    kw = (q or "").strip().lower()
    if kw:
        matched_edges = []
        for e in edges:
            ma = meta.get(e["source_paper_id"]) or {}
            mb = meta.get(e["target_paper_id"]) or {}
            hay = " ".join((
                ma.get("title", ""), ma.get("title_zh") or "",
                mb.get("title", ""), mb.get("title_zh") or "",
                e.get("insight") or "", " ".join(e.get("conditions") or []),
            )).lower()
            if kw in hay:
                matched_edges.append(e)
        edges = matched_edges

    cat_cnt: dict[str, int] = {}
    for e in edges:
        if relation and e.get("relation") != relation:
            continue
        ca = (meta.get(e["source_paper_id"]) or {}).get("category") or ""
        cb = (meta.get(e["target_paper_id"]) or {}).get("category") or ""
        for cv in ({ca, cb} - {""}):
            cat_cnt[cv] = cat_cnt.get(cv, 0) + 1
    categories = [{"name": k, "count": v} for k, v in sorted(cat_cnt.items(), key=lambda x: (-x[1], x[0]))]

    if category:
        edges = [e for e in edges
                 if (meta.get(e["source_paper_id"]) or {}).get("category") == category
                 or (meta.get(e["target_paper_id"]) or {}).get("category") == category]

    sub_cnt: dict[str, int] = {}
    if category:
        for e in edges:
            if relation and e.get("relation") != relation:
                continue
            seen_sub: set[str] = set()
            for pid in (e["source_paper_id"], e["target_paper_id"]):
                mp = meta.get(pid) or {}
                if mp.get("category") == category and mp.get("subcategory"):
                    seen_sub.add(mp["subcategory"])
            for sv in seen_sub:
                sub_cnt[sv] = sub_cnt.get(sv, 0) + 1
    subcategories = [{"name": k, "count": v} for k, v in sorted(sub_cnt.items(), key=lambda x: (-x[1], x[0]))]

    if subcategory:
        def _match_sub(pid: str) -> bool:
            mp = meta.get(pid) or {}
            return mp.get("subcategory") == subcategory and (not category or mp.get("category") == category)
        edges = [e for e in edges if _match_sub(e["source_paper_id"]) or _match_sub(e["target_paper_id"])]

    rel_counts: dict[str, int] = {k: 0 for k in _REL_RANK}
    deg: dict[str, int] = {}
    deg_contra: dict[str, int] = {}
    deg_build: dict[str, int] = {}
    for e in edges:
        r = e.get("relation") or ""
        if r in rel_counts:
            rel_counts[r] += 1
        for pid in (e["source_paper_id"], e["target_paper_id"]):
            if pid in noted:
                deg[pid] = deg.get(pid, 0) + 1
                if r == "contradicts":
                    deg_contra[pid] = deg_contra.get(pid, 0) + 1
                elif r == "builds_on":
                    deg_build[pid] = deg_build.get(pid, 0) + 1

    hubs = []
    if offset == 0 and deg:
        top_pids = sorted(deg, key=lambda pid: (-deg_contra.get(pid, 0), -deg_build.get(pid, 0), -deg[pid], pid))[:12]
        hubs = [{**_paper_brief(pid, noted[pid]), "degree": deg[pid],
                 "contradicts": deg_contra.get(pid, 0), "builds_on": deg_build.get(pid, 0)}
                for pid in top_pids]

    all_count = len(edges)
    if relation:
        edges = [e for e in edges if e.get("relation") == relation]

    if sort == "confidence":
        edges.sort(key=lambda e: (-(e.get("confidence") or 0.0), _REL_RANK.get(e.get("relation", ""), 9), e["source_paper_id"]))
    elif sort == "recent":
        edges.sort(key=lambda e: (str(e.get("created_at") or ""), e.get("confidence") or 0.0), reverse=True)
    else:
        edges.sort(key=lambda e: (_REL_RANK.get(e.get("relation", ""), 9), -(e.get("confidence") or 0.0), e["source_paper_id"]))

    page = edges[offset:offset + limit]
    items = [
        {**_edge_out(e),
         "paper_a": _paper_brief(e["source_paper_id"], meta.get(e["source_paper_id"])),
         "paper_b": _paper_brief(e["target_paper_id"], meta.get(e["target_paper_id"]))}
        for e in page
    ]
    scope = "all" if db.topics.count_documents({"scope": "all"}, limit=1) else None
    topics_count = db.topics.count_documents({"scope": scope} if scope else {})
    return {
        "items": items,
        "total": len(edges),
        "counts": {"notes": len(noted), "topics": topics_count, "all": all_count, **rel_counts},
        "venues": venues,
        "categories": categories,
        "subcategories": subcategories,
        "hubs": hubs,
    }


@router.get("/paper/{conf}/{pid}")
def paper_links(conf: str, pid: str) -> dict:
    db = get_db()
    me = f"{conf}:{pid}"
    edges = list(db.paper_edges.find({"status": "accepted", "$or": [{"source_paper_id": me},
                                                                     {"target_paper_id": me}]}))
    others = {e["target_paper_id"] if e["source_paper_id"] == me else e["source_paper_id"] for e in edges}
    meta = {p["_id"]: p for p in db.papers.find({"_id": {"$in": list(others | {me})}},
                                                  {"title": 1, "title_zh": 1, "venue": 1, "note_path": 1})}
    out = []
    for e in edges:
        o = e["target_paper_id"] if e["source_paper_id"] == me else e["source_paper_id"]
        m = meta.get(o, {})
        c, i = _split(o)
        out.append({**_edge_out(e), "other": {"id": o, "conf": c, "pid": i, "title": m.get("title", o), "title_zh": m.get("title_zh") or "",
                                              "venue": m.get("venue"), "has_note": note_exists(m.get("note_path"))},
                    "outgoing": e["source_paper_id"] == me})
    out.sort(key=lambda x: (not x["other"]["has_note"], -(x["confidence"] or 0)))
    topics = [{"id": t["_id"], "name": t["name"], "summary": t.get("summary", "")}
              for t in db.topics.find({"papers": me}, {"md": 0})]
    return {"paper": _paper_brief(me, meta.get(me)), "edges": out, "topics": topics}


@router.get("/topics")
def topics() -> list[dict]:
    db = get_db()
    ts = list(db.topics.find({}, {"md": 0, "cards": 0, "digests": 0}))
    snap_counts = {
        d["_id"]: d["n"]
        for d in db.topic_snapshots.aggregate([{"$group": {"_id": "$topic_id", "n": {"$sum": 1}}}])
    }
    titles = {p["_id"]: p.get("title_zh") or p["title"] for p in db.papers.find(
        {"_id": {"$in": [x for t in ts for x in t.get("papers", [])]}}, {"title": 1, "title_zh": 1})}
    return [{"id": t["_id"], "name": t["name"], "summary": t.get("summary", ""), "scope": t.get("scope", ""),
             "keywords": t.get("keywords") or [],
             "area": t.get("area"), "style": t.get("style", ""),
             "question": t.get("question", ""), "revision": t.get("revision", 1),
             "concept_count": len(t.get("concept_slugs") or []),
             "relation_count": len(t.get("relations") or []),
             "snapshot_count": snap_counts.get(t["_id"], 0),
             "papers": [{"id": x, "title": titles.get(x, x)} for x in t.get("papers", [])],
             "updated_at": t.get("updated_at")}
            for t in sorted(ts, key=lambda t: (t.get("style") != "synthesis-v2", -len(t.get("papers", []))))]


def _routes(md: str, stem_of: dict[str, str]) -> list[dict]:
    """解析整合筆記「## 方法路線」底下的 ### 路線 → [{name, intro, papers[]}](論文依 [[stem]] 對回 id)。"""
    m = re.search(r"^## 方法路線[^\n]*\n(.*?)(?=^## |\Z)", md, re.S | re.M)
    if not m:
        return []
    pid_of = {v: k for k, v in stem_of.items()}
    out, seen = [], set()
    for blk in re.split(r"^### ", m.group(1), flags=re.M)[1:]:
        name, _, body = blk.partition("\n")
        intro = " ".join(ln.strip() for ln in body.split("\n") if ln.strip() and not ln.lstrip().startswith(("-", "*")))
        ps = []
        for stem in re.findall(r"\[\[([^\]|\\]+)", body):
            pid = pid_of.get(stem.strip())
            if pid and pid not in seen:
                seen.add(pid)
                ps.append(pid)
        if ps:
            out.append({"name": name.strip().strip("*# "), "intro": intro[:400], "papers": ps, "auto": []})
    return out


def _fill_routes(db, routes: list[dict], papers: list[str]) -> None:
    """模型常只在路線下列出部分論文 → 其餘論文依向量與各路線質心的相似度歸入(記在 auto)。"""
    if not routes:
        return
    emb = {p["_id"]: np.frombuffer(bytes(p["emb"]), dtype=np.float32) for p in db.papers.find(
        {"_id": {"$in": papers}, "emb": {"$exists": True}}, {"emb": 1})}
    unit = {k: v / max(float(np.linalg.norm(v)), 1e-9) for k, v in emb.items()}
    cents = []
    for r in routes:
        vs = [unit[p] for p in r["papers"] if p in unit]
        c = np.mean(vs, axis=0) if vs else None
        cents.append(None if c is None else c / max(float(np.linalg.norm(c)), 1e-9))
    listed = {p for r in routes for p in r["papers"]}
    for pid in papers:
        if pid in listed or pid not in unit:
            continue
        sims = [-1.0 if c is None else float(unit[pid] @ c) for c in cents]
        routes[int(np.argmax(sims))]["auto"].append(pid)


def _label(m: dict) -> str:
    """論文簡稱(發現內文的引用膠囊):英文標題冒號前的名稱,太長就用中文標題前段。"""
    en = re.split(r"[:：]", m.get("title", ""))[0].strip()
    if 0 < len(en) <= 28:
        return en
    zh = re.split(r"[:：]", m.get("title_zh") or "")[0].strip()
    return (zh or en)[:16]


AGENT_RUNS = Path(__file__).resolve().parents[3] / "cache" / "agent_runs"
KIND_OF = {"核心問題": "core", "主要發現": "consensus", "分歧與取捨": "conflict", "合看才得到的洞見": "insight", "尚未解決": "open"}
GENERIC = re.compile(r"^(本群論文|本主題|這群論文|多篇論文)?(共同的?)?(第[一二三四五]個)?(共同的?)?"
                     r"(核心問題|一致結論|多篇一致|看似矛盾|合看才得到的洞見|合看洞見|未解決問題|尚未解決|洞見)(是|為)?$")


def _split_title(text: str) -> tuple[str, str]:
    """發現 → (標題, 內文)。標題取 **粗體**;否則取第一個「:」「——」「。」前的短句
    (若只是「一致結論」這類泛稱就往後取)。切之前先遮住 [[連結]],避免切到論文標題裡的冒號。"""
    links: list[str] = []
    masked = re.sub(r"\[\[[^\]]*\]\]", lambda m: links.append(m.group(0)) or f"\x00{len(links) - 1}\x00", text)
    back = lambda s_: re.sub(r"\x00(\d+)\x00", lambda m: links[int(m.group(1))], s_).strip()  # noqa: E731
    m = re.match(r"^\*\*(.+?)\*\*\s*[:：]?\s*(.*)$", masked, re.S)
    if m:
        return back(m.group(1)), back(m.group(2))
    body = masked
    for _ in range(2):
        m = re.match(r"^(.{4,60}?)(?:[:：]|——|。)(.*)$", body, re.S)
        if not m:
            break
        head = m.group(1).strip()
        if GENERIC.match(head):
            body = m.group(2).strip()
            continue
        return back(head), back(m.group(2))
    return "", back(body)


def _findings(t: dict, stem_of: dict[str, str], label_of: dict[str, str] | None = None) -> list[dict]:
    """[{kind, title, text, papers}]:agent 版取執行紀錄(含完整依據論文),其餘從筆記條列與引用解析。"""
    f = AGENT_RUNS / t.get("scope", "") / f"{t['name']}.json"
    if t.get("style") == "agent" and f.exists():
        run = json.loads(f.read_text())
        label_of = label_of or {}
        link = {a: f"[[{stem_of[p]}|{label_of.get(p, a)}]]" for a, p in run.get("alias", {}).items() if p in stem_of}
        out = []
        for x in run.get("findings", []):
            # 代號 P12 → 論文連結(前端顯示成可點的膠囊)
            text = re.sub(r"(?<![A-Za-z0-9])P(\d+)(?!\d)", lambda m: link.get(f"P{m.group(1)}", m.group(0)), x["text"])
            title, body = _split_title(text)
            out.append({"kind": x["kind"], "title": title, "text": body, "papers": x["papers"]})
        return out
    pid_of = {v: k for k, v in stem_of.items()}
    out = []
    for sec in re.split(r"^## ", t.get("md", ""), flags=re.M)[1:]:
        head, _, body = sec.partition("\n")
        kind = KIND_OF.get(head.strip())
        if not kind:
            continue
        for ln in body.split("\n"):
            m = re.match(r"\s*(?:[-*]|\d+\.)\s+(.*)", ln)
            if not m:
                continue
            ps = list(dict.fromkeys(pid_of[s.strip()] for s in re.findall(r"\[\[([^\]|\\]+)", m.group(1)) if s.strip() in pid_of))
            title, body_ = _split_title(m.group(1))
            out.append({"kind": kind, "title": title, "text": body_, "papers": ps})
    return out


@router.get("/topic/{tid:path}/snapshots")
def topic_snapshots(tid: str) -> dict:
    """回傳該主題／融合的目前版本與所有升級前快照（供前端前後對比使用）。"""
    from pipelines.knowledge.topic_snapshots import compute_topic_metrics, snapshot_label

    db = get_db()
    t = db.topics.find_one({"_id": tid})
    if not t and (al := db.topic_aliases.find_one({"_id": tid})):
        t = db.topics.find_one({"_id": al["to"]})
    if not t:
        raise HTTPException(404, "topic not found")

    snaps = list(db.topic_snapshots.find({"topic_id": t["_id"]}).sort("captured_at", -1))
    return {
        "topic_id": t["_id"],
        "name": t.get("name", ""),
        "style": t.get("style", ""),
        "current": {
            "label": f"目前版本（{snapshot_label(t)}）",
            "style": t.get("style") or "read",
            "revision": t.get("revision"),
            "updated_at": t.get("updated_at"),
            "md": t.get("md") or "",
            "metrics": compute_topic_metrics(t),
        },
        "snapshots": [
            {
                "id": s["_id"],
                "label": s.get("label") or snapshot_label(s),
                "style": s.get("style") or "read",
                "revision": s.get("revision"),
                "reason": s.get("reason") or "",
                "captured_at": s.get("captured_at"),
                "source_updated_at": s.get("source_updated_at"),
                "md": s.get("md") or "",
                "metrics": s.get("metrics") or compute_topic_metrics(s),
            }
            for s in snaps
        ],
        "revisions": t.get("revisions") or [],
    }


@router.get("/topic/{tid:path}")
def topic(tid: str) -> dict:
    db = get_db()
    t = db.topics.find_one({"_id": tid})
    if not t and (al := db.topic_aliases.find_one({"_id": tid})):
        t = db.topics.find_one({"_id": al["to"]})  # 已被合併的子主題:回傳合併後的主題,前端據 id 轉址
    if not t:
        raise HTTPException(404, "topic not found")
    meta = {p["_id"]: p for p in db.papers.find({"_id": {"$in": t["papers"]}},
                                                  {"title": 1, "title_zh": 1, "venue": 1, "type": 1, "note_path": 1})}
    papers = []
    for pid in t["papers"]:
        m = meta.get(pid, {})
        c, i = _split(pid)
        papers.append({"id": pid, "conf": c, "pid": i, "title": m.get("title", pid), "title_zh": m.get("title_zh") or "",
                       "venue": m.get("venue") or "", "type": m.get("type") or "", "has_note": note_exists(m.get("note_path")),
                       "stem": _stem(m["note_path"]) if m.get("note_path") else ""})
    pset = set(t["papers"])
    n_edges = sum(1 for e in db.paper_edges.find({"status": "accepted", "source_paper_id": {"$in": t["papers"]}},
                                                  {"target_paper_id": 1}) if e["target_paper_id"] in pset)
    area = db.topic_areas.find_one({"_id": t["area"]}, {"name": 1}) if t.get("area") else None
    stem_of = {pid: _stem(m["note_path"]) for pid, m in meta.items() if m.get("note_path")}
    routes = _routes(t["md"], stem_of) if t.get("style") in ("read", "agent") else []
    _fill_routes(db, routes, t["papers"])
    out = {"id": t["_id"], "name": t["name"], "summary": t.get("summary", ""), "scope": t.get("scope", ""),
           "keywords": t.get("keywords") or [],
           "papers": papers, "edges": n_edges, "md": t["md"], "updated_at": t.get("updated_at"),
           "area": {"id": area["_id"], "name": area["name"]} if area else None,
           "cards": t.get("cards") or {}, "digests": t.get("digests") or {}, "routes": routes,
           "style": t.get("style", ""), "agent": t.get("agent"), "findings": _findings(t, stem_of, {pid: _label(m) for pid, m in meta.items()}),
           "snapshot_count": db.topic_snapshots.count_documents({"topic_id": t["_id"]})}
    if t.get("style") == "synthesis-v2":
        cslugs = t.get("concept_slugs") or []
        concept_docs = {
            c["slug"]: {
                "slug": c["slug"],
                "canonical_zh": c.get("canonical_zh", ""),
                "canonical_en": c.get("canonical_en", ""),
                "plain_summary": c.get("plain_summary", ""),
                "scope_note": c.get("scope_note", ""),
                "aliases": c.get("aliases") or [],
                "source_count": len(c.get("source_ids") or []),
                "angles": [
                    ri for ri in (c.get("relative_index") or [])
                    if ri.get("source_id") in pset
                ],
            }
            for c in db.concept_pages.find({"slug": {"$in": cslugs}}, {"md": 0})
        }
        claims_by_source: dict[str, list[dict]] = {}
        for cl in db.claims.find({"paper_id": {"$in": t["papers"]}}):
            claims_by_source.setdefault(cl["paper_id"], []).append({
                "id": cl["_id"],
                "claim": cl.get("claim", ""),
                "conditions": cl.get("conditions") or {},
                "evidence_type": cl.get("evidence_type", "observation"),
                "metric_or_number": cl.get("metric_or_number", ""),
                "location": cl.get("location") or {},
                "facets": cl.get("facets") or {},
                "verified": bool(cl.get("verified", True)),
                "concept_ids": cl.get("concept_ids") or [],
            })
        # 已定位過的主張附上原文頁碼（定位由 /api/writing/locate-claims 按需觸發）
        all_ids = [c["id"] for cs in claims_by_source.values() for c in cs]
        for loc in db.claim_locations.find({"_id": {"$in": all_ids}, "found": True}, {"key": 1, "page": 1}):
            for cs in claims_by_source.values():
                for c in cs:
                    if c["id"] == loc["_id"]:
                        c["pdf"] = {"page": loc["page"], "url": f"/api/original/{loc['key']}.pdf#page={loc['page']}"}
        out.update({
            "question": t.get("question", ""),
            "revision": t.get("revision", 1),
            "matrix": t.get("matrix") or {"dimensions": [], "rows": []},
            "relations": t.get("relations") or [],
            "synthesis": t.get("synthesis") or {},
            "revisions": t.get("revisions") or [],
            "verification": t.get("verification"),
            "user_notes": t.get("user_notes") or [],
            "concepts": [concept_docs[s] for s in cslugs if s in concept_docs],
            "claims_by_source": claims_by_source,
        })
    return out


@router.get("/areas")
def areas() -> list[dict]:
    db = get_db()
    n = {t["_id"]: len(t["papers"]) for t in db.topics.find({}, {"papers": 1})}
    return [{"id": a["_id"], "name": a["name"], "summary": a.get("summary", ""), "scope": a.get("scope", ""),
             "topics": [x for x in a["topics"] if x in n], "n_papers": sum(n.get(x, 0) for x in a["topics"]),
             "has_note": bool(a.get("md"))} for a in db.topic_areas.find({}, {"md": 0}).sort("order", 1)]


def _topic_scope(db, scope: str) -> tuple[str, dict]:
    from pipelines.knowledge import topic_links

    scope = scope or topic_links.default_scope(db)
    data = topic_links.aggregate(db, scope)
    if not data["topics"]:
        raise HTTPException(404, "這個範圍沒有主題")
    return scope, data


@router.get("/topic-graph")
def topic_graph(scope: str = "") -> dict:
    """主題層級的知識網:節點=子主題(依大主題分群),邊=兩主題論文之間已驗證關係的合計。

    邊上帶 topic_links.py 由 LLM 寫好的解讀(label / summary);論文配對明細另由 /topic-link 取得。
    stale=True 表示解讀產生後兩主題間的論文關係又有變動,需要重跑 topic_links。
    """
    db = get_db()
    scope, data = _topic_scope(db, scope)
    area_ids = data["area_ids"]
    areas_out = [{"id": a["_id"], "name": a["name"], "summary": a.get("summary", "")} for a in data["areas"]]
    if any(t.get("area") not in area_ids for t in data["topics"]):
        areas_out.append({"id": "", "name": "未分大主題", "summary": ""})
    links = {d["_id"]: d for d in db.topic_links.find({"scope": scope}, {"groups": 0})}

    edges_out = []
    for (a, b), agg in sorted(data["pairs"].items(), key=lambda kv: -kv[1]["weight"]):
        ln = links.get(f"{a}|{b}")
        edges_out.append({"a": a, "b": b, "weight": agg["weight"], "relations": agg["relations"],
                          "label": ln["label"] if ln else "", "summary": ln["summary"] if ln else "",
                          "stale": bool(ln) and ln.get("sig") != agg["sig"]})
    topics_out = [{"id": t["_id"], "name": t["name"], "summary": t.get("summary", ""),
                   "area": t.get("area") if t.get("area") in area_ids else "",
                   "n_papers": len(t.get("papers") or []), "intra": data["intra"].get(t["_id"], 0)}
                  for t in data["topics"]]
    tids = {t["_id"] for t in data["topics"]}
    domains_out = [{"id": d["_id"], "name": d["name"], "summary": d.get("summary", ""),
                    "topics": [x for x in d.get("topics") or [] if x in tids],
                    "primary": [x for x in d.get("primary") or [] if x in tids]}
                   for d in db.topic_domains.find({"scope": scope}).sort("order", 1)]
    tree_doc = db.topic_tree.find_one({"_id": scope}) or {}
    tree = None
    if tree_doc.get("nodes"):
        tree = {"root": tree_doc["root"], "nodes": {
            k: {"id": k, "name": n.get("name", ""), "summary": n.get("summary", ""), "depth": n.get("depth", 0),
                "children": n.get("children") or [], "leaf_topics": [x for x in n.get("leaf_topics") or [] if x in tids],
                "topics": [x for x in n.get("topics") or [] if x in tids]}
            for k, n in tree_doc["nodes"].items()}}
    return {"scope": scope, "areas": areas_out, "topics": topics_out, "edges": edges_out,
            "domains": [d for d in domains_out if d["topics"]], "tree": tree,
            "summarized": sum(1 for e in edges_out if e["summary"])}


@router.get("/topic-link")
def topic_link(a: str, b: str, scope: str = "", max_pairs: int = Query(8, ge=1, le=50)) -> dict:
    """一條主題連線的明細:LLM 分好的「共同問題」組(各附論文配對),以及沒被歸組的其他配對。"""
    if b < a:
        a, b = b, a
    db = get_db()
    scope, data = _topic_scope(db, scope)
    agg = data["pairs"].get((a, b))
    if not agg:
        raise HTTPException(404, "這兩個主題之間沒有論文關係")
    ln = db.topic_links.find_one({"_id": f"{a}|{b}"}) or {}
    fresh = ln.get("sig") == agg["sig"]  # 配對有變動時,舊的組別編號對不上,只顯示一般清單
    groups = ln.get("groups") or [] if fresh else []
    grouped = {i for g in groups for i in g["pairs"]}
    others = [i for i in range(len(agg["pairs"])) if i not in grouped][:max_pairs]
    used = sorted(grouped | set(others))
    ids = {x for i in used for x in (agg["pairs"][i]["pa"], agg["pairs"][i]["pb"])}
    titles = {p["_id"]: p.get("title_zh") or p.get("title") or p["_id"]
              for p in db.papers.find({"_id": {"$in": list(ids)}}, {"title": 1, "title_zh": 1})}

    def pair(i: int) -> dict:
        p = agg["pairs"][i]
        return {"a_paper": p["pa"], "b_paper": p["pb"], "a_title": titles.get(p["pa"], p["pa"]),
                "b_title": titles.get(p["pb"], p["pb"]), "relation": p["relation"],
                "a_is_source": p["source"] == p["pa"], "insight": p["insight"], "confidence": p["confidence"]}

    return {"a": a, "b": b, "weight": agg["weight"], "relations": agg["relations"],
            "label": ln.get("label", ""), "summary": ln.get("summary", ""), "stale": bool(ln) and not fresh,
            "groups": [{"theme": g["theme"], "takeaway": g.get("takeaway", ""), "pairs": [pair(i) for i in g["pairs"]]}
                       for g in groups],
            "others": [pair(i) for i in others], "others_total": len(agg["pairs"]) - len(grouped)}


@router.get("/area/{aid:path}")
def area(aid: str) -> dict:
    db = get_db()
    a = db.topic_areas.find_one({"_id": aid})
    if not a:
        raise HTTPException(404, "area not found")
    ts = {t["_id"]: t for t in db.topics.find({"_id": {"$in": a["topics"]}}, {"md": 0, "cards": 0})}
    topics = [{"id": x, "name": ts[x]["name"], "summary": ts[x].get("summary", ""), "n_papers": len(ts[x]["papers"])}
              for x in a["topics"] if x in ts]
    return {"id": a["_id"], "name": a["name"], "summary": a.get("summary", ""), "scope": a.get("scope", ""),
            "topics": topics, "n_papers": sum(t["n_papers"] for t in topics), "md": a.get("md", ""),
            "updated_at": a.get("updated_at")}


@router.get("/note-index")
def note_index() -> dict:
    """筆記檔名(stem)→ 站內路由。所有有 note_path 的論文(v1 專案筆記 + v2 vault 筆記)與主題。"""
    db = get_db()
    out = {}
    for p in db.papers.find({"note_path": {"$nin": [None, ""]}}, {"note_path": 1, "note_version": 1}):
        c, i = _split(p["_id"])
        stem = _stem(p["note_path"])
        if p.get("note_version") == "v2" or stem not in out:  # 撞名時 v2 優先
            out[stem] = f"/paper/{c}/{i}"
    for t in db.topics.find({}, {"note_path": 1}):
        if t.get("note_path"):
            out[_stem(t["note_path"])] = f"/topics/{t['_id']}"
    for a in db.topic_areas.find({"note_path": {"$exists": True}}, {"note_path": 1}):
        out[_stem(a["note_path"])] = f"/topics/{a['_id']}"
    for cp in db.concept_pages.find({}, {"slug": 1, "canonical_zh": 1, "note_path": 1}):
        href = f"/concepts/{cp['slug']}"
        out[cp["slug"]] = href
        if cp.get("canonical_zh"):
            out[cp["canonical_zh"]] = href
        if cp.get("note_path"):
            out[_stem(cp["note_path"])] = href
    return out


# ───────────────────────── 問題導向融合工作台與權威概念 API ─────────────────────────
class FuseRequest(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    paper_ids: list[str] = Field(min_length=2, max_length=15)
    title: str | None = Field(default=None, max_length=120)
    model: str | None = Field(default=None, max_length=120)


class AugmentRequest(BaseModel):
    add_paper_ids: list[str] = Field(min_length=1, max_length=10)
    question: str | None = Field(default=None, max_length=500)
    model: str | None = Field(default=None, max_length=120)


class NoteAppendRequest(BaseModel):
    text: str = Field(min_length=1, max_length=800)
    relation_id: str | None = Field(default=None, max_length=64)


class ConceptPatchRequest(BaseModel):
    aliases: list[str] | None = None
    plain_summary: str | None = Field(default=None, max_length=200)
    why_it_matters: str | None = Field(default=None, max_length=300)
    concrete_example: str | None = Field(default=None, max_length=500)
    scope_note: str | None = Field(default=None, max_length=500)
    definition: str | None = Field(default=None, max_length=1500)
    broader_slugs: list[str] | None = None
    narrower_slugs: list[str] | None = None
    related_slugs: list[str] | None = None


class HypothesisPatchRequest(BaseModel):
    status: Literal["open", "testing", "confirmed", "refuted"]
    result_note: str | None = Field(default=None, max_length=800)


class ReadinessRequest(BaseModel):
    paper_ids: list[str] = Field(min_length=1, max_length=30)


def _runner(request: FRequest) -> JobRunner:
    return request.app.state.jobs


def _candidate_item(m: dict, claimed_pids: set[str]) -> dict:
    key = f"{m['conf']}:{m['id']}"
    return {
        "id": key,
        "conf": m["conf"],
        "pid": str(m["id"]),
        "title": m.get("title", ""),
        "title_zh": m.get("title_zh") or "",
        "venue": m.get("venue") or "",
        "topic": m.get("topic") or "",
        "tech_tags": (m.get("tech_tags") or [])[:6],
        "benchmarks": (m.get("benchmarks") or [])[:5],
        "note_version": m.get("note_version") or ("v2" if str(m.get("note_path", "")).startswith("vault:") else "v1"),
        "has_claims": key in claimed_pids,
        "excerpt": (m.get("insight") or m.get("abstract") or "")[:200],
    }


_NOTE_JOB_FIELDS = ("id", "status", "error", "cancel_requested")


@router.post("/readiness")
def fusion_readiness(body: ReadinessRequest, jobs: JobRunner = Depends(_runner)) -> dict:
    """比較前的就緒檢查：逐篇回報是否已有可融合的深度筆記，以及最近一次筆記工作的狀態。

    順序依輸入、重複的 id 只算一篇；找不到的 id 放在 not_found。
    """
    ids = list(dict.fromkeys(x.strip() for x in body.paper_ids if x.strip()))
    db = get_db()
    docs = {
        d["_id"]: d
        for d in db.papers.find(
            {"_id": {"$in": ids}},
            {"title": 1, "title_zh": 1, "venue": 1, "conf": 1, "id": 1, "topic": 1,
             "tech_tags": 1, "benchmarks": 1, "note_path": 1, "note_version": 1, "insight": 1, "abstract": 1},
        )
    }
    claimed = set(db.claims.distinct("paper_id", {"paper_id": {"$in": ids}}))
    items, not_found = [], []
    for pid in ids:
        m = docs.get(pid)
        if m is None:
            not_found.append(pid)
            continue
        if "conf" not in m or "id" not in m:
            m = {**m, "conf": _split(pid)[0], "id": _split(pid)[1]}
        item = _candidate_item(m, claimed)
        item["ready"] = note_exists(m.get("note_path"))
        job = None if item["ready"] else public(jobs.latest_note(item["conf"], item["pid"]))
        item["note_job"] = {k: job.get(k) for k in _NOTE_JOB_FIELDS} if job else None
        items.append(item)
    return {
        "items": items,
        "not_found": not_found,
        "ready": sum(1 for x in items if x["ready"]),
        "missing": sum(1 for x in items if not x["ready"]),
    }


@router.get("/candidates")
def fusion_candidates(
    q: str = Query("", max_length=200),
    conf: str = Query("", max_length=60),
    limit: int = Query(40, ge=1, le=120),
    store: Store = Depends(get_store),
) -> dict:
    """回傳可參與融合的已有筆記論文，支援研究問題混合檢索或會議過濾。"""
    db = get_db()
    claimed_pids = set(db.claims.distinct("paper_id"))
    query = q.strip()
    conf_filter = conf.strip()

    def _has_local_note(m: dict) -> bool:
        np_str = m.get("note_path") or ""
        if not np_str:
            return False
        p = resolve_note(np_str)
        return bool(p and p.is_file())

    def _to_item(m: dict) -> dict:
        return _candidate_item(m, claimed_pids)

    if query:
        # 混合檢索 + 字串瀏覽聯集，確保中英文皆能找到有筆記的論文
        confs = [conf_filter] if conf_filter else None
        hybrid_hits = store.hybrid(query, [], confs=confs, topk=240, raw_query=query)
        kw_hits = store.browse(confs=confs, note_only=True, kw=query, sort="conf", limit=120)["results"]
        seen: set[str] = set()
        items = []
        for m in [*kw_hits, *hybrid_hits]:
            key = f"{m['conf']}:{m['id']}"
            if key in seen or not _has_local_note(m):
                continue
            seen.add(key)
            items.append(_to_item(m))
            if len(items) >= limit:
                break
        total_noted = sum(1 for m in store.meta if m.get("note_path"))
        return {"items": items, "total_noted": total_noted}

    # 無查詢詞：優先顯示 v2 深度筆記與最近更新
    q_filter: dict = {"note_path": {"$nin": [None, ""]}}
    if conf_filter:
        q_filter["conf"] = conf_filter
    cursor = db.papers.find(
        q_filter,
        {"title": 1, "title_zh": 1, "venue": 1, "conf": 1, "id": 1, "topic": 1,
         "tech_tags": 1, "benchmarks": 1, "note_path": 1, "note_version": 1, "insight": 1, "abstract": 1},
    ).sort([("note_version", -1), ("_id", -1)]).limit(limit * 3)
    items = []
    for m in cursor:
        if not _has_local_note(m):
            continue
        items.append(_to_item(m))
        if len(items) >= limit:
            break
    total_noted = db.papers.count_documents({"note_path": {"$nin": [None, ""]}})
    return {"items": items, "total_noted": total_noted}


@router.post("/fuse")
def start_fusion(body: FuseRequest, jobs: JobRunner = Depends(_runner)) -> dict:
    unique_ids = list(dict.fromkeys(x.strip() for x in body.paper_ids if x.strip()))
    if len(unique_ids) < 2:
        raise HTTPException(422, "請至少選擇 2 篇不同的論文筆記")
    try:
        job = jobs.start_fusion(
            question=body.question,
            paper_ids=unique_ids,
            title=body.title,
            model=body.model,
        )
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from None
    return {"job": public(job)}


@router.post("/topic/{tid:path}/augment")
def augment_topic(tid: str, body: AugmentRequest, jobs: JobRunner = Depends(_runner)) -> dict:
    db = get_db()
    existing = db.topics.find_one({"_id": tid}, {"style": 1, "question": 1, "name": 1})
    if not existing:
        raise HTTPException(404, "找不到該融合主題")
    if existing.get("style") != "synthesis-v2":
        raise HTTPException(422, "僅支援對問題導向融合主題（synthesis-v2）執行增量更新")
    unique_add = list(dict.fromkeys(x.strip() for x in body.add_paper_ids if x.strip()))
    if not unique_add:
        raise HTTPException(422, "請至少選擇 1 篇欲加入的論文筆記")
    question = (body.question or existing.get("question") or existing.get("name") or "").strip()
    try:
        job = jobs.start_fusion(
            question=question,
            paper_ids=unique_add,
            title=existing.get("name"),
            model=body.model,
            existing_topic_id=tid,
        )
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from None
    return {"job": public(job)}


@router.get("/fusion-jobs")
def fusion_jobs(jobs: JobRunner = Depends(_runner)) -> dict:
    return {"items": jobs.recent_fusions(limit=12)}


@router.post("/topic/{tid:path}/notes")
def append_topic_note(tid: str, body: NoteAppendRequest) -> dict:
    from pipelines.knowledge import fusion_engine

    db = get_db()
    doc = db.topics.find_one({"_id": tid})
    if not doc:
        raise HTTPException(404, "找不到融合主題")
    if doc.get("style") != "synthesis-v2":
        raise HTTPException(422, "僅 synthesis-v2 主題支援結構化個人批註")

    note_entry = {
        "id": f"note-{int(datetime.now(timezone.utc).timestamp() * 1000)}",
        "text": body.text.strip(),
        "relation_id": body.relation_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    user_notes = [*(doc.get("user_notes") or []), note_entry]
    relations = list(doc.get("relations") or [])
    if body.relation_id:
        for rel in relations:
            if rel.get("id") == body.relation_id:
                rel.setdefault("user_notes", []).append(note_entry)

    paper_ids = doc.get("papers") or []
    paper_metas = fusion_engine._load_papers_with_notes(db, paper_ids) if paper_ids else {}
    concepts = list(db.concept_pages.find({"slug": {"$in": doc.get("concept_slugs") or []}}))
    md = fusion_engine.render_synthesis_md(
        title=doc["name"],
        question=doc.get("question") or doc["name"],
        paper_ids=paper_ids,
        paper_metas=paper_metas,
        concepts=concepts,
        matrix=doc.get("matrix") or {},
        relations=relations,
        synthesis=doc.get("synthesis") or {},
        revisions=doc.get("revisions") or [],
        user_notes=user_notes,
        revision=int(doc.get("revision") or 1),
    )
    if doc.get("note_path"):
        out_path = fusion_engine.NOTES_DIR / doc["note_path"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
    db.topics.update_one(
        {"_id": tid},
        {"$set": {"user_notes": user_notes, "relations": relations, "md": md, "updated_at": datetime.now(timezone.utc)}},
    )
    return {"note": note_entry, "user_notes": user_notes, "relations": relations}


@router.get("/concepts")
def list_concept_pages(q: str = Query("", max_length=120)) -> dict:
    db = get_db()
    needle = q.strip().lower()
    docs = list(db.concept_pages.find({}, {"md": 0}).sort([("revision", -1), ("updated_at", -1)]))
    items = []
    for d in docs:
        haystack = " ".join([
            d.get("slug", ""),
            d.get("canonical_zh", ""),
            d.get("canonical_en", ""),
            " ".join(d.get("aliases") or []),
            d.get("plain_summary", ""),
            d.get("why_it_matters", ""),
            d.get("scope_note", ""),
            d.get("definition", ""),
            " ".join(str(ri.get("angle") or "") for ri in (d.get("relative_index") or [])),
        ]).lower()
        if needle and needle not in haystack:
            continue
        items.append({
            "slug": d["slug"],
            "canonical_zh": d.get("canonical_zh", ""),
            "canonical_en": d.get("canonical_en", ""),
            "aliases": d.get("aliases") or [],
            "plain_summary": d.get("plain_summary", ""),
            "why_it_matters": d.get("why_it_matters", ""),
            "scope_note": d.get("scope_note", ""),
            "definition": d.get("definition", ""),
            "broader_slugs": d.get("broader_slugs") or [],
            "narrower_slugs": d.get("narrower_slugs") or [],
            "related_slugs": d.get("related_slugs") or [],
            "source_count": len(d.get("source_ids") or []),
            "synthesis_count": len(d.get("synthesis_ids") or []),
            "angle_count": len(d.get("relative_index") or []),
            "revision": d.get("revision", 1),
            "updated_at": d.get("updated_at"),
        })
    return {"items": items, "total": len(docs)}


@router.get("/concepts/{slug}")
def get_concept_page(slug: str) -> dict:
    db = get_db()
    doc = db.concept_pages.find_one({"slug": slug})
    if not doc:
        raise HTTPException(404, "找不到權威概念頁")

    linked_slugs = list(dict.fromkeys([
        *(doc.get("broader_slugs") or []),
        *(doc.get("narrower_slugs") or []),
        *(doc.get("related_slugs") or []),
    ]))
    peers = {
        p["slug"]: {"slug": p["slug"], "canonical_zh": p.get("canonical_zh", ""), "canonical_en": p.get("canonical_en", "")}
        for p in db.concept_pages.find({"slug": {"$in": linked_slugs}}, {"slug": 1, "canonical_zh": 1, "canonical_en": 1})
    }

    sids = list(dict.fromkeys(
        [*(doc.get("source_ids") or []), *(ri.get("source_id") for ri in (doc.get("relative_index") or []) if ri.get("source_id"))]
    ))
    papers = {
        p["_id"]: {
            "id": p["_id"],
            "conf": p.get("conf") or p["_id"].split(":", 1)[0],
            "pid": str(p.get("id") or p["_id"].split(":", 1)[-1]),
            "title": p.get("title", ""),
            "title_zh": p.get("title_zh") or "",
            "venue": p.get("venue") or "",
        }
        for p in db.papers.find({"_id": {"$in": sids}}, {"conf": 1, "id": 1, "title": 1, "title_zh": 1, "venue": 1})
    }

    rel_idx = []
    for ri in doc.get("relative_index") or []:
        pm = papers.get(ri.get("source_id") or "")
        rel_idx.append({
            **ri,
            "paper": pm,
        })

    claims = [
        {
            "id": cl["_id"],
            "source_id": cl.get("source_id", ""),
            "source_title": cl.get("source_title", ""),
            "claim": cl.get("claim", ""),
            "conditions": cl.get("conditions") or {},
            "evidence_type": cl.get("evidence_type", ""),
            "metric_or_number": cl.get("metric_or_number", ""),
            "location": cl.get("location") or {},
            "verified": bool(cl.get("verified", True)),
        }
        for cl in db.claims.find({"concept_ids": slug}).limit(30)
    ]

    syntheses = [
        {"id": t["_id"], "name": t["name"], "question": t.get("question", ""), "paper_count": len(t.get("papers") or [])}
        for t in db.topics.find({"_id": {"$in": doc.get("synthesis_ids") or []}}, {"name": 1, "question": 1, "papers": 1})
    ]

    return {
        "slug": doc["slug"],
        "canonical_zh": doc.get("canonical_zh", ""),
        "canonical_en": doc.get("canonical_en", ""),
        "aliases": doc.get("aliases") or [],
        "plain_summary": doc.get("plain_summary", ""),
        "why_it_matters": doc.get("why_it_matters", ""),
        "concrete_example": doc.get("concrete_example", ""),
        "scope_note": doc.get("scope_note", ""),
        "definition": doc.get("definition", ""),
        "mechanism": doc.get("mechanism", ""),
        "broader": [peers[s] for s in (doc.get("broader_slugs") or []) if s in peers],
        "narrower": [peers[s] for s in (doc.get("narrower_slugs") or []) if s in peers],
        "related": [peers[s] for s in (doc.get("related_slugs") or []) if s in peers],
        "domain_tags": doc.get("domain_tags") or [],
        "relative_index": rel_idx,
        "failure_modes": doc.get("failure_modes") or [],
        "open_questions": doc.get("open_questions") or [],
        "claims": claims,
        "syntheses": syntheses,
        "user_notes": doc.get("user_notes") or [],
        "revision": doc.get("revision", 1),
        "md": doc.get("md", ""),
        "updated_at": doc.get("updated_at"),
    }


@router.patch("/concepts/{slug}")
def patch_concept_page(slug: str, body: ConceptPatchRequest) -> dict:
    from pipelines.knowledge import fusion_engine

    db = get_db()
    doc = db.concept_pages.find_one({"slug": slug})
    if not doc:
        raise HTTPException(404, "找不到權威概念頁")

    updates: dict = {"updated_at": datetime.now(timezone.utc), "revision": int(doc.get("revision") or 1) + 1}
    if body.aliases is not None:
        updates["aliases"] = list(dict.fromkeys(a.strip() for a in body.aliases if a.strip()))
    if body.plain_summary is not None:
        updates["plain_summary"] = body.plain_summary.strip()
    if body.why_it_matters is not None:
        updates["why_it_matters"] = body.why_it_matters.strip()
    if body.concrete_example is not None:
        updates["concrete_example"] = body.concrete_example.strip()
    if body.scope_note is not None:
        updates["scope_note"] = body.scope_note.strip()
    if body.definition is not None:
        updates["definition"] = body.definition.strip()

    existing_slugs = {p["slug"] for p in db.concept_pages.find({}, {"slug": 1})}
    if body.broader_slugs is not None:
        updates["broader_slugs"] = [s for s in body.broader_slugs if s in existing_slugs and s != slug]
    if body.narrower_slugs is not None:
        updates["narrower_slugs"] = [s for s in body.narrower_slugs if s in existing_slugs and s != slug]
    if body.related_slugs is not None:
        updates["related_slugs"] = [s for s in body.related_slugs if s in existing_slugs and s != slug]

    db.concept_pages.update_one({"slug": slug}, {"$set": updates})
    updated = db.concept_pages.find_one({"slug": slug})
    assert updated is not None
    fusion_engine.save_concept_markdown(db, updated)
    for nb in fusion_engine._sync_skos_neighbors(db, updated):
        fusion_engine.save_concept_markdown(db, nb)
    return get_concept_page(slug)


@router.post("/concepts/{slug}/notes")
def append_concept_note(slug: str, body: NoteAppendRequest) -> dict:
    from pipelines.knowledge import fusion_engine

    db = get_db()
    doc = db.concept_pages.find_one({"slug": slug})
    if not doc:
        raise HTTPException(404, "找不到權威概念頁")
    entry = {
        "id": f"cnote-{int(datetime.now(timezone.utc).timestamp() * 1000)}",
        "text": body.text.strip(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    user_notes = [*(doc.get("user_notes") or []), entry]
    db.concept_pages.update_one(
        {"slug": slug},
        {"$set": {"user_notes": user_notes, "updated_at": datetime.now(timezone.utc)}},
    )
    doc["user_notes"] = user_notes
    fusion_engine.save_concept_markdown(db, doc)
    return {"note": entry, "user_notes": user_notes}


@router.get("/lint")
def knowledge_lint() -> dict:
    from pipelines.knowledge import fusion_engine

    return fusion_engine.lint_knowledge_base(get_db())


def _split_note_sections(raw_md: str) -> list[dict]:
    body = re.sub(r"^\ufeff?---\s*\r?\n.*?\r?\n---\s*(?:\r?\n|$)", "", raw_md or "", count=1, flags=re.S)
    body = re.sub(r"<!--fusion:start-->.*", "", body, flags=re.S)
    body = re.sub(r"<!--links:start-->.*?<!--links:end-->", "", body, flags=re.S).strip()

    heading_re = re.compile(r"^(?:##\s+TL;DR|#\s+(?!#).+?)\s*$", re.MULTILINE)
    matches = list(heading_re.finditer(body))
    sections: list[dict] = []
    if not matches:
        return [{"id": "sec-0", "title": "筆記全文", "body": body}] if body else []

    for idx, m in enumerate(matches):
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        title = re.sub(r"^#+\s*", "", m.group(0)).strip()
        chunk = body[start:end].strip()
        if chunk:
            sections.append({"id": f"sec-{idx}", "title": title, "body": chunk})
    return sections


@router.get("/paper-sections/{conf}/{pid}")
def paper_sections(conf: str, pid: str) -> dict:
    db = get_db()
    full_id = f"{conf}:{pid}"
    p = db.papers.find_one(
        {"_id": full_id},
        {"title": 1, "title_zh": 1, "venue": 1, "note_path": 1},
    )
    if not p:
        raise HTTPException(404, "找不到論文")
    note_path = resolve_note(p.get("note_path") or "") if p.get("note_path") else None
    if not note_path or not note_path.is_file():
        raise HTTPException(404, "論文尚未生成筆記")
    raw_md = note_path.read_text(encoding="utf-8")
    return {
        "id": full_id,
        "conf": conf,
        "pid": pid,
        "title": p.get("title", ""),
        "title_zh": p.get("title_zh") or "",
        "venue": p.get("venue") or "",
        "sections": _split_note_sections(raw_md),
    }


@router.patch("/topic/{tid:path}/hypothesis/{idx}")
def patch_hypothesis(tid: str, idx: int, body: HypothesisPatchRequest) -> dict:
    from pipelines.knowledge import fusion_engine

    db = get_db()
    doc = db.topics.find_one({"_id": tid})
    if not doc:
        raise HTTPException(404, "找不到融合主題")
    if doc.get("style") != "synthesis-v2":
        raise HTTPException(422, "僅 synthesis-v2 主題支援假說追蹤")
    synthesis = dict(doc.get("synthesis") or {})
    hyps = list(synthesis.get("hypotheses") or [])
    if idx < 0 or idx >= len(hyps):
        raise HTTPException(404, "找不到指定的假說條目")

    target = dict(hyps[idx])
    target["status"] = body.status
    if body.result_note is not None:
        target["result_note"] = body.result_note.strip()
    target["updated_at"] = datetime.now(timezone.utc).isoformat()
    hyps[idx] = target
    synthesis["hypotheses"] = hyps

    paper_ids = doc.get("papers") or []
    paper_metas = fusion_engine._load_papers_with_notes(db, paper_ids) if paper_ids else {}
    concepts = list(db.concept_pages.find({"slug": {"$in": doc.get("concept_slugs") or []}}))
    md = fusion_engine.render_synthesis_md(
        title=doc["name"],
        question=doc.get("question") or doc["name"],
        paper_ids=paper_ids,
        paper_metas=paper_metas,
        concepts=concepts,
        matrix=doc.get("matrix") or {},
        relations=doc.get("relations") or [],
        synthesis=synthesis,
        revisions=doc.get("revisions") or [],
        user_notes=doc.get("user_notes") or [],
        revision=int(doc.get("revision") or 1),
    )
    if doc.get("note_path"):
        out_path = fusion_engine.NOTES_DIR / doc["note_path"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")

    db.topics.update_one(
        {"_id": tid},
        {"$set": {"synthesis": synthesis, "md": md, "updated_at": datetime.now(timezone.utc)}},
    )
    return {"hypotheses": hyps}


# ───────────────────────── 回訪：問題融合的新論文提醒 ─────────────────────────
_UPDATES_TTL = 600
_updates_cache: dict[str, tuple[float, list[dict]]] = {}


class SeenRequest(BaseModel):
    topic_id: str = Field(min_length=3, max_length=300)


def topic_updates(store: Store, db, t: dict, limit: int = 5) -> list[dict]:
    """和研究問題最相關的前 15 篇有筆記論文中，比融合裡所有論文都新（seq 較大）、
    也比上次「已看過」更新的那些。"""
    import time

    hit = _updates_cache.get(t["_id"])
    if hit and time.time() - hit[0] < _UPDATES_TTL:
        return hit[1]
    have = set(t.get("papers") or [])
    q = (t.get("question") or t.get("name") or "").strip()
    if not q or not have:
        return []
    base = max([d.get("seq", 0) for d in db.papers.find({"_id": {"$in": list(have)}}, {"seq": 1})]
               + [int(t.get("updates_seen_seq") or 0)])
    hits = [m for m in store.hybrid(q, [], topk=15, raw_query=q, note_only=True)
            if f"{m['conf']}:{m['id']}" not in have]
    ids = [f"{m['conf']}:{m['id']}" for m in hits]
    seq = {d["_id"]: d.get("seq", 0) for d in db.papers.find({"_id": {"$in": ids}}, {"seq": 1})}
    out = [{"id": pid, "conf": m["conf"], "pid": str(m["id"]), "title": m.get("title", ""),
            "title_zh": m.get("title_zh") or "", "venue": m.get("venue") or ""}
           for m, pid in zip(hits, ids) if seq.get(pid, 0) > base][:limit]
    _updates_cache[t["_id"]] = (time.time(), out)
    return out


_updates_pool = None
_updates_inflight: set[str] = set()


def _refresh_updates(store: Store, t: dict) -> None:
    try:
        topic_updates(store, get_db(), t)
    except Exception:  # noqa: BLE001 — 檢索服務暫時失敗就等下次
        pass
    finally:
        _updates_inflight.discard(t["_id"])


@router.get("/fusion-updates")
def fusion_updates(store: Store = Depends(get_store)) -> dict:
    """每個問題融合可加入的新論文數，給清單頁顯示提醒。
    檢索要呼叫 embedding 服務，可能很慢，所以只回傳快取，過期或沒算過的放到背景計算；
    pending=True 時前端稍後再問一次。"""
    import time
    from concurrent.futures import ThreadPoolExecutor

    global _updates_pool
    db = get_db()
    topics = list(db.topics.find({"style": "synthesis-v2"}, {"question": 1, "name": 1, "papers": 1, "updates_seen_seq": 1}))
    items: dict[str, int] = {}
    pending = False
    for t in topics:
        hit = _updates_cache.get(t["_id"])
        if hit:
            items[t["_id"]] = len(hit[1])
        if not hit or time.time() - hit[0] >= _UPDATES_TTL:
            pending = True
            if t["_id"] not in _updates_inflight:
                _updates_inflight.add(t["_id"])
                _updates_pool = _updates_pool or ThreadPoolExecutor(max_workers=1, thread_name_prefix="fusion-updates")
                _updates_pool.submit(_refresh_updates, store, t)
    return {"items": items, "pending": pending}


@router.get("/fusion-updates/{tid:path}")
def fusion_updates_of(tid: str, store: Store = Depends(get_store)) -> dict:
    db = get_db()
    t = db.topics.find_one({"_id": tid}, {"question": 1, "name": 1, "papers": 1, "updates_seen_seq": 1})
    if not t:
        raise HTTPException(404, "找不到該融合主題")
    return {"items": topic_updates(store, db, t)}


@router.post("/fusion-updates/seen")
def fusion_updates_seen(body: SeenRequest) -> dict:
    """先不加入：把目前最新的論文序號記成已看過，之後只提醒更新的論文。"""
    db = get_db()
    top = db.papers.find_one({}, {"seq": 1}, sort=[("seq", -1)])
    res = db.topics.update_one({"_id": body.topic_id, "style": "synthesis-v2"},
                               {"$set": {"updates_seen_seq": (top or {}).get("seq", 0)}})
    if not res.matched_count:
        raise HTTPException(404, "找不到該融合主題")
    _updates_cache.pop(body.topic_id, None)
    return {"ok": True}


# ───────────────────────── 依需求補筆記 ─────────────────────────
_CITE_NUM = re.compile(r"(?<![!\[\\])\[(\d{1,3}(?:\s*[,，]\s*\d{1,3})*)\](?!\()")


def cited_without_note(turns: list[dict], has_note) -> list[tuple[str, dict, int]]:
    """問答回答裡實際引用、但還沒有深度筆記的論文，依被引用的回答數排序。"""
    counts: dict[str, int] = {}
    info: dict[str, dict] = {}
    for t in turns:
        if t.get("note"):
            continue
        sources = t.get("sources") or []
        nums = {int(n) for g in _CITE_NUM.findall(t.get("answer") or "") for n in re.split(r"\s*[,，]\s*", g)}
        seen = set()
        for n in nums:
            if not 1 <= n <= len(sources):
                continue
            s = sources[n - 1]
            pid = f"{s.get('conf')}:{s.get('id')}"
            if pid in seen or has_note(pid):
                continue
            seen.add(pid)
            counts[pid] = counts.get(pid, 0) + 1
            info.setdefault(pid, s)
    return sorted(((pid, info[pid], c) for pid, c in counts.items()), key=lambda x: -x[2])


@router.get("/note-demand")
def note_demand(limit: int = Query(20, ge=1, le=100), store: Store = Depends(get_store)) -> dict:
    db = get_db()
    turns = [d.get("turn") or {} for d in db.chat_turns.find({}, {"turn.answer": 1, "turn.sources": 1, "turn.note": 1})]

    def has_note(pid: str) -> bool:
        i = store.by_key.get(pid)
        return i is None or bool(store.meta[i].get("note_path"))  # 不在論文庫的不列

    rows = cited_without_note(turns, has_note)[:limit]
    return {"items": [{"id": pid, "conf": s.get("conf"), "pid": str(s.get("id")), "title": s.get("title", ""),
                       "title_zh": s.get("title_zh") or "", "venue": s.get("venue") or "", "cited": c}
                      for pid, s, c in rows],
            "turns": len(turns)}
