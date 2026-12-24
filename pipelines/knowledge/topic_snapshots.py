"""主題整合與問題融合筆記的升級前快照封存與品質指標計算。

在 topic_agent.py 或 fusion_engine.py 覆寫 db.topics 之前呼叫 save_topic_snapshot()，
將舊版全文與結構化品質指標封存至 db.topic_snapshots，供前端「前後對比」分頁直接對照。
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any

SPARSE_CELL_MARKERS = {"", "—", "-", "無", "未提及", "未明說", "未指定", "見原文", "見原文限制", "N/A", "n/a"}
CROSS_ONLY_KINDS = {"consensus", "complementary", "condition_diff", "conflict", "terminology_diff"}


def ensure_snapshot_indexes(db) -> None:
    try:
        db.topic_snapshots.create_index([("topic_id", 1), ("captured_at", -1)])
    except Exception:  # noqa: BLE001
        pass


def strip_frontmatter(md: str) -> str:
    return re.sub(r"^---\n[\s\S]*?\n---\n\s*", "", md or "")


def compute_topic_metrics(doc: dict[str, Any]) -> dict[str, Any]:
    """從主題或融合文件計算一致的品質指標（供改前／改後數值對比）。"""
    md = str(doc.get("md") or "")
    body = strip_frontmatter(md)
    style = str(doc.get("style") or "read")
    sections = re.findall(r"^##\s+(.+)$", body, flags=re.M)
    wiki_links = re.findall(r"\[\[[^\]\n]+\]\]", body)

    metrics: dict[str, Any] = {
        "style": style,
        "revision": doc.get("revision"),
        "md_chars": len(body.strip()),
        "section_count": len(sections),
        "wiki_links": len(wiki_links),
        "papers": len(doc.get("papers") or []),
    }

    agent = doc.get("agent")
    if isinstance(agent, dict):
        metrics.update({
            "papers_read": agent.get("papers_read"),
            "deep_read": agent.get("deep_read"),
            "outliers": agent.get("outliers"),
            "findings": agent.get("findings"),
            "routes": agent.get("routes"),
            "unsupported_before": agent.get("unsupported_before"),
            "unsupported_after": agent.get("unsupported_after"),
            "critic_applied": (agent.get("critic") or {}).get("applied") if isinstance(agent.get("critic"), dict) else None,
        })

    if style == "synthesis-v2" or doc.get("matrix") or doc.get("relations"):
        rels = doc.get("relations") or []
        single_src = sum(
            1 for r in rels
            if isinstance(r, dict)
            and r.get("kind") in CROSS_ONLY_KINDS
            and len(r.get("source_ids") or []) < 2
        )
        matrix = doc.get("matrix") or {}
        dims = matrix.get("dimensions") or []
        rows = matrix.get("rows") or []
        sparse = 0
        for row in rows:
            cells = row.get("cells") or {}
            for d in dims:
                val = str(cells.get(d.get("key", ""), "") or "").strip()
                if val in SPARSE_CELL_MARKERS:
                    sparse += 1
        ver = doc.get("verification") or {}
        metrics.update({
            "relations_count": len(rels),
            "single_source_relations": single_src,
            "matrix_rows": len(rows),
            "matrix_dims": len(dims),
            "sparse_cells": sparse,
            "numbers_checked": ver.get("numbers_checked"),
            "unsupported_before": ver.get("unsupported_before"),
            "unsupported_after": ver.get("unsupported_after"),
            "critic_applied": (ver.get("critic") or {}).get("applied") if isinstance(ver.get("critic"), dict) else None,
        })

    return metrics


def snapshot_label(doc: dict[str, Any]) -> str:
    style = str(doc.get("style") or "read")
    if style == "synthesis-v2":
        rev = doc.get("revision") or 1
        return f"v{rev}"
    if style == "agent":
        return "Agent 精讀版"
    if style == "read":
        return "舊版 (read)"
    return style or "舊版"


def save_topic_snapshot(
    db,
    existing_doc: dict[str, Any] | None,
    *,
    new_md: str | None = None,
    reason: str = "upgrade",
) -> str | None:
    """在覆寫 db.topics 前封存既有文件；若無舊文或內容完全相同則略過。"""
    if not existing_doc:
        return None
    tid = existing_doc.get("_id")
    md = str(existing_doc.get("md") or "")
    if not tid or not md.strip():
        return None
    if new_md is not None and md.strip() == str(new_md).strip():
        return None

    ensure_snapshot_indexes(db)
    md_sha1 = hashlib.sha1(md.encode("utf-8")).hexdigest()
    snap_id = f"{tid}@{md_sha1[:12]}"
    now = datetime.now(timezone.utc)

    snap = {
        "_id": snap_id,
        "topic_id": tid,
        "name": existing_doc.get("name", ""),
        "scope": existing_doc.get("scope", ""),
        "style": existing_doc.get("style") or "read",
        "revision": existing_doc.get("revision"),
        "label": snapshot_label(existing_doc),
        "reason": reason,
        "md": md,
        "md_sha1": md_sha1,
        "summary": existing_doc.get("summary", ""),
        "papers_count": len(existing_doc.get("papers") or []),
        "metrics": compute_topic_metrics(existing_doc),
        "source_updated_at": existing_doc.get("updated_at"),
        "captured_at": now,
    }
    db.topic_snapshots.replace_one({"_id": snap_id}, snap, upsert=True)
    return snap_id
