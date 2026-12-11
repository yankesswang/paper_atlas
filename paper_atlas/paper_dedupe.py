"""同一會議內的論文去重:所有寫入 papers 的路徑共用這裡的規則。

會議官網(virtual site)常把同一篇 oral/spotlight 同時列在 oral 場次與 poster 場次,
兩筆 event id 不同,以 conf:id 當主鍵就會變成兩筆。判定規則:
  同 conf + 正規化標題相同 + (兩邊都有作者時)作者至少重疊一人 → 同一篇。
合併時保留「先出現」的那筆(維持 build_index 依行序 resume 的前提),
其餘欄位取較好的值(較高的發表形式、openreview 連結、較長摘要…)。
"""
from __future__ import annotations

import re

TYPE_RANK = {"oral": 0, "spotlight": 1, "highlight": 2, "long": 3, "short": 4, "poster": 5,
             "findings": 6, "demo": 7, "industry": 8, "workshop": 9}


def norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (title or "").lower())


def title_key(conf: str, title: str) -> str:
    """候選分組鍵。同名論文可以共存，論文的唯一識別是 conf:id。"""
    return f"{conf}|{norm_title(title)}"


def _authors(s: str) -> set[str]:
    return {re.sub(r"[^a-z]", "", a.lower()) for a in re.split(r"[;,]", s or "") if a.strip()} - {""}


def authors_overlap(a: str, b: str) -> bool:
    return bool(_authors(a) & _authors(b))


def same_paper(a: dict, b: dict) -> bool:
    if a.get("conf") != b.get("conf") or not norm_title(a.get("title", "")):
        return False
    if norm_title(a.get("title", "")) != norm_title(b.get("title", "")):
        return False
    aa, ab = _authors(a.get("authors", "")), _authors(b.get("authors", ""))
    return not (aa and ab) or bool(aa & ab)


def better_type(a: str, b: str) -> str:
    return min((a or "", b or ""), key=lambda t: (TYPE_RANK.get(t, 99), t == ""))


def _is_openreview(url: str) -> bool:
    return "openreview.net/forum" in (url or "")


def merge_into(keep: dict, other: dict) -> dict:
    """把 other 的資訊併入 keep(就地修改並回傳)。不處理 id/conf/note 相關欄位以外的特殊語意。"""
    keep["type"] = better_type(keep.get("type", ""), other.get("type", ""))
    for field in ("url", "openreview"):
        if field in other and not _is_openreview(keep.get(field, "")) and _is_openreview(other.get(field, "")):
            keep[field] = other[field]
    if len(other.get("abstract") or "") > len(keep.get("abstract") or ""):
        keep["abstract"] = other["abstract"]
    for k, v in other.items():
        if v not in (None, "", [], {}) and keep.get(k) in (None, "", [], {}):
            keep[k] = v
    return keep


def group_duplicates(rows: list[dict]) -> list[list[int]]:
    """回傳重複群組(row 索引,依出現順序;第一個是保留者)。只回傳 >1 筆的群組。"""
    by_key: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_key.setdefault(title_key(r.get("conf", ""), r.get("title", "")), []).append(i)
    groups = []
    for idxs in by_key.values():
        if len(idxs) < 2 or not norm_title(rows[idxs[0]].get("title", "")):
            continue
        # 作者不重疊的視為不同論文,各自成群
        clusters: list[list[int]] = []
        for i in idxs:
            for c in clusters:
                if same_paper(rows[c[0]], rows[i]):
                    c.append(i)
                    break
            else:
                clusters.append([i])
        groups += [c for c in clusters if len(c) > 1]
    return groups


def dedupe_rows(rows: list[dict]) -> tuple[list[dict], int]:
    """去重一批 row(保留首筆、併入其餘)。回傳 (新 list, 移除筆數)。"""
    drop: set[int] = set()
    for g in group_duplicates(rows):
        for i in g[1:]:
            merge_into(rows[g[0]], rows[i])
            drop.add(i)
    return [r for i, r in enumerate(rows) if i not in drop], len(drop)
