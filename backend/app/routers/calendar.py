"""會議時程：主要 AI 會議的投稿截止與會期。

資料來自社群維護的 ccfddl（https://ccfddl.com，GitHub: ccfddl/ccf-deadlines），
一次抓整份 allconf.yml，只挑主要會議。記憶體快取 12 小時，並寫一份到磁碟；
抓不到時用磁碟上的舊資料並標示 stale。
"""
from __future__ import annotations

import re
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import yaml
from fastapi import APIRouter, Depends, HTTPException

from ..deps import get_store
from ..jobs import REPO, UA
from ..store import Store

router = APIRouter(prefix="/api", tags=["calendar"])

SOURCE_URL = "https://ccfddl.com/conference/allconf.yml"
SOURCE_SITE = "https://ccfddl.com"
CACHE_FILE = REPO / ".cache" / "ccfddl_allconf.yml"
TTL = 12 * 3600

# (ccfddl title, 顯示名稱, 領域)
GROUPS = {
    "ml": "機器學習", "cv": "電腦視覺", "nlp": "自然語言", "ai": "人工智慧",
    "dm": "資料探勘與檢索", "robot": "機器人", "media": "語音與多媒體",
}
MAJOR: list[tuple[str, str, str]] = [
    ("NeurIPS", "NeurIPS", "ml"), ("ICML", "ICML", "ml"), ("ICLR", "ICLR", "ml"),
    ("AISTATS", "AISTATS", "ml"), ("UAI", "UAI", "ml"), ("COLT", "COLT", "ml"), ("COLM", "COLM", "ml"),
    ("CVPR", "CVPR", "cv"), ("ICCV", "ICCV", "cv"), ("ECCV", "ECCV", "cv"), ("WACV", "WACV", "cv"),
    ("BMVC", "BMVC", "cv"), ("3DV", "3DV", "cv"), ("MICCAI", "MICCAI", "cv"),
    ("ACL", "ACL", "nlp"), ("EMNLP", "EMNLP", "nlp"), ("NAACL", "NAACL", "nlp"),
    ("EACL", "EACL", "nlp"), ("COLING", "COLING", "nlp"),
    ("AAAI", "AAAI", "ai"), ("IJCAI", "IJCAI", "ai"),
    ("SIGKDD", "KDD", "dm"), ("SIGIR", "SIGIR", "dm"), ("WWW", "WWW", "dm"),
    ("WSDM", "WSDM", "dm"), ("CIKM", "CIKM", "dm"),
    ("ICRA", "ICRA", "robot"), ("IROS", "IROS", "robot"), ("RSS", "RSS", "robot"), ("CoRL", "CoRL", "robot"),
    ("ACM MM", "ACM MM", "media"), ("ICASSP", "ICASSP", "media"), ("InterSpeech", "Interspeech", "media"),
]
MILESTONES = [("abstract_deadline", "abstract"), ("deadline", "paper"),
              ("rebuttal_deadline", "rebuttal"), ("decision_deadline", "decision")]
MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}

_lock = threading.Lock()
_cache: dict = {"at": 0.0, "data": None, "fetched": None, "stale": False}


# ── 解析 ──
def _tz(name: str | None):
    s = (name or "AoE").strip()
    if s.upper() == "AOE":
        return timezone(timedelta(hours=-12))
    if s.upper() in ("UTC", "GMT", "UTC+0", "UTC-0"):
        return timezone.utc
    if s.upper() == "PT":
        return ZoneInfo("America/Los_Angeles")
    m = re.fullmatch(r"UTC([+-])(\d{1,2})(?::?(\d{2}))?", s, re.I)
    if m:
        sign = 1 if m.group(1) == "+" else -1
        return timezone(sign * timedelta(hours=int(m.group(2)), minutes=int(m.group(3) or 0)))
    return timezone(timedelta(hours=-12))


def _deadline(raw, tz) -> str | None:
    """'2026-11-16 23:59:59' + 時區 → UTC ISO；TBD / 無法解析回 None。"""
    if raw is None:
        return None
    if isinstance(raw, datetime):
        dt = raw
    else:
        s = str(raw).strip()
        try:
            dt = datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            try:
                dt = datetime.strptime(s, "%Y-%m-%d").replace(hour=23, minute=59, second=59)
            except ValueError:
                return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=tz)
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


_RANGE = re.compile(
    r"([A-Za-z]{3,})\.?\s+(\d{1,2})(?:\s*(?:-|–|to)\s*(?:([A-Za-z]{3,})\.?\s+)?(\d{1,2}))?")


def _dates(text: str | None, year: int) -> tuple[str | None, str | None]:
    """會期文字（'June 20-25, 2027'、'May 28-June 2, 2028'）→ 起訖日期。"""
    if not text:
        return None, None
    m = _RANGE.search(text)
    if not m or m.group(1)[:3].lower() not in MONTHS:
        return None, None
    years = re.findall(r"\b(20\d{2})\b", text)
    y = int(years[-1]) if years else year
    m1 = MONTHS[m.group(1)[:3].lower()]
    m2 = MONTHS.get((m.group(3) or m.group(1))[:3].lower(), m1)
    try:
        start = date(y - 1 if m2 < m1 else y, m1, int(m.group(2)))
        end = date(y, m2, int(m.group(4) or m.group(2)))
    except ValueError:
        return None, None
    return start.isoformat(), end.isoformat()


def _library(store: Store) -> dict[tuple[str, int], str]:
    """論文庫已收錄的屆次：('cvpr', 2026) → 'CVPR 2026'。"""
    out: dict[tuple[str, int], str] = {}
    for label in {m["venue"] for m in store.meta}:
        m = re.fullmatch(r"(.+?)\s*(20\d{2})", label.strip())
        if m:
            out[(m.group(1).lower().replace(" ", ""), int(m.group(2)))] = label
    return out


def _build(raw: list[dict], store: Store) -> list[dict]:
    by_title = {c.get("title"): c for c in raw}
    lib = _library(store)
    this_year = datetime.now(timezone.utc).year
    out = []
    for title, name, group in MAJOR:
        c = by_title.get(title)
        if not c:
            continue
        rank = c.get("rank") or {}
        for e in c.get("confs") or []:
            year = int(e.get("year") or 0)
            if year < this_year - 1:
                continue
            tz = _tz(e.get("timezone"))
            ms = []
            for i, t in enumerate(e.get("timeline") or []):
                for field, kind in MILESTONES:
                    if field in t:
                        ms.append({"kind": kind, "at": _deadline(t[field], tz),
                                   "round": i, "comment": t.get("comment") or ""})
            start, end = _dates(e.get("date"), year)
            label = lib.get((name.lower().replace(" ", ""), year)) or lib.get((title.lower().replace(" ", ""), year))
            out.append({
                "id": e.get("id") or f"{title.lower()}{year}",
                "name": name, "full": c.get("description") or "", "group": group,
                "rank": {"ccf": rank.get("ccf") or "", "core": rank.get("core") or ""},
                "year": year, "link": e.get("link") or "", "place": e.get("place") or "",
                "date_text": e.get("date") or "", "start": start, "end": end,
                "timezone": e.get("timezone") or "AoE", "milestones": ms,
                "library": label,
            })
    return out


# ── 抓取與快取 ──
def _load_raw() -> tuple[list[dict], str, bool]:
    with _lock:
        if _cache["data"] is not None and time.time() - _cache["at"] < TTL:
            return _cache["data"], _cache["fetched"], _cache["stale"]
        try:
            with urlopen(Request(SOURCE_URL, headers={"User-Agent": UA}), timeout=30) as r:
                body = r.read()
            data = yaml.safe_load(body)
            if not isinstance(data, list) or not data:
                raise ValueError("格式不符")
            CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
            CACHE_FILE.write_bytes(body)
            fetched, stale = datetime.now(timezone.utc).isoformat(timespec="seconds"), False
        except Exception as e:  # noqa: BLE001
            if _cache["data"] is not None:
                data, fetched = _cache["data"], _cache["fetched"]
            elif CACHE_FILE.exists():
                data = yaml.safe_load(CACHE_FILE.read_bytes())
                fetched = datetime.fromtimestamp(CACHE_FILE.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
            else:
                raise HTTPException(503, f"無法取得會議時程資料（{e}），而且沒有舊的快取可用。請稍後再試。") from None
            stale = True
        # 失敗時也記下時間，避免每個請求都重抓；10 分鐘後再試
        _cache.update(at=time.time() - (TTL - 600 if stale else 0), data=data, fetched=fetched, stale=stale)
        return data, fetched, stale


@router.get("/calendar")
def calendar(store: Store = Depends(get_store)) -> dict:
    raw, fetched, stale = _load_raw()
    return {
        "conferences": _build(raw, store),
        "groups": GROUPS,
        "source": SOURCE_SITE,
        "fetched": fetched,
        "stale": stale,
    }
