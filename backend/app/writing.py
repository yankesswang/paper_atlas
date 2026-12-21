"""寫作助手的純邏輯：主張的原文線索、BibTeX、句子切分、LLM JSON 解析、會議統計。

這裡不碰資料庫與網路，方便測試；路由在 routers/writing.py。
"""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter

# ── 主張 → 原文線索 ──
_NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?%?")
_TERM = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[-.][A-Za-z0-9]+)+|[A-Z][A-Za-z0-9]{2,}")
_YEARS = re.compile(r"(?:19|20)\d{2}")


def _conds(claim: dict) -> dict:
    c = claim.get("conditions") or {}
    return c if isinstance(c, dict) else {}


def claim_needles(claim: dict) -> list[str]:
    """從主張抽出能在 PDF 原文裡逐字找到的線索：帶小數或百分比的數字、資料集與模型名稱。"""
    text = " ".join(str(claim.get(k) or "") for k in ("metric_or_number", "claim"))
    loc = claim.get("location") or {}
    if isinstance(loc, dict):
        text += " " + str(loc.get("quote") or "")
    nums = []
    for m in _NUM.findall(text):
        bare = m.rstrip("%")
        if _YEARS.fullmatch(bare) or ("." not in bare and len(bare) < 2):
            continue  # 年份、個位數太常見，當線索會誤中
        nums.append(bare)
    conds = _conds(claim)
    terms = [str(conds.get(k) or "") for k in ("dataset", "model")]
    terms += _TERM.findall(text)
    terms = [t.strip() for t in terms if t and len(t.strip()) >= 3 and not t.strip().isdigit()]
    return list(dict.fromkeys(nums + terms))[:16]


# ── BibTeX ──
def venue_year(venue: str, conf: str = "") -> str:
    m = re.search(r"(?:19|20)\d{2}", venue or "") or re.search(r"(?:19|20)\d{2}", conf or "")
    return m.group(0) if m else ""


def _ascii(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def _authors(raw) -> list[str]:
    if isinstance(raw, list):
        names = [str(x) for x in raw]
    else:
        names = re.split(r"\s*;\s*|\s+and\s+|\s*,\s*(?=[A-Z][a-z]+\s)", str(raw or ""))
    return [n.strip() for n in names if n.strip()]


_STOP = {"a", "an", "the", "on", "of", "for", "to", "in", "and", "with", "towards", "toward", "is", "are", "do", "does"}


def bib_key(paper: dict) -> str:
    authors = _authors(paper.get("authors"))
    last = _ascii(authors[0].split()[-1]).lower() if authors else "anon"
    words = [w for w in re.findall(r"[a-z0-9]+", _ascii(paper.get("title") or "").lower()) if w not in _STOP]
    key = f"{re.sub(r'[^a-z]', '', last) or 'anon'}{venue_year(paper.get('venue', ''), paper.get('conf', ''))}{words[0] if words else ''}"
    return key


def _esc(s: str) -> str:
    return re.sub(r"([&%$#_])", r"\\\1", str(s or "").replace("\n", " ")).strip()


def bibtex(papers: list[dict]) -> tuple[str, dict[str, str]]:
    """回傳 (BibTeX 全文, {paper_id: key})；同名 key 依序加 b、c…。"""
    used: Counter[str] = Counter()
    keys: dict[str, str] = {}
    entries = []
    for p in papers:
        base = bib_key(p)
        used[base] += 1
        key = base if used[base] == 1 else f"{base}{chr(ord('a') + used[base] - 1)}"
        pid = f"{p.get('conf')}:{p.get('id')}"
        keys[pid] = key
        fields = [("title", "{" + _esc(p.get("title")) + "}")]
        authors = _authors(p.get("authors"))
        if authors:
            fields.append(("author", " and ".join(_esc(a) for a in authors)))
        venue = re.sub(r"\s*(?:19|20)\d{2}\s*", " ", p.get("venue") or "").strip()
        if venue:
            fields.append(("booktitle", _esc(venue)))
        year = venue_year(p.get("venue", ""), p.get("conf", ""))
        if year:
            fields.append(("year", year))
        url = p.get("url") or p.get("pdf_url")
        if url:
            fields.append(("url", str(url)))
        body = ",\n".join(f"  {k} = {{{v}}}" if k != "title" else f"  {k} = {v}" for k, v in fields)
        entries.append(f"@inproceedings{{{key},\n{body}\n}}")
    return "\n\n".join(entries) + ("\n" if entries else ""), keys


# ── 草稿切句 ──
_CITE = re.compile(r"\\cite[tp]?\*?\{[^}]+\}|\[\d+(?:\s*[,–-]\s*\d+)*\]|\([A-Z][^()]{1,60}?\d{4}[a-z]?\)|et al\.?")
_SENT = re.compile(r"(?<=[。！？!?])\s*|(?<=[.;])\s+(?=[A-Z\\(])|\n{2,}")


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"(?m)^\s*%.*$", "", text or "")  # LaTeX 整行註解（句中的 10% 不能被當成註解）
    parts = [re.sub(r"\s+", " ", s).strip() for s in _SENT.split(text)]
    return [s for s in parts if len(s) >= 12]


def checkable(sentence: str) -> bool:
    """值得核對的句子：有引用標記，或描述了具體數字。"""
    return bool(_CITE.search(sentence)) or bool(re.search(r"\d+(?:\.\d+)?\s*%|\d+\.\d+", sentence))


def pick_checkable(text: str, limit: int = 10) -> tuple[list[str], int]:
    sents = [s for s in split_sentences(text) if checkable(s)]
    return sents[:limit], max(0, len(sents) - limit)


def strip_cites(sentence: str) -> str:
    return re.sub(r"\s+", " ", _CITE.sub(" ", sentence)).strip()


# ── LLM JSON ──
def parse_json(text: str):
    """容忍 ```json 圍欄與前後說明文字，取第一個完整的 JSON 物件或陣列。"""
    t = re.sub(r"^```(?:json)?\s*|\s*```\s*$", "", (text or "").strip(), flags=re.M)
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S)
    starts = [i for i in (t.find("{"), t.find("[")) if i >= 0]
    if not starts:
        raise ValueError("模型沒有回傳 JSON")
    obj, _ = json.JSONDecoder().raw_decode(t[min(starts):])
    return obj


# ── 統計 ──
def condition_counts(claims: list[dict], field: str, top: int = 8) -> list[dict]:
    """一批主張裡最常出現的資料集或模型（不分大小寫合併，保留最常見的寫法）。"""
    spell: dict[str, Counter] = {}
    for c in claims:
        v = str(_conds(c).get(field) or "").strip()
        if not v or v.lower() in {"n/a", "none", "未說明", "不明"}:
            continue
        for part in re.split(r"\s*[、,;/]\s*", v):
            if len(part) >= 2:
                spell.setdefault(part.lower(), Counter())[part] += 1
    ranked = sorted(spell.values(), key=lambda c: -sum(c.values()))[:top]
    return [{"name": c.most_common(1)[0][0], "count": sum(c.values())} for c in ranked]


def venue_family(venue: str) -> str:
    """'EMNLP 2026' → 'EMNLP'；'NeurIPS 2025' → 'NeurIPS'。"""
    return re.sub(r"\s*(?:19|20)\d{2}.*$", "", venue or "").strip()
