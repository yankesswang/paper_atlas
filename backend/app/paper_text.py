"""Lazy full-text retrieval. Page numbers are physical PDF pages, starting at 1."""
import hashlib
import logging
import re
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from .article_images import paper_pdfs

ROOT = Path(__file__).resolve().parents[2] / ".cache" / "paper-text"
_LOCKS = [Lock() for _ in range(32)]
log = logging.getLogger(__name__)


def _build(data: bytes, index: Path):
    raw = subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", "-", "-"],
                         input=data, capture_output=True, check=True, timeout=30).stdout.decode()
    # Preserve empty pages so links still match the PDF viewer.
    pages = [re.sub(r"[ \t]{3,}", "   ", p).strip() for p in raw.split("\f")]
    if not any(len(p) >= 60 for p in pages):
        raise ValueError("No readable PDF text")
    with closing(sqlite3.connect(index)) as db:
        db.execute("CREATE VIRTUAL TABLE pages USING fts5(body)")
        db.executemany("INSERT INTO pages(rowid,body) VALUES (?,?)", enumerate(pages, 1))
        db.commit()


def _index(paper, conf, pid):
    source = str(paper.get("pdf_url") or paper.get("url") or "")
    key = hashlib.sha256(f"{conf}\0{pid}\0{source}".encode()).hexdigest()
    folder = ROOT / key
    with _LOCKS[int(key[:2], 16) % len(_LOCKS)]:
        if folder.is_dir():
            return folder
        ROOT.mkdir(parents=True, exist_ok=True)
        for data in paper_pdfs(paper, conf, pid):
            if not data.startswith(b"%PDF"):
                continue
            with TemporaryDirectory(dir=ROOT) as tmp:
                stage = Path(tmp)
                try:
                    _build(data, stage / "text.sqlite")
                except (OSError, ValueError, subprocess.SubprocessError):
                    continue
                (stage / "source.pdf").write_bytes(data)
                stage.rename(folder)
                return folder
    return None


_HINTS = {
    "附錄": "appendix additional supplementary", "訓練": "training", "超參數": "hyperparameters learning rate",
    "公式": "equation loss objective", "消融": "ablation", "實驗": "experiments results",
    "資料集": "dataset benchmark", "限制": "limitations", "結論": "conclusion", "數據": "results table",
    "準確": "accuracy", "方法": "method approach", "模型": "model", "架構": "architecture",
    "比較": "comparison baseline", "成本": "cost", "效能": "performance", "推論": "inference",
    "證明": "proof theorem", "結果": "results", "表格": "table", "演算法": "algorithm",
}


def _rank(db, question):
    query = question.lower()
    words = re.findall(r"[a-z][a-z0-9-]+", query)
    for zh, en in _HINTS.items():
        if zh in query:
            words.extend(en.split())
    words = list(dict.fromkeys(words))[:40] or ["abstract", "introduction"]
    expr = " OR ".join(f'"{w}"' for w in words)
    scores = {n: 10 / (1 + i) for i, (n,) in enumerate(db.execute(
        "SELECT rowid FROM pages WHERE pages MATCH ? ORDER BY rank LIMIT 20", (expr,)))}
    scores.setdefault(1, 0.1)
    explicit = {int(a or b) for a, b in re.findall(r"(?:page|p\.)\s*(\d{1,4})|第?\s*(\d{1,4})\s*頁", query)}
    patterns = []
    for name, label in [(r"表格?|table", "table"), (r"圖|fig(?:ure)?\.?", r"fig(?:ure)?\.?"),
                        (r"演算法|algorithm", "algorithm")]:
        for num in re.findall(rf"(?:{name})\s*(\d{{1,3}})", query):
            patterns.append(rf"{label}\s*{num}\b\s*[.:]?")
    for num in re.findall(r"(?:公式|方程式|式|eq(?:uation)?\.?)\s*[(（]?\s*(\d{1,3})", query):
        patterns.append(rf"(?m:\(\s*{num}\s*\)[ \t]*$)")
    for letter in re.findall(r"(?:附錄|appendix)\s*([a-z])\b", query):
        patterns.append(rf"(?m:^[ \t]*(?:appendix\s+)?{letter}\s+[A-Z])")
    if explicit or patterns or "附錄" in query or "appendix" in query:
        appendix = False
        for n, text in db.execute("SELECT rowid,body FROM pages ORDER BY rowid"):
            if re.search(r"^\s*a\s*ppendix\b", text, re.I | re.M):
                appendix = True
            bonus = 1000 if n in explicit else 0
            if appendix and ("附錄" in query or "appendix" in query):
                bonus += 5
            for pat in patterns:
                matches = re.findall(pat, text, re.I)
                if matches:
                    bonus += 100 if any(m.endswith((':', '.')) for m in matches) else 30
            if appendix:
                for letter in re.findall(r"(?:附錄|appendix)\s*([a-z])\b", query):
                    toc = re.search(rf"^{letter}\s+[^\n]+?\s+(\d{{1,4}})\s*$", text, re.I | re.M)
                    if toc:
                        scores[int(toc[1])] = 150
            if bonus:
                scores[n] = scores.get(n, 0) + bonus
    return sorted(scores, key=scores.get, reverse=True)


def _is_number(s):
    return bool(re.fullmatch(r"[\d.,]+%?", s))


def best_page(pages, needles):
    """在各頁全文裡找最多「線索」命中的那一頁。數字命中權重 3，詞語 1；
    至少要命中一個數字，或兩個以上的詞語，才算找到。回傳 (頁碼, 命中線索, 片段) 或 None。"""
    needles = [n for n in dict.fromkeys(x.strip() for x in needles) if len(n) >= 2][:16]
    if not needles:
        return None
    best = None
    for n, body in pages:
        if not body:
            continue
        low = body.lower()
        hits = [x for x in needles if (re.search(rf"(?<![\d.]){re.escape(x)}(?![\d])", body) if _is_number(x)
                                       else x.lower() in low)]
        nums = sum(_is_number(x) for x in hits)
        score = 3 * nums + (len(hits) - nums)
        if (nums or len(hits) >= 2) and (best is None or score > best[0]):
            anchor = next((x for x in hits if _is_number(x)), hits[0])
            at = low.find(anchor.lower())
            snippet = re.sub(r"\s+", " ", body[max(0, at - 140):at + 160]).strip()
            best = (score, n, hits, snippet)
    return best and (best[1], best[2], best[3])


def locate(paper, conf, pid, needles):
    """找出主張在原文的實體頁碼。回傳 {key, page, hits, snippet}；讀不到原文或找不到時回傳 None。"""
    try:
        folder = _index(paper, conf, pid)
        if not folder:
            return None
        with closing(sqlite3.connect(folder / "text.sqlite")) as db:
            found = best_page(db.execute("SELECT rowid, body FROM pages ORDER BY rowid"), needles)
        if found:
            page, hits, snippet = found
            return {"key": folder.name, "page": page, "hits": hits, "snippet": snippet[:320]}
    except (OSError, ValueError, subprocess.SubprocessError, sqlite3.Error):
        log.warning("Cannot locate claim in %s/%s", conf, pid, exc_info=True)
    return None


def retrieve(paper, conf, pid, query, previous=""):
    try:
        folder = _index(paper, conf, pid)
        if not folder:
            return None
        with closing(sqlite3.connect(folder / "text.sqlite")) as db:
            ranked = _rank(db, query)
            if previous and len(query) < 50:
                ranked[1:1] = _rank(db, previous)[:1]
            pages = {}
            for n in dict.fromkeys(ranked):
                row = db.execute("SELECT body FROM pages WHERE rowid=?", (n,)).fetchone()
                if row and row[0]:
                    pages[n] = row[0][:6000]
                if len(pages) == 4:
                    break
            if pages:
                return folder.name, pages
    except (OSError, ValueError, subprocess.SubprocessError, sqlite3.Error):
        log.warning("Cannot index paper %s/%s", conf, pid, exc_info=True)
    return None
