"""Match AKBC conference-era (2019-2022) papers to arXiv via the live arXiv API
and download PDFs. OpenReview 全被 Cloudflare challenge 擋(403),arXiv 無反爬。

流程:每篇用 arXiv API 以標題查詢 → 取回候選 → 正規化標題比對(exact 或 Jaccard
>=--min-jaccard)確認是同一篇 → 抓 https://arxiv.org/pdf/<id> 存 pdf/<year>/。
節流:每次 API 查詢間隔 --sleep 秒(arXiv 建議 >=3s)。可 resume(已存在跳過)。

用法:
  python scripts/akbc/download_arxiv_pdfs.py [--years 2019,2020,2021,2022] [--min-jaccard 0.9] [--sleep 3.5]
"""
from __future__ import annotations

import argparse
import csv
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "papers.csv"
PDF_DIR = ROOT / "pdf"
UA = {"User-Agent": "Mozilla/5.0 (research paper collector; contact yankesswang@gmail.com)"}
ATOM = {"a": "http://www.w3.org/2005/Atom"}
API = "http://export.arxiv.org/api/query"


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", s.lower())).strip()


def jaccard(a: str, b: str) -> float:
    ta, tb = set(norm(a).split()), set(norm(b).split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


STOP = {"a", "an", "the", "of", "for", "with", "and", "or", "to", "in", "on",
        "as", "at", "by", "via", "from", "using", "is", "are"}


def _query_forms(title: str):
    """依序產生多種查詢式(由精到寬),第一個有命中就採用。"""
    clean = re.sub(r'["]', "", title)
    head = clean.split(":")[0].strip()          # 冒號前主標題
    sig = [w for w in re.findall(r"[A-Za-z0-9]+", clean)
           if len(w) > 2 and w.lower() not in STOP]
    forms = []
    if head and head != clean:
        forms.append('ti:"%s"' % head)          # 主標題 phrase(對 "X: subtitle" 最有效)
    forms.append('ti:"%s"' % clean[:120])        # 全標題 phrase
    if len(sig) >= 3:
        forms.append("ti:" + " AND ti:".join(sig[:5]))  # 前 5 個實詞 AND
    # 去重保序
    seen, out = set(), []
    for f in forms:
        if f not in seen:
            seen.add(f); out.append(f)
    return out


def arxiv_search(title: str, sleep: float):
    """Query arXiv API with several query forms; return first non-empty candidate list."""
    for q in _query_forms(title):
        url = f"{API}?" + urllib.parse.urlencode(
            {"search_query": q, "max_results": 5, "sortBy": "relevance"})
        got = None
        for attempt in range(3):
            try:
                r = requests.get(url, headers=UA, timeout=40)
                if r.status_code == 200:
                    root = ET.fromstring(r.text)
                    got = [((e.find("a:id", ATOM).text or "").split("/abs/")[-1],
                            (e.find("a:title", ATOM).text or "").strip())
                           for e in root.findall("a:entry", ATOM)]
                    break
            except Exception:
                pass
            time.sleep(sleep * (attempt + 1))
        if got:
            return got
        time.sleep(sleep)   # 這個查詢式沒中,換下一個前也節流
    return []


def download(arxiv_id: str, dest: Path):
    url = f"https://arxiv.org/pdf/{arxiv_id}"
    r = requests.get(url, headers=UA, timeout=90, allow_redirects=True)
    if r.status_code == 200 and r.content[:4] == b"%PDF":
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(r.content)
        return True, f"{len(r.content)} bytes"
    return False, f"http={r.status_code}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", default="2019,2020,2021,2022")
    ap.add_argument("--min-jaccard", type=float, default=0.9)
    ap.add_argument("--sleep", type=float, default=3.5)
    args = ap.parse_args()
    years = set(args.years.split(","))

    rows = [r for r in csv.DictReader(CSV.open())
            if r["dblp_key"] and r["year"] in years]
    print(f"待比對 conference 論文:{len(rows)}(arXiv live API,間隔 {args.sleep}s)", flush=True)

    log = []
    ok = already = nomatch = fail = 0
    for i, r in enumerate(rows, 1):
        bib = r["dblp_key"].split("/")[-1]
        dest = PDF_DIR / r["year"] / f"{bib}.pdf"
        if dest.exists() and dest.stat().st_size > 10000:
            already += 1
            log.append({**base(r, bib), "arxiv_id": "", "jaccard": "", "status": "already"})
            continue
        cands = arxiv_search(r["title"], args.sleep)
        time.sleep(args.sleep)
        best_id, best_j, best_t = None, 0.0, ""
        for aid, at in cands:
            j = jaccard(r["title"], at)
            if j > best_j:
                best_id, best_j, best_t = aid, j, at
        if not best_id or best_j < args.min_jaccard:
            nomatch += 1
            log.append({**base(r, bib), "arxiv_id": best_id or "", "jaccard": f"{best_j:.2f}",
                        "status": "no-arxiv-match"})
            print(f"({i}/{len(rows)}) ?? [{r['year']}] j={best_j:.2f} {r['title'][:48]}", flush=True)
            continue
        got, detail = download(best_id, dest)
        time.sleep(args.sleep)
        if got:
            ok += 1
            st = "ok"
            print(f"({i}/{len(rows)}) ok [{r['year']}] {best_id:12s} j={best_j:.2f} {r['title'][:42]}", flush=True)
        else:
            fail += 1
            st = f"fail:{detail}"
            print(f"({i}/{len(rows)}) !! [{r['year']}] {best_id} {detail}", flush=True)
        log.append({**base(r, bib), "arxiv_id": best_id, "jaccard": f"{best_j:.2f}", "status": st})

    logpath = ROOT / "pdf_arxiv_log.csv"
    with logpath.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["year", "bibkey", "title", "arxiv_id", "jaccard", "status"])
        w.writeheader()
        w.writerows(log)
    print(f"\n下載 {ok} | 已存在 {already} | 無 arXiv {nomatch} | 失敗 {fail}", flush=True)
    print(f"log: {logpath}", flush=True)


def base(r, bib):
    return {"year": r["year"], "bibkey": bib, "title": r["title"]}


if __name__ == "__main__":
    main()
