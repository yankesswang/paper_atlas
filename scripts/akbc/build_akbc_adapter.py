"""把 AKBC papers.csv 轉成 RAG 管線(build_index.py)吃的 schema,輸出到
~/Documents/AKBC/akbc_papers.csv,讓前端「會議篩選」能新增 AKBC chip。

管線 schema:id,type,title,authors,topic_top,topic_sub,topic_source,session,
            openreview,pdf_url,virtualsite,abstract,llm_related,llm_signal

對照:
  id        <- dblp_key 末段(唯一)
  type      <- 'workshop' / 'conference'(沿用 format)
  topic_top <- 固定 'Knowledge Base Construction'
  openreview<- ee 裡的 openreview forum 連結(有才填)
  pdf_url   <- 若本地已下載 → 指本地 pdf;否則用原 ee
  abstract  <- 對已對到 arxiv_id 的論文抓 arXiv 摘要;其餘留空(title-only embedding)
"""
from __future__ import annotations

import csv
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "papers.csv"
OUTDIR = Path.home() / "Documents" / "AKBC"
OUTDIR.mkdir(parents=True, exist_ok=True)
OUT = OUTDIR / "akbc_papers.csv"
UA = {"User-Agent": "Mozilla/5.0 (research; yankesswang@gmail.com)"}
ATOM = {"a": "http://www.w3.org/2005/Atom"}

COLS = ["id", "type", "title", "authors", "topic_top", "topic_sub", "topic_source",
        "session", "openreview", "pdf_url", "virtualsite", "abstract",
        "llm_related", "llm_signal"]


def arxiv_abstract(arxiv_id: str) -> str:
    aid = re.sub(r"v\d+$", "", arxiv_id)
    url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {"id_list": aid, "max_results": 1})
    try:
        r = requests.get(url, headers=UA, timeout=40)
        root = ET.fromstring(r.text)
        e = root.find("a:entry", ATOM)
        if e is not None:
            summ = e.find("a:summary", ATOM)
            if summ is not None and summ.text:
                return re.sub(r"\s+", " ", summ.text).strip()
    except Exception:
        pass
    return ""


def main():
    rows = [r for r in csv.DictReader(SRC.open()) if r["dblp_key"]]
    out = []
    fetched = 0
    for r in rows:
        bib = r["dblp_key"].split("/")[-1]
        openreview = ""
        for u in (r.get("ee_all") or "").split(" | "):
            if "openreview.net/forum" in u:
                openreview = u
                break
        abstract = ""
        aid = r.get("arxiv_id") or ""
        if aid:
            abstract = arxiv_abstract(aid)
            if abstract:
                fetched += 1
            time.sleep(3.2)  # arXiv 節流
            print(f"  abs {'ok ' if abstract else '-- '} {aid:12s} {r['title'][:45]}", flush=True)
        out.append({
            "id": bib,
            "type": r["format"],                       # workshop / conference
            "title": r["title"],
            "authors": r["authors"],
            "topic_top": "Knowledge Base Construction",
            "topic_sub": "",
            "topic_source": "venue",
            "session": f"AKBC {r['year']} · {r['edition']}",
            "openreview": openreview,
            "pdf_url": r.get("pdf_path") or r.get("pdf_url") or "",
            "virtualsite": "",
            "abstract": abstract,
            "llm_related": "",
            "llm_signal": "",
        })
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(out)
    print(f"\n寫出 {len(out)} 列 → {OUT}")
    print(f"其中 {fetched} 篇有 arXiv 摘要,其餘 title-only")


if __name__ == "__main__":
    main()
