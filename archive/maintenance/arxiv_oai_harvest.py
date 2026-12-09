"""arXiv OAI-PMH 元資料收割 → 本地標題索引(解決 API 逐篇查詢被限流的問題)。

OAI-PMH 是 arXiv 官方批次介面(ListRecords,~1000 筆/請求,resumptionToken 翻頁),
收割 cs 全類 + 指定起始日期,存 title/id jsonl。之後匹配全在本地做,零限流。

用法:
  python archive/maintenance/arxiv_oai_harvest.py --from-date 2024-06-01          # 收割(~30-60min)
  python archive/maintenance/arxiv_oai_harvest.py --match icml2026 neurips2025 iclr2026   # 本地匹配回填 CSV
"""
from __future__ import annotations

import argparse
import csv
import html as H
import json
import re
import time
import urllib.parse
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parents[2]
IDX = HERE / "arxiv_title_index.jsonl"
OAI = "https://oaipmh.arxiv.org/oai"
UA = {"User-Agent": "paper-pipeline/1.0 (academic use)"}

CONFS = {
    "icml2026": Path.home() / "Documents/ICML2026/icml2026_papers.csv",
    "neurips2025": Path.home() / "Documents/NeurIPS2025/neurips2025_papers.csv",
    "iclr2026": Path.home() / "Documents/ICLR2026/iclr2026_papers.csv",
}


def harvest(from_date: str) -> None:
    n = 0
    token = None
    with IDX.open("w") as out:
        while True:
            if token:
                q = f"verb=ListRecords&resumptionToken={urllib.parse.quote(token)}"
            else:
                q = (f"verb=ListRecords&metadataPrefix=oai_dc&set=cs"
                     f"&from={from_date}")
            for attempt in range(5):
                try:
                    with urlopen(Request(f"{OAI}?{q}", headers=UA), timeout=120) as r:
                        xml = r.read().decode("utf-8", "replace")
                    break
                except Exception as e:  # noqa: BLE001
                    wait = 30 * (attempt + 1)
                    print(f"  retry in {wait}s: {str(e)[:80]}", flush=True)
                    time.sleep(wait)
            else:
                raise RuntimeError("OAI harvest failed repeatedly")
            # 503 Retry-After 禮貌處理(arXiv OAI 常用)
            m503 = re.search(r"Retry-After[:=]\s*(\d+)", xml)
            for rec in re.findall(r"<record>(.*?)</record>", xml, re.S):
                aid = re.search(r"<identifier>oai:arXiv.org:([^<]+)</identifier>", rec)
                tit = re.search(r"<dc:title>(.*?)</dc:title>", rec, re.S)
                if aid and tit:
                    title = H.unescape(re.sub(r"\s+", " ", tit.group(1))).strip()
                    out.write(json.dumps({"id": aid.group(1), "t": title},
                                         ensure_ascii=False) + "\n")
                    n += 1
            tk = re.search(r'<resumptionToken[^>]*>([^<]+)</resumptionToken>', xml)
            token = tk.group(1) if tk else None
            print(f"  harvested {n} (token={'yes' if token else 'END'})", flush=True)
            if not token:
                break
            time.sleep(4)  # OAI 禮貌間隔
    print(f"done: {n} records -> {IDX}")


def norm_words(s: str) -> frozenset:
    return frozenset(re.findall(r"[a-z0-9]+", s.lower()))


def match(confs: list[str], min_sim: float = 0.85) -> None:
    """本地匹配:詞集合 Jaccard。先用「前 3 個詞」倒排索引縮小候選,再精算。"""
    index = []
    for line in IDX.open():
        r = json.loads(line)
        index.append((r["id"], r["t"], norm_words(r["t"])))
    print(f"local index: {len(index)} arxiv titles")
    # 倒排:詞 → 條目(取詞長 >3 的前綴詞降噪)
    inv: dict[str, list[int]] = {}
    for i, (_, _, ws) in enumerate(index):
        for w in list(ws)[:12]:
            if len(w) > 3:
                inv.setdefault(w, []).append(i)

    for conf in confs:
        csvp = CONFS[conf]
        rows = list(csv.DictReader(csvp.open()))
        filled = 0
        for r in rows:
            if "arxiv.org" in (r.get("pdf_url") or ""):
                continue
            ws = norm_words(str(r["title"]))
            cand: dict[int, int] = {}
            for w in ws:
                if len(w) > 3:
                    for i in inv.get(w, []):
                        cand[i] = cand.get(i, 0) + 1
            best, best_sim = None, 0.0
            for i, hits in sorted(cand.items(), key=lambda kv: -kv[1])[:50]:
                aws = index[i][2]
                sim = len(ws & aws) / max(len(ws | aws), 1)
                if sim > best_sim:
                    best_sim, best = sim, index[i][0]
            if best and best_sim >= min_sim:
                r["pdf_url"] = f"http://arxiv.org/pdf/{best}"
                filled += 1
        with csvp.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        total_ax = sum(1 for r in rows if "arxiv.org" in (r.get("pdf_url") or ""))
        print(f"{conf}: +{filled} newly matched, total arxiv links = {total_ax}/{len(rows)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-date", default="2024-06-01")
    ap.add_argument("--match", nargs="*", default=None)
    ap.add_argument("--min-sim", type=float, default=0.85)
    args = ap.parse_args()
    if args.match:
        match(args.match, args.min_sim)
    else:
        harvest(args.from_date)
