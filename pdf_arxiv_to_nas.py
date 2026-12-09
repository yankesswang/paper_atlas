"""arXiv PDF → NAS(OpenReview 反爬繞道:會議論文多有 arXiv 版,直抓無 challenge)。

兩個子命令:
  match     對 <conf> CSV 中 pdf_url 非 arXiv 的論文做 arXiv 模糊標題匹配
            (分段 AND 查詢 + Jaccard≥0.6,比 paper_notes 的 0.55 嚴——這是拿全文,
            錯配成本高),命中就把 pdf_url 原地改寫成 arXiv 連結 + 寫 report
  download  下載 CSV 中所有 arxiv pdf_url → 本地暫存分批 → tar-over-ssh 上 NAS
            (resume:raw/arxiv_pdf_done.txt)

用法:
  python pdf_arxiv_to_nas.py match --conf icml2026 [--limit 500]
  python pdf_arxiv_to_nas.py download --conf icml2026 [--batch 200]
"""
from __future__ import annotations

import argparse
import csv
import html as H
import json
import re
import subprocess
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

CONFS = {
    "icml2026": Path.home() / "Documents/ICML2026/icml2026_papers.csv",
    "neurips2025": Path.home() / "Documents/NeurIPS2025/neurips2025_papers.csv",
    "iclr2026": Path.home() / "Documents/ICLR2026/iclr2026_papers.csv",
}
NAS = "Arthur@10.8.22.42"
NAS_ROOT = "/volume1/public/ailab_intern/PaperLibrary"
PW = str(Path.home() / ".nas_pw")
STAGE_ROOT = Path.home() / "pdf_staging"
UA = "Mozilla/5.0 (X11; Linux x86_64) Chrome/126.0 Safari/537.36"


def get(url: str, timeout: int = 60) -> bytes:
    req = Request(url, headers={"User-Agent": UA})
    with urlopen(req, timeout=timeout) as r:
        return r.read()


def slugify(s: str, maxlen: int = 80) -> str:
    s = re.sub(r"[\s_]+", "-", re.sub(r"[^\w\s-]", "", s)).strip()
    return s[:maxlen].rstrip("-")


def title_sim(a: str, b: str) -> float:
    wa = set(re.findall(r"[a-z0-9]+", a.lower()))
    wb = set(re.findall(r"[a-z0-9]+", b.lower()))
    return len(wa & wb) / max(len(wa | wb), 1)


def arxiv_find(title: str, min_sim: float = 0.6) -> str | None:
    queries = [f'ti:"{title}"']
    parts = [p.strip() for p in title.split(":") if len(p.strip()) > 8]
    if len(parts) >= 2:
        queries.append(" AND ".join(f'ti:"{p}"' for p in parts[:2]))
    words = sorted(re.findall(r"[A-Za-z][\w-]{4,}", title), key=len, reverse=True)[:5]
    if words:
        queries.append(" AND ".join(f'ti:"{w}"' for w in words))
    best, best_sim = None, 0.0
    for q in queries:
        url = ("http://export.arxiv.org/api/query?search_query="
               + urllib.parse.quote(q) + "&max_results=8")
        try:
            xml = get(url, timeout=30).decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            time.sleep(3)
            continue
        for e in re.findall(r"<entry>(.*?)</entry>", xml, re.S):
            t = re.search(r"<title>(.*?)</title>", e, re.S)
            aid = re.search(r"<id>http://arxiv.org/abs/([^<]+)</id>", e)
            if not t or not aid:
                continue
            sim = title_sim(H.unescape(re.sub(r"\s+", " ", t.group(1))), title)
            if sim > best_sim:
                best_sim, best = sim, aid.group(1)
        if best_sim > 0.9:
            break
        time.sleep(1.2)  # arXiv API 禮貌速率
    return f"http://arxiv.org/pdf/{best}" if best and best_sim >= min_sim else None


def cmd_match(conf: str, limit: int, workers: int) -> None:
    csvp = CONFS[conf]
    rows = list(csv.DictReader(csvp.open()))
    report_p = csvp.parent / "arxiv_fill_report.csv"
    tried: set[str] = set()
    if report_p.exists():
        tried = {r["id"] for r in csv.DictReader(report_p.open())}
    todo = [r for r in rows
            if "arxiv.org" not in (r.get("pdf_url") or "") and str(r["id"]) not in tried]
    if limit:
        todo = todo[:limit]
    print(f"{conf}: {len(todo)} to match ({len(tried)} already tried)")

    new_report = []
    lock_write = report_p.exists()

    def one(r):
        url = arxiv_find(str(r["title"]))
        return r, url

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:  # arXiv 建議低並發
        futs = {ex.submit(one, r): r for r in todo}
        n = 0
        for fut in as_completed(futs):
            n += 1
            try:
                r, url = fut.result()
            except Exception:  # noqa: BLE001
                continue
            if url:
                r["pdf_url"] = url
            new_report.append({"id": r["id"], "title": r["title"][:120],
                               "status": "matched" if url else "not_found",
                               "arxiv_pdf_url": url or ""})
            if n % 50 == 0 or n == len(todo):
                rate = n / max(time.time() - t0, 1)
                hit = sum(1 for x in new_report if x["status"] == "matched")
                print(f"  {n}/{len(todo)} matched={hit} "
                      f"({rate*60:.0f}/min ETA {(len(todo)-n)/max(rate,.01)/60:.0f}m)", flush=True)

    # 原地改寫 CSV + 追加 report
    with csvp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with report_p.open("a" if lock_write else "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "title", "status", "arxiv_pdf_url"])
        if not lock_write:
            w.writeheader()
        w.writerows(new_report)
    hit = sum(1 for x in new_report if x["status"] == "matched")
    print(f"done: {hit}/{len(new_report)} matched -> CSV updated, report {report_p}")


def cmd_download(conf: str, batch: int, workers: int) -> None:
    csvp = CONFS[conf]
    conf_dir = {"icml2026": "ICML2026", "neurips2025": "NeurIPS2025",
                "iclr2026": "ICLR2026"}[conf]
    nas_dir = f"{NAS_ROOT}/{conf_dir}/pdfs"
    stage = STAGE_ROOT / conf_dir
    stage.mkdir(parents=True, exist_ok=True)
    subprocess.run(["sshpass", "-f", PW, "ssh", "-p", "22", NAS, f"mkdir -p {nas_dir}"],
                   capture_output=True, timeout=60)
    done_p = csvp.parent / "raw/arxiv_pdf_done.txt"
    done = set(done_p.read_text().split()) if done_p.exists() else set()

    rows = list(csv.DictReader(csvp.open()))
    jobs = [(str(r["id"]), r["title"], r["pdf_url"]) for r in rows
            if "arxiv.org" in (r.get("pdf_url") or "") and str(r["id"]) not in done]
    print(f"{conf}: {len(jobs)} arXiv PDFs to download ({len(done)} done)")

    def fetch(eid, title, url):
        data = get(url.replace("http://", "https://"), timeout=120)
        if not data.startswith(b"%PDF"):
            return None
        dest = stage / f"{slugify(title)}-{eid}.pdf"
        dest.write_bytes(data)
        time.sleep(0.4)  # arXiv 禮貌速率
        return dest

    t0 = time.time()
    total = 0
    for bi in range(0, len(jobs), batch):
        got = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(fetch, e, t, u): e for e, t, u in jobs[bi:bi + batch]}
            for fut in as_completed(futs):
                try:
                    p = fut.result()
                    if p:
                        got.append((futs[fut], p))
                except Exception as exc:  # noqa: BLE001
                    print(f"  !! {futs[fut]}: {str(exc)[:80]}", flush=True)
        if got:
            names = [p.name for _, p in got]
            tar = subprocess.Popen(["tar", "-C", str(stage), "-cf", "-", *names],
                                   stdout=subprocess.PIPE)
            up = subprocess.run(["sshpass", "-f", PW, "ssh", "-p", "22", NAS,
                                 f"tar -xf - -C {nas_dir}"],
                                stdin=tar.stdout, capture_output=True, timeout=1800)
            tar.wait()
            if up.returncode == 0:
                done_p.parent.mkdir(exist_ok=True)
                with done_p.open("a") as fh:
                    fh.write("\n".join(e for e, _ in got) + "\n")
                for _, p in got:
                    p.unlink(missing_ok=True)
                total += len(got)
                rate = (bi + batch) / max(time.time() - t0, 1)
                print(f"batch {bi//batch+1}: +{len(got)} → NAS (total {total}) "
                      f"ETA {(len(jobs)-bi-batch)/max(rate,.01)/60:.0f}m", flush=True)
            else:
                print("  !! NAS push failed, staging kept", flush=True)
                return
    print(f"done: {total} PDFs on NAS ({nas_dir})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["match", "download"])
    ap.add_argument("--conf", required=True, choices=sorted(CONFS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    if args.cmd == "match":
        cmd_match(args.conf, args.limit, min(args.workers, 3))
    else:
        cmd_download(args.conf, args.batch, args.workers)
