"""ICML 2026 論文 metadata + abstract 抓取(主會場 + workshop 清單)。

來源:
  - 主會 JSON: https://icml.cc/static/virtual/data/icml-2026-orals-posters.json
    (title/authors/topic/decision/session/OpenReview 連結;abstract 欄為空)
  - abstract: 各論文虛擬頁 <div class="abstract-text">(可斷點續傳,存 abstracts.jsonl)
  - workshop: /virtual/2026/events/workshop 列表 → 各 workshop 頁(名稱/簡介/連結)

用法:
  python archive/icml/fetch_icml.py --step main       # 下載主會 JSON
  python archive/icml/fetch_icml.py --step abstracts  # 抓 abstract(resume,~30-40min)
  python archive/icml/fetch_icml.py --step workshops  # 抓 44 個 workshop 頁
"""
from __future__ import annotations

import argparse
import html as htmllib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "raw"
RAW.mkdir(parents=True, exist_ok=True)

UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")
BASE = "https://icml.cc"

_ABS_RE = re.compile(r'class="abstract-text[^"]*"[^>]*>(.*?)</div>', re.S)
_TAG_RE = re.compile(r"<[^>]+>")


def get(url: str, timeout: int = 30, retries: int = 3) -> str:
    last = None
    for i in range(retries):
        try:
            req = Request(url, headers={"User-Agent": UA})
            with urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"{url}: {last}")


def clean(fragment: str) -> str:
    return htmllib.unescape(_TAG_RE.sub(" ", fragment)).strip()


def step_main() -> None:
    out = RAW / "icml-2026-orals-posters.json"
    txt = get(f"{BASE}/static/virtual/data/icml-2026-orals-posters.json", timeout=120)
    out.write_text(txt)
    n = len(json.loads(txt)["results"])
    print(f"main json: {n} entries -> {out}")


def step_abstracts(workers: int = 6) -> None:
    data = json.loads((RAW / "icml-2026-orals-posters.json").read_text())["results"]
    cache_path = RAW / "abstracts.jsonl"
    done: set[int] = set()
    if cache_path.exists():
        for line in cache_path.open():
            try:
                done.add(json.loads(line)["id"])
            except json.JSONDecodeError:
                pass
    todo = [x for x in data if x["id"] not in done]
    print(f"abstracts: {len(done)} cached, {len(todo)} to fetch")

    def fetch_one(item):
        eid = item["id"]
        kind = "poster" if item.get("eventtype") != "Oral" else "poster"  # oral 頁同樣走 poster 路徑
        url = f"{BASE}/virtual/2026/poster/{eid}"
        try:
            page = get(url)
        except RuntimeError:
            # oral 專屬路徑備援
            page = get(f"{BASE}/virtual/2026/oral/{eid}")
        m = _ABS_RE.search(page)
        return {"id": eid, "abstract": clean(m.group(1)) if m else ""}

    t0 = time.time()
    with cache_path.open("a") as fh, ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_one, x): x["id"] for x in todo}
        n = 0
        for fut in as_completed(futs):
            n += 1
            try:
                rec = fut.result()
            except Exception as e:  # noqa: BLE001
                rec = {"id": futs[fut], "abstract": "", "error": str(e)[:200]}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if n % 100 == 0:
                rate = n / max(time.time() - t0, 1)
                print(f"  {n}/{len(todo)} ({rate:.1f}/s, ETA {(len(todo)-n)/max(rate,.01)/60:.0f}m)",
                      flush=True)
    print("abstracts done")


def step_workshops() -> None:
    lst = get(f"{BASE}/virtual/2026/events/workshop")
    ids = sorted(set(re.findall(r"/virtual/2026/workshop/(\d+)", lst)))
    print(f"{len(ids)} workshops")
    out = []
    for wid in ids:
        page = get(f"{BASE}/virtual/2026/workshop/{wid}")
        title = clean(re.search(r"<title>(.*?)</title>", page, re.S).group(1))
        title = re.sub(r"^ICML\s*(2026)?\s*", "", title).strip()
        m_abs = _ABS_RE.search(page)
        desc = clean(m_abs.group(1)) if m_abs else ""
        links = sorted(set(re.findall(r'href="(https?://(?:openreview\.net|sites\.google\.com|github\.io|[^"]*workshop[^"]*)[^"]*)"', page)))
        out.append({"id": int(wid), "title": title, "description": desc[:2000],
                    "links": links[:8],
                    "virtualsite_url": f"{BASE}/virtual/2026/workshop/{wid}"})
        time.sleep(0.3)
    (RAW / "workshops.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"workshops -> {RAW/'workshops.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["main", "abstracts", "workshops"])
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.step == "main":
        step_main()
    elif args.step == "abstracts":
        step_abstracts(args.workers)
    else:
        step_workshops()
