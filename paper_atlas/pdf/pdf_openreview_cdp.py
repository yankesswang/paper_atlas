"""經使用者 Chrome(CDP)下載 OpenReview PDF——curl 直抓會被 JS challenge 擋
(ChallengeRequiredError),真實瀏覽器會自動過 challenge 且帶登入態。

前置:Chrome 開啟 remote debugging(chrome://inspect/#remote-debugging →
勾選 "Allow remote debugging for this browser instance",必要時重啟 Chrome)。

原理:開一個背景 tab 導到 openreview.net(過 challenge、取得 cookie),之後
在該 tab 的 page context 用 fetch(credentials:'include') 抓 PDF → base64 →
存檔。單線程 + 節流,對站點友善。可 resume(已存在跳過)。

用法:
  python -m paper_atlas.pdf.pdf_openreview_cdp [--type oral] [--topic "Deep Learning"] [--limit N]
  python -m paper_atlas.pdf.pdf_openreview_cdp --port 9222 --sleep 0.8
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import re
import time
import urllib.request
from pathlib import Path

import websocket  # websocket-client

from paper_atlas.paths import ROOT as REPO_ROOT

ROOT = REPO_ROOT.parent


def safe_dir(s: str) -> str:
    return re.sub(r"[^\w\s&+-]", "", s).strip().replace(" ", "_") or "_Unclassified"


def slugify(s: str, maxlen: int = 80) -> str:
    s = re.sub(r"[^\w\s-]", "", s).strip()
    s = re.sub(r"[\s_]+", "-", s)
    return s[:maxlen].rstrip("-") or "untitled"


class Tab:
    def __init__(self, port: int):
        raw = urllib.request.urlopen(
            urllib.request.Request(f"http://localhost:{port}/json/new?url=about:blank",
                                   method="PUT"), timeout=10).read()
        info = json.loads(raw)
        self.tab_id = info["id"]
        self.port = port
        self.ws = websocket.create_connection(info["webSocketDebuggerUrl"], timeout=120)
        self._mid = 0

    def cmd(self, method: str, **params):
        self._mid += 1
        self.ws.send(json.dumps({"id": self._mid, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == self._mid:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})

    def navigate(self, url: str, settle: float = 3.0):
        self.cmd("Page.navigate", url=url)
        time.sleep(settle)

    def eval_async(self, expr: str, timeout_note: str = ""):
        r = self.cmd("Runtime.evaluate", expression=expr, awaitPromise=True,
                     returnByValue=True)
        res = r.get("result", {})
        if res.get("subtype") == "error" or r.get("exceptionDetails"):
            raise RuntimeError(str(r.get("exceptionDetails", res))[:300])
        return res.get("value")

    def close(self):
        try:
            self.ws.close()
        finally:
            urllib.request.urlopen(
                f"http://localhost:{self.port}/json/close/{self.tab_id}", timeout=10)


FETCH_JS = """
(async () => {
  try {
    const r = await fetch(%s, {credentials: 'include'});
    if (!r.ok) return 'HTTP ' + r.status;
    const buf = await r.arrayBuffer();
    const bytes = new Uint8Array(buf);
    if (bytes[0] !== 0x25 || bytes[1] !== 0x50) return 'NOT_PDF len=' + bytes.length;
    let bin = '';
    const chunk = 0x8000;
    for (let i = 0; i < bytes.length; i += chunk)
      bin += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
    return 'B64:' + btoa(bin);
  } catch (e) { return 'ERR ' + e.message; }
})()
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9222)
    ap.add_argument("--type", default="")
    ap.add_argument("--topic", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sleep", type=float, default=0.8, help="每篇間隔秒數(站點友善)")
    args = ap.parse_args()

    rows = list(csv.DictReader((ROOT / "icml2026_papers.csv").open()))
    jobs = []
    for r in rows:
        if not r["pdf_url"]:
            continue
        if args.type and r["type"] != args.type:
            continue
        if args.topic and r["topic_top"] != args.topic:
            continue
        dest = ROOT / safe_dir(r["topic_top"]) / r["type"] / f"{slugify(r['title'])}-{r['id']}.pdf"
        if dest.exists() and dest.stat().st_size > 10000:
            continue
        jobs.append((r["pdf_url"], dest))
        if args.limit and len(jobs) >= args.limit:
            break
    print(f"{len(jobs)} PDFs to download via CDP", flush=True)
    if not jobs:
        return

    tab = Tab(args.port)
    try:
        tab.cmd("Page.enable")
        tab.navigate("https://openreview.net/", settle=5.0)  # 過 challenge
        ok = err = 0
        t0 = time.time()
        for i, (url, dest) in enumerate(jobs, 1):
            try:
                out = tab.eval_async(FETCH_JS % json.dumps(url))
                if isinstance(out, str) and out.startswith("B64:"):
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(base64.b64decode(out[4:]))
                    ok += 1
                else:
                    err += 1
                    if err <= 5 or err % 50 == 0:
                        print(f"  !! {dest.name}: {str(out)[:120]}", flush=True)
                    if isinstance(out, str) and ("HTTP 403" in out or "HTTP 429" in out):
                        print("  rate-limited/challenged — 休息 60s 並重導首頁", flush=True)
                        time.sleep(60)
                        tab.navigate("https://openreview.net/", settle=5.0)
            except Exception as e:  # noqa: BLE001
                err += 1
                print(f"  !! {dest.name}: {str(e)[:120]}", flush=True)
                time.sleep(5)
            if i % 25 == 0 or i == len(jobs):
                rate = i / max(time.time() - t0, 1)
                print(f"({i}/{len(jobs)}) ok={ok} err={err} | {rate*60:.0f}/min "
                      f"ETA {(len(jobs)-i)/max(rate,1e-9)/60:.0f}m", flush=True)
            time.sleep(args.sleep)
    finally:
        tab.close()


if __name__ == "__main__":
    main()
