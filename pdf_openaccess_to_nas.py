"""CVPR 2026 PDF:openaccess.thecvf.com 直抓 → 本地暫存分批 → tar-over-ssh 上 NAS → 刪本地。

本地磁碟只剩 ~48GB,故採分批中轉(BATCH 檔案數一批,單批 ~2GB 內)。
NAS 無 home 目錄 → rsync 不可用,用 tar pipe;密碼走 sshpass -f ~/.nas_pw。
resume:已成功上 NAS 的 id 記在 raw/pdf_done.txt。

用法:
  python cvpr_pdf_to_nas.py [--batch 300] [--workers 2] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path.home() / "Documents/CVPR2026"
STAGE = Path.home() / "pdf_staging/CVPR2026"
NAS = "Arthur@10.8.22.42"
NAS_DIR = "/volume1/public/ailab_intern/PaperLibrary/CVPR2026/pdfs"
PW = str(Path.home() / ".nas_pw")
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36"


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def slugify(s: str, maxlen: int = 80) -> str:
    s = re.sub(r"[^\w\s-]", "", s).strip()
    s = re.sub(r"[\s_]+", "-", s)
    return s[:maxlen].rstrip("-") or "untitled"


def ssh(cmd: str) -> subprocess.CompletedProcess:
    return subprocess.run(["sshpass", "-f", PW, "ssh", "-p", "22", NAS, cmd],
                          capture_output=True, text=True, timeout=600)


def push_batch(files: list[Path]) -> bool:
    names = [f.name for f in files]
    tar = subprocess.Popen(["tar", "-C", str(STAGE), "-cf", "-", *names],
                           stdout=subprocess.PIPE)
    up = subprocess.run(["sshpass", "-f", PW, "ssh", "-p", "22", NAS,
                         f"tar -xf - -C {NAS_DIR}"],
                        stdin=tar.stdout, capture_output=True, timeout=1800)
    tar.wait()
    return up.returncode == 0 and tar.returncode == 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=300)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    STAGE.mkdir(parents=True, exist_ok=True)
    ssh(f"mkdir -p {NAS_DIR}")

    t2pdf = json.loads((ROOT / "raw/openaccess_pdf_map.json").read_text())
    data = json.loads((ROOT / "raw/orals-posters.json").read_text())["results"]
    done_path = ROOT / "raw/pdf_done.txt"
    done = set(done_path.read_text().split()) if done_path.exists() else set()

    jobs = []
    for x in data:
        eid = str(x["id"])
        if eid in done:
            continue
        pdf = t2pdf.get(norm(str(x.get("name") or "")))
        if not pdf:
            continue
        jobs.append((eid, str(x.get("name") or ""),
                     f"https://openaccess.thecvf.com{pdf}"))
        if args.limit and len(jobs) >= args.limit:
            break
    print(f"{len(jobs)} PDFs to fetch ({len(done)} already on NAS)", flush=True)

    def fetch(eid: str, title: str, url: str) -> Path | None:
        dest = STAGE / f"{slugify(title)}-{eid}.pdf"
        req = Request(url, headers={"User-Agent": UA})
        with urlopen(req, timeout=90) as r:
            data = r.read()
        if not data.startswith(b"%PDF"):
            return None
        dest.write_bytes(data)
        time.sleep(0.3)
        return dest

    t0 = time.time()
    total_ok = 0
    for bi in range(0, len(jobs), args.batch):
        batch = jobs[bi:bi + args.batch]
        got: list[tuple[str, Path]] = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(fetch, e, t, u): e for e, t, u in batch}
            for fut in as_completed(futs):
                try:
                    p = fut.result()
                    if p:
                        got.append((futs[fut], p))
                except Exception as exc:  # noqa: BLE001
                    print(f"  !! {futs[fut]}: {str(exc)[:100]}", flush=True)
        if got and push_batch([p for _, p in got]):
            with done_path.open("a") as fh:
                fh.write("\n".join(e for e, _ in got) + "\n")
            for _, p in got:
                p.unlink(missing_ok=True)
            total_ok += len(got)
            rate = (bi + len(batch)) / max(time.time() - t0, 1)
            print(f"batch {bi//args.batch + 1}: +{len(got)} → NAS "
                  f"(total {total_ok}) ETA {(len(jobs)-bi-len(batch))/max(rate,.01)/60:.0f}m",
                  flush=True)
        elif got:
            print("  !! NAS push failed — staging kept, abort", flush=True)
            return
    print(f"done: {total_ok} PDFs on NAS", flush=True)


if __name__ == "__main__":
    main()
