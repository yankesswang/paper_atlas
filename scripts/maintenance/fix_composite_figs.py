"""修正「拼圖」被抽錯的論文圖。

arXiv HTML 版的 TikZ / 多面板圖由多張 <img> 拼成,舊的抽圖程式只取第一張,
把「圖中的例圖」當成整張圖嵌進筆記(例:SATURN 架構圖 → 一張車子照片)。

做法(只動確定抽錯的圖):
  1. 掃 notes/**/figs/arxiv_<id>_figNN.*,挑出長寬都 < 400px 的可疑圖,依論文分組
  2. 每篇讀 arXiv HTML,找出含多張 <img> 的 <figure>(拼圖),下載它的第一張 <img>
  3. 第一張 <img> 的位元組與筆記裡某張圖完全相同 → 那張就是抽錯的;
     從 PDF 依「Figure N」截出整張圖替換(截不到就保留原圖並記錄)
  4. 被換掉的舊圖備份到 backup 目錄,manifest.json 記錄每一筆,可用 --undo 還原

用法:
  python3 scripts/maintenance/fix_composite_figs.py                 # 執行
  python3 scripts/maintenance/fix_composite_figs.py --dry-run       # 只檢查不替換
  python3 scripts/maintenance/fix_composite_figs.py --undo <manifest.json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pipelines.notes import paper_notes as pn  # noqa: E402

NOTES = ROOT / "notes"
BACKUP_ROOT = ROOT.parent / "paper_atlas_1" / "fig_fix_backup"
Image.MAX_IMAGE_PIXELS = None
SMALL = 400
FIG_RE = re.compile(r"^arxiv_(\d{4}_\d{4,5})_fig(\d+)\.(png|jpe?g|gif|webp)$", re.I)
NUM_RE = re.compile(r"(?:Figure|Fig\.?)\s*(\d+)", re.I)

sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731


def suspects() -> dict[str, list[Path]]:
    by_paper: dict[str, list[Path]] = defaultdict(list)
    for f in NOTES.rglob("figs/arxiv_*_fig*.*"):
        m = FIG_RE.match(f.name)
        if not m:
            continue
        try:
            with Image.open(f) as im:
                w, h = im.size
        except Exception:  # noqa: BLE001
            continue
        if max(w, h) < SMALL:
            by_paper[m.group(1)].append(f)
    return by_paper


def fetch_html(base_id: str) -> tuple[str, str] | None:
    for cand in (base_id, f"{base_id}v1", f"{base_id}v2", f"{base_id}v3"):
        try:
            return cand, pn.get_retry(f"https://arxiv.org/html/{cand}", timeout=60).decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            continue
    return None


def img_url(src: str, ver_id: str, base_id: str) -> str:
    src = src.lstrip("/")
    if src.startswith("http"):
        return src
    if src.startswith((ver_id, base_id)):
        return "https://arxiv.org/html/" + src
    return f"https://arxiv.org/html/{ver_id}/{src}"


def composites(h: str) -> list[tuple[str, str]]:
    """[(第一張 img 的 src, 圖號)]:含 2 張以上 <img> 的 figure。"""
    out = []
    for block in re.findall(r"<figure[^>]*>(.*?)</figure>", h, re.S):
        imgs = re.findall(r'<img[^>]+src="([^"]+)"', block)
        if len(imgs) < 2 or imgs[0].startswith("data:"):
            continue
        cap = re.search(r"<figcaption[^>]*>(.*?)</figcaption>", block, re.S)
        n = NUM_RE.search(re.sub(r"<[^>]+>", " ", cap.group(1))) if cap else None
        out.append((imgs[0], n.group(1) if n else ""))
    return out


def run(dry: bool, limit: int = 0) -> None:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    bdir = BACKUP_ROOT / stamp
    manifest = {"created": stamp, "replaced": [], "unresolved": [], "errors": []}
    mpath = bdir / "manifest.json"
    papers = suspects()
    if limit:
        papers = dict(sorted(papers.items())[:limit])
    print(f"可疑論文 {len(papers)} 篇,可疑圖 {sum(map(len, papers.values()))} 張", flush=True)
    checked = 0
    for i, (aid, files) in enumerate(sorted(papers.items()), 1):
        base_id = aid.replace("_", ".")
        try:
            got = fetch_html(base_id)
            if not got:
                manifest["errors"].append({"paper": base_id, "error": "no arXiv HTML"})
                continue
            ver_id, h = got
            comps = composites(h)
            if not comps:
                continue
            want = {sha(f.read_bytes()): f for f in files}
            matches: dict[Path, set[str]] = defaultdict(set)
            seen_src: dict[str, bytes] = {}
            for src, num in comps:
                try:
                    data = seen_src.get(src) or pn.get_retry(img_url(src, ver_id, base_id), timeout=60)
                    seen_src[src] = data
                except Exception:  # noqa: BLE001
                    continue
                f = want.get(sha(data))
                if f:
                    matches[f].add(num)
                time.sleep(0.3)
            wrong: list[tuple[Path, str]] = []
            for f, nums in matches.items():
                # 同一張小圖(圖例、icon)出現在好幾張拼圖裡 → 無法判斷是哪一張圖,不動
                if len(nums) != 1 or "" in nums:
                    manifest["unresolved"].append({"paper": base_id, "file": str(f.relative_to(NOTES)),
                                                   "figure": ",".join(sorted(nums)), "reason": "ambiguous"})
                    print(f"  [{i}] {base_id} {f.name}: 對應到多張圖 {sorted(nums)},保留原圖", flush=True)
                    continue
                wrong.append((f, next(iter(nums))))
            if not wrong:
                continue
            pdf_figs = pn._figures_from_pdf(base_id, 30)
            by_num = {}
            for pf in pdf_figs:
                m = NUM_RE.search(pf.get("caption", ""))
                if m and m.group(1) not in by_num:
                    by_num[m.group(1)] = pf["data"]
            for f, num in wrong:
                # 同一張圖可能出現在多個資料夾(同篇論文多份筆記)→ 位元組相同的全部一起換
                same = [g for g in NOTES.rglob(f"figs/{f.name}") if g.read_bytes() == f.read_bytes()]
                new = by_num.get(num)
                if not new:
                    manifest["unresolved"].append({"paper": base_id, "file": str(f.relative_to(NOTES)), "figure": num})
                    print(f"  [{i}] {base_id} {f.name}: Figure {num or '?'} 在 PDF 截不到,保留原圖", flush=True)
                    continue
                for g in same:
                    rel = g.relative_to(NOTES)
                    if not dry:
                        dst = bdir / "notes" / rel
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(g, dst)
                        g.write_bytes(new)
                    manifest["replaced"].append({"paper": base_id, "file": str(rel), "figure": num})
                print(f"  [{i}] {base_id} {f.name} → PDF Figure {num}" + ("(dry-run)" if dry else ""), flush=True)
        except Exception as e:  # noqa: BLE001
            manifest["errors"].append({"paper": base_id, "error": str(e)[:200]})
        finally:
            checked += 1
            if not dry and (manifest["replaced"] or manifest["unresolved"]):
                bdir.mkdir(parents=True, exist_ok=True)
                mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
            if checked % 25 == 0:
                print(f"進度 {checked}/{len(papers)}:已替換 {len(manifest['replaced'])} 張", flush=True)
            time.sleep(1.0)  # 對 arXiv 客氣一點
    print(f"完成:檢查 {checked} 篇,替換 {len(manifest['replaced'])} 張,"
          f"截不到 {len(manifest['unresolved'])} 張,錯誤 {len(manifest['errors'])} 篇", flush=True)
    if not dry and (manifest["replaced"] or manifest["unresolved"] or manifest["errors"]):
        bdir.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
        print(f"manifest: {mpath}", flush=True)


def undo(mpath: Path) -> None:
    man = json.loads(mpath.read_text())
    bdir = mpath.parent
    n = 0
    for r in man["replaced"]:
        src = bdir / "notes" / r["file"]
        if src.is_file():
            shutil.copy2(src, NOTES / r["file"])
            n += 1
    print(f"已還原 {n} 張")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--undo", type=Path)
    ap.add_argument("--limit", type=int, default=0, help="只處理前 N 篇(測試用)")
    a = ap.parse_args()
    if a.undo:
        undo(a.undo)
    else:
        run(a.dry_run, a.limit)
