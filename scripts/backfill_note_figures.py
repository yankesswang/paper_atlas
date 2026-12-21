"""替已產生但沒有任何論文原圖的筆記補圖(只抓圖、插圖,不重新生成筆記)。

找圖順序:
  1. 筆記或資料庫紀錄裡的 arXiv ID → arXiv HTML 圖(失敗退 PDF 依圖說截圖)
  2. 資料庫紀錄的 PDF(OpenReview / ACL Anthology / NAS)→ 依圖說截圖
  3. 用原文標題查 arXiv → arXiv HTML 圖

圖嵌到「三、實驗證明了什麼」標題下,圖檔寫進筆記同層的 figs/。

用法:
  python scripts/backfill_note_figures.py --dry-run --limit 20
  python scripts/backfill_note_figures.py --workers 3
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipelines.notes import paper_notes as pn  # noqa: E402

ARXIV_LINK = re.compile(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5}(?:v\d+)?)")
EMBED = re.compile(r"!\[\[([^\]]+)\]\]")


def real_embeds(text: str) -> list[str]:
    """論文原圖嵌入(排除「一圖看懂」總覽圖卡)。"""
    return [e for e in EMBED.findall(text) if "_overview." not in e] + [m[2] for m in pn.official.REMOTE.finditer(text)]


def load_records() -> tuple[dict[str, dict], dict[str, dict]]:
    """回傳 (note_path → 紀錄, 檔名 slug → 紀錄);筆記檔名就是 note_slug(原文標題)。"""
    from rag import db

    col = db.get_db().papers
    by_path, by_slug = {}, {}
    for r in col.find({}, {"_id": 1, "id": 1, "conf": 1, "title": 1, "url": 1, "pdf_url": 1,
                           "import_source_url": 1, "note_path": 1}):
        if r.get("note_path"):
            by_path[r["note_path"]] = r
        if r.get("title"):
            slug = pn.note_slug(r["title"])
            # 同標題多筆時優先保留有 note_path 的那筆
            if slug not in by_slug or r.get("note_path"):
                by_slug[slug] = r
    return by_path, by_slug


def find_figs(text: str, rec: dict | None, max_figs: int) -> tuple[list[dict], str]:
    m = ARXIV_LINK.search(text) or (rec and ARXIV_LINK.search(
        f"{rec.get('import_source_url', '')} {rec.get('url', '')} {rec.get('pdf_url', '')}"))
    if m:
        figs = pn.fetch_figures(m.group(1), max_figs=max_figs)
        if figs:
            return figs, f"arxiv:{m.group(1)}"
    if rec is None:
        return [], "no-record"
    conf, pid = rec["conf"], str(rec["id"])
    url = rec.get("url") or ""
    row = {"id": pid, "title": rec["title"], "pdf_url": rec.get("pdf_url") or "",
           "openreview": url if "/forum?" in url else ""}
    got = None
    for name, fn in (("openreview", lambda: pn.openreview_pdf_text(row)),
                     ("anthology", lambda: pn.anthology_pdf_text(row)),
                     ("nas", lambda: pn.nas_pdf_text(conf, row))):
        try:
            got = fn()
        except Exception:  # noqa: BLE001
            got = None
        if got:
            figs = pn._figs_from_pdf_bytes(got[1], f"{conf}_{pid}", max_figs)
            if figs:
                return figs, f"pdf:{name}"
            break
    if not m:
        ax = pn.arxiv_lookup(rec["title"])
        if ax and ax.get("arxiv_id"):
            figs = pn.fetch_figures(ax["arxiv_id"], max_figs=max_figs)
            if figs:
                return figs, f"arxiv-lookup:{ax['arxiv_id']}"
    return [], "pdf-found-no-figs" if got else "no-source"


def process(md: Path, rec: dict | None, *, embed_n: int, dry: bool) -> dict:
    text = md.read_text(encoding="utf-8", errors="replace")
    if real_embeds(text):
        return {"note": str(md), "status": "already-has-figs"}
    try:
        figs, src = find_figs(text, rec, max_figs=8)
    except Exception as e:  # noqa: BLE001
        return {"note": str(md), "status": "error", "error": str(e)[:200]}
    if not figs:
        return {"note": str(md), "status": "no-figs", "source": src}
    chosen = pn.main_figs_first(figs)[:embed_n]
    if not dry:
        # 重讀一次再寫,縮小與其他程序同時改檔的時間窗
        cur = md.read_text(encoding="utf-8", errors="replace")
        if real_embeds(cur):
            return {"note": str(md), "status": "already-has-figs"}
        body, local = pn.official.prepare(pn.insert_figs(cur, chosen), chosen)
        for f in local:
            figdir = md.parent / "figs"
            figdir.mkdir(exist_ok=True)
            (figdir / f["fname"]).write_bytes(f["data"])
        md.write_text(body, encoding="utf-8")
    return {"note": str(md), "status": "added", "source": src, "n": len(chosen),
            "captioned": sum(1 for f in chosen if f.get("caption"))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=pn.NOTES_ROOT)
    ap.add_argument("--limit", type=int, default=0, help="最多處理幾篇(0 = 全部)")
    ap.add_argument("--embed", type=int, default=4, help="每篇最多嵌幾張圖")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true", help="只抓圖、不寫檔")
    ap.add_argument("--log", type=Path, default=ROOT / "logs" / f"backfill_figs_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")
    args = ap.parse_args()

    recs, by_slug = load_records()
    todo = []
    for md in sorted(args.root.rglob("*.md")):
        rel_parts = md.relative_to(args.root).parts
        if any(p.startswith("_") or p == "figs" for p in rel_parts):
            continue  # _MOC 等主題整理筆記不是單篇論文
        if real_embeds(md.read_text(encoding="utf-8", errors="replace")):
            continue
        rel = str(md.relative_to(args.root.parent))
        todo.append((md, recs.get(rel) or by_slug.get(md.stem)))
    if args.limit:
        todo = todo[: args.limit]
    print(f"notes without figures: {len(todo)}  (dry-run={args.dry_run})", flush=True)

    args.log.parent.mkdir(parents=True, exist_ok=True)
    stats: dict[str, int] = {}
    lock = Lock()
    with ThreadPoolExecutor(args.workers) as ex, args.log.open("a", encoding="utf-8") as log:
        futs = {ex.submit(process, md, rec, embed_n=args.embed, dry=args.dry_run): md for md, rec in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            with lock:
                stats[r["status"]] = stats.get(r["status"], 0) + 1
                log.write(json.dumps(r, ensure_ascii=False) + "\n")
                log.flush()
            print(f"[{i}/{len(todo)}] {r['status']:<16} {r.get('source', ''):<28} "
                  f"{r.get('n', '')} {Path(r['note']).name[:60]}", flush=True)
    print("summary:", json.dumps(stats, ensure_ascii=False), f"log: {args.log}")


if __name__ == "__main__":
    main()
