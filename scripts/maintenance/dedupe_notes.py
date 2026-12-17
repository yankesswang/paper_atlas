"""清理重複的論文筆記(同一篇論文在 notes/ 裡有兩份 .md)。

成因:
  - v1 寫筆記時,若目標檔名已存在且檔內沒有這篇的 `paper-atlas-id` 標記(舊版程式產生的筆記都沒有),
    會改存成 `<檔名>-<12 碼雜湊>.md`,舊檔留著 → 同資料夾兩份,資料庫指向有雜湊的新版。
  - 重新產生時分類到不同資料夾,舊資料夾的檔案沒刪 → 跨資料夾兩份。
  - 去重時刪掉的論文紀錄留下的孤兒筆記。

處理(每組留資料庫指向的那份;--switch 先把指向舊版的論文改指新版):
  1. 沒被引用的那份移到 notes 外的備份資料夾(不會被 sync_export 上傳)。
  2. 留下的那份若是 `<檔名>-<雜湊>.md` 且同資料夾的另一份正是 `<檔名>.md`:改回正式檔名、更新資料庫 note_path,
     並把所有筆記裡的 [[<檔名>-<雜湊>]] 連結改成 [[<檔名>]](主題筆記多半連的就是正式檔名)。
  所有動作寫進 manifest.json,可用 --undo 還原。

用法:
  python3 scripts/maintenance/dedupe_notes.py --groups dups.json --switch switch.json            # 試跑
  python3 scripts/maintenance/dedupe_notes.py --groups dups.json --switch switch.json --apply    # 執行
  python3 scripts/maintenance/dedupe_notes.py --undo <backup_dir>/manifest.json
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))
from app.db import get_db  # noqa: E402
from app.store import NOTES_DIR, VAULT_NOTES_DIR  # noqa: E402

HASH = re.compile(r"-[0-9a-f]{12}$")


def plan(groups: list[list[dict]], switch: dict[str, str]) -> dict:
    db = get_db()
    ref = {d["note_path"]: d["_id"] for d in db.papers.find({"note_path": {"$nin": [None, ""]}}, {"note_path": 1})}
    db_switch, moves, renames = [], [], []
    for g in groups:
        rels = [n["rel"] for n in g]
        keep = next((r for r in rels if r in ref), None)
        if keep is None:
            continue
        if keep in switch:  # 資料庫指向舊版 → 改指新版
            new = switch[keep]
            db_switch.append({"paper": ref[keep], "from": keep, "to": new})
            keep_pid, keep = ref[keep], new
        else:
            keep_pid = ref[keep]
        for drop in (r for r in rels if r != keep):
            moves.append(drop)
            kp, dp = Path(keep), Path(drop)
            # 同資料夾、留下的是 <檔名>-<雜湊>、丟掉的是 <檔名> → 留下的改回正式檔名
            if kp.parent == dp.parent and HASH.search(kp.stem) and HASH.sub("", kp.stem) == dp.stem:
                renames.append({"paper": keep_pid, "from": keep, "to": drop})
    return {"db_switch": db_switch, "moves": moves, "renames": renames}


def link_rewrites(renames: list[dict]) -> dict[str, list[str]]:
    """所有筆記(專案 notes + vault)裡指向要改名檔案的 [[舊 stem]] → 會改的檔案清單"""
    m = {Path(r["from"]).stem: Path(r["to"]).stem for r in renames}
    if not m:
        return {}
    pat = re.compile(r"\[\[(" + "|".join(re.escape(s) for s in sorted(m, key=len, reverse=True)) + r")(?=[\]|#])")
    hits: dict[str, list[str]] = {}
    for root in (NOTES_DIR, VAULT_NOTES_DIR):
        for p in root.rglob("*.md"):
            if ".fig_fix_backup" in p.parts:
                continue
            t = p.read_text(errors="ignore")
            found = sorted(set(pat.findall(t)))
            if found:
                hits[str(p)] = found
    return hits


def _save(log: dict, backup: Path) -> None:
    (backup / "manifest.json").write_text(json.dumps(log, ensure_ascii=False, indent=1))


def rewrite_links(log: dict, backup: Path) -> int:
    """依 manifest 的 renames,把目前所有筆記裡的 [[<檔名>-<雜湊>]] 改成 [[<檔名>]];每改一個檔就更新 manifest。
    一定要在搬移 / 改名「之後」才掃描(之前掃的清單會含已改名的檔案)。"""
    m = {Path(r["from"]).stem: Path(r["to"]).stem for r in log["renames"]}
    if not m:
        return 0
    pat = re.compile(r"\[\[(" + "|".join(re.escape(x) for x in sorted(m, key=len, reverse=True)) + r")(?=[\]|#])")
    done = {x["file"] for x in log["links"]}
    n = 0
    for root in (NOTES_DIR, VAULT_NOTES_DIR):
        for p in root.rglob("*.md"):
            if ".fig_fix_backup" in p.parts or not p.exists():
                continue
            t = p.read_text(errors="ignore")
            new = pat.sub(lambda mm: "[[" + m[mm.group(1)], t)
            if new == t:
                continue
            keep = backup / "link_originals" / p.relative_to(p.anchor)
            if str(p) not in done:  # 已備份過的(上次跑到一半)保留最原始的版本
                keep.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, keep)
                log["links"].append({"file": str(p), "backup": str(keep)})
            p.write_text(new)
            n += 1
            _save(log, backup)
    return n


def apply(pl: dict, backup: Path) -> dict:
    db = get_db()
    backup.mkdir(parents=True)
    log = {"db_switch": [], "moves": [], "renames": [], "links": [], "created": datetime.now().isoformat()}
    # 1. 資料庫改指新版
    for s in pl["db_switch"]:
        db.papers.update_one({"_id": s["paper"], "note_path": s["from"]}, {"$set": {"note_path": s["to"]}})
        log["db_switch"].append(s)
        _save(log, backup)
    # 2. 沒被引用的副本移到備份
    for rel in pl["moves"]:
        src, dst = NOTES_DIR / rel, backup / "notes" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(src, dst)
        log["moves"].append(rel)
        _save(log, backup)
    # 3. 新版改回正式檔名 + 資料庫路徑
    for r in pl["renames"]:
        src, dst = NOTES_DIR / r["from"], NOTES_DIR / r["to"]
        assert not dst.exists(), dst
        src.rename(dst)
        db.papers.update_one({"_id": r["paper"], "note_path": r["from"]}, {"$set": {"note_path": r["to"]}})
        log["renames"].append(r)
        _save(log, backup)
    _save(log, backup)
    # 4. 連結改成正式檔名(原檔先備份)
    rewrite_links(log, backup)
    return log


def undo(manifest: Path) -> None:
    db = get_db()
    log = json.loads(manifest.read_text())
    backup = manifest.parent
    for item in log["links"]:
        shutil.copy2(item["backup"], item["file"])
    for r in reversed(log["renames"]):
        (NOTES_DIR / r["to"]).rename(NOTES_DIR / r["from"])
        db.papers.update_one({"_id": r["paper"]}, {"$set": {"note_path": r["from"]}})
    for rel in log["moves"]:
        shutil.move(backup / "notes" / rel, NOTES_DIR / rel)
    for s in log["db_switch"]:
        db.papers.update_one({"_id": s["paper"]}, {"$set": {"note_path": s["from"]}})
    print("undone:", {k: len(v) for k, v in log.items() if isinstance(v, list)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups")
    ap.add_argument("--switch")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--undo")
    ap.add_argument("--finish-links", help="manifest.json:上次跑到一半時,補完剩下的連結改寫")
    ap.add_argument("--dry-run-links", action="store_true", help="搭配 --finish-links:只計算還有幾個檔要改")
    ap.add_argument("--backup-root", default=str(NOTES_DIR.resolve().parent / "notes_dedupe_backup"))
    a = ap.parse_args()
    if a.undo:
        undo(Path(a.undo))
        return
    if a.finish_links:
        mf = Path(a.finish_links)
        log = json.loads(mf.read_text())
        if a.dry_run_links:
            m = {Path(r["from"]).stem for r in log["renames"]}
            pat = re.compile(r"\[\[(" + "|".join(re.escape(x) for x in sorted(m, key=len, reverse=True)) + r")(?=[\]|#])")
            n = sum(1 for root in (NOTES_DIR, VAULT_NOTES_DIR) for p in root.rglob("*.md")
                    if ".fig_fix_backup" not in p.parts and pat.search(p.read_text(errors="ignore")))
            print("files still linking to old -hash names:", n)
            return
        print("rewrote links in", rewrite_links(log, mf.parent), "files; manifest links total", len(log["links"]))
        return
    groups = [g for g in json.loads(Path(a.groups).read_text()) if all(n["rel"].startswith("00_頂會自動筆記") for n in g)]
    switch = json.loads(Path(a.switch).read_text()) if a.switch else {}
    pl = plan(groups, switch)
    links = link_rewrites(pl["renames"])
    print(f"groups {len(groups)} | DB switch {len(pl['db_switch'])} | move to backup {len(pl['moves'])} | "
          f"rename to canonical {len(pl['renames'])} | files with links to rewrite {len(links)} "
          f"({sum(len(v) for v in links.values())} distinct link targets)")
    if a.apply:
        backup = Path(a.backup_root) / datetime.now().strftime("%Y%m%d-%H%M%S")
        log = apply(pl, backup)
        print("applied:", {k: len(v) for k, v in log.items() if isinstance(v, list)}, "->", backup / "manifest.json")


if __name__ == "__main__":
    main()
