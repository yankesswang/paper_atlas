"""python -m tagging <cmd>

  init                         建 collections / validator / 索引,種子 domain 層(TECH_CATEGORIES)
  migrate  [--min-count 2] [--limit N]   舊 tag 遷移 dry run → tagging/reports/migrate_<ts>/
  eval-build --report DIR      產生人工標註 pair → tagging/eval/pairs_<ts>.csv
  calibrate --pairs CSV [--write]        依標註選 auto_same_cos 門檻
  extract --conf C [--sample 250]        ① abstract 抽取 → tag_candidates(provisional)
  stats   --conf C                       ① 抽取品質統計
  resolve-dry --report DIR --conf C      ① 結果對提議 pool 跑 ②(不寫 DB)
  interest --conf C                      依 vault 手寫筆記算興趣分 → reports/interest_<conf>.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

from . import config


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m tagging")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    m = sub.add_parser("migrate")
    m.add_argument("--min-count", type=int, default=2)
    m.add_argument("--limit", type=int)
    m.add_argument("--workers", type=int, default=4)
    e = sub.add_parser("eval-build")
    e.add_argument("--report", type=Path, required=True)
    e.add_argument("--per-bin", type=int, default=40)
    e.add_argument("--alt-model", default="text-embedding-bge-m3-embeddings")
    c = sub.add_parser("calibrate")
    c.add_argument("--pairs", type=Path, required=True)
    c.add_argument("--target", type=float, default=0.99)
    c.add_argument("--min-pred", type=int, default=20)
    c.add_argument("--write", action="store_true")
    x = sub.add_parser("extract")
    x.add_argument("--conf", required=True)
    x.add_argument("--sample", type=int)
    x.add_argument("--seed", type=int, default=42)
    x.add_argument("--workers", type=int, default=4)
    x.add_argument("--types", help="逗號分隔 paper type(如 main)")
    x.add_argument("--mode", choices=["full", "lean"], default="full")
    x.add_argument("--ranks", help="依 interest 排名取區間,如 1:400 或 401:")
    x.add_argument("--promote-top", type=int, help="興趣前 N 名中只有精簡版的論文改用完整版重抽")
    s = sub.add_parser("stats")
    s.add_argument("--conf", required=True)
    s.add_argument("--mode", choices=["full", "lean"], default="full")
    it = sub.add_parser("interest")
    it.add_argument("--conf", required=True)
    it.add_argument("--types", help="逗號分隔 paper type")
    r = sub.add_parser("resolve-dry")
    r.add_argument("--report", type=Path, required=True)
    r.add_argument("--conf", required=True)
    r.add_argument("--limit", type=int)
    a = ap.parse_args()

    if a.cmd == "init":
        from . import store
        store.ensure_schema()
        n = store.seed_domains()
        print(f"schema ok; seeded {n} domain tags; total tags = {store.db().tags.count_documents({})}")
    elif a.cmd == "migrate":
        from . import migrate
        migrate.dry_run(min_count=a.min_count, limit=a.limit, workers=a.workers)
    elif a.cmd == "eval-build":
        from . import evalset
        evalset.build(a.report, n_per_bin=a.per_bin, alt_model=a.alt_model or None)
    elif a.cmd == "calibrate":
        from . import evalset
        evalset.calibrate(a.pairs, a.target, a.min_pred, a.write)
    elif a.cmd == "extract":
        from . import extract
        extract.run(a.conf, a.sample, a.seed, a.workers, a.types.split(",") if a.types else None,
                    a.mode, a.ranks, a.promote_top)
    elif a.cmd == "stats":
        from . import extract
        extract.stats(a.conf, mode=a.mode)
    elif a.cmd == "interest":
        from . import interest
        interest.score(a.conf, a.types.split(",") if a.types else None)
    elif a.cmd == "resolve-dry":
        from . import dryrun
        dryrun.run(a.report, a.conf, a.limit)
    _ = config


if __name__ == "__main__":
    main()
