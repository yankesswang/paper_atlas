"""會議註冊表：讓「新增會議」不必再改各腳本裡寫死的 CONFS。

單一來源 venues.json(與本檔同目錄)，由 Web 介面(/api/venues)或手動編輯寫入。
各管線腳本在自己的內建 CONFS 之後合併註冊表(內建優先，註冊表只補新的 key):

  venue_pipeline.py   pipeline_confs()   site/year/root/taxonomy
  fetch_nlp_ai.py     fetch_confs()      anthology / aaai 抓取設定
  llm_filter.py       roots()            資料根目錄
  extract_insights.py csv_paths()        總表 CSV
  rag/build_index.py  index_confs()      (顯示名稱, 總表 CSV)，依註冊順序附加在內建之後

kind:
  virtual   : icml.cc 系虛擬會議網站(NeurIPS / ICLR / ICML / CVPR…)
              需 site、slug、year;主 JSON = {site}/static/virtual/data/{slug}-{year}-orals-posters.json
  anthology : ACL Anthology(ACL / EMNLP / NAACL…)，需 venue、year
  aaai      : AAAI OJS 主刊，需 volume、year
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from paper_atlas.paths import ROOT

REG_PATH = ROOT / "venues.json"
KINDS = ("virtual", "anthology", "aaai")


def load() -> dict:
    """回傳 {key: entry}，保留註冊順序。"""
    if not REG_PATH.exists():
        return {}
    return json.loads(REG_PATH.read_text()).get("venues", {})


def save(venues: dict) -> None:
    """原子寫入，避免半寫檔讓所有管線腳本讀壞。"""
    fd, tmp = tempfile.mkstemp(dir=REG_PATH.parent, prefix=".venues.", suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump({"venues": venues}, f, ensure_ascii=False, indent=2)
    os.replace(tmp, REG_PATH)


def root_of(entry: dict) -> Path:
    return Path(os.path.expanduser(entry["root"]))


def virtual_json_url(entry: dict) -> str:
    return (f"{entry['site'].rstrip('/')}/static/virtual/data/"
            f"{entry['slug']}-{entry['year']}-orals-posters.json")


def pipeline_confs() -> dict:
    out = {}
    for k, e in load().items():
        cfg = {"site": e.get("site") or "", "year": int(e["year"]), "root": root_of(e)}
        if e.get("taxonomy"):
            cfg["taxonomy"] = list(e["taxonomy"])
        out[k] = cfg
    return out


def fetch_confs() -> dict:
    out = {}
    for k, e in load().items():
        if e["kind"] == "anthology":
            out[k] = {"kind": "anthology", "venue": e["venue"], "year": int(e["year"]),
                      "root": root_of(e)}
        elif e["kind"] == "aaai":
            out[k] = {"kind": "aaai", "volume": int(e["volume"]), "year": int(e["year"]),
                      "root": root_of(e)}
    return out


def roots() -> dict:
    return {k: root_of(e) for k, e in load().items()}


def csv_paths() -> dict:
    return {k: root_of(e) / f"{k}_papers.csv" for k, e in load().items()}


def index_confs() -> dict:
    return {k: (e["label"], root_of(e) / f"{k}_papers.csv") for k, e in load().items()}


def merge(base: dict, extra: dict) -> dict:
    """內建設定優先；註冊表只補上 base 沒有的 key(維持插入順序)。"""
    for k, v in extra.items():
        base.setdefault(k, v)
    return base
