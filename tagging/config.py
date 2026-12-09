"""端點、模型、版本與門檻。環境變數可覆寫;門檻以 thresholds.json(calibrate 產出)為準。"""
from __future__ import annotations

import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent

CHAT_API = os.environ.get("TAG_CHAT_API", "http://10.8.22.63:1234/v1")
CHAT_MODEL = os.environ.get("TAG_CHAT_MODEL", "qwen3.8-27b")
REASONING_EFFORT = os.environ.get("TAG_REASONING_EFFORT", "none")

EMB_API = os.environ.get("TAG_EMB_API", "http://10.8.22.92:1234/v1")
EMB_MODEL = os.environ.get("TAG_EMB_MODEL", "text-embedding-qwen3-embedding-0.6b")
# 向量版本:換模型或換「送進 embedding 的文字格式」都要 bump,舊向量即失效需重算
EMB_VERSION = os.environ.get("TAG_EMB_VERSION", "v1:name+definition")

EXTRACTOR_VERSION = "extract-v3"   # v3:task 分 area(應用領域)/task 兩級;v2:task 層 + 名稱/模糊 evidence
RESOLVER_VERSION = "resolve-v1"

TAG_TYPES = ("domain", "task", "concept", "entity")
TAG_STATUS = ("candidate", "accepted", "merged", "rejected")
RELATIONS = ("same", "broader", "narrower", "related", "new")
CENTRALITY = ("core", "supporting", "mentioned")

# 召回深度與送 LLM 判定的數量
RECALL_VECTOR_K = 20
RECALL_LEXICAL_K = 20
JUDGE_K = 8

THRESHOLDS_PATH = HERE / "thresholds.json"

# 未校準前的保守預設:
#   auto_same_cos = None → 不允許「只靠向量」自動合併,一律交 LLM;
#   LLM 判 same 且 confidence ≥ judge_same_conf 才直接沿用,否則進 review queue。
#   新 alias 一律進 review(不自動寫入)。
DEFAULT_THRESHOLDS = {
    "auto_same_cos": None,
    "judge_same_conf": 0.9,
    "promote_min_papers": 2,
    "promote_min_conf": 0.7,
    "promote_block_cos": 0.85,  # 轉正前若仍有比這更像的 accepted tag 未解決 → 擋下
    "extract_keep": ["core", "supporting"],
    "extract_min_conf": 0.6,
    "calibrated": False,
}


def thresholds() -> dict:
    t = dict(DEFAULT_THRESHOLDS)
    if THRESHOLDS_PATH.exists():
        t.update(json.loads(THRESHOLDS_PATH.read_text()))
    return t
