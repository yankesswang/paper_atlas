"""四層可溯源、問題導向筆記融合引擎（Paper Atlas Synthesis v2）。

架構對應知識組織四層：
  1. 來源與分面（Source & Facets）：保留深度筆記與結構化研究分面，預留 source_type（paper / youtube / blog）。
  2. 權威概念詞表（SKOS Concept Pages & Relative Index）：對齊既有概念與別名，維護 BT/NT/RT 關係與相對索引視角。
  3. 帶條件的主張（Claims & 6-Way Argument Relations）：每條主張含成立條件、證據類型與原文定位；
     跨來源關係區分 consensus / complementary / condition_diff / conflict / terminology_diff / gap。
  4. 問題導向整合（Synthesis Matrix + 推論分流 + 假說演化 + 增量更新）：產出綜合矩陣、數字核對與版本演化紀錄，
     並雙向寫入 MongoDB 與 Obsidian Markdown。

用法：
  python3 -m pipelines.knowledge.fusion_engine fuse --question "研究問題" --papers "emnlp2026:...,emnlp2026:..." [--title "..."] [--model "..."]
  python3 -m pipelines.knowledge.fusion_engine augment --topic "fusion:..." --add-papers "emnlp2026:..." [--question "..."] [--model "..."]
  python3 -m pipelines.knowledge.fusion_engine lint
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from pymongo import ASCENDING


from pipelines import cloud_llm
from pipelines.paths import ROOT
from rag.db import get_db as get_db
from tagging.llm import parse_json
from tagging.textnorm import normalize, tokens
from pipelines.knowledge.synthesis_critic import critique_fusion_output
from pipelines.knowledge.topic_snapshots import save_topic_snapshot
from pipelines.knowledge.topic_agent import _nums, note_text
from pipelines.knowledge.topic_synthesis import (
    NOTES_DIR,
    TOPIC_ROOT,
    _short,
    digest,
    escape_table_links,
    fix_links,
    resolve as resolve_note_path,
    tldr,
)
from tagging.terms import TERM_RULE  # noqa: E402  技術術語保留英文,見 tagging/terms.py

CLAIMS_CACHE_DIR = ROOT / "cache" / "fusion_claims"
FUSION_DIR = NOTES_DIR / TOPIC_ROOT / "融合"
CONCEPT_DIR = NOTES_DIR / TOPIC_ROOT / "_概念"

RELATION_KINDS = (
    "consensus",
    "complementary",
    "condition_diff",
    "conflict",
    "terminology_diff",
    "gap",
)

RELATION_LABELS = {
    "consensus": "一致共識",
    "complementary": "互補拼圖",
    "condition_diff": "條件差異",
    "conflict": "真正衝突",
    "terminology_diff": "用語差異",
    "gap": "資訊缺口",
}

EVIDENCE_TYPES = ("experiment", "ablation", "theory", "observation", "speculation")


# ───────────────────────── 環境設定與 LLM ─────────────────────────
def _load_backend_env() -> dict[str, str]:
    env_file = ROOT / "backend" / ".env"
    parsed: dict[str, str] = {}
    if not env_file.exists():
        return parsed
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        parsed[k.strip()] = v.strip().strip('"').strip("'")
    return parsed


def _cfg(key: str, default: str = "") -> str:
    if os.environ.get(key):
        return os.environ[key]
    return _load_backend_env().get(key, default)


def default_llm_endpoint() -> tuple[str, str, str, str]:
    """回傳 (api_base, model, reasoning_effort, api_token)。"""
    gcc_url = _cfg("GCC_URL")
    if gcc_url:
        api = f"{gcc_url.rstrip('/')}/v1"
    else:
        api = _cfg("LLM_API_BASE", "http://127.0.0.1:8088/v1").rstrip("/")
        if not api.endswith("/v1"):
            api = f"{api}/v1"
    model = _cfg("NOTE_CHAT_MODEL") or _cfg("CHAT_MODEL") or "qwen3.8-27b"
    effort = _cfg("REASONING_EFFORT", "off")
    token = _cfg("GCC_API_TOKEN", "")
    return api, model, effort, token


def make_llm_caller(
    model_override: str | None = None,
    api_override: str | None = None,
    token_override: str | None = None,
) -> tuple[Callable[[str, str, int], dict], str]:
    """建立回傳 JSON dict 的 LLM 呼叫函式，回傳 (caller, resolved_model_name)。"""
    api, model, effort, token = default_llm_endpoint()
    if api_override:
        api = api_override.rstrip("/")
        if not api.endswith("/v1"):
            api = f"{api}/v1"
    if model_override and model_override != "auto":
        model = model_override
    if token_override is not None:
        token = token_override

    def call_json(system: str, user: str, max_tokens: int = 3500) -> dict:
        # Qwen3 推理模型在過低 temperature 下易在 <think> 陷入重複循環，加微溫與輕量 presence_penalty
        body: dict[str, Any] = {
            "model": model,
            "temperature": 0.35,
            "presence_penalty": 0.4,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if effort:
            body["reasoning_effort"] = effort
            if effort.strip().lower() in ("off", "none") and not cloud_llm.split(model):
                body["think"] = False
        headers = {
            "Content-Type": "application/json",
            "X-GCC-Source": "paper-atlas",
            "X-GCC-Priority": _cfg("GCC_PRIORITY", "10"),
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        last_err: Exception | None = None
        prompt_user = user
        for attempt in range(4):
            body["messages"][1]["content"] = prompt_user
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            try:
                if cloud_llm.split(model):
                    payload = cloud_llm.complete(body, timeout=300)
                else:
                    req = Request(f"{api}/chat/completions", data=data, headers=headers)
                    with urlopen(req, timeout=300) as resp:
                        payload = json.load(resp)
                choice = payload["choices"][0]
                content = (choice["message"].get("content") or "").strip()
                if not content and choice.get("finish_reason") == "length":
                    body["max_tokens"] = min(int(body["max_tokens"] * 1.4), 9000)
                    raise ValueError(f"Empty content due to length limit (bumped max_tokens={body['max_tokens']})")
                parsed = parse_json(content)
                if isinstance(parsed, list):
                    parsed = next((x for x in parsed if isinstance(x, dict)), {})
                if isinstance(parsed, dict):
                    return parsed
                raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")
            except HTTPError as exc:
                msg = exc.read().decode("utf-8", errors="replace")[:300]
                last_err = RuntimeError(f"HTTP {exc.code}: {msg}")
                low_msg = msg.lower()
                ctx_err = ("context size" in low_msg) or ("context length" in low_msg) or ("上下文上限" in msg)
                if exc.code < 500 and not ctx_err:
                    raise last_err from None
                time.sleep(min(20 * (attempt + 1), 60))
            except (URLError, TimeoutError, ConnectionError) as exc:
                last_err = exc
                time.sleep(min(15 * (attempt + 1), 45))
            except ValueError as exc:
                last_err = exc
                prompt_user = (
                    user
                    + "\n\n【格式修正】前次輸出不是合法 JSON 物件。請只輸出一個合法 JSON 物件，不要加任何說明或 Markdown 圍欄。"
                )
        raise RuntimeError(f"LLM 呼叫失敗: {last_err}")

    return call_json, model


def ensure_fusion_indexes(db) -> None:
    db.claims.create_index([("source_id", ASCENDING)])
    db.claims.create_index([("paper_id", ASCENDING)])
    db.claims.create_index([("concept_ids", ASCENDING)])
    db.claims.create_index([("synthesis_ids", ASCENDING)])
    db.claims.create_index([("facets.problem", ASCENDING)])
    db.concept_pages.create_index([("slug", ASCENDING)], unique=True)
    db.concept_pages.create_index([("aliases", ASCENDING)])
    db.concept_pages.create_index([("source_ids", ASCENDING)])
    db.concept_pages.create_index([("synthesis_ids", ASCENDING)])


# ───────────────────────── 小工具 ─────────────────────────
def _now() -> datetime:
    return datetime.now(timezone.utc)


def _safe_filename(name: str, fallback: str = "untitled") -> str:
    clean = re.sub(r'[\\/:*?"<>|]+', "-", (name or "").strip()).strip(". ")
    return (clean[:60] or fallback).strip()


def _slugify(raw: str, prefix: str = "item") -> str:
    s = re.sub(r"[^a-z0-9-]+", "-", (raw or "").lower().strip())
    s = re.sub(r"-{2,}", "-", s).strip("-")
    if not s or not s[0].isalpha():
        digest_hex = hashlib.sha1((raw or prefix).encode("utf-8")).hexdigest()[:8]
        s = f"{prefix}-{s or digest_hex}"
    return s[:64].rstrip("-")


def _paper_link(paper: dict) -> str:
    stem = paper.get("stem") or paper.get("title") or paper["_id"]
    disp = _short(paper.get("title_zh") or paper.get("title") or stem)
    return f"[[{stem}|{disp}]]"


def _verify_numbers_and_quote(claim_text: str, metric: str, quote: str, full_text: str) -> bool:
    low_text = re.sub(r"\s+", " ", full_text).lower()
    if quote:
        q_norm = re.sub(r"\s+", " ", quote).strip().lower()
        if len(q_norm) >= 10 and q_norm[:36] in low_text:
            return True
    nums = _nums(f"{claim_text} {metric}")
    if nums:
        return all(n in full_text for n in nums)
    return bool(claim_text.strip())


def _load_papers_with_notes(db, paper_ids: list[str]) -> dict[str, dict]:
    docs = {
        p["_id"]: p
        for p in db.papers.find(
            {"_id": {"$in": paper_ids}},
            {"title": 1, "title_zh": 1, "venue": 1, "conf": 1, "id": 1, "type": 1, "topic": 1, "note_path": 1, "note_version": 1, "tech_tags": 1, "benchmarks": 1},
        )
    }
    out: dict[str, dict] = {}
    for pid in paper_ids:
        p = docs.get(pid)
        if not p or not p.get("note_path"):
            raise ValueError(f"論文不存在或尚未生成筆記: {pid}")
        path = resolve_note_path(p["note_path"])
        if path is None or not path.exists():
            raise ValueError(f"找不到論文筆記檔案 ({p.get('note_path')}): {pid}")
        out[pid] = {
            **p,
            "path": path,
            "stem": path.stem,
            "full_text": note_text(path),
        }
    return out


# ───────────────────────── 共用直白寫作憲法 ─────────────────────────
PLAIN_STYLE_RULES = """寫作風格要求（給沒讀過原論文的工程師看的）：
- 用台灣繁體中文口語化工程表達，一句話講清楚一件事，不要堆砌論文長句。
- 嚴格禁用空泛包裝詞：禁止「該過程涉及」「核心能力」「全鏈路」「範式轉移」「深刻轉變」「構建連貫的證據鏈」「多維度賦能」「有機結合」「顯著提升（未帶數字）」「本質上是一種」「多分辨率記憶基底」等詞彙。
- 先講做法與結果（做了什麼 → 發生什麼改變 → 有什麼代價/限制），多用具體數字與真實場景例子。"""

# ───────────────────────── Stage 1: Claims & Facets ─────────────────────────
CLAIM_EXTRACT_SYS = f"""你是幫工程師快速抓重點的研究分析師。請精讀一篇論文筆記，抽取出「帶條件的主張（Claims）」、「研究分面（Facets）」與「核心概念候選」。
{PLAIN_STYLE_RULES}

規則：
1. 只能根據筆記內容，不得編造不存在的實驗結果或數字。
2. claims 抽取 3–5 條最有比較價值的主張：
   - claim: 一句白話直說「做了什麼做法 → 在什麼條件下產生什麼結果（帶具體數字或變化）」（繁體中文）
   - conditions: {{"model": "使用的模型/規模或(未明說)", "dataset": "基準或資料集", "task": "任務場景", "budget_or_setting": "關鍵限制/預算/超參設定"}}
   - evidence_type: 必須是 "experiment"（實證對比）| "ablation"（消融）| "theory"（理論推導）| "observation"（現象觀察）| "speculation"（作者推測）之一
   - metric_or_number: 關鍵指標與數字（逐字抄自筆記，無數字則寫空字串）
   - location: {{"section": "出現在筆記哪一章節(如 四、實驗結果)", "quote": "筆記中可核對的短句片段(15–50 字)"}}
3. facets:
   - problem: 這篇處理的核心問題（繁中 4–16 字，白話直說）
   - method_family: 方法家族（繁中 4–16 字，不用花俏命名）
   - task: 主要任務類型（繁中或英文 4–20 字）
   - models: ["出現的主要模型名"]
   - benchmarks: ["出現的基準資料集"]
4. concepts 抽取 2–3 個**跨論文可重複使用、一眼看懂的中層技術概念**：
   - 嚴格禁止把單篇論文自創的系統名、單篇專用評測設計或生造術語當概念名（禁止如「代理控制的漸進式揭露」「結構化證據充分性反思」「配對任務評估」「雙軌結果驗證」「動態模擬用戶注入」）。
   - 應該用通用好懂的中層概念，例如：「分層記憶檢索」「記憶寫入過濾」「記憶整理與壓縮」「事實與觀點分離」「證據利用（找到卻不會用）」「圖譜結構化記憶」「長期對話記憶」「提示注入防禦」「代理中止決策」。
   - 把這篇論文獨有的具體做法或評測技巧寫在 `angle`，不要塞進 `canonical_zh`！
   - canonical_zh: 繁體中文好懂概念名（4–12 字）
   - canonical_en: 英文對應標準名稱
   - aliases: ["常見別名、縮寫或該論文使用的說法"]
   - scope_note: 「包含：...；不包含：...」格式的一句話
   - angle: 這篇論文具體怎麼做這個概念（用直白動作寫，如「用 L0–L3 由粗到細分層讀取，先看目錄再翻原文來省 token」）
   - location: 主要討論章節（如「二、核心演算法直覺」）

只輸出合法 JSON：
{{"claims":[...],"facets":{{...}},"concepts":[...]}}"""
CLAIM_EXTRACT_SYS += TERM_RULE


def extract_paper_claims(
    db,
    pid: str,
    paper_meta: dict,
    note_path: Path,
    llm_fn: Callable[[str, str, int], dict],
    force: bool = False,
) -> dict:
    """從單篇論文筆記抽取結構化主張、分面與概念候選，快取至 cache/fusion_claims 並寫入 db.claims。"""
    CLAIMS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CLAIMS_CACHE_DIR / (re.sub(r"[^\w.-]", "_", pid) + ".json")

    raw_text = paper_meta.get("full_text") or note_text(note_path)
    text_hash = hashlib.sha1(raw_text.encode("utf-8")).hexdigest()[:16]
    extracted: dict | None = None

    if cache_file.exists() and not force:
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if cached.get("text_hash") == text_hash and cached.get("claims"):
                extracted = cached
        except Exception:  # noqa: BLE001
            extracted = None

    if extracted is None:
        user_prompt = (
            f"論文標題：{paper_meta.get('title', '')}\n"
            f"中文標題：{paper_meta.get('title_zh', '')}\n"
            f"會議：{paper_meta.get('venue', '')}\n\n"
            f"=== 筆記正文 ===\n{raw_text[:8000]}"
        )
        res = llm_fn(CLAIM_EXTRACT_SYS, user_prompt, 3200)
        claims_in = res.get("claims") if isinstance(res.get("claims"), list) else []
        facets_in = res.get("facets") if isinstance(res.get("facets"), dict) else {}
        concepts_in = res.get("concepts") if isinstance(res.get("concepts"), list) else []

        clean_claims = []
        for idx, c in enumerate(claims_in[:5]):
            if not isinstance(c, dict) or not str(c.get("claim", "")).strip():
                continue
            cond = c.get("conditions") if isinstance(c.get("conditions"), dict) else {}
            loc = c.get("location") if isinstance(c.get("location"), dict) else {}
            ev_type = str(c.get("evidence_type") or "observation").strip().lower()
            if ev_type not in EVIDENCE_TYPES:
                ev_type = "observation"
            claim_str = str(c.get("claim", "")).strip()
            metric_str = str(c.get("metric_or_number") or "").strip()
            quote_str = str(loc.get("quote") or "").strip()
            verified = _verify_numbers_and_quote(claim_str, metric_str, quote_str, raw_text)
            clean_claims.append({
                "index": idx,
                "claim": claim_str,
                "conditions": {
                    "model": str(cond.get("model") or "未指定").strip(),
                    "dataset": str(cond.get("dataset") or "未指定").strip(),
                    "task": str(cond.get("task") or "未指定").strip(),
                    "budget_or_setting": str(cond.get("budget_or_setting") or "").strip(),
                },
                "evidence_type": ev_type,
                "metric_or_number": metric_str,
                "location": {
                    "section": str(loc.get("section") or "全文").strip(),
                    "quote": quote_str[:240],
                },
                "verified": verified,
            })

        if not clean_claims:
            d = digest(note_path)
            fallback_claim = re.sub(r"\s+", " ", tldr(note_path))[:260] or paper_meta.get("title", pid)
            clean_claims.append({
                "index": 0,
                "claim": fallback_claim,
                "conditions": {"model": "見原文", "dataset": "見原文", "task": paper_meta.get("topic", ""), "budget_or_setting": ""},
                "evidence_type": "experiment",
                "metric_or_number": "",
                "location": {"section": "TL;DR", "quote": " ".join(d.get("problem") or [])[:200]},
                "verified": True,
            })

        clean_facets = {
            "problem": str(facets_in.get("problem") or paper_meta.get("topic") or "").strip(),
            "method_family": str(facets_in.get("method_family") or "").strip(),
            "task": str(facets_in.get("task") or paper_meta.get("topic") or "").strip(),
            "models": [str(x).strip() for x in (facets_in.get("models") or []) if str(x).strip()][:8],
            "benchmarks": [str(x).strip() for x in (facets_in.get("benchmarks") or paper_meta.get("benchmarks") or []) if str(x).strip()][:8],
        }

        clean_concepts = []
        for c in concepts_in[:4]:
            if not isinstance(c, dict):
                continue
            zh = str(c.get("canonical_zh") or "").strip()
            en = str(c.get("canonical_en") or "").strip()
            if not (zh or en):
                continue
            aliases = [str(a).strip() for a in (c.get("aliases") or []) if str(a).strip()]
            clean_concepts.append({
                "canonical_zh": zh or en,
                "canonical_en": en or zh,
                "aliases": list(dict.fromkeys([x for x in [zh, en, *aliases] if x])),
                "scope_note": str(c.get("scope_note") or "").strip(),
                "angle": str(c.get("angle") or clean_facets["problem"] or "核心方法").strip(),
                "location": str(c.get("location") or "二、核心演算法直覺").strip(),
            })

        extracted = {
            "paper_id": pid,
            "text_hash": text_hash,
            "claims": clean_claims,
            "facets": clean_facets,
            "concepts": clean_concepts,
            "extracted_at": _now().isoformat(),
        }
        cache_file.write_text(json.dumps(extracted, ensure_ascii=False, indent=1), encoding="utf-8")

    # Upsert 進 MongoDB claims collection
    now = _now()
    active_ids: list[str] = []
    for c in extracted["claims"]:
        cid = f"paper:{pid}|c{c['index']}"
        active_ids.append(cid)
        existing = db.claims.find_one({"_id": cid}, {"concept_ids": 1, "synthesis_ids": 1}) or {}
        db.claims.replace_one(
            {"_id": cid},
            {
                "_id": cid,
                "source_type": "paper",
                "source_id": pid,
                "paper_id": pid,
                "source_title": paper_meta.get("title_zh") or paper_meta.get("title") or pid,
                "claim": c["claim"],
                "conditions": c["conditions"],
                "evidence_type": c["evidence_type"],
                "metric_or_number": c["metric_or_number"],
                "location": c["location"],
                "facets": extracted["facets"],
                "verified": bool(c.get("verified", True)),
                "concept_ids": existing.get("concept_ids", []),
                "synthesis_ids": existing.get("synthesis_ids", []),
                "updated_at": now,
            },
            upsert=True,
        )
    db.claims.delete_many({"paper_id": pid, "_id": {"$nin": active_ids}})
    return extracted


# ───────────────────────── Stage 2: SKOS 概念對齊與概念頁 ─────────────────────────
CONCEPT_RECONCILE_SYS = f"""你是把艱澀論文術語翻譯成直白知識詞表的編輯（兼 SKOS 權威控制專家）。
給你一個「新概念候選」與一組「既有權威概念頁」清單（可能為空），以及相關來源的使用角度。
{PLAIN_STYLE_RULES}

任務：
1. 判斷新概念與既有概念的 SKOS 關係（避免為每篇論文各造孤立名詞）：
   - "same"：本質上是同一概念或只是某篇論文針對既有概念的具體做法（例如既有「分層記憶檢索」，新候選是「L0-L3 漸進揭露」），優先選 "same" 合併並填 target_slug，把具體做法留在相對索引。
   - "narrower"：新概念是既有某概念的明確下位子類（填 target_slug 與 broader_slugs）
   - "broader"：新概念是既有某概念的上位大類（填 target_slug 與 narrower_slugs）
   - "related"：不同但互相影響的概念（填入 related_slugs）
   - "new"：確實沒有可歸屬既有概念的全新中層通用概念（概念名必須直白通用，禁止照抄單篇自創系統名）
2. 產出「3 秒就能看懂」的結構化說明（全部用繁體中文）：
   - slug: 英文 kebab-case（若 relation="same" 則填 target_slug）
   - canonical_zh: 直白好懂的中層概念名（例：「分層記憶檢索」「證據利用」）；canonical_en 與 aliases（收錄別名/論文術語）
   - plain_summary: **一句大白話（≤35 字）**，讓沒看過論文的人 3 秒懂這是什麼（例：「不要把整份歷史一次塞給模型，改先看目錄、需要再翻原文」）。
   - why_it_matters: **一句話講痛點（≤50 字）**，說明不處理這件事會出什麼問題（例：「全塞進視窗太貴太慢、又容易被無關記憶干擾答錯」）。
   - concrete_example: **1–2 句具體生活或工程例子（≤80 字）**，實際演一遍（例：「像查百科全書先看目錄再翻內文；模型先讀日期摘要，確認是找旅遊紀錄才展開完整對話」）。
   - scope_note: 強制寫成「包含：...；不包含：...」格式的一句話（讓邊界一目了然）。
   - definition: 1–2 句直白核心定義（禁止論文腔、禁止重複 plain_summary 的空話）。
   - mechanism: 用 \\n 分隔的 2–3 條短步驟，每條格式「動作名：白話說明（≤40 字）」。
   - failure_modes: ["什麼情況下會出錯或失效，直接講後果（1–3 條）"]
   - open_questions: ["目前還沒解決的具體工程或研究疑問（1–3 條）"]
   - broader_slugs / narrower_slugs / related_slugs: 只能使用既有概念清單中出現的 slug（或空陣列）

只輸出合法 JSON。"""
CONCEPT_RECONCILE_SYS += TERM_RULE


def render_concept_md(
    doc: dict,
    paper_metas: dict[str, dict] | None = None,
    synth_titles: dict[str, str] | None = None,
    concept_names: dict[str, str] | None = None,
) -> str:
    """將 concept_pages 文件渲染為直白易讀、符合權威控制與相對索引的 Obsidian Markdown。"""
    paper_metas = paper_metas or {}
    synth_titles = synth_titles or {}
    concept_names = concept_names or {}
    zh = doc.get("canonical_zh") or doc.get("slug")
    en = doc.get("canonical_en") or ""
    aliases = doc.get("aliases") or []
    bt = doc.get("broader_slugs") or []
    nt = doc.get("narrower_slugs") or []
    rt = doc.get("related_slugs") or []
    rel_idx = doc.get("relative_index") or []

    def _concept_link(cslug: str) -> str:
        czh = concept_names.get(cslug)
        if not czh:
            return f"[[{cslug}]]"
        fname = _safe_filename(czh, cslug)
        return f"[[{fname}]]" if fname == czh else f"[[{fname}|{czh}]]"

    lines = [
        "---",
        f'title: "{zh}"',
        f'slug: "{doc["slug"]}"',
        f'canonical_en: "{en}"',
        "type: concept-authority",
        f"revision: {doc.get('revision', 1)}",
        f"updated: {_now():%Y-%m-%d}",
        "aliases:",
        *[f'  - "{a.replace(chr(34), "")}"' for a in aliases[:12]],
        "tags:",
        "  - 權威概念",
        "  - 相對索引",
        "---",
        f"# {zh}" + (f" ({en})" if en and en.lower() != zh.lower() else ""),
        "",
    ]
    if doc.get("plain_summary"):
        lines.append(f"> **一句白話**：{doc['plain_summary']}")
    if doc.get("why_it_matters"):
        lines.append(f"> **解決什麼痛點**：{doc['why_it_matters']}")
    if doc.get("concrete_example"):
        lines.append(f"> **舉個例子**：{doc['concrete_example']}")
    if aliases:
        lines.append(f"> **別名（見）**：{' · '.join(aliases)}")
    if doc.get("scope_note"):
        lines.append(f"> **範圍界定**：{doc['scope_note']}")
    lines.append("")

    if doc.get("definition"):
        lines += ["## 定義與機制", "", doc["definition"]]
        if doc.get("mechanism"):
            lines += ["", doc["mechanism"]]
        lines.append("")

    if bt or nt or rt:
        lines += ["## SKOS 概念關係（另見）", ""]
        if bt:
            lines.append("- **上位詞（BT）**：" + "、".join(_concept_link(s) for s in bt))
        if nt:
            lines.append("- **下位詞（NT）**：" + "、".join(_concept_link(s) for s in nt))
        if rt:
            lines.append("- **相關詞（RT）**：" + "、".join(_concept_link(s) for s in rt))
        lines.append("")

    if rel_idx:
        lines += [
            "## 相對索引（跨領域查找角度）",
            "",
            "| 查找角度 | 領域 / 問題脈絡 | 來源與定位 | 重點摘要 |",
            "| :--- | :--- | :--- | :--- |",
        ]
        for entry in rel_idx:
            sid = entry.get("source_id", "")
            pm = paper_metas.get(sid) or {}
            stem = pm.get("stem") or entry.get("source_stem") or sid
            disp = _short(pm.get("title_zh") or pm.get("title") or entry.get("source_title") or sid)
            link_cell = f"[[{stem}\\|{disp}]]" if stem else disp
            loc = entry.get("location") or ""
            src_cell = f"{link_cell}（{loc}）" if loc else link_cell
            angle = str(entry.get("angle") or "").replace("|", "/")
            dpath = str(entry.get("domain_path") or "").replace("|", "/")
            note = str(entry.get("note") or "").replace("|", "/")
            lines.append(f"| {angle} | {dpath} | {src_cell} | {note} |")
        lines.append("")

    if doc.get("failure_modes"):
        lines += ["## 常見限制與失敗條件", ""]
        for fm in doc["failure_modes"]:
            lines.append(f"- {fm}")
        lines.append("")

    if doc.get("open_questions"):
        lines += ["## 尚待回答的問題", ""]
        for oq in doc["open_questions"]:
            lines.append(f"- {oq}")
        lines.append("")

    if doc.get("synthesis_ids"):
        lines += ["## 引用此概念的整合筆記", ""]
        for tid in doc["synthesis_ids"]:
            label = synth_titles.get(tid) or tid.removeprefix("fusion:")
            lines.append(f"- [[{label}]]")
        lines.append("")

    if doc.get("user_notes"):
        lines += ["## 個人批註", ""]
        for un in doc["user_notes"]:
            lines.append(f"- `{un.get('created_at', '')[:10]}` {un.get('text', '')}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def save_concept_markdown(db, doc: dict, paper_metas: dict[str, dict] | None = None) -> str:
    CONCEPT_DIR.mkdir(parents=True, exist_ok=True)
    synth_titles = {
        t["_id"]: t.get("name", "")
        for t in db.topics.find({"_id": {"$in": doc.get("synthesis_ids") or []}}, {"name": 1})
    }
    linked_slugs = list(dict.fromkeys([
        *(doc.get("broader_slugs") or []),
        *(doc.get("narrower_slugs") or []),
        *(doc.get("related_slugs") or []),
    ]))
    concept_names = {
        c["slug"]: c.get("canonical_zh") or c["slug"]
        for c in db.concept_pages.find({"slug": {"$in": linked_slugs}}, {"slug": 1, "canonical_zh": 1})
    }
    if paper_metas is None:
        sids = [e.get("source_id") for e in (doc.get("relative_index") or []) if e.get("source_id")]
        paper_metas = {}
        for p in db.papers.find({"_id": {"$in": sids}}, {"title": 1, "title_zh": 1, "note_path": 1}):
            path = resolve_note_path(p.get("note_path", "")) if p.get("note_path") else None
            paper_metas[p["_id"]] = {**p, "stem": path.stem if path else p["_id"]}

    md = render_concept_md(doc, paper_metas, synth_titles, concept_names)
    fname = f"{_safe_filename(doc.get('canonical_zh') or doc['slug'], doc['slug'])}.md"
    rel_path = f"{TOPIC_ROOT}/_概念/{fname}"
    out_path = NOTES_DIR / rel_path
    out_path.write_text(md, encoding="utf-8")
    db.concept_pages.update_one({"_id": doc["_id"]}, {"$set": {"note_path": rel_path, "md": md}})
    return rel_path


def _sync_skos_neighbors(db, doc: dict) -> list[dict]:
    """雙向維護 BT / NT / RT 邊並更新受影響鄰居的 Markdown。"""
    slug = doc["slug"]
    updated_neighbors: list[dict] = []

    def add_link(target_slug: str, field: str) -> None:
        if not target_slug or target_slug == slug:
            return
        nb = db.concept_pages.find_one({"slug": target_slug})
        if not nb:
            return
        cur = list(nb.get(field) or [])
        if slug not in cur:
            cur.append(slug)
            db.concept_pages.update_one(
                {"_id": nb["_id"]},
                {"$set": {field: cur, "updated_at": _now()}},
            )
            nb[field] = cur
            updated_neighbors.append(nb)

    for b in doc.get("broader_slugs") or []:
        add_link(b, "narrower_slugs")
    for n in doc.get("narrower_slugs") or []:
        add_link(n, "broader_slugs")
    for r in doc.get("related_slugs") or []:
        add_link(r, "related_slugs")
    return updated_neighbors


def _merge_occurrences(rel_idx: list[dict], occurrences: list[dict]) -> list[dict]:
    """把本次抽取的出處併入相對索引。

    同一篇論文重新抽取後，舊抽取留下的條目已過期（說法改寫但意思相同），整批換成新的；
    同一次抽取裡不同角度的條目則保留。
    """
    fresh = {o["source_id"]: o.get("extracted_at") for o in occurrences}
    out = [r for r in rel_idx if r.get("source_id") not in fresh or r.get("extracted_at") == fresh[r["source_id"]]]
    seen = {(r.get("source_id"), r.get("angle")) for r in out}
    for occ in occurrences:
        key = (occ["source_id"], occ["angle"])
        if key not in seen:
            out.append(occ)
            seen.add(key)
    return out


def _merge_into_page(
    db,
    page: dict,
    cand: dict,
    fusion_id: str,
    paper_metas: dict[str, dict],
    judged: dict | None = None,
) -> None:
    """把概念候選併入既有概念頁。只有來源論文增加時才升版本。judged 是 LLM 判定 same 時的輸出。"""
    def _texts(key: str) -> list[str]:
        return [str(x).strip() for x in ((judged or {}).get(key) or []) if str(x).strip()]

    old_sources = list(page.get("source_ids") or [])
    source_ids = list(dict.fromkeys([*old_sources, *(o["source_id"] for o in cand["occurrences"])]))
    updates: dict[str, Any] = {
        "aliases": list(dict.fromkeys([
            *(page.get("aliases") or []), cand["canonical_zh"], cand["canonical_en"], *cand["aliases"], *_texts("aliases"),
        ])),
        "relative_index": _merge_occurrences(list(page.get("relative_index") or []), cand["occurrences"]),
        "source_ids": source_ids,
        "synthesis_ids": list(dict.fromkeys([*(page.get("synthesis_ids") or []), fusion_id])),
        "revision": int(page.get("revision") or 1) + (len(source_ids) > len(old_sources)),
        "updated_at": _now(),
    }
    if judged is not None:
        for k in ("failure_modes", "open_questions"):
            updates[k] = list(dict.fromkeys([*(page.get(k) or []), *_texts(k)]))[:6]
        for k in ("plain_summary", "why_it_matters", "concrete_example"):
            val = str(judged.get(k) or "").strip()
            if val and not page.get(k):
                updates[k] = val
    db.concept_pages.update_one({"_id": page["_id"]}, {"$set": updates})
    page.update(updates)
    save_concept_markdown(db, page, paper_metas)


def _with_previous_concepts(db, prev_doc: dict, concepts: list[dict]) -> list[dict]:
    """增量更新時保留融合頁原有的概念：每次只會重新對齊排名前幾個候選，沒排進去的不代表已經無關。

    概念頁的 synthesis_ids 也算數，之前更新時漏掉的概念會在這裡補回來。
    """
    prev_slugs = list(prev_doc.get("concept_slugs") or [])
    pages = {
        c["slug"]: c
        for c in db.concept_pages.find({"$or": [{"slug": {"$in": prev_slugs}}, {"synthesis_ids": prev_doc["_id"]}]}).sort("_id", 1)
    }
    pages.update({c["slug"]: c for c in concepts})
    order = dict.fromkeys([*prev_slugs, *(c["slug"] for c in concepts), *pages])
    return [pages[s] for s in order if s in pages]


def _char_bigrams(text: str) -> set[str]:
    clean = re.sub(r"\s+", "", (text or "").lower())
    return {clean[i : i + 2] for i in range(max(0, len(clean) - 1))} if len(clean) >= 2 else ({clean} if clean else set())


def _concept_text(item: dict) -> str:
    aliases = item.get("aliases") or []
    return " ".join(
        x for x in (item.get("canonical_zh"), item.get("canonical_en"), *list(aliases)[:6], item.get("scope_note")) if x
    )


def _embed_texts_safe(texts: list[str]) -> list[list[float]] | None:
    """可選語意向量化：本機 embedding 服務不可用或測試環境無服務時靜默降級回傳 None。"""
    if not texts:
        return None
    try:
        from tagging.llm import embed
        vecs = embed(texts)
        if vecs is not None and len(vecs) == len(texts):
            return [list(map(float, v)) for v in vecs]
    except Exception:  # noqa: BLE001
        return None
    return None


def _cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na > 1e-9 and nb > 1e-9 else 0.0


def _recall_existing_concepts(
    cand: dict,
    existing_pages: list[dict],
    emb_cache: dict[str, list[float] | None],
    top_k: int = 8,
) -> list[dict]:
    """混合召回既有概念頁：Embedding 語意相似度 ∪ 詞元/中文 2-gram 重疊（避免換個說法就重複造頁）。"""
    if not existing_pages:
        return []
    cand_txt = _concept_text(cand)
    c_toks = set(tokens(cand_txt))
    c_bigrams = _char_bigrams(f"{cand.get('canonical_zh', '')}{cand.get('canonical_en', '')}")

    # 嘗試批次補齊尚未快取的向量（只請求一次；失敗則在本次呼叫記為不可用，避免重複超時）
    if "__emb_disabled__" not in emb_cache:
        need_keys: list[str] = []
        need_texts: list[str] = []
        cand_key = f"cand:{normalize(cand_txt)[:80]}"
        if cand_key not in emb_cache:
            need_keys.append(cand_key)
            need_texts.append(cand_txt)
        for p in existing_pages:
            pk = f"page:{p['slug']}"
            if pk not in emb_cache:
                need_keys.append(pk)
                need_texts.append(_concept_text(p))
        if need_texts:
            vecs = _embed_texts_safe(need_texts)
            if vecs is None:
                emb_cache["__emb_disabled__"] = None
            else:
                for k, v in zip(need_keys, vecs):
                    emb_cache[k] = v

    cand_vec = emb_cache.get(f"cand:{normalize(cand_txt)[:80]}")
    scored: list[tuple[float, dict]] = []
    for p in existing_pages:
        p_txt = _concept_text(p)
        p_toks = set(tokens(p_txt))
        p_bigrams = _char_bigrams(f"{p.get('canonical_zh', '')}{p.get('canonical_en', '')}")
        tok_j = len(c_toks & p_toks) / max(len(c_toks | p_toks), 1)
        bg_j = len(c_bigrams & p_bigrams) / max(len(c_bigrams | p_bigrams), 1)
        lex_score = 0.65 * tok_j + 0.35 * bg_j
        p_vec = emb_cache.get(f"page:{p['slug']}")
        sem_score = _cosine_sim(cand_vec, p_vec) if (cand_vec and p_vec) else 0.0
        score = 0.6 * sem_score + 0.4 * lex_score if (cand_vec and p_vec) else lex_score
        scored.append((score, p))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [p for _, p in scored[:top_k]]


def reconcile_concepts(
    db,
    question: str,
    extracted_by_pid: dict[str, dict],
    paper_metas: dict[str, dict],
    fusion_id: str,
    llm_fn: Callable[[str, str, int], dict],
) -> list[dict]:
    """把各篇抽出的概念候選對齊既有概念詞表，維護 SKOS 與相對索引，回傳本次關聯的 concept_pages 清單。"""
    ensure_fusion_indexes(db)
    existing_pages = list(db.concept_pages.find({}))
    by_slug = {p["slug"]: p for p in existing_pages}
    alias_to_slug: dict[str, str] = {}
    for p in existing_pages:
        for nm in [p.get("canonical_zh"), p.get("canonical_en"), p.get("slug"), *(p.get("aliases") or [])]:
            if nm:
                alias_to_slug[normalize(nm)] = p["slug"]

    domain_tags = [
        t.get("canonical_zh") or t.get("canonical_en")
        for t in db.tags.find({"type": {"$in": ["domain", "concept"]}}, {"canonical_zh": 1, "canonical_en": 1}).limit(60)
    ]
    domain_tags = [x for x in domain_tags if x]

    # 彙整候選概念：依出現論文數與和問題的字詞重疊排序，選 3–6 個核心概念
    q_toks = set(tokens(question))
    grouped: dict[str, dict] = {}
    for pid, ext in extracted_by_pid.items():
        facets = ext.get("facets") or {}
        dpath = " / ".join(x for x in (facets.get("problem"), facets.get("method_family")) if x)
        for c in ext.get("concepts") or []:
            key = normalize(c.get("canonical_en") or c.get("canonical_zh") or "")
            if not key:
                continue
            grp = grouped.setdefault(
                key,
                {
                    "canonical_zh": c["canonical_zh"],
                    "canonical_en": c["canonical_en"],
                    "aliases": set(),
                    "scope_notes": [],
                    "occurrences": [],
                },
            )
            grp["aliases"].update(c.get("aliases") or [])
            if c.get("scope_note"):
                grp["scope_notes"].append(c["scope_note"])
            grp["occurrences"].append({
                "source_type": "paper",
                "source_id": pid,
                "source_title": paper_metas[pid].get("title_zh") or paper_metas[pid].get("title") or pid,
                "source_stem": paper_metas[pid]["stem"],
                "angle": c.get("angle") or "核心方法",
                "domain_path": dpath or paper_metas[pid].get("topic") or "研究論文",
                "location": c.get("location") or "全文",
                "note": c.get("scope_note") or (ext["claims"][0]["claim"] if ext.get("claims") else ""),
                "extracted_at": ext.get("extracted_at"),
            })

    def cand_score(item: dict) -> tuple[int, int]:
        n_src = len({o["source_id"] for o in item["occurrences"]})
        c_toks = set(tokens(f"{item['canonical_zh']} {item['canonical_en']} {' '.join(item['aliases'])}"))
        return (n_src, len(q_toks & c_toks))

    ranked = sorted(grouped.values(), key=cand_score, reverse=True)[:6]
    if not ranked and grouped:
        ranked = list(grouped.values())[:3]

    touched_slugs: list[str] = []
    source_to_concepts: dict[str, list[str]] = {pid: [] for pid in extracted_by_pid}
    emb_cache: dict[str, list[float] | None] = {}

    for cand in ranked:
        cand_keys = {normalize(x) for x in [cand["canonical_zh"], cand["canonical_en"], *cand["aliases"]] if x}
        exact_slug = next((alias_to_slug[k] for k in cand_keys if k in alias_to_slug), None)

        if exact_slug and exact_slug in by_slug:
            _merge_into_page(db, by_slug[exact_slug], cand, fusion_id, paper_metas)
            for occ in cand["occurrences"]:
                source_to_concepts[occ["source_id"]].append(exact_slug)
            touched_slugs.append(exact_slug)
            continue

        # 混合召回既有概念（Embedding 語意相似度 ∪ 詞元/中文 bigram 重疊）送 LLM 進行 SKOS 判定
        scored_existing = _recall_existing_concepts(cand, existing_pages, emb_cache, top_k=8)
        existing_brief = [
            {
                "slug": p["slug"],
                "canonical_zh": p.get("canonical_zh", ""),
                "canonical_en": p.get("canonical_en", ""),
                "aliases": (p.get("aliases") or [])[:5],
                "scope_note": p.get("scope_note", ""),
            }
            for p in scored_existing
        ]
        user_payload = {
            "research_question": question,
            "candidate": {
                "canonical_zh": cand["canonical_zh"],
                "canonical_en": cand["canonical_en"],
                "aliases": sorted(cand["aliases"])[:8],
                "scope_notes": cand["scope_notes"][:3],
                "angles": [f"{o['angle']} ({o['note'][:80]})" for o in cand["occurrences"][:4]],
            },
            "existing_concepts": existing_brief,
            "existing_domains": domain_tags[:20],
        }
        res = llm_fn(CONCEPT_RECONCILE_SYS, json.dumps(user_payload, ensure_ascii=False), 1600)
        rel = str(res.get("relation") or "new").lower()
        target_slug = str(res.get("target_slug") or "").strip()

        if rel == "same" and target_slug in by_slug:
            _merge_into_page(db, by_slug[target_slug], cand, fusion_id, paper_metas, judged=res)
            for occ in cand["occurrences"]:
                source_to_concepts[occ["source_id"]].append(target_slug)
            touched_slugs.append(target_slug)
            continue

        # 新建概念頁
        base_slug = _slugify(str(res.get("slug") or cand["canonical_en"] or cand["canonical_zh"]), prefix="concept")
        slug = base_slug
        n_idx = 2
        while slug in by_slug:
            slug = f"{base_slug}-{n_idx}"
            n_idx += 1

        broader = [s for s in (res.get("broader_slugs") or []) if s in by_slug and s != slug]
        narrower = [s for s in (res.get("narrower_slugs") or []) if s in by_slug and s != slug]
        related = [s for s in (res.get("related_slugs") or []) if s in by_slug and s != slug]
        if rel == "narrower" and target_slug in by_slug and target_slug not in broader:
            broader.append(target_slug)
        elif rel == "broader" and target_slug in by_slug and target_slug not in narrower:
            narrower.append(target_slug)
        elif rel == "related" and target_slug in by_slug and target_slug not in related:
            related.append(target_slug)

        zh = str(res.get("canonical_zh") or cand["canonical_zh"]).strip()
        en = str(res.get("canonical_en") or cand["canonical_en"]).strip()
        aliases = list(dict.fromkeys([
            x for x in [zh, en, cand["canonical_zh"], cand["canonical_en"], *cand["aliases"], *(res.get("aliases") or [])]
            if isinstance(x, str) and x.strip()
        ]))
        src_ids = list(dict.fromkeys(o["source_id"] for o in cand["occurrences"]))
        for sid in src_ids:
            source_to_concepts[sid].append(slug)

        raw_mech = res.get("mechanism")
        if isinstance(raw_mech, list):
            mech_str = "\n".join(str(x).strip() for x in raw_mech if str(x).strip())
        else:
            mech_str = str(raw_mech or "").strip()
        mech_str = re.sub(r"[（(]≤\d+\s*字[）)]", "", mech_str).strip()

        now = _now()
        new_doc = {
            "_id": f"concept:{slug}",
            "slug": slug,
            "canonical_zh": zh,
            "canonical_en": en,
            "aliases": aliases,
            "plain_summary": str(res.get("plain_summary") or "").strip(),
            "why_it_matters": str(res.get("why_it_matters") or "").strip(),
            "concrete_example": str(res.get("concrete_example") or "").strip(),
            "scope_note": str(res.get("scope_note") or (cand["scope_notes"][0] if cand["scope_notes"] else "")).strip(),
            "definition": str(res.get("definition") or "").strip(),
            "mechanism": mech_str,
            "broader_slugs": broader,
            "narrower_slugs": narrower,
            "related_slugs": related,
            "domain_tags": [str(x).strip() for x in (res.get("domain_tags") or []) if str(x).strip()][:4],
            "relative_index": cand["occurrences"],
            "failure_modes": [str(x).strip() for x in (res.get("failure_modes") or []) if str(x).strip()][:5],
            "open_questions": [str(x).strip() for x in (res.get("open_questions") or []) if str(x).strip()][:5],
            "source_ids": src_ids,
            "synthesis_ids": [fusion_id],
            "user_notes": [],
            "revision": 1,
            "created_at": now,
            "updated_at": now,
        }
        db.concept_pages.replace_one({"_id": new_doc["_id"]}, new_doc, upsert=True)
        by_slug[slug] = new_doc
        existing_pages.append(new_doc)
        for nm in aliases:
            alias_to_slug[normalize(nm)] = slug
        save_concept_markdown(db, new_doc, paper_metas)
        for nb in _sync_skos_neighbors(db, new_doc):
            save_concept_markdown(db, nb)
        touched_slugs.append(slug)

    # 回填 concept_ids 至 db.claims
    for pid, cslugs in source_to_concepts.items():
        if not cslugs:
            continue
        uniq_c = list(dict.fromkeys(cslugs))
        for cl in db.claims.find({"paper_id": pid}, {"concept_ids": 1, "synthesis_ids": 1}):
            merged_c = list(dict.fromkeys([*(cl.get("concept_ids") or []), *uniq_c]))
            merged_s = list(dict.fromkeys([*(cl.get("synthesis_ids") or []), fusion_id]))
            db.claims.update_one({"_id": cl["_id"]}, {"$set": {"concept_ids": merged_c, "synthesis_ids": merged_s}})

    uniq_touched = list(dict.fromkeys(touched_slugs))
    fresh_by_slug = {
        c["slug"]: c for c in db.concept_pages.find({"slug": {"$in": uniq_touched}})
    }
    return [fresh_by_slug[s] for s in uniq_touched if s in fresh_by_slug]


# ───────────────────────── Stage 3: Synthesis Matrix (3a) & 6-Way Relations (3b) ─────────────────────────
MATRIX_ONLY_SYS = f"""你是幫工程師寫架構對照表的主題閱讀（Syntopical Reading）分析師。
給你一個「研究問題」、多篇論文的結構化「帶條件主張（Claims）」與「分面（Facets）」。
{PLAIN_STYLE_RULES}

本步驟只建立「標題」與「綜合矩陣（Synthesis Matrix）」（直接精簡輸出 JSON，不要在思考中逐一草擬長文）：
1. title: 直白好懂、有觀點的繁體中文標題（約 12–24 字，例：「長對話 Agent 記憶：何時該存、怎麼查、為什麼還是答錯」）
2. slug: 簡短英文 kebab-case slug（例如 agent-memory-write-retrieve-use-tradeoffs）
3. dimensions: 4–5 個橫向對齊所有論文的比較維度，每項 {{"key": "英文snake_case", "label": "繁中欄位名", "description": "比較什麼"}}。
   預設涵蓋：解決痛點(bottleneck)、核心做法(mechanism)、適用條件(conditions)、實測表現(evidence)、代價與缺口(limits)。
4. matrix_rows: 每篇輸入論文一列，格式：
   {{"source_id": "原樣 source_id", "cells": {{"dim_key": "動詞開頭短句，帶關鍵數字，簡潔易掃讀"}}, "location_hint": "關鍵章節"}}

嚴格規則：source_id 原樣取自輸入，不得捏造數字或來源。只輸出合法 JSON。"""
MATRIX_ONLY_SYS += TERM_RULE

RELATIONS_ONLY_SYS = f"""你是幫工程師拆解跨論文論證的主題閱讀（Syntopical Reading）分析師。
給你一個「研究問題」、已整理好的「綜合矩陣」、各篇關鍵主張與既有關係提示。
{PLAIN_STYLE_RULES}

本步驟只建立 4–6 條**跨來源**論證關係（每條 `source_ids` 須含 **≥2 篇不同論文**，禁止把單篇內部對照或消融寫成 conflict/condition_diff！）：
- "consensus": 條件可比下，多篇得出一致結論
- "complementary": 多篇各自處理不同環節，拼成完整解
- "condition_diff": 多篇表面矛盾，實因模型/資料集/預算設定不同
- "conflict": 多篇在同任務、同指標、可比條件下得出真正不相容的主張
- "terminology_diff": 多篇使用相同名詞但內涵不同，或名詞不同但機制相同
- "gap": 多篇共同未測或迴避的實證空白

只輸出合法 JSON：
{{"relations":[{{"id":"rel-1","kind":"...","title":"短標題","plain_takeaway":"一句白話點破重點","so_what":"一句實戰啟示","summary":"2 句證據對照（點名論文與數字）","source_ids":["id1","id2"],"claim_ids":[],"conditions_compared":"對齊的條件"}}]}}

嚴格規則：source_id 原樣取自輸入，不得捏造數字或來源。直接輸出 JSON，不要長篇草擬。"""
RELATIONS_ONLY_SYS += TERM_RULE

# 保留相容別名
MATRIX_RELATIONS_SYS = MATRIX_ONLY_SYS


def build_matrix_and_relations(
    question: str,
    paper_ids: list[str],
    paper_metas: dict[str, dict],
    claims_by_pid: dict[str, list[dict]],
    concepts: list[dict],
    existing_edges: list[dict],
    llm_fn: Callable[[str, str, int], dict],
) -> tuple[str, str, dict, list[dict]]:
    def _compact_cond(cond: dict) -> str:
        parts = [
            str(cond.get(k) or "").strip()
            for k in ("model", "dataset", "task", "budget_or_setting")
        ]
        parts = [p for p in parts if p and p not in ("未指定", "未明說", "未明說（通用架構）")]
        return " | ".join(parts)[:140]

    sources_payload = []
    for pid in paper_ids:
        pm = paper_metas[pid]
        cls = claims_by_pid.get(pid, [])
        facets = (cls[0].get("facets") if cls else {}) or {}
        compact_facets = {k: v for k, v in facets.items() if v}
        sources_payload.append({
            "source_id": pid,
            "title": (pm.get("title_zh") or pm.get("title") or pid)[:60],
            "facets": {k: compact_facets[k] for k in ("problem", "method_family") if k in compact_facets},
            "claims": [
                {
                    "claim": c["claim"][:140],
                    "cond": _compact_cond(c.get("conditions") or {})[:90],
                    "type": c["evidence_type"],
                    "metric": c["metric_or_number"][:60],
                }
                for c in cls[:3]
            ],
        })

    matrix_payload = {
        "research_question": question,
        "concepts": [{"slug": c["slug"], "name": c["canonical_zh"]} for c in concepts],
        "sources": sources_payload,
    }

    # Step 3a: 專注產出標題與綜合矩陣（避免單次呼叫在推理模型下燒光 token）
    res_matrix = llm_fn(MATRIX_ONLY_SYS, json.dumps(matrix_payload, ensure_ascii=False), 6000)
    title = str(res_matrix.get("title") or question[:28]).strip()
    slug = _slugify(str(res_matrix.get("slug") or question), prefix="fusion")

    dims_raw = res_matrix.get("dimensions") if isinstance(res_matrix.get("dimensions"), list) else []
    dims = []
    for i, d in enumerate(dims_raw[:6]):
        if isinstance(d, dict) and d.get("key") and d.get("label"):
            dims.append({
                "key": str(d["key"]).strip(),
                "label": str(d["label"]).strip(),
                "description": str(d.get("description") or "").strip(),
            })
    if not dims:
        dims = [
            {"key": "bottleneck", "label": "處理瓶頸", "description": "試圖解決的核心問題"},
            {"key": "mechanism", "label": "核心機制", "description": "採用的方法與技術"},
            {"key": "conditions", "label": "成立條件", "description": "模型、資料集與預算"},
            {"key": "evidence", "label": "證據與數字", "description": "實驗類型與量化結果"},
            {"key": "limits", "label": "限制與缺口", "description": "未解問題與風險"},
        ]

    rows_in = {
        str(r.get("source_id")): r
        for r in (res_matrix.get("matrix_rows") or [])
        if isinstance(r, dict) and r.get("source_id") in paper_metas
    }
    matrix_rows = []
    for pid in paper_ids:
        r = rows_in.get(pid)
        cls = claims_by_pid.get(pid, [])
        facets = (cls[0].get("facets") if cls else {}) or {}
        if r and isinstance(r.get("cells"), dict):
            cells = {d["key"]: str(r["cells"].get(d["key"]) or "—").strip() for d in dims}
            loc_hint = str(r.get("location_hint") or (cls[0].get("location") or {}).get("section") if cls else "全文").strip()
        else:
            # 保底從結構化 claims 補齊該論文
            first_c = cls[0] if cls else {}
            cond = first_c.get("conditions") or {}
            cells = {}
            for idx_d, d in enumerate(dims):
                if idx_d == 0:
                    cells[d["key"]] = facets.get("problem") or "—"
                elif idx_d == 1:
                    cells[d["key"]] = facets.get("method_family") or first_c.get("claim", "—")[:70]
                elif idx_d == 2:
                    cells[d["key"]] = f"{cond.get('model', '')} / {cond.get('dataset', '')}".strip(" /") or "—"
                elif idx_d == 3:
                    cells[d["key"]] = f"{first_c.get('evidence_type', '')}: {first_c.get('metric_or_number', '')}".strip(": ") or "—"
                else:
                    cells[d["key"]] = cond.get("budget_or_setting") or "見原文限制"
            loc_hint = ((first_c.get("location") or {}).get("section")) or "全文"
        matrix_rows.append({
            "source_type": "paper",
            "source_id": pid,
            "source_title": paper_metas[pid].get("title_zh") or paper_metas[pid].get("title") or pid,
            "stem": paper_metas[pid]["stem"],
            "cells": cells,
            "location_hint": loc_hint,
        })

    matrix = {"dimensions": dims, "rows": matrix_rows}
    _backfill_sparse_matrix_cells(question, matrix, paper_metas, llm_fn)

    # Step 3b: 以整理好的綜合矩陣為基礎，專注產出 6 類跨來源論證關係
    rel_payload = {
        "research_question": question,
        "sources": [{"source_id": r["source_id"], "title": r["source_title"][:50], "cells": r["cells"]} for r in matrix_rows],
        "known_edges": [
            {
                "a": e["source_paper_id"],
                "b": e["target_paper_id"],
                "rel": e["relation"],
                "insight": str(e.get("insight") or "")[:140],
            }
            for e in existing_edges[:12]
        ],
    }
    res_rels = llm_fn(RELATIONS_ONLY_SYS, json.dumps(rel_payload, ensure_ascii=False), 6000)
    raw_rels_in = res_rels.get("relations") if isinstance(res_rels, dict) else None
    if not raw_rels_in and isinstance(res_matrix.get("relations"), list):
        raw_rels_in = res_matrix.get("relations")

    valid_pids = set(paper_ids)
    cross_only_kinds = {"consensus", "complementary", "condition_diff", "conflict", "terminology_diff"}
    raw_relations = []
    for idx, rel in enumerate(raw_rels_in or []):
        if not isinstance(rel, dict) or not str(rel.get("summary") or "").strip():
            continue
        kind = str(rel.get("kind") or "complementary").strip().lower()
        if kind not in RELATION_KINDS:
            kind = "complementary"
        sids = list(dict.fromkeys(s for s in (rel.get("source_ids") or []) if s in valid_pids))
        if not sids:
            sids = paper_ids[:2]
        raw_relations.append({
            "id": str(rel.get("id") or f"rel-{idx + 1}"),
            "kind": kind,
            "title": str(rel.get("title") or RELATION_LABELS[kind]).strip(),
            "plain_takeaway": str(rel.get("plain_takeaway") or "").strip(),
            "so_what": str(rel.get("so_what") or "").strip(),
            "summary": str(rel.get("summary") or "").strip(),
            "source_ids": sids,
            "claim_ids": [str(x) for x in (rel.get("claim_ids") or []) if isinstance(x, str)],
            "conditions_compared": str(rel.get("conditions_compared") or "").strip(),
            "user_notes": [],
        })

    # 硬性跨來源過濾：當輸入 ≥2 篇論文時，禁止單篇內部實驗冒充跨來源 conflict / condition_diff 等論證關係
    if len(paper_ids) >= 2:
        relations = [
            r for r in raw_relations
            if not (r["kind"] in cross_only_kinds and len(r["source_ids"]) < 2)
        ]
        # 若全數都被濾掉（極少見的弱模型退化），保留非 conflict 的項目避免整區空白
        if not relations:
            relations = [r for r in raw_relations if r["kind"] != "conflict"]
    else:
        relations = raw_relations

    return title, slug, matrix, relations


SPARSE_CELL_MARKERS = {"", "—", "-", "無", "未提及", "未明說", "未指定", "見原文", "見原文限制", "N/A", "n/a"}

MATRIX_BACKFILL_SYS = """你是精準查證員。綜合矩陣裡有幾個格子目前缺漏或只有佔位符。
請只根據提供的「論文筆記正文」為每個缺漏格子補上精準短句（動詞開頭、帶具體數字、≤35 字）；
若筆記正文確實完全沒有相關測試或說明，請明確填「原文未測（Not Reported）」，絕對不可猜測或編造！
只輸出合法 JSON：{"fills":[{"source_id":"...","dim_key":"...","value":"..."}]}"""
MATRIX_BACKFILL_SYS += TERM_RULE


def _backfill_sparse_matrix_cells(
    question: str,
    matrix: dict,
    paper_metas: dict[str, dict],
    llm_fn: Callable[[str, str, int], dict],
) -> int:
    """問題導向證據回查：若矩陣有空洞格子，回掃該篇筆記全文一次補齊或誠實標註「原文未測」。"""
    dims_by_key = {d["key"]: d for d in (matrix.get("dimensions") or [])}
    missing: list[dict] = []
    for row in matrix.get("rows") or []:
        sid = row.get("source_id", "")
        if sid not in paper_metas:
            continue
        for k, val in (row.get("cells") or {}).items():
            if str(val or "").strip() in SPARSE_CELL_MARKERS and k in dims_by_key:
                missing.append({"source_id": sid, "dim_key": k, "dim_label": dims_by_key[k]["label"], "dim_desc": dims_by_key[k].get("description", "")})
    if not missing:
        return 0
    need_sids = list(dict.fromkeys(m["source_id"] for m in missing))[:6]
    excerpts = {sid: (paper_metas[sid].get("full_text") or "")[:3200] for sid in need_sids}
    payload = {
        "research_question": question,
        "missing_cells": [m for m in missing if m["source_id"] in excerpts][:16],
        "paper_notes": excerpts,
    }
    try:
        res = llm_fn(MATRIX_BACKFILL_SYS, json.dumps(payload, ensure_ascii=False), 1800)
    except Exception:  # noqa: BLE001
        return 0
    fills = res.get("fills") if isinstance(res, dict) and isinstance(res.get("fills"), list) else []
    by_sid = {r["source_id"]: r for r in (matrix.get("rows") or [])}
    applied = 0
    for item in fills:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("source_id") or "")
        dk = str(item.get("dim_key") or "")
        val = str(item.get("value") or "").strip()
        if sid in by_sid and dk in (by_sid[sid].get("cells") or {}) and val and val not in SPARSE_CELL_MARKERS:
            by_sid[sid]["cells"][dk] = val
            applied += 1
    return applied


# ───────────────────────── Stage 4: 三段分流整合、核對與寫入 ─────────────────────────
SYNTHESIS_SYS = f"""你是幫系統架構師做技術決策的資深總結者。根據「研究問題」、「綜合矩陣」與「6 類論證關係」，產出直接、好懂、區分證據與推論的實戰總結。
{PLAIN_STYLE_RULES}

【段落資訊分工（嚴格避免同一組數字跨段車軲轆重複）】：
- 所有單篇論文的完整指標與條件已經在「綜合矩陣」裡，**禁止在下列段落重複羅列單篇摘要**！
1. summary: 2 句直球回答研究問題！用「大家原本以為…（舊直覺）→ 這批論文合起來證實其實是…（實際發現）」寫法，最多帶 1 組最具代表性的對比數字。
2. decision_rules: 2–4 條「實戰怎麼選」速查規則，每條格式：
   {{"when": "什麼場景/預算/問題（≤25字）", "do": "建議採用的具體做法（≤30字）", "why": "一句核心取捨或代價（≤40字，避免重抄完整跑分表）", "source_ids": ["..."]}}。
3. current_understanding: 2–3 條**跨論文綜合後成立的確定事實**（若輸入 ≥2 篇論文，每條必須綜合 ≥2 篇 `source_ids`，禁止把矩陣裡的單篇結果再抄一遍！），每條 {{"text": "一句話講清跨篇共同規律或關鍵邊界", "source_ids": ["..."]}}。
4. inferences: 2–3 條「跨來源系統推論」（單看一篇得不到，合看多篇才浮現的機制或架構判斷；嚴禁寫「A 與 B 互補」空話），每條 {{"text": "一句話結論+一句具體因果理由", "basis_sources": ["..."], "confidence": "high|medium"}}。
5. hypotheses: 2–3 條可檢驗的「待驗證假說」，每條 {{"hypothesis": "一句可測對錯的話", "next_experiment": "拿什麼模型/資料集、比哪兩組、看什麼指標", "basis_sources": ["..."]}}。
6. reading_order: 推薦 3–5 篇閱讀順序，每條 {{"source_id": "...", "why": "為什麼先讀這篇（≤25字，講具體收穫）"}}。
7. 若輸入包含 previous_synthesis 與 added_source_ids（增量更新模式），請額外輸出：
   - change_summary: 一句話說明這次多併入幾篇與補進哪塊拼圖
   - belief_shift: 用「原本以為… → 新加入的論文證明… → 所以現在改成…」的 2 句對比寫法。

嚴格規定：source_id 必須原樣使用輸入提供的 ID；數字只能來自輸入素材。只輸出合法 JSON。"""
SYNTHESIS_SYS += TERM_RULE

REPAIR_NUMS_SYS = """你是嚴格的事實校對編輯。下列句子裡的數字在被引用的論文筆記全文中找不到。
請參考提供的論文主張與數字，將錯誤數字改回正確值；若無對應數字則改寫為定性描述，保留原意與條列/文字語氣。
只輸出 JSON：{"fixes":[{"id":"...","field":"summary|text","old":"原句","new":"修正句"}]}"""


def _check_unsupported_items(
    relations: list[dict],
    synthesis: dict,
    paper_metas: dict[str, dict],
) -> tuple[int, list[dict]]:
    checked = 0
    bad: list[dict] = []

    def check_item(item_id: str, field: str, text: str, sids: list[str]) -> None:
        nonlocal checked
        # 排除來源 ID（完整 ID 與冒號後半段論文編號，如 neurips2026:151111 或 151111），不當成實驗數據
        clean_text = re.sub(r"\b[a-z]+\d{4}:[\w.-]+\b", "", text or "")
        for sid in sids:
            clean_text = clean_text.replace(sid, "")
            tail_id = sid.split(":", 1)[-1]
            if len(tail_id) >= 4 and tail_id.isdigit():
                clean_text = re.sub(rf"(?<![\d.]){re.escape(tail_id)}(?![\d.])", "", clean_text)
        nums = _nums(clean_text)
        if not nums or not sids:
            return
        checked += len(nums)
        combined = "\n".join(paper_metas[s]["full_text"] for s in sids if s in paper_metas)
        missing = sorted(n for n in nums if n not in combined)
        if missing:
            bad.append({"id": item_id, "field": field, "text": text, "bad": missing, "source_ids": sids})

    for r in relations:
        check_item(r["id"], "relation_summary", r["summary"], r.get("source_ids") or [])
        if r.get("plain_takeaway"):
            check_item(f"{r['id']}:takeaway", "plain_takeaway", r["plain_takeaway"], r.get("source_ids") or [])
    for idx, dr in enumerate(synthesis.get("decision_rules") or []):
        if dr.get("why"):
            check_item(f"dr-{idx}", "decision_rule_why", dr["why"], dr.get("source_ids") or [])
    for idx, u in enumerate(synthesis.get("current_understanding") or []):
        check_item(f"u-{idx}", "understanding", u.get("text", ""), u.get("source_ids") or [])
    for idx, inf in enumerate(synthesis.get("inferences") or []):
        check_item(f"inf-{idx}", "inference", inf.get("text", ""), inf.get("basis_sources") or [])
    return checked, bad


def _repair_unsupported_items(
    bad: list[dict],
    relations: list[dict],
    synthesis: dict,
    claims_by_pid: dict[str, list[dict]],
    paper_metas: dict[str, dict],
    llm_fn: Callable[[str, str, int], dict],
) -> None:
    if not bad:
        return
    ref_sids = {s for b in bad for s in b["source_ids"] if s in paper_metas}
    refs = {
        s: [
            {"claim": c["claim"], "metric": c["metric_or_number"], "conditions": c["conditions"]}
            for c in claims_by_pid.get(s, [])
        ]
        for s in ref_sids
    }
    payload = {"problematic": bad[:16], "source_claims": refs}
    try:
        res = llm_fn(REPAIR_NUMS_SYS, json.dumps(payload, ensure_ascii=False), 2400)
    except Exception:  # noqa: BLE001
        return
    fixes_by_id = {str(fx.get("id")): str(fx.get("new") or "").strip() for fx in (res.get("fixes") or []) if isinstance(fx, dict)}
    for r in relations:
        if r["id"] in fixes_by_id and fixes_by_id[r["id"]]:
            r["summary"] = fixes_by_id[r["id"]]
        tk = f"{r['id']}:takeaway"
        if tk in fixes_by_id and fixes_by_id[tk]:
            r["plain_takeaway"] = fixes_by_id[tk]
    for idx, dr in enumerate(synthesis.get("decision_rules") or []):
        dk = f"dr-{idx}"
        if dk in fixes_by_id and fixes_by_id[dk]:
            dr["why"] = fixes_by_id[dk]
    for idx, u in enumerate(synthesis.get("current_understanding") or []):
        k = f"u-{idx}"
        if k in fixes_by_id and fixes_by_id[k]:
            u["text"] = fixes_by_id[k]
    for idx, inf in enumerate(synthesis.get("inferences") or []):
        k = f"inf-{idx}"
        if k in fixes_by_id and fixes_by_id[k]:
            inf["text"] = fixes_by_id[k]


def render_synthesis_md(
    title: str,
    question: str,
    paper_ids: list[str],
    paper_metas: dict[str, dict],
    concepts: list[dict],
    matrix: dict,
    relations: list[dict],
    synthesis: dict,
    revisions: list[dict],
    user_notes: list[dict],
    revision: int,
) -> str:
    """渲染四層整合筆記為可讀且斷行安全的 Obsidian Markdown。"""
    now_str = f"{_now():%Y-%m-%d}"
    fm_lines = [
        "---",
        f'title: "{title.replace(chr(34), "")}"',
        "type: synthesis",
        "style: synthesis-v2",
        "generated: true",
        f'question: "{question.replace(chr(34), "")}"',
        f"revision: {revision}",
        f"updated: {now_str}",
        "tags:",
        "  - 主題整合",
        "  - 問題融合",
        "concepts:",
        *[f'  - "[[{c["canonical_zh"]}]]"' for c in concepts],
        "papers:",
        *[f'  - "[[{paper_metas[pid]["stem"]}]]"' for pid in paper_ids if pid in paper_metas],
        "---",
    ]

    body: list[str] = [
        *fm_lines,
        f"# {title}",
        "",
        f"> [!question] 研究問題（v{revision}）",
        f"> {question}",
        "",
        "## 一句話",
        "",
        synthesis.get("summary") or "",
        "",
    ]
    if synthesis.get("decision_rules"):
        body += ["## 實戰怎麼選（速查規則）", ""]
        for dr in synthesis["decision_rules"]:
            cites = "、".join(_paper_link(paper_metas[s]) for s in (dr.get("source_ids") or []) if s in paper_metas)
            why_part = f"（{dr['why']}）" if dr.get("why") else ""
            body.append(f"- **若 {dr.get('when', '')}** → **{dr.get('do', '')}**{why_part}" + (f"｜{cites}" if cites else ""))
        body.append("")
    body += [
        "## 現階段理解（有來源證據支撐）",
        "",
    ]
    for u in synthesis.get("current_understanding") or []:
        cites = "、".join(_paper_link(paper_metas[s]) for s in (u.get("source_ids") or []) if s in paper_metas)
        body.append(f"- {u.get('text', '')}" + (f"（依據：{cites}）" if cites else ""))
    body.append("")

    # 綜合矩陣表格
    dims = matrix.get("dimensions") or []
    rows = matrix.get("rows") or []
    if dims and rows:
        body += ["## 綜合矩陣（Synthesis Matrix）", ""]
        header = "| 來源論文 | " + " | ".join(d["label"] for d in dims) + " |"
        sep = "| :--- | " + " | ".join(":---" for _ in dims) + " |"
        body += [header, sep]
        for r in rows:
            pid = r.get("source_id", "")
            pm = paper_metas.get(pid)
            src_cell = _paper_link(pm) if pm else r.get("source_title", pid)
            cells = [str((r.get("cells") or {}).get(d["key"], "—")).replace("|", "/").replace("\n", " ") for d in dims]
            body.append(f"| {src_cell} | " + " | ".join(cells) + " |")
        body.append("")

    # 6 類論證關係
    body += ["## 論證關係與條件對齊", ""]
    by_kind: dict[str, list[dict]] = {}
    for rel in relations:
        by_kind.setdefault(rel["kind"], []).append(rel)
    for kind in RELATION_KINDS:
        group = by_kind.get(kind) or []
        if not group:
            continue
        body.append(f"### {RELATION_LABELS[kind]}")
        body.append("")
        for rel in group:
            cites = "、".join(_paper_link(paper_metas[s]) for s in (rel.get("source_ids") or []) if s in paper_metas)
            cond_note = f"｜對齊條件：{rel['conditions_compared']}" if rel.get("conditions_compared") else ""
            takeaway = f"〔重點：{rel['plain_takeaway']}〕 " if rel.get("plain_takeaway") else ""
            sowhat = f"｜實戰啟示：{rel['so_what']}" if rel.get("so_what") else ""
            body.append(f"- **{rel['title']}**：{takeaway}{rel['summary']}{sowhat}{cond_note}" + (f"（{cites}）" if cites else ""))
        body.append("")

    # 跨來源推論
    if synthesis.get("inferences"):
        body += ["## 跨來源推論（系統綜合判斷）", ""]
        for inf in synthesis["inferences"]:
            cites = "、".join(_paper_link(paper_metas[s]) for s in (inf.get("basis_sources") or []) if s in paper_metas)
            conf = "高信心" if inf.get("confidence") == "high" else "待補強"
            body.append(f"- **[{conf}推論]** {inf.get('text', '')}" + (f"（參考：{cites}）" if cites else ""))
        body.append("")

    # 待驗證假說
    if synthesis.get("hypotheses"):
        body += ["## 待驗證假說與下一步實驗", ""]
        for hyp in synthesis["hypotheses"]:
            cites = "、".join(_paper_link(paper_metas[s]) for s in (hyp.get("basis_sources") or []) if s in paper_metas)
            body.append(f"- **假說**：{hyp.get('hypothesis', '')} — *下一步驗證*：{hyp.get('next_experiment', '')}" + (f"（{cites}）" if cites else ""))
        body.append("")

    # 關聯概念
    if concepts:
        body += ["## 關聯概念（權威詞表）", ""]
        for c in concepts:
            body.append(f"- [[{_safe_filename(c['canonical_zh'], c['slug'])}|{c['canonical_zh']}]]：{c.get('scope_note') or c.get('definition', '')}")
        body.append("")

    # 建議閱讀順序
    if synthesis.get("reading_order"):
        body += ["## 建議閱讀順序", ""]
        for i, ro in enumerate(synthesis["reading_order"], 1):
            pm = paper_metas.get(ro.get("source_id", ""))
            lnk = _paper_link(pm) if pm else ro.get("source_id", "")
            body.append(f"{i}. {lnk}：{ro.get('why', '')}")
        body.append("")

    # 理解演進紀錄
    if revisions:
        body += ["## 理解演進紀錄", ""]
        for rv in revisions:
            body.append(
                f"- **v{rv.get('revision', 1)}**（{str(rv.get('created_at', ''))[:10]}，{rv.get('paper_count', 0)} 篇）："
                f"{rv.get('change_summary', '')} {rv.get('belief_shift', '')}".strip()
            )
        body.append("")

    if user_notes:
        body += ["## 個人批註與實測", ""]
        for un in user_notes:
            prefix = f"[{un['relation_id']}] " if un.get("relation_id") else ""
            body.append(f"- `{str(un.get('created_at', ''))[:10]}` {prefix}{un.get('text', '')}")
        body.append("")

    md = "\n".join(body)
    md = escape_table_links(md)
    return fix_links(md, [paper_metas[pid] for pid in paper_ids if pid in paper_metas])


def synthesize_and_verify(
    db,
    question: str,
    title: str,
    slug: str,
    paper_ids: list[str],
    paper_metas: dict[str, dict],
    claims_by_pid: dict[str, list[dict]],
    concepts: list[dict],
    matrix: dict,
    relations: list[dict],
    llm_fn: Callable[[str, str, int], dict],
    model_name: str,
    prev_doc: dict | None = None,
    added_pids: list[str] | None = None,
) -> dict:
    t0 = time.time()
    payload: dict[str, Any] = {
        "research_question": question,
        "title": title,
        "matrix": matrix,
        "relations": relations,
        "concepts": [{"slug": c["slug"], "name": c["canonical_zh"]} for c in concepts],
    }
    if prev_doc:
        payload["previous_synthesis"] = {
            "revision": prev_doc.get("revision", 1),
            "summary": (prev_doc.get("synthesis") or {}).get("summary", ""),
            "current_understanding": (prev_doc.get("synthesis") or {}).get("current_understanding", []),
            "hypotheses": (prev_doc.get("synthesis") or {}).get("hypotheses", []),
        }
        payload["added_source_ids"] = added_pids or []

    res = llm_fn(SYNTHESIS_SYS, json.dumps(payload, ensure_ascii=False), 8000)
    valid_pids = set(paper_ids)
    synthesis = {
        "summary": str(res.get("summary") or "").strip(),
        "decision_rules": [
            {
                "when": str(dr.get("when") or "").strip(),
                "do": str(dr.get("do") or "").strip(),
                "why": str(dr.get("why") or "").strip(),
                "source_ids": [s for s in (dr.get("source_ids") or []) if s in valid_pids],
            }
            for dr in (res.get("decision_rules") or [])
            if isinstance(dr, dict) and str(dr.get("when") or "").strip() and str(dr.get("do") or "").strip()
        ][:4],
        "current_understanding": [
            {
                "text": str(u.get("text") or "").strip(),
                "source_ids": [s for s in (u.get("source_ids") or []) if s in valid_pids],
            }
            for u in (res.get("current_understanding") or [])
            if isinstance(u, dict) and str(u.get("text") or "").strip()
        ][:5],
        "inferences": [
            {
                "text": str(inf.get("text") or "").strip(),
                "basis_sources": [s for s in (inf.get("basis_sources") or []) if s in valid_pids],
                "confidence": "high" if inf.get("confidence") == "high" else "medium",
            }
            for inf in (res.get("inferences") or [])
            if isinstance(inf, dict) and str(inf.get("text") or "").strip()
        ][:4],
        "hypotheses": [
            {
                "hypothesis": str(h.get("hypothesis") or "").strip(),
                "next_experiment": str(h.get("next_experiment") or "").strip(),
                "basis_sources": [s for s in (h.get("basis_sources") or []) if s in valid_pids],
            }
            for h in (res.get("hypotheses") or [])
            if isinstance(h, dict) and str(h.get("hypothesis") or "").strip()
        ][:4],
        "reading_order": [
            {
                "source_id": ro.get("source_id"),
                "why": str(ro.get("why") or "").strip(),
            }
            for ro in (res.get("reading_order") or [])
            if isinstance(ro, dict) and ro.get("source_id") in valid_pids
        ][:6],
    }

    # 對抗式審稿 + 精準補丁（去除跨段重複、假洞見、單篇重述與遺漏反例），再做數字忠實度核對
    critic_report = critique_fusion_output(
        question=question,
        matrix=matrix,
        relations=relations,
        synthesis=synthesis,
        claims_by_pid=claims_by_pid,
        llm_json_fn=llm_fn,
    )

    checked, bad0 = _check_unsupported_items(relations, synthesis, paper_metas)
    if bad0:
        _repair_unsupported_items(bad0, relations, synthesis, claims_by_pid, paper_metas, llm_fn)
    _, bad1 = _check_unsupported_items(relations, synthesis, paper_metas)

    now = _now()
    revision = int((prev_doc or {}).get("revision") or 0) + 1
    revisions = list((prev_doc or {}).get("revisions") or [])
    if prev_doc:
        change_summary = str(res.get("change_summary") or f"增量加入 {len(added_pids or [])} 篇筆記").strip()
        belief_shift = str(res.get("belief_shift") or "已將新來源併入綜合矩陣並更新跨來源論證關係。").strip()
    else:
        change_summary = f"初版建立（融合 {len(paper_ids)} 篇筆記）"
        belief_shift = synthesis["summary"]

    revisions.append({
        "revision": revision,
        "created_at": now.isoformat(),
        "paper_count": len(paper_ids),
        "added_papers": added_pids if prev_doc else paper_ids,
        "change_summary": change_summary,
        "belief_shift": belief_shift,
    })

    user_notes = list((prev_doc or {}).get("user_notes") or [])
    md = render_synthesis_md(
        title=title,
        question=question,
        paper_ids=paper_ids,
        paper_metas=paper_metas,
        concepts=concepts,
        matrix=matrix,
        relations=relations,
        synthesis=synthesis,
        revisions=revisions,
        user_notes=user_notes,
        revision=revision,
    )
    # 若舊版融合筆記已附掛科普總覽圖卡（_overview.png），保留在「## 一句話」下不遺失（同時檢查 DB 與磁碟檔）
    if prev_doc:
        prev_md_sources = [prev_doc.get("md") or ""]
        if prev_doc.get("note_path"):
            disk_p = NOTES_DIR / prev_doc["note_path"]
            if disk_p.exists():
                try:
                    prev_md_sources.append(disk_p.read_text(encoding="utf-8", errors="ignore"))
                except OSError:
                    pass
        for src_md in prev_md_sources:
            m_ov = re.search(r"(!\[\[[^\]]+_overview\.png\]\](?:\n\*[^\n]+\*)?)", src_md)
            if m_ov and m_ov.group(1) not in md:
                md = re.sub(r"(^## 一句話\n\n)", rf"\1{m_ov.group(1)}\n\n", md, count=1, flags=re.M)
                break

    FUSION_DIR.mkdir(parents=True, exist_ok=True)
    rel_path = f"{TOPIC_ROOT}/融合/{_safe_filename(title, slug)}.md"
    (NOTES_DIR / rel_path).write_text(md, encoding="utf-8")

    tid = prev_doc["_id"] if prev_doc else f"fusion:{slug}"
    if not prev_doc and db.topics.find_one({"_id": tid}, {"_id": 1}):
        tid = f"fusion:{slug}-{hashlib.sha1(now.isoformat().encode()).hexdigest()[:6]}"

    save_topic_snapshot(db, prev_doc, new_md=md, reason="fusion_upgrade")

    verification = {
        "numbers_checked": checked,
        "unsupported_before": len(bad0),
        "unsupported_after": len(bad1),
        "critic": critic_report,
        "model": model_name,
        "seconds": round(time.time() - t0, 1),
    }

    doc = {
        "_id": tid,
        "name": title,
        "summary": synthesis["summary"] or question,
        "question": question,
        "scope": "synthesis",
        "style": "synthesis-v2",
        "revision": revision,
        "papers": paper_ids,
        "concept_slugs": [c["slug"] for c in concepts],
        "matrix": matrix,
        "relations": relations,
        "synthesis": synthesis,
        "revisions": revisions,
        "verification": verification,
        "user_notes": user_notes,
        "note_path": rel_path,
        "md": md,
        "cards": {pid: tldr(paper_metas[pid]["path"]) for pid in paper_ids},
        "digests": {pid: digest(paper_metas[pid]["path"]) for pid in paper_ids},
        "updated_at": now,
    }
    if prev_doc and "updates_seen_seq" in prev_doc:
        doc["updates_seen_seq"] = prev_doc["updates_seen_seq"]
    db.topics.replace_one({"_id": tid}, doc, upsert=True)
    return doc


# ───────────────────────── 端對端主流程（供 CLI 與 JobRunner 呼叫） ─────────────────────────
def run_fusion_job(
    *,
    question: str,
    paper_ids: list[str],
    title: str | None = None,
    model: str | None = None,
    existing_topic_id: str | None = None,
    force_claims: bool = False,
    on_stage: Callable[[str, str], None] | None = None,
    emit: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict:
    """執行完整四階段筆記融合或增量更新。"""
    def log(msg: str) -> None:
        if emit:
            emit(msg)

    def stage(key: str, status: str) -> None:
        if on_stage:
            on_stage(key, status)

    def check_cancel() -> None:
        if cancel_event and cancel_event.is_set():
            raise RuntimeError("工作已取消")

    db = get_db()
    ensure_fusion_indexes(db)
    llm_fn, model_name = make_llm_caller(model_override=model)

    prev_doc: dict | None = None
    added_pids: list[str] = []
    if existing_topic_id:
        prev_doc = db.topics.find_one({"_id": existing_topic_id})
        if not prev_doc:
            raise ValueError(f"找不到既有融合主題: {existing_topic_id}")
        old_pids = list(prev_doc.get("papers") or [])
        added_pids = [p for p in paper_ids if p not in old_pids]
        all_pids = list(dict.fromkeys([*old_pids, *paper_ids]))
        if not question.strip():
            question = prev_doc.get("question") or prev_doc.get("name", "")
    else:
        all_pids = list(dict.fromkeys(paper_ids))

    if len(all_pids) < 2:
        raise ValueError("至少需要 2 篇論文筆記才能進行融合")

    paper_metas = _load_papers_with_notes(db, all_pids)
    log(f"載入 {len(all_pids)} 篇論文筆記，使用模型 {model_name}")

    # Stage 1: Claims & Facets (並行呼叫 GCC 多節點加快首次萃取)
    stage("fusion_claims", "running")
    extracted_by_pid: dict[str, dict] = {}
    claims_by_pid: dict[str, list[dict]] = {}
    log_lock = threading.Lock()
    workers = max(1, min(2, len(all_pids)))

    def _run_one_claim(pid: str) -> tuple[str, dict, list[dict]]:
        check_cancel()
        title_s = _short(paper_metas[pid].get("title_zh") or paper_metas[pid]["title"])
        with log_lock:
            log(f"[1/4] 精讀抽主張: {title_s}")
        ext = extract_paper_claims(db, pid, paper_metas[pid], paper_metas[pid]["path"], llm_fn, force=force_claims)
        cls = list(db.claims.find({"paper_id": pid}))
        return pid, ext, cls

    if workers == 1:
        for pid in all_pids:
            _, ext, cls = _run_one_claim(pid)
            extracted_by_pid[pid] = ext
            claims_by_pid[pid] = cls
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_run_one_claim, pid): pid for pid in all_pids}
            for fut in as_completed(futs):
                pid, ext, cls = fut.result()
                extracted_by_pid[pid] = ext
                claims_by_pid[pid] = cls
        # 依 all_pids 原本順序重排 dict
        extracted_by_pid = {pid: extracted_by_pid[pid] for pid in all_pids}
        claims_by_pid = {pid: claims_by_pid[pid] for pid in all_pids}
    stage("fusion_claims", "done")

    # Stage 2: SKOS Concept Reconciliation
    check_cancel()
    stage("fusion_concepts", "running")
    tentative_id = prev_doc["_id"] if prev_doc else f"fusion:{_slugify(title or question, 'fusion')}"
    log("[2/4] 對齊 SKOS 權威概念詞表與相對索引…")
    concepts = reconcile_concepts(db, question, extracted_by_pid, paper_metas, tentative_id, llm_fn)
    if prev_doc:
        concepts = _with_previous_concepts(db, prev_doc, concepts)
    log(f"[2/4] 完成對齊 {len(concepts)} 個權威概念頁: {', '.join(c['canonical_zh'] for c in concepts)}")
    stage("fusion_concepts", "done")

    # Stage 3: Synthesis Matrix & 6-Way Relations
    check_cancel()
    stage("fusion_matrix", "running")
    log("[3/4] 建立問題導向 Synthesis Matrix 與 6 類論證關係…")
    existing_edges = list(
        db.paper_edges.find(
            {"status": "accepted", "source_paper_id": {"$in": all_pids}, "target_paper_id": {"$in": all_pids}},
            {"source_paper_id": 1, "target_paper_id": 1, "relation": 1, "insight": 1},
        )
    )
    gen_title, gen_slug, matrix, relations = build_matrix_and_relations(
        question, all_pids, paper_metas, claims_by_pid, concepts, existing_edges, llm_fn
    )
    final_title = (title or (prev_doc.get("name") if prev_doc else None) or gen_title).strip()
    final_slug = prev_doc["_id"].removeprefix("fusion:") if prev_doc else gen_slug
    log(f"[3/4] 建立 {len(matrix['rows'])} 列矩陣與 {len(relations)} 條論證關係")
    stage("fusion_matrix", "done")

    # Stage 4: Synthesis, Number Verification & Persistence
    check_cancel()
    stage("fusion_verify", "running")
    log("[4/4] 生成推論與可檢驗假說，並進行數字核對與 Obsidian 同步…")
    result_doc = synthesize_and_verify(
        db=db,
        question=question,
        title=final_title,
        slug=final_slug,
        paper_ids=all_pids,
        paper_metas=paper_metas,
        claims_by_pid=claims_by_pid,
        concepts=concepts,
        matrix=matrix,
        relations=relations,
        llm_fn=llm_fn,
        model_name=model_name,
        prev_doc=prev_doc,
        added_pids=added_pids,
    )
    # 修正新建時 tentative_id 與實際 _id 若有差異的 synthesis_ids
    if result_doc["_id"] != tentative_id:
        for c in concepts:
            fresh = db.concept_pages.find_one({"_id": c["_id"]}) or c
            sids = [result_doc["_id"] if x == tentative_id else x for x in (fresh.get("synthesis_ids") or [])]
            if result_doc["_id"] not in sids:
                sids.append(result_doc["_id"])
            uniq_sids = list(dict.fromkeys(sids))
            db.concept_pages.update_one({"_id": fresh["_id"]}, {"$set": {"synthesis_ids": uniq_sids}})
            fresh["synthesis_ids"] = uniq_sids
            save_concept_markdown(db, fresh, paper_metas)
    log(
        f"[4/4] 完成！{result_doc['_id']} v{result_doc['revision']} · "
        f"核對 {result_doc['verification']['numbers_checked']} 個數字 "
        f"({result_doc['verification']['unsupported_before']}→{result_doc['verification']['unsupported_after']} 未佐證)"
    )
    stage("fusion_verify", "done")
    return result_doc


# ───────────────────────── Stage 5: 知識庫稽核 (Lint) ─────────────────────────
WIKILINK_RE = re.compile(r"\[\[([^\]|\\#]+)(?:\\?\|[^\]]*)?\]\]")


def lint_knowledge_base(db) -> dict:
    """檢查 synthesis-v2 融合頁與 concept_pages 的斷鏈、別名衝突、缺證據與孤立節點。"""
    problems: list[dict] = []

    known_stems: set[str] = set()
    for p in db.papers.find({"note_path": {"$nin": [None, ""]}}, {"note_path": 1}):
        known_stems.add(Path(p["note_path"]).stem)
    for t in db.topics.find({}, {"name": 1, "note_path": 1}):
        if t.get("note_path"):
            known_stems.add(Path(t["note_path"]).stem)
        if t.get("name"):
            known_stems.add(t["name"])

    concept_pages = list(db.concept_pages.find({}))
    for cp in concept_pages:
        known_stems.add(cp["slug"])
        if cp.get("canonical_zh"):
            known_stems.add(_safe_filename(cp["canonical_zh"], cp["slug"]))
        if cp.get("note_path"):
            known_stems.add(Path(cp["note_path"]).stem)

    # 1. 別名衝突與孤立概念檢查
    alias_owners: dict[str, list[str]] = {}
    for cp in concept_pages:
        for a in cp.get("aliases") or []:
            k = normalize(a)
            if k:
                alias_owners.setdefault(k, []).append(cp["slug"])
        if not (cp.get("source_ids") or []) or not (cp.get("synthesis_ids") or []):
            problems.append({
                "kind": "orphan_concept",
                "target": cp["slug"],
                "message": f"概念「{cp.get('canonical_zh', cp['slug'])}」缺少來源或融合頁連結",
            })
        for link_target in set(WIKILINK_RE.findall(cp.get("md") or "")):
            if link_target not in known_stems:
                problems.append({
                    "kind": "broken_link",
                    "target": cp["slug"],
                    "message": f"概念頁「{cp.get('canonical_zh')}」存在斷鏈 [[{link_target}]]",
                })

    for k, slugs in alias_owners.items():
        uniq = sorted(set(slugs))
        if len(uniq) > 1:
            problems.append({
                "kind": "alias_conflict",
                "target": ", ".join(uniq),
                "message": f"別名正規化鍵「{k}」同時出現在多個概念頁: {', '.join(uniq)}",
            })

    # 2. Synthesis v2 融合頁稽核
    synth_docs = list(db.topics.find({"style": "synthesis-v2"}))
    for doc in synth_docs:
        tid = doc["_id"]
        for link_target in set(WIKILINK_RE.findall(doc.get("md") or "")):
            if link_target not in known_stems:
                problems.append({
                    "kind": "broken_link",
                    "target": tid,
                    "message": f"融合頁「{doc.get('name')}」存在斷鏈 [[{link_target}]]",
                })
        for rel in doc.get("relations") or []:
            if not (rel.get("source_ids") or []):
                problems.append({
                    "kind": "missing_evidence",
                    "target": tid,
                    "message": f"融合頁「{doc.get('name')}」的論證關係「{rel.get('title')}」缺少依據來源",
                })
        un_after = ((doc.get("verification") or {}).get("unsupported_after")) or 0
        if un_after > 0:
            problems.append({
                "kind": "unverified_numbers",
                "target": tid,
                "message": f"融合頁「{doc.get('name')}」仍有 {un_after} 處未佐證數字",
            })

    return {
        "checked_syntheses": len(synth_docs),
        "checked_concepts": len(concept_pages),
        "checked_claims": db.claims.count_documents({}),
        "problems": problems,
        "ok": len(problems) == 0,
    }


# ───────────────────────── CLI ─────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description="Paper Atlas 四層筆記融合引擎")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_fuse = sub.add_parser("fuse", help="建立新的問題導向融合筆記")
    p_fuse.add_argument("--question", required=True)
    p_fuse.add_argument("--papers", required=True, help="逗號分隔 paper_id，例如 emnlp2026:...,emnlp2026:...")
    p_fuse.add_argument("--title", default=None)
    p_fuse.add_argument("--model", default=None)
    p_fuse.add_argument("--force-claims", action="store_true")

    p_aug = sub.add_parser("augment", help="增量加入新筆記到既有融合頁")
    p_aug.add_argument("--topic", required=True, help="既有融合主題 _id，例如 fusion:...")
    p_aug.add_argument("--add-papers", required=True, help="逗號分隔欲加入的 paper_id")
    p_aug.add_argument("--question", default="")
    p_aug.add_argument("--model", default=None)
    p_aug.add_argument("--force-claims", action="store_true")

    sub.add_parser("lint", help="稽核融合頁、概念頁與斷鏈")

    args = ap.parse_args()
    if args.cmd == "lint":
        report = lint_knowledge_base(get_db())
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    pids = [x.strip() for x in (args.papers if args.cmd == "fuse" else args.add_papers).split(",") if x.strip()]
    doc = run_fusion_job(
        question=args.question,
        paper_ids=pids,
        title=getattr(args, "title", None),
        model=args.model,
        existing_topic_id=getattr(args, "topic", None),
        force_claims=args.force_claims,
        emit=lambda line: print(line, flush=True),
    )
    print(f"DONE: {doc['_id']} | {doc['name']} | v{doc['revision']} | {doc['note_path']}")


if __name__ == "__main__":
    main()
