"""OpenAI 相容 chat / embedding 客戶端(LM Studio)。"""
from __future__ import annotations

import json
import os
import re
import time
from hashlib import sha256
from pathlib import Path
from uuid import uuid4
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

from pipelines import cloud_llm

from . import config


def _post(url: str, body: dict, timeout: int = 300, tries: int = 4, token: str = "",
          idempotency_key: str = "") -> dict:
    """5xx / 連線錯誤(LM Studio 載入模型、多程序同時打)時退避重試;4xx 直接拋出。"""
    if url.endswith("/chat/completions") and cloud_llm.split(body.get("model")):
        return cloud_llm.complete(body, timeout)
    data = json.dumps(body).encode()
    headers = {"Content-Type": "application/json"}
    if url.endswith("/chat/completions") and (source := os.environ.get("TAG_GCC_SOURCE")):
        headers["X-GCC-Source"] = source
        headers["X-GCC-Priority"] = os.environ.get("GCC_PRIORITY", "10")
    elif url.endswith("/chat/completions") and (prio := os.environ.get("GCC_PRIORITY")):
        headers["X-GCC-Priority"] = prio  # 直接走 OpenAI 相容端點時也能指定 GCC 優先序(0–10,8 以上為高)
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if idempotency_key:
        headers["Idempotency-Key"] = idempotency_key
    for i in range(tries):
        try:
            req = Request(url, data=data, headers=headers)
            with urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except HTTPError as e:
            if e.code < 500 or i == tries - 1:
                raise
        except OSError:
            if i == tries - 1:
                raise
        time.sleep(10 * 2 ** i)
    raise RuntimeError("unreachable")


def gcc_note_cache_key(body: dict) -> str:
    fields = {k: v for k, v in body.items() if k != "chat_template_kwargs"}
    return sha256(json.dumps(fields, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def gcc_chat(api: str, body: dict, token: str = "") -> str:
    """Submit one inference and poll its result without holding a gateway connection open."""
    cache_dir = os.environ.get("GCC_NOTE_CACHE_DIR")
    cache = Path(cache_dir) / f"{gcc_note_cache_key(body)}.txt" if cache_dir else None
    if cache and cache.is_file():
        return cache.read_text(encoding="utf-8")
    if cloud_llm.split(body.get("model")):
        from pipelines.notes import note_progress

        note_progress.checkpoint()
        out = cloud_llm.text(body)
        note_progress.checkpoint()
        return out
    from uuid import uuid4

    from gpu_control_center_client import GCCClient, GCCUncertainError

    from pipelines.notes import note_progress

    client = GCCClient(api.rstrip("/").removesuffix("/v1"), token=token,
                       source=os.environ.get("TAG_GCC_SOURCE", "paper-atlas-notes"))
    payload = {
        "priority": int(os.environ.get("GCC_PRIORITY", "10")),
        "sla_class": "interactive",
        "timeout_seconds": 300,
        **{k: v for k, v in body.items() if k != "chat_template_kwargs"},
    }

    def on_update(job, key: str) -> None:
        note_progress.emit("gcc", id=job.id, status=job.status, percent=job.progress,
                           phase=job.phase, node_id=job.node_id, key=key)

    for attempt in range(3):
        note_progress.checkpoint()
        key = uuid4().hex
        note_progress.emit("submission", key=key)
        try:
            submitted = client.submit_text(payload, idempotency_key=key)
        except GCCUncertainError as exc:
            raise note_progress.NoteTrackingError(f"無法確認 GCC 是否收到請求（{key}）。") from exc
        except Exception:
            note_progress.emit("submission_rejected", key=key)
            note_progress.checkpoint()
            raise
        try:
            job = client.wait(submitted.id, initial=submitted, on_update=lambda job: on_update(job, key),
                              cancel_requested=note_progress.cancelled,
                              timeout=float(os.environ.get("GCC_WAIT_SECONDS", "900")))  # 低優先序的工作可能排隊很久
        except GCCUncertainError as exc:
            raise note_progress.NoteTrackingError(f"無法確認 GCC 工作狀態（{submitted.id}）。") from exc
        if job.status == "unknown":
            raise note_progress.NoteTrackingError(f"GCC 工作狀態不明（{job.id}）。")
        note_progress.checkpoint()
        if job.status == "completed":
            return (job.result.get("text") or "").strip()
        error = job.error or f"Inference {job.status}"
        if (job.status != "failed" or attempt == 2
                or not any(f"HTTP {code}" in error for code in (500, 502, 503, 504))):
            raise RuntimeError(error)
        time.sleep(5 * (attempt + 1))
    raise AssertionError("inference retry loop exhausted")


def chat(system: str, user: str, max_tokens: int = 1500, retries: int = 3) -> str:
    body = {"model": config.CHAT_MODEL, "temperature": 0.0, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if config.REASONING_EFFORT:
        body["reasoning_effort"] = config.REASONING_EFFORT
    if os.environ.get("TAG_GCC_SOURCE"):
        return gcc_chat(config.CHAT_API, body, os.environ.get("TAG_CHAT_API_TOKEN", ""))
    err = None
    for i in range(retries):
        try:
            d = _post(f"{config.CHAT_API}/chat/completions", body,
                      token=os.environ.get("TAG_CHAT_API_TOKEN", ""))
            return (d["choices"][0]["message"].get("content") or "").strip()
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"chat failed: {err}")


_MISSING_OPEN_QUOTE = re.compile(r'("[A-Za-z_]+"\s*:\s*)(?=[^\s"\[\]{}0-9\-tfn])')
_DOUBLE_OPEN_BRACE = re.compile(r'\{(\s*)\{')  # 合法 JSON 中 { 後不可能緊接 {(需先有 key)


def parse_json(text: str):
    """依序嘗試:① 原樣、只從最先出現的括號解析 ② 修補常見格式錯誤後同上 ③ 原寬鬆解析。
    修補:值缺開頭引號,如 "definition":將…" → "definition":"將…";陣列元素多一個開頭 { 如 [{ {"level":…} ]
    (qwen 偶發,且對同一輸入會穩定重現)。
    不先走寬鬆解析,是因為外層物件壞掉時它會退而抓到內層的陣列(如 domains),回傳錯誤形狀。"""
    fixed = _DOUBLE_OPEN_BRACE.sub(r'{\1', _MISSING_OPEN_QUOTE.sub(r'\1"', text))
    for t in (text, fixed):
        try:
            j = _parse_json_raw(t, first_only=True)
        except ValueError:
            continue
        if t is fixed and isinstance(j, dict):
            j = _drop_early_close(t) or j
        return j
    return _parse_json_raw(text)


def _drop_early_close(text: str):
    """外層物件被多餘的 } 提早關閉(後面還接著 , "key":)→ 刪掉那個 } 再解析,最多 3 次。"""
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.M)
    t = t[t.find("{"):]
    dec = json.JSONDecoder()
    for _ in range(3):
        try:
            obj, end = dec.raw_decode(t)
        except ValueError:
            return None
        if not re.match(r'\s*,\s*"', t[end:]):
            return obj
        t = t[:end - 1] + t[end:]
    return None


def _parse_json_raw(text: str, first_only: bool = False):
    """容忍 ```json 圍欄與前後雜訊,取第一個完整 JSON 物件/陣列。"""
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.M)
    starts = sorted((t.find(o), o, c) for o, c in (("{", "}"), ("[", "]")) if t.find(o) >= 0)
    for s, opener, closer in starts:   # 以先出現的括號為準(陣列內含物件時不可先抓 {)
        depth, in_str, esc = 0, False, False
        for i in range(s, len(t)):
            c = t[i]
            if in_str:
                esc = (c == "\\") and not esc
                if c == '"' and not esc:
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == opener:
                depth += 1
            elif c == closer:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(t[s:i + 1])
                    except json.JSONDecodeError:
                        break
        if first_only:
            break
    raise ValueError(f"no JSON in: {text[:200]}")


def chat_json(system: str, user: str, max_tokens: int = 1500):
    """失敗時把錯誤回饋給模型重試一次。"""
    out = chat(system, user, max_tokens)
    try:
        return parse_json(out)
    except ValueError:
        out = chat(system, user + "\n\n上次輸出不是合法 JSON。只輸出 JSON,不要任何其他文字。", max_tokens)
        return parse_json(out)


def chat_obj(system: str, user: str, max_tokens: int = 1500) -> dict:
    """期望 JSON 物件的呼叫:模型偶爾包成 [{...}] → 取第一個物件;其他形狀視為失敗。"""
    j = chat_json(system, user, max_tokens)
    if isinstance(j, list):
        j = next((x for x in j if isinstance(x, dict)), None)
    if not isinstance(j, dict):
        raise ValueError(f"expected JSON object, got {type(j).__name__}")
    return j


def embed(texts: list[str], batch: int = 32) -> np.ndarray:
    """回傳 L2 正規化後的 float32 矩陣(cos = 內積)。"""
    out: list[list[float]] = []
    for i in range(0, len(texts), batch):
        d = _post(f"{config.EMB_API}/embeddings", {"model": config.EMB_MODEL, "input": texts[i:i + batch]})
        out += [e["embedding"] for e in sorted(d["data"], key=lambda e: e["index"])]
    m = np.asarray(out, dtype=np.float32)
    if len(m):
        m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
    return m


def tag_embed_text(name_zh: str, name_en: str, definition: str) -> str:
    """送進 embedding 的文字格式(改這裡要 bump config.EMB_VERSION)。"""
    names = " / ".join(x for x in (name_zh, name_en) if x)
    return f"{names}: {definition}" if definition else names
