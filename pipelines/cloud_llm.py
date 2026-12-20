"""雲端模型(OpenAI / Gemini / OpenRouter),皆走 OpenAI 相容的 chat/completions。

模型 id 以供應商為前綴,例如 `openai:<model>`;沒有前綴的 id 一律維持原本的本機路徑。
金鑰放在環境變數或 backend/.env;有填金鑰的供應商才會出現在模型選單。
Embedding 不在此處理:論文庫向量與本機 embedding 模型綁定。
"""
from __future__ import annotations

import json
import re
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from pydantic_settings import BaseSettings, SettingsConfigDict

from pipelines.paths import ROOT

PROVIDERS = {
    "openai": ("OpenAI", "https://api.openai.com/v1"),
    "gemini": ("Google Gemini", "https://generativelanguage.googleapis.com/v1beta/openai"),
    "openrouter": ("OpenRouter", "https://openrouter.ai/api/v1"),
}
# 模型清單中不能拿來做文字問答的型號;pro / codex 僅支援 Responses API。
_NOT_CHAT = re.compile(
    r"audio|realtime|tts|transcribe|image|embed|search|moderation|instruct|codex|deep-research|live|"
    r"-pro(?:-|$)|gpt-3|-\d{4}-\d{2}-\d{2}$"
)
_models_cache: dict[tuple[str, str], tuple[float, list[str]]] = {}


class CloudSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / "backend" / ".env",
                                      env_file_encoding="utf-8", extra="ignore")

    OPENAI_API_KEY: str = ""
    GEMINI_API_KEY: str = ""
    OPENROUTER_API_KEY: str = ""
    # 選單顯示的型號(逗號分隔);留空 = 向供應商查詢(OpenRouter 型號太多,必須指定)
    OPENAI_MODELS: str = ""
    GEMINI_MODELS: str = ""
    OPENROUTER_MODELS: str = ""


def split(model: str | None) -> tuple[str, str] | None:
    """`openai:xxx` → ("openai", "xxx");本機模型回傳 None。"""
    provider, _, name = (model or "").strip().partition(":")
    return (provider, name) if provider in PROVIDERS and name else None


def _key(provider: str) -> str:
    return getattr(CloudSettings(), f"{provider.upper()}_API_KEY").strip()


def request(body: dict) -> Request:
    """把本機格式的 chat body 轉成供應商接受的請求(丟掉 num_ctx、sla_class 等 GCC 欄位)。"""
    provider, name = split(body["model"])
    key = _key(provider)
    if not key:
        raise RuntimeError(f"尚未設定 {provider.upper()}_API_KEY(請填在 backend/.env)。")
    payload = {"model": name, "messages": body["messages"]}
    if body.get("stream"):
        payload["stream"] = True
    max_tokens = body.get("max_tokens")
    temperature = body.get("temperature")
    if provider == "openai":
        # GPT-5 與 o 系列不接受自訂 temperature,且推理 token 會算在輸出上限內。
        reasoning = not name.startswith("gpt-4")
        if max_tokens:
            payload["max_completion_tokens"] = max_tokens + (8000 if reasoning else 0)
        if reasoning:
            temperature = None
            if body.get("reasoning_effort") in ("low", "medium", "high"):
                payload["reasoning_effort"] = body["reasoning_effort"]
    elif max_tokens:
        # Gemini 的思考 token 同樣佔用輸出上限。
        payload["max_tokens"] = max_tokens + (8000 if provider == "gemini" else 0)
    if temperature is not None:
        payload["temperature"] = temperature
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    if body.get("stream"):
        headers["Accept"] = "text/event-stream"
    return Request(f"{PROVIDERS[provider][1]}/chat/completions",
                   data=json.dumps(payload).encode(), headers=headers)


def open_chat(body: dict, timeout: int = 420, tries: int = 3):
    """送出請求並回傳 HTTP response;429 / 5xx 退避重試,錯誤訊息帶上供應商的說明。"""
    provider = split(body["model"])[0]
    label = PROVIDERS[provider][0]
    req = request(body)
    for attempt in range(tries):
        try:
            return urlopen(req, timeout=timeout)
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            retryable = (exc.code == 429 and "insufficient_quota" not in detail) or exc.code >= 500
            if not retryable or attempt == tries - 1:
                raise RuntimeError(f"{label} HTTP {exc.code}:{' '.join(detail.split())[:250]}") from None
        except OSError as exc:
            if attempt == tries - 1:
                raise RuntimeError(f"無法連線到 {label}:{exc}") from None
        time.sleep(3 * (attempt + 1))
    raise AssertionError("unreachable")


def complete(body: dict, timeout: int = 420) -> dict:
    """非串流呼叫,回傳 OpenAI 格式的 response dict。"""
    with open_chat({**body, "stream": False}, timeout) as response:
        return json.load(response)


def text(body: dict, timeout: int = 420) -> str:
    """回傳回答正文;空白回答(推理用光 token、內容過濾)視為失敗。"""
    choice = complete(body, timeout)["choices"][0]
    out = (choice["message"].get("content") or "").strip()
    if not out:
        raise RuntimeError(f"雲端模型未回傳內容(finish={choice.get('finish_reason')})")
    return out


def _list_models(provider: str) -> list[str]:
    settings = CloudSettings()
    if configured := getattr(settings, f"{provider.upper()}_MODELS"):
        return [m.strip() for m in configured.split(",") if m.strip()]
    if provider == "openrouter":
        return []
    key = _key(provider)
    cached = _models_cache.get((provider, key))
    if cached and cached[0] > time.monotonic():
        return cached[1]
    ttl = 600
    try:
        req = Request(f"{PROVIDERS[provider][1]}/models", headers={"Authorization": f"Bearer {key}"})
        with urlopen(req, timeout=8) as response:
            rows = json.load(response)["data"]
        rows.sort(key=lambda row: row.get("created") or 0, reverse=True)
        ids = [row["id"].removeprefix("models/") for row in rows]
        prefix = r"(?:gpt-|o\d)" if provider == "openai" else r"gemini-"
        ids = [i for i in ids if re.match(prefix, i) and not _NOT_CHAT.search(i)]
    except (OSError, ValueError, KeyError, TypeError):
        ids, ttl = [], 30  # 金鑰錯誤或斷網:短暫快取,避免每次開頁面都卡住
    _models_cache[(provider, key)] = (time.monotonic() + ttl, ids)
    return ids


def catalog() -> list[dict[str, str]]:
    """已設定金鑰的供應商模型,供前端選單使用。"""
    return [
        {"id": f"{provider}:{name}", "label": f"{label} · {name}", "group": label, "provider": provider}
        for provider, (label, _) in PROVIDERS.items() if _key(provider)
        for name in _list_models(provider)
    ]
