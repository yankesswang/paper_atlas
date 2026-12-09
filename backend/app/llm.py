"""LLM provider 抽象層。

把原 rag/server.py 的 `_post` / `chat` / `_emb_query` 邏輯(打 OpenAI 相容端點的
/chat/completions 與 /embeddings)封裝成可替換的 provider。目前只有本地 LM Studio
實作;日後要接雲端(Anthropic / OpenAI 相容雲服務)只要新增一個 Provider 類別、
在 build_provider() 加分支即可,Store 完全不需改動。
"""
from __future__ import annotations

import json
from typing import Protocol
from urllib.request import Request, urlopen

import numpy as np


class LLMProvider(Protocol):
    """檢索核心(Store)依賴的最小 LLM 介面。"""

    def chat(self, system: str, user: str, max_tokens: int = 2500) -> str: ...

    def embed(self, text: str) -> np.ndarray:
        """回傳單一 query 的 L2-normalized float32 向量。"""
        ...


class LMStudioProvider:
    """本地 LM Studio / GCC(OpenAI 相容 API)。支援 chat 與 embedding 分離端點。"""

    def __init__(self, api: str, chat_model: str, emb_model: str,
                 reasoning_effort: str = "", emb_api: str = "",
                 api_token: str = ""):
        self.api = api.rstrip("/")
        self.emb_api = (emb_api or api).rstrip("/")
        self.chat_model = chat_model
        self.emb_model = emb_model
        # 推理模型(qwen3.x)用:off/none/low/...;空 = 不傳
        self.reasoning_effort = reasoning_effort
        self.api_token = api_token

    def _post(self, base: str, path: str, body: dict, timeout: int = 300,
              auth: bool = False) -> dict:
        headers = {"Content-Type": "application/json"}
        if auth and self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"
        req = Request(f"{base}{path}", data=json.dumps(body).encode(),
                      headers=headers)
        with urlopen(req, timeout=timeout) as r:
            return json.load(r)

    def chat(self, system: str, user: str, max_tokens: int = 2500) -> str:
        d = self._post(self.api, "/chat/completions", {
            "model": self.chat_model, "temperature": 0.0, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            **({"reasoning_effort": self.reasoning_effort}
               if self.reasoning_effort else {})}, auth=True)
        return (d["choices"][0]["message"]["content"] or "").strip()

    def embed(self, text: str) -> np.ndarray:
        v = np.asarray(
            self._post(self.emb_api, "/embeddings",
                       {"model": self.emb_model, "input": [text]},
                       timeout=60)["data"][0]["embedding"],
            dtype=np.float32)
        return v / max(np.linalg.norm(v), 1e-9)


def build_provider(settings) -> LLMProvider:
    """依 config 建立 provider。目前僅本地;預留雲端分支。"""
    # 未來:if settings.LLM_PROVIDER == "cloud": return CloudProvider(...)
    return LMStudioProvider(
        api=settings.LLM_API_BASE,
        chat_model=settings.CHAT_MODEL,
        emb_model=settings.EMB_MODEL,
        reasoning_effort=settings.REASONING_EFFORT,
        emb_api=settings.EMB_API_BASE,
        api_token=settings.GCC_API_TOKEN,
    )
