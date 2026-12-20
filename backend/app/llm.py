"""LLM provider 抽象層。

把原 rag/server.py 的 `_post` / `chat` / `_emb_query` 邏輯(打 OpenAI 相容端點的
/chat/completions 與 /embeddings)封裝成可替換的 provider，並支援：
- 針對長文寫作動態覆寫 `temperature`、`reasoning_effort` 與 `model`
- 雲端模型 (`openai:…` / `gemini:…` / `openrouter:…`)，見 pipelines/cloud_llm.py
- 選用本機已登入的 Claude Code Headless (`claude:sonnet` / `claude:opus` / `claude:haiku`) 作為寫作引擎
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator, Protocol
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from pipelines import cloud_llm


def _estimate_prompt_tokens(system: str, user: str) -> int:
    combined = f"{system}\n{user}"
    cjk_chars = len(re.findall(r"[\u3000-\u9fff\uf900-\ufaff\uff00-\uffef]", combined))
    other_chars = max(0, len(combined) - cjk_chars)
    return int(cjk_chars * 0.95 + other_chars * 0.34) + 768


def estimate_num_ctx(system: str, user: str, max_tokens: int) -> int:
    """依中英文字元比例精準估算 GCC context_length（對齊 Qwen3 實測分詞率，避免誤觸 64k 導致 24GB 顯卡 OOM）。"""
    prompt_tokens = _estimate_prompt_tokens(system, user)
    needed = prompt_tokens + max(max_tokens, 1024)
    for bucket in (8192, 16384, 32768, 65536, 131072, 262144):
        if needed <= bucket:
            return bucket
    return 262144


def find_claude_binary() -> str | None:
    explicit = os.environ.get("DKOL_CLAUDE_BIN") or os.environ.get("CLAUDE_BIN")
    found = explicit or shutil.which("claude")
    if found and Path(found).is_file():
        return found
    home = Path.home()
    bundled = sorted(
        home.glob(".vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for cand in [home / ".local/bin/claude", home / ".claude/local/claude", *bundled]:
        if cand.is_file():
            return str(cand)
    return None


def claude_cli_chat(
    system: str,
    user: str,
    *,
    model: str = "sonnet",
    schema: dict[str, Any] | None = None,
    reasoning_effort: str | None = "off",
    timeout: int = 300,
) -> str:
    """Invoke sandboxed `claude -p` headless CLI (no tools, no MCP, no session persistence)."""
    binary = find_claude_binary()
    if not binary:
        raise RuntimeError("找不到 claude 執行檔；請改用 GCC 本機模型或安裝 Claude Code。")
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k != "CLAUDECODE" and (not k.startswith("CLAUDE_CODE_") or k == "CLAUDE_CODE_OAUTH_TOKEN")
    }
    eff = (reasoning_effort or "").strip().lower()
    if eff in ("", "off", "none"):
        clean_env["MAX_THINKING_TOKENS"] = "0"
    elif eff == "low":
        clean_env["MAX_THINKING_TOKENS"] = "2048"
    with tempfile.TemporaryDirectory(prefix="atlas-claude-") as cwd:
        sys_file = Path(cwd) / "system.txt"
        sys_file.write_text(system, encoding="utf-8")
        cmd = [
            binary,
            "-p",
            "--output-format",
            "json",
            "--model",
            model,
            "--system-prompt-file",
            str(sys_file),
            "--tools",
            "",
            "--strict-mcp-config",
            "--setting-sources",
            "",
            "--disable-slash-commands",
            "--no-session-persistence",
        ]
        # Do NOT pass --json-schema alongside --tools "": Claude CLI implements --json-schema via a
        # structured-output tool call, which deadlocks when tools are disabled; system prompt already carries schema.
        _ = schema
        done = subprocess.run(
            cmd,
            cwd=cwd,
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=timeout,
            input=user,
        )
    result: dict[str, Any] | None = None
    raw_out = (done.stdout or "").strip()
    if raw_out:
        try:
            parsed = json.loads(raw_out)
            if isinstance(parsed, dict):
                result = parsed
        except ValueError:
            for line in raw_out.splitlines():
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if isinstance(ev, dict) and ev.get("type") == "result":
                    result = ev
    if result is None or result.get("is_error"):
        detail = (result or {}).get("result") or done.stderr.strip() or f"exit {done.returncode}"
        raise RuntimeError(f"claude -p 失敗：{str(detail)[:300]}")
    if schema and result.get("structured_output") is not None:
        return json.dumps(result["structured_output"], ensure_ascii=False)
    return str(result.get("result") or "").strip()


class LLMProvider(Protocol):
    """檢索核心(Store)依賴的最小 LLM 介面。"""

    def chat(
        self,
        system: str,
        user: str,
        max_tokens: int = 2500,
        *,
        num_ctx: int | None = None,
        sla_class: str | None = None,
        priority: int | None = None,
        timeout_seconds: int | None = None,
        temperature: float = 0.0,
        reasoning_effort: str | None = None,
        model: str | None = None,
        schema: dict[str, Any] | None = None,
        messages: list[dict[str, str]] | None = None,
    ) -> str: ...

    def chat_stream(
        self,
        system: str,
        user: str,
        max_tokens: int = 2500,
        *,
        temperature: float = 0.0,
        reasoning_effort: str | None = None,
        model: str | None = None,
        timeout_seconds: int | None = None,
        sla_class: str | None = None,
        priority: int | None = None,
        messages: list[dict[str, str]] | None = None,
    ) -> Iterator[str]: ...

    def embed(self, text: str) -> np.ndarray:
        """回傳單一 query 的 L2-normalized float32 向量。"""
        ...

    def set_embedding(self, api: str, model: str, send_task: bool = False) -> None: ...


class OutputLimit(RuntimeError):
    """The provider explicitly reported that generation hit its token budget."""


def stream_answer(llm: LLMProvider, prep: dict) -> Iterator[str]:
    """Continue only length-limited replies, preserving the original evidence and question."""
    messages = prep["messages"]
    tail = ""
    for attempt in range(4):
        pending = ""
        emitted = False
        limited = False
        try:
            for chunk in llm.chat_stream(
                prep["system"], "", prep.get("max_tokens", 8192),
                reasoning_effort=prep.get("reasoning_effort"),
                model=prep["model"], messages=messages, sla_class="realtime", priority=10,
            ):
                if attempt and not emitted:
                    pending += chunk
                    if len(pending) < 128:
                        continue
                    chunk = _without_overlap(tail, pending)
                    pending = ""
                if chunk:
                    emitted = True
                    tail = (tail + chunk)[-4000:]
                    yield chunk
        except OutputLimit:
            limited = True
        if pending:
            chunk = _without_overlap(tail, pending)
            if chunk:
                emitted = True
                tail = (tail + chunk)[-4000:]
                yield chunk
        if not emitted:
            raise RuntimeError("模型未產生新的回答內容，請重試。")
        if not limited:
            return
        messages = [*prep["messages"], {"role": "assistant", "content": tail},
                    {"role": "user", "content": "上段輸出因長度限制中斷。從最後一個字後直接續寫至完成，"
                     "保留原本的格式與引用，勿重複前文、加開場白或重述問題。"}]
    raise OutputLimit("已自動續寫三次，仍達到模型輸出上限，回答尚未完成。")


def _without_overlap(tail: str, text: str) -> str:
    for size in range(min(len(text), len(tail), 128), 7, -1):
        if tail.endswith(text[:size]):
            return text[size:]
    return text


def _check_finish(reason: str | None) -> None:
    if reason in ("length", "max_tokens", "max_output_tokens"):
        raise OutputLimit("模型達到輸出上限")
    if reason and reason not in ("stop", "end_turn", "eos", "eos_token"):
        raise RuntimeError(f"模型未正常完成回答（{reason}）")


class LMStudioProvider:
    """本地 LM Studio / GCC(OpenAI 相容 API)，亦可按請求切換 `claude:<model>`。"""

    def __init__(
        self,
        api: str,
        chat_model: str,
        emb_model: str,
        reasoning_effort: str = "",
        emb_api: str = "",
        api_token: str = "",
    ):
        self.api = api.rstrip("/")
        self.emb_api = (emb_api or api).rstrip("/")
        self.chat_model = chat_model
        self.emb_model = emb_model
        self.emb_send_task = False
        self.reasoning_effort = reasoning_effort
        self.api_token = api_token

    def _post(
        self, base: str, path: str, body: dict, timeout: int = 360, auth: bool = False, tries: int = 3
    ) -> dict:
        headers = {"Content-Type": "application/json"}
        if auth and self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"
        data = json.dumps(body).encode()
        for attempt in range(tries):
            try:
                req = Request(f"{base}{path}", data=data, headers=headers)
                with urlopen(req, timeout=timeout) as r:
                    return json.load(r)
            except HTTPError as exc:
                if exc.code < 500 or attempt == tries - 1:
                    raise
            except OSError:
                if attempt == tries - 1:
                    raise
            time.sleep(3 * (attempt + 1))
        raise RuntimeError("unreachable")

    def chat(
        self,
        system: str,
        user: str,
        max_tokens: int = 2500,
        *,
        num_ctx: int | None = None,
        sla_class: str | None = None,
        priority: int | None = None,
        timeout_seconds: int | None = None,
        temperature: float = 0.0,
        reasoning_effort: str | None = None,
        model: str | None = None,
        schema: dict[str, Any] | None = None,
        messages: list[dict[str, str]] | None = None,
    ) -> str:
        eff_model = (model or "").strip() or self.chat_model
        if eff_model.startswith("gcc:"):
            eff_model = eff_model.split(":", 1)[1].strip() or self.chat_model
        eff_timeout = timeout_seconds or 420
        eff_reasoning = self.reasoning_effort if reasoning_effort is None else reasoning_effort
        if eff_model.startswith("claude:"):
            c_model = eff_model.split(":", 1)[1].strip() or "sonnet"
            c_user = user
            if messages:
                hist = "\n\n".join(
                    f"[{'使用者' if m.get('role') == 'user' else '助理'}]\n{m.get('content', '')}"
                    for m in messages[:-1]
                )
                if hist:
                    c_user = f"=== 先前對話 ===\n{hist}\n\n=== 本輪問題 ===\n{messages[-1].get('content', user)}"
            return claude_cli_chat(
                system,
                c_user,
                model=c_model,
                schema=schema,
                reasoning_effort=eff_reasoning,
                timeout=eff_timeout,
            )

        msg_list = [{"role": "system", "content": system}]
        if messages:
            msg_list.extend(messages)
        else:
            msg_list.append({"role": "user", "content": user})
        all_user_text = "\n".join(m.get("content", "") for m in msg_list[1:])

        if cloud_llm.split(eff_model):
            return cloud_llm.text({"model": eff_model, "messages": msg_list, "max_tokens": max_tokens,
                                   "temperature": temperature, "reasoning_effort": eff_reasoning},
                                  timeout=eff_timeout)

        if num_ctx is None:
            p_toks = _estimate_prompt_tokens(system, all_user_text)
            # Keep 27B/35B models inside 32k KV cache on 24GB GPUs whenever prompt fits with >=4.5k headroom
            if p_toks <= 28000 and p_toks + max_tokens > 32768:
                max_tokens = max(4096, 32768 - p_toks)
        eff_ctx = num_ctx or estimate_num_ctx(system, all_user_text, max_tokens)
        payload: dict[str, Any] = {
            "model": eff_model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "num_ctx": eff_ctx,
            "context_length": eff_ctx,
            "timeout_seconds": eff_timeout,
            "messages": msg_list,
        }
        if eff_reasoning and eff_reasoning != "auto":
            payload["reasoning_effort"] = eff_reasoning
        if sla_class:
            payload["sla_class"] = sla_class
        if priority is not None:
            payload["priority"] = priority
        d = self._post(self.api, "/chat/completions", payload, timeout=eff_timeout + 45, auth=True)
        return (d["choices"][0]["message"]["content"] or "").strip()

    def chat_stream(
        self,
        system: str,
        user: str,
        max_tokens: int = 2500,
        *,
        temperature: float = 0.0,
        reasoning_effort: str | None = None,
        model: str | None = None,
        timeout_seconds: int | None = None,
        sla_class: str | None = None,
        priority: int | None = None,
        messages: list[dict[str, str]] | None = None,
    ) -> Iterator[str]:
        eff_model = (model or "").strip() or self.chat_model
        if eff_model.startswith("gcc:"):
            eff_model = eff_model.split(":", 1)[1].strip() or self.chat_model
        eff_timeout = timeout_seconds or 420
        eff_reasoning = self.reasoning_effort if reasoning_effort is None else reasoning_effort
        if eff_model.startswith("claude:"):
            yield self.chat(
                system, user, max_tokens, temperature=temperature,
                reasoning_effort=eff_reasoning, model=eff_model,
                timeout_seconds=eff_timeout, messages=messages,
            )
            return

        msg_list = [{"role": "system", "content": system}]
        if messages:
            msg_list.extend(messages)
        else:
            msg_list.append({"role": "user", "content": user})
        if cloud_llm.split(eff_model):
            response = cloud_llm.open_chat(
                {"model": eff_model, "messages": msg_list, "max_tokens": max_tokens, "stream": True,
                 "temperature": temperature, "reasoning_effort": eff_reasoning},
                timeout=eff_timeout,
            )
        else:
            all_user_text = "\n".join(m.get("content", "") for m in msg_list[1:])
            p_toks = _estimate_prompt_tokens(system, all_user_text)
            if p_toks <= 28000 and p_toks + max_tokens > 32768:
                max_tokens = max(4096, 32768 - p_toks)
            eff_ctx = estimate_num_ctx(system, all_user_text, max_tokens)
            payload: dict[str, Any] = {
                "model": eff_model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "num_ctx": eff_ctx,
                "context_length": eff_ctx,
                "timeout_seconds": eff_timeout,
                "stream": True,
                "messages": msg_list,
            }
            if eff_reasoning and eff_reasoning != "auto":
                payload["reasoning_effort"] = eff_reasoning
            if sla_class:
                payload["sla_class"] = sla_class
            if priority is not None:
                payload["priority"] = priority
            headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
            if self.api_token:
                headers["Authorization"] = f"Bearer {self.api_token}"
            req = Request(f"{self.api}/chat/completions", data=json.dumps(payload).encode(), headers=headers)
            response = urlopen(req, timeout=eff_timeout + 45)
        with response as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/event-stream" not in ctype:
                d = json.loads(resp.read().decode("utf-8", errors="replace"))
                if d.get("error"):
                    raise RuntimeError("模型請求失敗：" + str(d["error"])[:250])
                choice = (d.get("choices") or [{}])[0]
                txt = (choice.get("message", {}).get("content") or "").strip()
                if txt:
                    yield txt
                _check_finish(choice.get("finish_reason"))
                return
            reason = None
            done = False
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    done = True
                    break
                try:
                    ev = json.loads(body)
                except ValueError:
                    continue
                if ev.get("error"):
                    raise RuntimeError("模型串流失敗：" + str(ev["error"])[:250])
                choice = (ev.get("choices") or [{}])[0]
                reason = choice.get("finish_reason") or reason
                delta = choice.get("delta") or {}
                chunk = delta.get("content")
                if chunk:
                    yield chunk
            _check_finish(reason)
            if not done and not reason:
                raise RuntimeError("模型連線中斷，回答尚未完成。")

    def set_embedding(self, api: str, model: str, send_task: bool = False) -> None:
        self.emb_api = api.rstrip("/")
        self.emb_model = model
        self.emb_send_task = send_task

    def embed(self, text: str) -> np.ndarray:
        body: dict[str, Any] = {"model": self.emb_model, "input": [text]}
        if self.emb_send_task:
            body["task"] = "query"
        v = np.asarray(
            self._post(
                self.emb_api,
                "/embeddings",
                body,
                timeout=60,
            )["data"][0]["embedding"],
            dtype=np.float32,
        )
        return v / max(np.linalg.norm(v), 1e-9)


def build_provider(settings) -> LLMProvider:
    """依 config 建立 provider。"""
    return LMStudioProvider(
        api=settings.LLM_API_BASE,
        chat_model=settings.CHAT_MODEL,
        emb_model=settings.EMB_MODEL,
        reasoning_effort=settings.REASONING_EFFORT,
        emb_api=settings.EMB_API_BASE,
        api_token=settings.GCC_API_TOKEN,
    )
