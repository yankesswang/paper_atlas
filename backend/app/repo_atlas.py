"""GitHub repo 解析：透過 DeepWiki MCP 挖出 repo 的運作方式、架構圖與關鍵檔案。

流程：GitHub API 取基本資料 → DeepWiki read_wiki_structure 取 wiki 目錄
     → 以固定題組並行呼叫 ask_wiki_question，每題一個段落：白話說明、核心運作方式、
       厲害之處與可借鏡，其後為架構、執行流程（含 mermaid 圖）等技術段落。
結果存在 MongoDB：
  repo_atlas  {_id: "owner/repo"(小寫), repo, status, meta, toc, sections[],
               progress{done,total}, error, created, updated}
DeepWiki 公開 MCP 不需 API key；回答已由 DeepWiki 依原始碼檢索，品質遠高於只讀 README。
"""
from __future__ import annotations

import http.client
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger(__name__)

DEEPWIKI_MCP = "https://mcp.deepwiki.com/mcp"
GITHUB_API = "https://api.github.com/repos/"
ASK_TIMEOUT = 300
RETRY_BACKOFF = 5  # 秒，第 n 次重試等 n 倍
UA = "paper-atlas-repo-atlas"

_STYLE = (
    "請用繁體中文（台灣用語）回答，具體引用原始碼路徑（相對 repo 根目錄）與類別/函式名稱，"
    "不要空泛描述。mermaid flowchart 的節點標籤用雙引號包住（例如 A[\"名稱\"]）；"
    "sequenceDiagram 的參與者請寫成 participant A as 名稱，名稱與訊息文字都不要加引號。"
)

# 所有題目共用的排版要求：粗體結論先行 + callout 標重點，方便掃讀（前端 MarkdownMath 支援 Obsidian callout）
_FORMAT = (
    "\n排版規則（請嚴格遵守，方便快速掃讀）：\n"
    "- 每個條列或段落開頭先寫一句 **粗體結論**（25 字以內），後面再補充說明；不要寫超過 3 行的大段文字。\n"
    "- 關鍵名詞、數字與取捨用 **粗體**，但一段最多 2 處，避免整段都是粗體；"
    "專有名詞第一次出現時用「中文（English）」寫法。\n"
    "- 程式碼識別字、指令與路徑用 `反引號`。\n"
    "- 用 Obsidian callout 標出重點，各自獨立成段：一句話總結用「> [!abstract] 一句話」、"
    "可借鏡或實用技巧用「> [!tip] 可借鏡」、限制或風險用「> [!warning] 注意」。\n"
    "- 小標題用 ###。"
)
_PLAIN_STYLE = "請用繁體中文（台灣用語）回答，簡潔、多用條列。"
_IDEA_STYLE = (
    "請用繁體中文（台灣用語）回答。重點放在想法與取捨，程式碼位置只在佐證時附上，不要逐檔流水帳。"
    "mermaid flowchart 的節點標籤用雙引號包住（例如 A[\"名稱\"]）。"
)

# (key, 段落標題, 問題, 附加的回答風格)
# 頁面重點：白話說明 → 核心運作方式（附比喻與實際資料）→ 實例走一遍 → 厲害之處與可借鏡（附 Python 範例）；\n# 其餘為讀原始碼用的技術段落。
QUESTIONS: list[tuple[str, str, str, str]] = [
    ("plain", "這是什麼",
     "請用完全不懂程式的人也能看懂的白話回答，不要提類別、函式名稱或檔案路徑：\n"
     "1) 一句話說明這是什麼東西。\n"
     "2) 它屬於哪一類東西（例如 AI 寫程式助手、聊天機器人、自動化工具、開發框架、函式庫、資源清單、教學）？"
     "最接近哪個大家熟悉的知名產品或專案（請直接點名，例如 Claude Code、Codex、Cursor、ChatGPT、LangChain、Zapier）？"
     "相同處與最大的差別是什麼？\n"
     "3) 實際使用情境：使用者從安裝、打開到完成一件事，具體會輸入什麼、看到什麼。\n"
     "4) 它能幫誰解決什麼問題？不適合誰？\n"
     "5) 一句話總結為什麼值得關注。", _PLAIN_STYLE),
    ("core", "核心運作方式",
     "請說明這個專案的「核心運作方式」：不是列出模組，而是它靠哪 3–5 個關鍵機制或核心想法運作起來。\n"
     "每個機制請包含：\n"
     "1) 白話來說它是什麼；\n"
     "2) 生活化比喻：用一句日常生活的事物類比（例如記帳本、餐廳點餐、門禁），標為「比喻：」；\n"
     "3) 實例：用一個具體的小任務走一遍，並用程式碼區塊列出這個機制實際處理的資料長什麼樣"
     "（例如事件紀錄、訊息 JSON、設定檔，可簡化，但格式要貼近專案真實格式）；\n"
     "4) 為什麼要這樣設計、解決了什麼問題；5) 對應的關鍵程式碼位置。\n"
     "最後附一張只畫核心機制的簡化 mermaid flowchart（10 個節點以內）。", _IDEA_STYLE),
    ("example", "實例走一遍",
     "請用「實例走一遍」的方式讓讀者真正看懂這個專案：\n"
     "挑一個最典型、具體的實際任務（請寫出使用者實際輸入的那句話或指令；"
     "若 repo 內有測試快照、範例或文件中的真實紀錄，優先使用），從頭到尾走一遍專案內部實際會發生什麼，共 5–8 步。\n"
     "每一步包含：1) 這一步發生了什麼（白話一句）；"
     "2) 這一步實際的資料長什麼樣：用程式碼區塊列出簡化後的真實格式"
     "（例如訊息 JSON、事件紀錄、工具呼叫參數、設定檔、API 請求或回應）；3) 由哪個元件負責（附路徑）。\n"
     "最後說明使用者最終看到的結果長什麼樣。", _IDEA_STYLE),
    ("insights", "厲害之處與可借鏡",
     "請分析這個專案「厲害在哪、有什麼可以借鏡」：\n"
     "1) 跟同類專案相比（請直接點名同類的知名專案），它最厲害或最不尋常的 2–4 個設計是什麼？"
     "為什麼這樣做比較好、難在哪裡？\n"
     "2) 可以借鏡套用到自己專案的做法，列 5–8 點。每點包含：做法是什麼、適合用在什麼情境、"
     "套用前 vs 套用後（各一句話對比）、要付出的代價。\n"
     "其中最重要的 3 點，各附一段 10–20 行的 Python 極簡範例，示範如何在自己的專案實作；"
     "範例必須體現這個專案自身的核心設計（不要泛用的工程技巧），不需依賴這個專案、接近可執行即可。\n"
     "3) 不建議照抄的部分與已知限制。", _IDEA_STYLE),
    ("overview", "定位與快速上手",
     "這個 repo 要解決什麼問題？請說明：1) 一段話定位與目標使用者；2) 核心概念與專有名詞；"
     "3) 技術棧；4) 安裝並跑起最小範例的實際指令（依 README 與設定檔）。", _STYLE),
    ("architecture", "架構與模組",
     "請說明這個 repo 的整體架構：主要目錄或套件、各自職責、彼此的依賴方向與分層。"
     "最後附一張 mermaid flowchart 架構圖（用 subgraph 分層，節點標上對應路徑）。", _STYLE),
    ("flow", "執行流程",
     "請以最核心的使用情境，從使用者輸入或進入點開始，逐步說明到產出結果的端到端執行流程，"
     "每一步列出經過的關鍵檔案、類別或函式。最後附一張 mermaid sequenceDiagram。", _STYLE),
    ("files", "關鍵檔案導讀",
     "如果要讀懂這個 repo 的原始碼，應該依序閱讀哪 8–12 個檔案？"
     "請用 Markdown 表格列出：順序、檔案路徑、職責、閱讀時要注意的重點。", _STYLE),
]

_REPO_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})/[A-Za-z0-9._-]{1,100}$")


class RepoAtlasError(RuntimeError):
    pass


class ContextTooLong(RepoAtlasError):
    """本地模型載入的 context 放不下這份摘錄；改用較短的摘錄重試。"""


def parse_repo(raw: str) -> str:
    """接受 owner/repo、GitHub/DeepWiki 網址或 git clone 網址，回傳 owner/repo。"""
    s = (raw or "").strip()
    m = re.match(r"^(?:https?://)?(?:www\.)?(?:github\.com|deepwiki\.com|gitdiagram\.com)/([^/\s?#]+)/([^/\s?#]+)", s)
    if m:
        s = f"{m.group(1)}/{m.group(2)}"
    else:
        m = re.match(r"^git@github\.com:([^/\s]+)/([^/\s]+)$", s)
        if m:
            s = f"{m.group(1)}/{m.group(2)}"
    s = re.sub(r"\.git$", "", s.strip("/"))
    if not _REPO_RE.match(s) or s.split("/")[1] in (".", ".."):
        raise ValueError(f"無法辨識的 GitHub repo：{raw!r}（請輸入 owner/repo 或 GitHub 網址）")
    return s


def repo_key(repo: str) -> str:
    return repo.lower()


# ── DeepWiki MCP（streamable HTTP，回應為 SSE）──

def _mcp_call(tool: str, args: dict[str, Any], timeout: int = ASK_TIMEOUT, retries: int = 2) -> str:
    """呼叫 DeepWiki MCP 工具；連線中斷、5xx、429 等暫時性錯誤會退避重試。"""
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                       "params": {"name": tool, "arguments": args}}).encode()
    last: Exception | None = None
    for attempt in range(retries + 1):
        if attempt:
            time.sleep(RETRY_BACKOFF * attempt)
        req = urllib.request.Request(DEEPWIKI_MCP, data=body, method="POST", headers={
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": UA,
        })
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            last = RepoAtlasError(f"DeepWiki 回應 HTTP {e.code}")
            if e.code == 429 or e.code >= 500:
                continue
            raise last from e
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as e:
            # IncompleteRead 等：SSE 串流中途被切斷
            last = RepoAtlasError(f"DeepWiki 連線中斷：{type(e).__name__} {e}".strip())
            continue
        try:
            return _parse_mcp_result(raw)
        except RepoAtlasError as e:
            if "沒有回傳結果" not in str(e):  # 工具明確回報的錯誤（如 repo 不存在）不重試
                raise
            last = e
    assert last is not None
    raise last


def _parse_mcp_result(raw: str) -> str:
    """從 SSE（或純 JSON）回應中找出 id=1 的結果；略過進度通知。"""
    payloads = [ln[5:].strip() for ln in raw.splitlines() if ln.startswith("data:")]
    if not payloads and raw.strip().startswith("{"):
        payloads = [raw.strip()]
    for p in payloads:
        try:
            msg = json.loads(p)
        except ValueError:
            continue
        if msg.get("id") != 1:
            continue
        if "error" in msg:
            raise RepoAtlasError(f"DeepWiki 錯誤：{msg['error'].get('message', msg['error'])}")
        res = msg.get("result") or {}
        text = "\n".join(c.get("text", "") for c in res.get("content", []) if c.get("type") == "text").strip()
        if res.get("isError"):
            raise RepoAtlasError(text or "DeepWiki 回傳錯誤")
        return text
    raise RepoAtlasError("DeepWiki 沒有回傳結果")


_SEARCH_LINK = re.compile(r"\n*View this search on DeepWiki:\s*(\S+)\s*$")


_TAIL_JUNK = re.compile(r"\s*</?(?:final|answer|response)\b[^\n]*$", re.I)


def split_answer(text: str) -> tuple[str, str]:
    """把回答末尾的「View this search on DeepWiki: <url>」拆出來，並去掉尾端殘留的標記雜訊。"""
    m = _SEARCH_LINK.search(text)
    md, link = (text[: m.start()], m.group(1)) if m else (text, "")
    return _TAIL_JUNK.sub("", md.strip()).strip(), link


def wiki_structure(repo: str) -> str:
    text = _mcp_call("read_wiki_structure", {"repoName": repo}, timeout=90)
    return re.sub(r"^Available pages for [^\n]*:\s*", "", text).strip()


def ask(repo: str, question: str, style: str = _STYLE) -> tuple[str, str]:
    prompt = f"{question}\n{style}{_FORMAT}"
    return split_answer(_mcp_call("ask_wiki_question", {"repoName": repo, "question": prompt}))


# ── GitHub 基本資料（失敗不影響解析）──

def github_meta(repo: str, token: str = "") -> dict[str, Any]:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": UA}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        with urllib.request.urlopen(urllib.request.Request(GITHUB_API + repo, headers=headers), timeout=20) as r:
            d = json.loads(r.read())
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise RepoAtlasError(f"GitHub 找不到 {repo}（可能是私有或拼錯）") from e
        log.warning("github meta %s: HTTP %s", repo, e.code)
        return {}
    except Exception as e:  # noqa: BLE001 — 只是補充資料
        log.warning("github meta %s: %s", repo, e)
        return {}
    lic = (d.get("license") or {}).get("spdx_id") or ""
    return {
        "full_name": d.get("full_name") or repo,
        "description": d.get("description") or "",
        "stars": d.get("stargazers_count"),
        "forks": d.get("forks_count"),
        "language": d.get("language") or "",
        "license": "" if lic == "NOASSERTION" else lic,
        "topics": d.get("topics") or [],
        "homepage": d.get("homepage") or "",
        "default_branch": d.get("default_branch") or "",
        "pushed_at": (d.get("pushed_at") or "")[:10],
        "archived": bool(d.get("archived")),
    }


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


_LOCAL_SYSTEM = (
    "你是資深軟體架構師兼技術作家，正在幫讀者看懂一個 GitHub repo。"
    "你只能根據使用者提供的「repo 原始碼摘錄」回答；摘錄沒有涵蓋的部分要明說「摘錄中未見」，不可編造檔案、函式或功能。"
    "直接輸出 Markdown 內容，不要開場白或結語。"
)
_THINK = re.compile(r"<think>[\s\S]*?</think>\s*", re.I)

LocalChat = Callable[[str, str], str]


def ask_local(chat: LocalChat, repo: str, context: str, question: str, style: str) -> str:
    user = (f"# repo：{repo}\n\n以下是這個 repo 的原始碼摘錄（檔案樹與重要檔案，部分截斷）：\n\n{context}\n\n"
            f"---\n\n# 問題\n{question}\n{style}{_FORMAT}")
    try:
        out = chat(_LOCAL_SYSTEM, user)
    except Exception as e:  # noqa: BLE001 — provider 例外型別不一，統一轉成段落錯誤
        detail = str(e)
        body = getattr(e, "read", None)
        if callable(body):  # urllib HTTPError：錯誤原因在回應本文
            try:
                detail += " " + body().decode("utf-8", "replace")
            except Exception:  # noqa: BLE001
                pass
        if re.search(r"context[_ ]length|exceed[s_ ]?(the )?(available )?context|context size", detail, re.I):
            raise ContextTooLong(f"模型 context 不足：{detail[:200]}") from e
        raise RepoAtlasError(f"本地 LLM 呼叫失敗：{type(e).__name__} {detail}"[:400]) from e
    md = _TAIL_JUNK.sub("", _THINK.sub("", out or "")).strip()
    if not md:
        raise RepoAtlasError("本地 LLM 沒有回傳內容")
    return md


def _run_questions(answer: Callable[[str, str], tuple[str, str]], save: Callable[[dict[str, Any]], None],
                   workers: int, label: str) -> None:
    """並行回答固定題組；每完成一題就寫回進度，單題失敗只記在該段。"""
    sections: list[dict[str, Any] | None] = [None] * len(QUESTIONS)
    lock = threading.Lock()

    def run(i: int) -> None:
        key, title, q, style = QUESTIONS[i]
        try:
            md, link = answer(q, style)
            sec = {"key": key, "title": title, "md": md, "source_url": link, "error": ""}
        except Exception as e:  # noqa: BLE001 — 單段失敗不影響其他段落
            msg = str(e) if isinstance(e, RepoAtlasError) else f"未預期錯誤：{type(e).__name__} {e}"
            sec = {"key": key, "title": title, "md": "", "source_url": "", "error": msg}
        with lock:
            sections[i] = sec
            done = [s for s in sections if s is not None]
            save({"sections": done, "progress": {"done": len(done), "total": len(QUESTIONS)}})

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run, range(len(QUESTIONS))))

    final = [s for s in sections if s is not None]
    if not any(s["md"] for s in final):
        raise RepoAtlasError(f"{label}所有問題都失敗：" + "；".join(s["error"] for s in final if s["error"])[:500])
    save({"sections": final})


def analyze(repo: str, save: Callable[[dict[str, Any]], None], *, token: str = "",
            workers: int = 4, local_chat: LocalChat | None = None, local_budget: int = 70000,
            local_workers: int = 2, local_model: str = "") -> None:
    """執行一次完整解析；每完成一步就呼叫 save(partial_update) 寫回資料庫。

    優先用 DeepWiki；DeepWiki 沒有索引或連不上時，若有 local_chat 就改走本地備案：
    clone repo → 挑重要檔案組成摘錄 → 由本地 LLM 回答同一套題組。
    """
    meta = github_meta(repo, token)
    if meta.get("full_name") and meta["full_name"].lower() == repo.lower():
        repo = meta["full_name"]  # 用 GitHub 的正式大小寫
    save({"meta": meta, "repo": repo})

    try:
        toc = wiki_structure(repo)
    except RepoAtlasError as e:
        hint = f"可到 https://deepwiki.com/{repo} 建立索引，完成後重新解析即可改用 DeepWiki"
        if local_chat is None:
            raise RepoAtlasError(f"{e}（{hint}）") from e
        _analyze_local(repo, save, local_chat, budget=local_budget, workers=local_workers,
                       model=local_model, reason=f"DeepWiki 無法使用：{str(e)[:200]}", hint=hint)
        return

    save({"toc": toc, "engine": {"kind": "deepwiki", "note": ""}})
    _run_questions(lambda q, style: ask(repo, q, style), save, workers, "DeepWiki ")


def _analyze_local(repo: str, save: Callable[[dict[str, Any]], None], chat: LocalChat, *, budget: int,
                   workers: int, model: str, reason: str, hint: str) -> None:
    from . import repo_source  # 延遲匯入：只有備案路徑需要 git

    base = {"kind": "local", "model": model, "note": reason, "hint": hint}
    save({"toc": "", "engine": {**base, "status": "clone 中"}})
    # 由大到小三種長度：GCC 可能把請求排到 context 較小（如 16k）的節點，放不下就退一級
    budgets = [budget, int(budget * 0.55), int(budget * 0.32)]
    try:
        levels = repo_source.snapshot(repo, budgets)
    except repo_source.RepoSourceError as e:
        raise RepoAtlasError(f"{reason}；本地備案也失敗：{e}") from e
    files = levels[0][1]
    engine = {**base, "files": files, "context_chars": len(levels[0][0]), "reduced": []}
    save({"engine": engine})
    lock = threading.Lock()

    def answer(q: str, style: str) -> tuple[str, str]:
        last: ContextTooLong | None = None
        for i, (ctx, _) in enumerate(levels):
            try:
                md = ask_local(chat, repo, ctx, q, style)
            except ContextTooLong as e:
                last = e
                continue
            if i:
                key = next(k for k, _, qq, _ in QUESTIONS if qq == q)
                with lock:
                    engine["reduced"].append(key)
                    save({"engine": engine})
            return md, ""
        raise RepoAtlasError(f"摘錄縮到最短仍超過模型 context（{last}）")

    _run_questions(answer, save, workers, "本地 LLM ")


# ── 既有 GitHub 筆記（AI Digest 寫入 Obsidian 的 AI Knowledge/GitHub）──

def _frontmatter(text: str) -> dict[str, str]:
    m = re.match(r"^---\n([\s\S]*?)\n---", text)
    out: dict[str, str] = {}
    if m:
        for ln in m.group(1).splitlines():
            kv = re.match(r"^([\w-]+):\s*(.+)$", ln)
            if kv:
                out[kv.group(1)] = kv.group(2).strip().strip('"')
    return out


def note_candidates(notes_dir: Path) -> list[dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not notes_dir.is_dir():
        return []
    for md in notes_dir.rglob("*.md"):
        try:
            fm = _frontmatter(md.read_text(encoding="utf-8")[:4000])
            repo = parse_repo(fm.get("repo") or fm.get("url") or "")
        except (OSError, ValueError):
            continue
        key = repo_key(repo)
        if key in out:
            continue
        title = fm.get("title", "")
        if "：" in title:
            title = title.split("：", 1)[1]
        out[key] = {
            "repo": repo,
            "summary": title,
            "category": fm.get("category", ""),
            "date": fm.get("date", ""),
            "note_path": str(md),
        }
    return sorted(out.values(), key=lambda x: x["date"], reverse=True)
