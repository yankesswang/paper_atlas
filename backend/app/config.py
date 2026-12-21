"""服務設定，與管線共用 backend/.env 和 MongoDB 設定。"""
from __future__ import annotations

from pipelines.config import MongoSettings


class Settings(MongoSettings):
    # ── LLM(本地 LM Studio / GCC,OpenAI 相容)──
    LLM_API_BASE: str = "http://10.8.22.76:1234/v1"
    # Embedding 專用端點;留空 = 沿用 LLM_API_BASE(例如 chat 走 GCC、embedding 走 LM Studio)
    EMB_API_BASE: str = ""
    CHAT_MODEL: str = "gpt-oss-20b"
    EMB_MODEL: str = "text-embedding-nomic-embed-text-v1.5"
    # 推理模型(qwen3.x)的 reasoning_effort(off/none/low/medium...);空 = 不傳
    REASONING_EFFORT: str = ""

    # ── GPU Control Center (深度筆記) ──
    GCC_URL: str = "http://127.0.0.1:8088"
    ARTICLE_IMAGE_MODEL: str = "comfyui:minimax_h3_image_pruned_int8_convrot.safetensors"
    GCC_API_TOKEN: str = ""
    NOTE_CHAT_MODEL: str = "qwen3.8-27b"
    NOTE_VISION_MODEL: str = "qwen3.5-4b"
    # X 長文寫作引擎：留空沿用 CHAT_MODEL（如 qwen3.8-27b），亦可指定 claude:sonnet / claude:opus
    WRITER_MODEL: str = ""
    WRITER_REASONING_EFFORT: str = "off"
    # 網址收錄的組稿模型，留空使用 CHAT_MODEL。
    PAPER_IMPORT_COMPOSE_MODEL: str = ""
    PAPER_IMPORT_EXTRACT_MODEL: str = ""

    # 沿用既有帳號的收藏資料（預設對應原本的 admin）。
    LIBRARY_OWNER: str = "admin"

    # ── 會議匯入管線(/api/venues 觸發的背景工作)──
    # 管線腳本所在的 repo 根目錄;留空 = backend/ 的上一層
    PIPELINE_ROOT: str = ""
    # 執行管線腳本的 Python;留空 = 與 backend 相同的直譯器
    PIPELINE_PYTHON: str = ""
    # 分類 / LLM 相關判定用的 chat 端點與模型(對齊各腳本原本的預設)
    PIPELINE_CHAT_API: str = "http://10.8.22.92:1234/v1"
    PIPELINE_CHAT_MODEL: str = "openai/gpt-oss-20b"
    # 建索引(embedding)與技術標籤用的端點;留空 = LLM_API_BASE
    PIPELINE_EMB_API: str = ""
    # 新會議資料夾的預設父目錄
    PIPELINE_DATA_DIR: str = "~/Documents"

    # ── Repo 解析(/api/repos,DeepWiki MCP)──
    # AI Digest 寫入的 GitHub 筆記資料夾,作為「從既有筆記挑選」的來源
    REPO_NOTES_DIR: str = "~/Documents/arthurwang_DB/AI Knowledge/GitHub"
    NEWS_NOTES_DIR: str = "~/Documents/arthurwang_DB/AI Knowledge/新聞庫"  # 新聞庫 Markdown（Obsidian）
    # 選填:提高 GitHub API 額度(未設定為每小時 60 次)
    GITHUB_TOKEN: str = ""
    # DeepWiki 沒有索引時的本地備案:clone repo → 挑重要檔案 → 本地 LLM 回答同一套題組
    REPO_FALLBACK: bool = True
    # 留空 = CHAT_MODEL;可改 claude:sonnet(context 大、品質高,但原始碼摘錄會送到 Anthropic)
    REPO_FALLBACK_MODEL: str = ""
    # 原始碼摘錄字元上限;預設對齊 27B 模型 32k context(約 2.2 萬 token + 5k 回答空間)
    REPO_FALLBACK_CONTEXT_CHARS: int = 70000
    REPO_FALLBACK_WORKERS: int = 2

    # CORS 允許來源(逗號分隔);dev 預設放行 Vite。
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"

    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]


settings = Settings()
