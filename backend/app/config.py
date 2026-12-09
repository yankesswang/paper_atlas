"""服務設定(pydantic-settings)。環境變數或 .env 覆寫。

沿用既有的 PAPER_PIPELINE_MONGO_URI / PAPER_PIPELINE_DB(db.py 直接讀 os.environ,
這裡再宣告一次讓 /docs 與驗證統一);新增 LLM 與共享收藏設定。
"""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ── 儲存 ──
    PAPER_PIPELINE_MONGO_URI: str = "mongodb://localhost:27017"
    PAPER_PIPELINE_DB: str = "paper_pipeline"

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
    GCC_API_TOKEN: str = ""
    NOTE_CHAT_MODEL: str = "qwen3.8-27b"
    NOTE_VISION_MODEL: str = "qwen3.5-4b"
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

    # CORS 允許來源(逗號分隔);dev 預設放行 Vite。
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"

    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]


settings = Settings()
