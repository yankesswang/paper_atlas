# Paper Pipeline

**頂會論文庫 × RAG 智能問答 × Obsidian 知識圖譜**

從「會議官網爬蟲」到「Obsidian 圖譜筆記」的完整可重用管線，附帶一個本地 RAG 智能問答介面。全程本地模型（LM Studio `gpt-oss-20b` + `nomic-embed`），外部依賴只有 arXiv / 會議官網。

---

## 架構總覽

```text
pipelines/
  ingest/                  會議匯入、註冊與 LLM 相關性標記
  pdf/                     PDF 下載與 NAS 傳輸
  notes/                   批次筆記、單篇深度筆記和圖卡
  knowledge/               筆記圖譜、分類樹、主題階層與文獻融合
  paper_dedupe.py           匯入與索引共用的論文去重
rag/                       向量索引與共用 MongoDB 存取層
tagging/                   技術標籤與文字處理
backend/                   FastAPI 後端
frontend/                  React + Vite + TypeScript 前端
scripts/                   資料維護與 AKBC 專用工具
archive/                   舊版 RAG、ICML 專用工具與一次性維護腳本
```

從 repo 根目錄用 `python -m pipelines.<目錄>.<模組>` 執行原本放在根目錄的工具。
例如 `python paper_notes.py --picks my_picks.csv` 改成
`python -m pipelines.notes.paper_notes --picks my_picks.csv`，原有參數照用。
`scripts/` 和 `archive/` 仍可依下面範例以檔案路徑執行。

---

## Web 服務（重構版：FastAPI + React）

網頁服務分為 **FastAPI 後端**（`backend/`）與
**React + Vite + TypeScript 前端**（`frontend/`），網頁和 API 可直接使用，收藏與閱讀進度共用。
檢索核心（hybrid RRF、問題形狀路由、分類樹導航、概念層、研究地圖）**邏輯零改動**，
只把 LLM 呼叫抽象為 provider 層（`backend/app/llm.py`），日後可切換本地 / 雲端。
資料層仍是同一個 MongoDB（`paper_pipeline`）。

### 後端(FastAPI)

```bash
cd backend
pip install -r requirements.txt
pip install ../../GPU-Control-Center/client-package
cp .env.example .env          # 視需求填寫 LLM_API_BASE 等設定
uvicorn app.main:app --host 0.0.0.0 --port 8777
# 自動 API 文件：http://localhost:8777/docs
```

**設定**（環境變數或 `backend/.env`）：`PAPER_PIPELINE_MONGO_URI` / `PAPER_PIPELINE_DB`
（後端和管線共用，環境變數優先）、`LLM_API_BASE`（LM Studio，OpenAI 相容）、`CHAT_MODEL` / `EMB_MODEL`、
`CORS_ORIGINS`、`LIBRARY_OWNER`（預設 `admin`，對應既有收藏的帳號名稱）。

深度筆記透過相鄰 `GPU-Control-Center` 專案的 Python client 提交與追蹤 GCC 工作。
設定 `GCC_URL` 和有讀取、推論權限的 `GCC_API_TOKEN`。若設定了 `PIPELINE_PYTHON`，
也要用該直譯器安裝 client，以供筆記子程序使用。

同一個 MongoDB 資料庫一次只支援一個後端程序。請使用單一 Uvicorn worker。
啟動時會取得工作目錄的 `.cache/job-runner.lock`，並在 MongoDB 登記工作目錄。另一個程序會在復原工作前被拒絕。
異常中斷後，請從原工作目錄重新啟動並保留鎖檔，讓後端在上次的子程序退出後復原。若原工作目錄已無法使用，須先確認原後端和子程序均已停止，再由管理者解除資料庫 `runner_locks` 裡的 `paper-atlas-runner` 紀錄。

### 雲端模型(OpenAI / Gemini / OpenRouter)

在 `backend/.env` 填入 `OPENAI_API_KEY`、`GEMINI_API_KEY` 或 `OPENROUTER_API_KEY`，重啟後端，問答、論文問答、筆記融合與深度筆記的模型選單就會多出對應型號。模型 id 為 `供應商:型號`（如 `openai:<型號>`），`CHAT_MODEL`、`NOTE_CHAT_MODEL`、`REPO_FALLBACK_MODEL` 等設定也可以直接使用。

OpenAI 與 Gemini 的清單向供應商查詢，可用 `OPENAI_MODELS` / `GEMINI_MODELS` 指定；OpenRouter 必須填 `OPENROUTER_MODELS`。Embedding 仍使用本機模型。命令列的匯入與知識圖譜腳本（`--api` 參數者）尚未全部支援雲端模型。使用雲端模型時，問題、論文內容與筆記會送到該供應商，並依用量計費。

### 前端(React + Vite)

需 Node ≥ 18（本機用 `nvm use 22`）。dev proxy 已把 `/api`、`/figs` 轉到 `:8777`。

```bash
cd frontend
npm install
npm run dev          # http://localhost:5173
npm run build        # 產出 dist/（prod 靜態託管；prod 需自行反代 /api 到後端）
```

**分頁**：搜尋問答 / 篩選瀏覽為完整核心頁；研究地圖 / 分類樹 / 概念整合 / 統計全景 /
論文詳情為已接 API 的骨架頁（持續完善）。

### API 端點

`POST /api/search`、`POST /api/ask`、
`GET /api/browse` `/api/facets` `/api/stats` `/api/map` `/api/tree` `/api/node`
`/api/concepts` `/api/concept` `/api/debates` `/api/paper`、`GET /figs/{name}`。
新聞庫：`GET /api/news`（篩選：`q` `topic` `type` `entity`）、`GET /api/news/{id}`、`POST /api/news/ingest`（只收本機）。

### 新聞庫

AI Digest 每天評分 7 分以上的新聞，一篇一份結構化筆記，存在 MongoDB `news` collection，前端在 `/news`。

- 每篇的欄位：一句話結論 `lead`、帶標籤的重點 `points`（`{label, text}`，例如「結果」「做法」「限制」）、
  `why`、`background`、`topic`（跟論文庫同一份主題清單，另加「產業與應用」）、`news_type`、`entities`（公司／模型／產品）、重點圖 `figures`。
- 以正規化後的網址當 key（去掉追蹤參數、`www`、結尾斜線）。同一篇重送只更新內容，並補上收錄日期，保留第一次收錄時間和已有的重點圖。
- 每次寫入同時產生 Obsidian 筆記：`NEWS_NOTES_DIR/<主題>/<日期> <標題>.md`（預設 `~/Documents/arthurwang_DB/AI Knowledge/新聞庫`）。
- 資料由 digest 那邊送進來：`arthur_knowledge_assistant/digest/ai/horizon/news_export.py`，
  每日排程在重點圖步驟之後執行。沒有 `_news.json` 的日子可以用 `--from-md` 從當天 Markdown 補建。

### AI Digest 生成筆記

生成時將文章正文或 README 保存到 `AI_DIGEST_DATA/note_sources`，以來源網址對應。Atlas 的「原文」顯示抓取的文字，外部連結保留原網站。圖片取自來源快照及筆記引用的 Obsidian 附件。從筆記開啟日報時會定位到最近收錄日的「全部抓取」，將該篇排在第一張。

在「筆記專區」貼上單一公開文章或 GitHub 專案網址，按「生成筆記」。Atlas 透過 `/api/library/digest/import` 將工作交給本機生成服務（127.0.0.1 的 1700 埠），同頁顯示進度及全文連結。arXiv 網址會轉入論文流程。生成期間可在同一分頁重新整理查看進度。

「筆記專區」（`/notes`）管理 AI Digest 的文章、GitHub 和模型筆記。「共享收藏」（`/library`）只列論文，選 AI Digest 論文（`/library?digest=1`）可查看來自 Digest 的論文。兩區共用分類與標籤名稱，各自統計數量。Atlas API 啟動後每 30 秒掃描一次 `AI_DIGEST_DATA`（預設 `~/Project/arthur_knowledge_assistant/digest/ai/horizon/data`）下的 link_notes 和 paper_notes 工作紀錄，只收錄 done。原生 Atlas 論文沿用論文頁，其餘從 `AI_DIGEST_VAULT`（預設 `~/Documents/arthurwang_DB/AI Knowledge`）讀取 Markdown 快照，存入 library_items。來源網址符合已載入的單篇論文時沿用該收藏，並提供原收錄頁連結。標籤、分類、閱讀狀態和個人註記在 Atlas 管理，不回寫 Obsidian。取消收藏後重新掃描不會自動加回。

### 跨機同步 AI Digest

兩端更新 Paper Atlas 後，沿用既有的 `scripts/sync_export.sh` 與 `scripts/sync_import.sh` 排程。匯出端將下列資料增量複製至 `$SYNC_REMOTE/digest`（預設 `gdrive:paper_atlas_sync/digest`），匯入端存到 `AI_DIGEST_MIRROR`（預設 `~/.local/share/paper_atlas/digest`）。若自訂目錄，匯入程式和 Atlas API 要設定相同路徑。兩端使用 rclone copy，不會連帶刪除舊檔。

- `note_sources/` 存放原文快照和來源圖片，`summaries/` 只保留按日期整理的網址索引。
- `link_notes/` 與 `paper_notes/` 保存各狀態的工作 JSON 和對應日誌，可能包含來源機器的絕對路徑。請限制同步目錄的存取權。匯入端不會重新排程這些工作。
- `notes/<工作類型>/<工作檔名>.md` 備份已完成的非原生筆記，原生論文沿用原本的論文同步。匯出程式在 `VAULT`（預設為 `AI_DIGEST_VAULT` 的上層）尋找筆記嵌入的圖片與 PDF，存入 `attachments/`。不複製生成服務設定或整個 Obsidian 庫。

遠端的筆記清單與正文沿用 MongoDB 同步。API 優先讀本機原文，找不到時讀同步副本。閱讀已同步的原文與附件不需要啟動生成服務。若要單獨補傳或補抓檔案，可分別在匯出端執行 `python3 scripts/sync_digest.py export`、匯入端執行 `python3 scripts/sync_digest.py import`，兩者都不會改動 MongoDB。首次部署請先匯出再匯入。

## 快速上手

### 以網址收錄單篇論文

開啟「共享收藏」，貼上 arXiv、ACL Anthology、CVF Open Access 或 OpenReview 的論文頁面或 PDF 網址，按「收錄並生成深度筆記」。原文需公開且 PDF 含可擷取的文字，伺服器需安裝 Poppler 的 `pdftotext`。收錄使用與論文頁相同的 v2 深度筆記流程，包含原文圖表、圖表解讀、標籤與跨文獻分析。論文圖以連結顯示，不存圖檔：arXiv HTML 有圖檔就直接嵌入（多面板每一格並排），沒有的放「看原論文 Figure N」連結。批次筆記與補圖腳本相同；`paper_notes --card` 才會另外存一張總覽圖卡。

完成後可以從「共享收藏」開啟論文及筆記，論文也會出現在共享論文庫。Markdown 自動存到 Obsidian 論文筆記目錄的分類資料夾，收錄結果會顯示實際路徑。同一來源的論文頁與 PDF 會共用收錄紀錄，可重新送出網址來升級舊版網址筆記。API 為 `POST /api/library/import`（送出 `{ "url": "…" }`）與 `GET /api/library/import`（共享收藏最近一次的工作）。

### 解析 GitHub repo

開啟「Repo 解析」，輸入 `owner/repo` 或 GitHub 網址，也可以從左欄挑選 AI Digest 已寫入 `AI Knowledge/GitHub` 的 repo。後端透過 [DeepWiki](https://deepwiki.com) 的公開 MCP（不需 API key）依原始碼回答 8 個固定問題：先是給非工程師看的白話說明「這是什麼」（像哪個知名產品、實際怎麼用、適合誰），接著是重點段落「核心運作方式」（3–5 個關鍵機制，各附生活化比喻、實際資料格式與設計理由）、「實例走一遍」（挑一個真實任務，逐步列出事件與資料）和「厲害之處與可借鏡」（與同類專案比較、套用前後對比、前 3 點附 Python 範例、不建議照抄的部分），最後「深入原始碼」為定位與快速上手、架構與模組（附 mermaid 架構圖）、執行流程（附時序圖）、關鍵檔案導讀。4 題並行，約 1–2 分鐘，結果存在 MongoDB `repo_atlas`，可重新解析。

每次解析完成後，後端會從筆記抽取一個案例，將 3–6 個核心模組的職責、資料依賴與 Python 範例存入同一份文件的 `lesson`。頁首可逐步播放資料流、點擊上游模組及查看變數。點「編輯 Python」修改 `run()` 的初始資料或 `data['欄位'] = 運算式`，按「執行並回放」即可比較變更。新版 Python 在瀏覽器的隔離環境以 Pyodide 執行，草稿僅留在該分頁。動畫呈現教學模擬的執行順序，原專案的詳細架構與實作仍可往下閱讀。

教學使用設定的本地備案模型，無本地模型時詢問 DeepWiki。後端僅計算限定的純量運算，驗證失敗會再產生一次。教學失敗不影響全文，舊筆記可透過「產生互動教學」或 `POST /api/repos/{owner}/{repo}/lesson` 單獨補建。已有教學時可在「原文簡介、標籤與解析操作」中重新產生。生成規則位於 `backend/app/repo_lesson.py`。

DeepWiki 尚未索引（或連不上）的 repo 會自動改走本地備案：淺 clone repo，依序挑 README／AGENTS.md／架構文件、套件設定、進入點與核心程式檔組成原始碼摘錄（其餘程式檔只放函式／類別大綱），再由本地 LLM 回答同一套題組，頁面會標示來源與讀取的檔案。GCC 若把請求排到 context 較小的節點，會自動改用較短的摘錄重試。要改用 DeepWiki，先到 `https://deepwiki.com/<owner>/<repo>` 建立索引再按「重新解析」。

解析內容中像檔案路徑的程式碼標記（`a/b.py`、只寫檔名的 `brain.py`、帶行號的 `agent.ts:120`）會比對 repo 的實際檔案清單，對得到的可以直接點：檔案在右側檢視器顯示 GitHub 上的原始碼（行號、語法上色、捲到引用的行、Markdown 可切換預覽），同名檔案有多個時先列出讓你選，資料夾則開 GitHub。對不到的路徑不會變成連結，也可以順便發現解析中寫錯的檔名。檔案清單取自 GitHub git/trees API，快取在 MongoDB `repo_trees` 一天；檔案內容只限清單內、1 MB 以內的文字檔。API：`POST /api/repos/{owner}/{repo}/resolve`（`{ "texts": [...] }`）、`GET /api/repos/{owner}/{repo}/file?path=…`。題組在 `backend/app/repo_atlas.py` 的 `QUESTIONS`；`.env` 可設 `GITHUB_TOKEN` 提高 GitHub API 額度、`REPO_NOTES_DIR` 改筆記來源資料夾；本地備案相關為 `REPO_FALLBACK`（預設開）、`REPO_FALLBACK_MODEL`（留空用 `CHAT_MODEL`，可設 `claude:sonnet`，但摘錄會送到 Anthropic）、`REPO_FALLBACK_CONTEXT_CHARS`（預設 70000）、`REPO_FALLBACK_WORKERS`。API：`POST /api/repos`（`{ "repo": "…", "refresh": false }`）、`GET /api/repos`、`GET /api/repos/candidates`、`GET|DELETE /api/repos/{owner}/{repo}`。

### 在進度中心管理筆記批次

「GCC 推論」會顯示 Paper Atlas 已送出、仍在排隊或執行中的推論，包含從命令列啟動的工作。
在「會議筆記批次」選擇已匯入的會議，再設定論文範圍、篇數上限、模型與並行篇數。
可依會議的論文類型、主題和技術標籤篩選（多選標籤須同時符合），也可以只處理標記為 AI 相關的論文。批次從中挑出尚無筆記的論文，開始前會顯示預計處理篇數。

暫停會停止派送新論文，已開始的論文會先跑完。調低並行篇數會等處理中的篇數低於新上限再補位。
取消會收尾已開始的論文。重新啟動同一個會議批次時，已登記且檔案仍存在的筆記會跳過。進度中心會區分全部完成、部分完成、失敗及已取消。
從本機頁面也可暫停或繼續同一目錄下以命令列啟動的批次。暫停期間 GCC 會繼續執行已收到的推論。
並行篇數可在從進度中心啟動的批次上即時調整。

### 新增一屆會議

```bash
# 1. 在 pipelines/ingest/venue_pipeline.py 的 CONFS 加一個 entry（site/year/root）
# 2. 下載主會 JSON
curl -o <root>/raw/orals-posters.json \
  "https://<site>/static/virtual/data/<conf>-<year>-orals-posters.json"

# 3. 跑爬蟲 → 分類 → 建庫
python -m pipelines.ingest.venue_pipeline --conf <name> --step abstracts
python -m pipelines.ingest.venue_pipeline --conf <name> --step classify
python -m pipelines.ingest.venue_pipeline --conf <name> --step build

# 4. LLM 相關標記
python -m pipelines.ingest.llm_filter --conf <name> --adjudicate

# 5. 選一批論文寫深度筆記（picks.csv 格式：conf,id 兩欄）
python -m pipelines.notes.paper_notes --picks my_picks.csv

# 6. 圖譜化（冪等，隨時重跑）
python -m pipelines.knowledge.note_graph

# 7. 主題整合（三層：大主題 → 子主題 → 個別論文筆記）
python -m pipelines.knowledge.topic_synthesis --conf <name>                 # 分群成子主題，各寫一篇易讀版整合筆記
python -m pipelines.knowledge.topic_hierarchy cards      --conf <name>      # 每篇論文的 TL;DR 卡片（不呼叫 LLM）
python -m pipelines.knowledge.topic_hierarchy fix-links  --conf <name>      # 修正整合筆記裡對不到筆記的 [[連結]]
python -m pipelines.knowledge.topic_hierarchy areas      --conf <name>      # 子主題分成 10–16 個大主題
python -m pipelines.knowledge.topic_hierarchy area-notes --conf <name>      # 每個大主題寫跨子主題的領域總覽

# 7b. 主題整合(agent 版,取代 topic_synthesis.py 的寫作步驟;分群沿用其 plan)
python -m pipelines.knowledge.topic_agent read --conf <name> --all --workers 3        # 精讀每篇筆記 → 閱讀卡(cache/agent_cards,只讀一次)
python -m pipelines.knowledge.topic_agent run  --conf <name> --all --workers 2        # agent 調查 → 撰寫 → 數字驗證(cache/agent_runs 存完整過程)
python -m pipelines.knowledge.topic_agent run  --conf <name> --topic "<子主題>" --force # 單一主題重跑

# 8. 概念層草稿(把不同主題裡相同的「方法路線」併成概念;寫入 route_concepts,不影響現有概念頁)
python -m pipelines.knowledge.route_concepts judge  --scope all            # 向量召回候選組,LLM 判斷哪些真的相同(可中斷續跑)
python -m pipelines.knowledge.route_concepts build  --scope all            # 寫入 route_concepts
python -m pipelines.knowledge.route_concepts sample --n 100 --out 檔案.md  # 抽樣供人工審核

# 9. 完整版筆記(以原始版為底,在原位置補進論文漏掉的重點並更正錯誤;不改動原筆記,論文頁可左右對照)
python -m pipelines.notes.full_notes iclr2026:10011541 [...]              # 輸出到 frontend/src/fullNotes/;可中斷續跑
python -m pipelines.notes.full_notes iclr2026:10011541 --out 目錄         # 先輸出到別處審閱

# 9b. 完整版筆記(補丁版:模型只寫小補丁,每篇固定 3 次呼叫;表格與排版由程式做)
python -m pipelines.notes.patch_notes make  iclr2026:10011810             # 產生補丁 cache/full_notes/patches/ 並套用
python -m pipelines.notes.patch_notes make  iclr2026:10011810 --no-model  # 不用模型,只補表格與參考資料
python -m pipelines.notes.patch_notes apply --all                         # 改版型後重新套用,不用模型;人工改過的詳細版不會被覆蓋
```

### 啟動舊版 RAG 問答介面

```bash
# 建立向量索引（首次或資料更新後；寫入 MongoDB）
python rag/build_index.py

# 啟動伺服器
python archive/rag/server.py --port 8777 --api http://127.0.0.1:1234/v1

# 開啟瀏覽器
open http://localhost:8777
```

### 儲存層：MongoDB

RAG 核心資料層存 **MongoDB**（`mongodb://localhost:27017`，db `paper_pipeline`，
由 `backend/.env` 或同名環境變數 `PAPER_PIPELINE_MONGO_URI` / `PAPER_PIPELINE_DB` 設定，環境變數優先）。共用存取層在 `rag/db.py`。

| Collection | 內容 |
|------------|------|
| `papers` | 每篇一 doc：`_id="conf:id"`、metadata（同舊 meta.jsonl 一列）、`emb`（float32 bytes）、`seq`（行序，taxonomy 的 paper 索引依賴此序） |
| `blobs` | `taxonomy`（分類樹）、`concepts`（概念層+edges）、`manual_tags`（人工標註）、`xy`（研究地圖投影快取） |

讀寫 MongoDB 的腳本：`rag/build_index.py`、`archive/rag/server.py`、`pipelines/knowledge/taxonomy_tree.py`、`pipelines/knowledge/concept_layer.py`。
上游爬蟲（venue_pipeline / llm_filter / insights）仍輸出 CSV/JSONL，由 `build_index.py` 匯入。
Obsidian Markdown 筆記留在檔案系統（Obsidian 需要）。

論文以 `conf:id` 唯一識別。`title_key` 用於查找候選，讓不同作者的同名論文可以共存。
整理既有重複資料時，先用 `python scripts/dedupe_papers.py` 檢查計畫。
暫停會寫入論文庫的服務及管線後，用 `python scripts/dedupe_papers.py --apply` 套用。
腳本會在 `.backup/` 保存備份及計畫。若中途停止，用相同資料庫設定重跑 `--apply` 即可續跑；完成後重啟後端以刷新記憶體索引。

舊檔案儲存（`rag/data/` 的 meta.jsonl / emb.npy / *.json）→ MongoDB 一次性遷移：

```bash
python3 archive/maintenance/migrate_to_mongo.py          # papers 已有資料時拒絕執行
python3 archive/maintenance/migrate_to_mongo.py --drop   # 清空重匯
```

---

## 輸出位置

| 輸出 | 路徑 |
|------|------|
| 論文庫 Markdown | `~/Documents/<CONF>/<主題>/<形式>/*.md` |
| 論文總表 | `<conf>_papers.csv` |
| RAG 索引 / 分類樹 / 概念層 | MongoDB `paper_pipeline`（`papers` + `blobs`） |
| NAS 鏡像 | `/volume1/public/ailab_intern/PaperLibrary/` |
| 深度筆記 | `notes/00_頂會自動筆記/`（repo 內） |
| 概念 hub | `_MOC/MOC-<概念>.md` + `_tag_registry.json` |
| 新聞庫 | MongoDB `news`；Markdown 在 `NEWS_NOTES_DIR/<主題>/` |

---

## 設計要點 / 已知坑

**爬蟲層**
- `abstract` 欄不一定在 JSON：NeurIPS 有、ICML/ICLR/CVPR 沒有 → 單篇頁面 `.abstract-text` 補抓
- CVPR Findings track：`decision=None`、虛擬頁無摘要，`label=findings`

**arXiv 匹配**
- arXiv 標題 ≠ 會議標題 → 分段 AND 查詢 + Jaccard ≥ 0.55 模糊匹配
- HTML 版本號：`html/<id>` 404 時試 無後綴/v1/v2/v3；仍無 → `pdfimages` 兜底

**LLM 後處理**
- 20B 輸出格式不穩：`fix_note_format()` 重建 frontmatter、`$..$ ` 數學、kebab tags；`strip_phantom_embeds()` 刪幻覺圖引用 — 一律後處理兜底，不信 prompt

**PDF 下載**
- OpenReview 反爬：`api2/notes` 與 pdf 都要過 JS challenge，curl 不可行，只能走使用者 Chrome（CDP）
- Synology scp 必帶 `-O`：無 sftp-server，新版 scp 預設 SFTP 靜默失敗（rc=0 空檔）
- 磁碟中轉：本地空間不足時 PDF 分批（300/批）下載 → 上 NAS → 刪本地

**概念標籤**
- 偶有誤配（詞表過度重用）與簡繁混雜 → 可在 `_tag_registry.json` 手動修剪後重跑 `python -m pipelines.knowledge.note_graph`（冪等）

---

## AKBC 論文集（DBLP 爬取）

`scripts/akbc/` 內的 `scrape_akbc.py`（metadata）+ `download_pdfs.py`（aclanthology PDF）+
`download_arxiv_pdfs.py`（arXiv PDF）：從 **DBLP toc XML** 抓 AKBC 全年份 metadata，
產 `bib/akbc<year>.bib` 與 `papers.csv`，並下載 PDF。

**AKBC 沿革**：早期是依附大會的 Workshop，2019 起獨立為 Conference。**未接 = Conference。**

| 年份 | 屆次 / 形式 | 依附 · 地點 | DBLP | 篇數 | PDF | 來源 |
|------|-------------|-------------|:----:|:----:|:---:|------|
| 2010 | 1st Workshop | Grenoble | ❌ 無 toc | — | — | — |
| 2012 | 2nd Workshop | @ NAACL-HLT | ✅ | 23 | **23/23** | aclanthology |
| 2013 | 3rd Workshop | @ CIKM | ✅ | 19 | 0/19 | 不在 arXiv |
| 2014 | 4th Workshop | @ NIPS | ❌ 無 toc | — | — | — |
| 2016 | 5th Workshop | @ NAACL-HLT | ✅ | 19 | **19/19** | aclanthology |
| 2017 | 6th Workshop | @ NIPS | ✅ | 22 | 10/22 | arXiv |
| **2019** | **1st Conference** | Amherst, USA | ✅ | 24 | 9/24 | arXiv |
| **2020** | **2nd Conference** | 線上 | ✅ | 29 | 19/29 | arXiv |
| **2021** | **3rd Conference** | 線上 | ✅ | 33 | 14/33 | arXiv |
| **2022** | **4th Conference** | London, UK | ✅ | 16 | 10/16 | arXiv |

**合計：185 篇 metadata（完整）；104 篇 PDF（56%）= 42 aclanthology + 62 arXiv。**

`papers.csv` 每列都有 `pdf_status` / `pdf_path` / `arxiv_id` 三欄可查每篇狀態。

**為什麼不是 100%？**
- **2010 / 2014**：DBLP 沒有 proceedings toc（非正式 workshop 未歸檔），CSV 以資訊列標記。
- **OpenReview 全封**：conference 年份全文託管在 OpenReview，該站已對 API / PDF /
  headless 瀏覽器一律回 `ChallengeRequiredError`(403，Cloudflare challenge)——
  raw fetch、無頭 Chrome(CDP)、官方 `openreview-py` client 三種都試過皆被擋。因此改走
  **arXiv**(無反爬)以標題比對抓開放版本。
- **arXiv 未涵蓋的 81 篇**：這些 KBC 論文只在 OpenReview / ACL 發表，從未上 arXiv
  (2013 CIKM workshop 尤其如此)——屬真實缺口，非程式問題。要補齊需用你本人已過
  challenge 的 Chrome 搭配既有的 `pipelines/pdf/pdf_openreview_cdp.py`。

```bash
python3 scripts/akbc/scrape_akbc.py         # ① 重建 bib/ 與 papers.csv(metadata)
python3 scripts/akbc/download_pdfs.py       # ② aclanthology PDF(2012/2016)→ pdf_download_log.csv
python3 scripts/akbc/download_arxiv_pdfs.py # ③ arXiv PDF(其餘年份，標題比對，可 resume)
#   選項:--years 2019,2020,2021,2022  --min-jaccard 0.88  --sleep 5
#   注意:arXiv 對突發查詢會限流,sleep 建議 >=5s,漏抓的重跑即可(已存在會跳過)
```

### 問答紀錄與跨裝置同步

每輪串流問答正常完成後，後端會把問題、回答與引用資訊寫入 MongoDB 的 `chat_turns`，不設到期時間或對話筆數上限。首頁「對話紀錄」可依標題或最後一次提問搜尋。點選對話會讀取全部輪次，追問時沿用最近三輪作為模型上下文，每輪回答取前 1500 字。重新生成成功後會替換最後一輪。舊版瀏覽器中已完成的回答會在開啟首頁時匯入，只有題目的紀錄仍可手動送出。

站台沒有個人登入。請在「跨裝置同步」備份同步碼，另一台裝置連到相同服務後可輸入此碼。切換同步碼不合併資料。同步碼存於瀏覽器，清除網站資料前請先備份。持有同步碼即可讀取及刪除該組對話，請保密並透過 HTTPS 或受信任的本機連線使用。伺服器僅將同步碼的 SHA-256 摘要存入資料庫。備份 MongoDB 時請一併包含 `chat_turns`。

### 深度筆記與 PDF 原文問答

在論文頁點右側藍色對話圖示，可選取筆記文字或直接提問，例如「公式 (3) 的各個變數代表什麼？」、「表 12 在比較哪些指標？」或「附錄 D 的實驗結果如何？」。

第一次提問會先找本機 PDF，再嘗試支援的公開來源。後端使用 Poppler 的 `pdftotext -layout` 依實體頁碼抽取文字，透過 SQLite FTS5 建立全文索引。原檔與索引位於 `.cache/paper-text/`，每篇按需建立。清除此目錄會使已存對話的原文連結失效，需再次提問以重建。每次檢索至多四頁，並搭配筆記內容送往選用的模型。頁碼按 PDF 檢視器從 1 開始計算，可能與頁尾印刷頁碼不同。

回答上方列出本輪提供給模型的原文頁面。點選頁碼可在新分頁開啟 PDF，跳頁取決於瀏覽器是否支援 `#page=`。若未取得可讀文字，畫面會提示僅使用筆記。掃描圖片不進行 OCR，雙欄文字、公式與表格可能抽取不完整，重要數值請對照原文。

### 編輯原始論文筆記

在論文頁工具列或筆記問答面板按「編輯筆記」。編輯器讀取完整的 Markdown 原檔，包含 YAML、圖片與 wiki 連結。可手動編輯、預覽並按 Ctrl/Cmd + S 儲存。問答中的「加入原始筆記」會將問題和回答加入草稿末尾，需另行儲存。

輸入 Agent 指令可先檢視差異，或勾選「本次允許 Agent 直接儲存整份草稿」。直接儲存包含尚未儲存的手動修改，每次執行後自動取消勾選。反白文字可限制修改範圍，送出前請確認選文字數。單次交給模型的文字上限為 24,000 字，超過時請分段。Agent 只讀取本次編輯範圍與指令，不會自行查證論文原文。

原檔由伺服器根據論文編號定位。本機可由 localhost 開啟。遠端需在可信任的 HTTPS 連線輸入伺服器使用者家目錄的 `~/.config/paper-atlas/note-edit.key`，持有金鑰者可修改所有已收錄的論文筆記。請勿分享或提交金鑰。新主機若未建立金鑰，只開放本機編輯。每次儲存會比對原檔版本並備份於 `.backup/note-edits/`。從「版本紀錄」載入後按儲存即可還原。如遇版本衝突，請先複製草稿再重新載入。

## 筆記偏好與改動紀錄

設定頁的「筆記偏好」收錄可編輯的格式規則、啟用狀態、待觀察事項與每次調整原因。偏好儲存在 MongoDB `note_preferences`，以 revision 檢查避免覆蓋其他分頁的修改，保留修改前後快照。初次使用會收錄目前已確認的公式、說明、步驟層級、內容保留與備份偏好。

這些偏好目前是 pipeline 優化的回顧依據，**尚未自動注入生成 prompt**。可匯出 JSON，包含偏好、偏好版本與筆記改動差異；也可從某次筆記修改指令建立偏好草稿，再手動整理及儲存。

此功能啟用後，問答自動修改與編輯器儲存會將成功寫入的紀錄保存在 `.backup/note-edits/<路徑雜湊>/<備份版本>.md.json`，記錄時間、來源、指令、原筆記、前後雜湊、diff 與對應 Markdown 備份。既有的純 Markdown 備份仍保留，但不會被虛構成具有修改指令的歷史。讀寫沿用原有本機／筆記編輯金鑰權限。

API：`GET /api/settings/note-preferences`、`PUT /api/settings/note-preferences`、`GET /api/settings/note-preferences/changes`（offset/limit 分頁）、`GET /api/settings/note-preferences/changes/{id}`。前端讀取用對應的 POST read 路由，讓瀏覽器送出本機權限檢查需要的 Origin。

### 論文圖表來源

新筆記與補圖在完成視覺分析後，將可明確對應的單張圖寫成 arXiv 官方 Markdown 圖片網址。讀者需要連網。網站延遲載圖，失敗時提供原文入口。多面板、來源不明或 PDF 擷取圖保留本機嵌入。有官方圖的筆記不再自動補入舊的總覽卡。原圖檔不會刪除。

在專案根目錄執行下列命令，先預覽再套用。僅處理具有版號且檔名符合該論文的引用，會略過隱藏目錄和已轉換的筆記。兩次使用同一狀態目錄可重用圖號對照表。加上 `--cached-only` 僅處理已有對照表的文章。

```bash
python3 -m scripts.migrate_official_figures --state .backup/official-figures notes
python3 -m scripts.migrate_official_figures --state .backup/official-figures --apply notes
```

狀態目錄的 `progress.json` 記錄本次執行進度。`changes.jsonl` 每行依序記錄檔案路徑、修改前及修改後的 SHA-256。原文保存在 `originals/<修改前雜湊>`。還原前須確認目前內容符合修改後雜湊，避免覆蓋新編輯。只有實際寫入的筆記才會有轉換標記。重新執行會重試暫時性失敗，404 會快取空對照表。
