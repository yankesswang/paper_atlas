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

## 快速上手

### 以網址收錄單篇論文

開啟「共享收藏」，貼上 arXiv、ACL Anthology、CVF Open Access 或 OpenReview 的論文頁面或 PDF 網址，按「收錄並生成深度筆記」。原文需公開且 PDF 含可擷取的文字，伺服器需安裝 Poppler 的 `pdftotext`。收錄使用與論文頁相同的 v2 深度筆記流程，包含原文圖表、圖表解讀、標籤與跨文獻分析。

完成後可以從「共享收藏」開啟論文及筆記，論文也會出現在共享論文庫。Markdown 自動存到 Obsidian 論文筆記目錄的分類資料夾，收錄結果會顯示實際路徑。同一來源的論文頁與 PDF 會共用收錄紀錄，可重新送出網址來升級舊版網址筆記。API 為 `POST /api/library/import`（送出 `{ "url": "…" }`）與 `GET /api/library/import`（共享收藏最近一次的工作）。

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
