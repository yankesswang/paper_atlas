# BM25 Top 30 漏掉 19% 到 33% 的答案：recall-eval 676 題與 t001 前面 16 則工具訊息的核對

BM25 取回的 Top 30 候選裡，有 19% 到 33% 的問題連正確答案都不在其中，後面的 Reranker 再強也只能對著錯的候選池排序。

這次沒有重跑 `baseline.py` 或 `score.py`，手上只有 recall-eval 的既有筆記。我做的是逐項核對：題數、session 數、百分比換算重算一遍，再看哪些數字不能放在一起比。

卡住的地方是兩組百分比。BM25 的 Top 30 在編碼 Agent 資料集漏掉 19% 到 33% 的題目；funes 關掉 Reranker 後 found@8 是 71% 到 86%，即前 8 名漏 14% 到 29%。兩個區間看起來能相減，但截斷點不同（30 與 8）、系統不同、子集也沒有逐一對應。以下每一節都分開標示三類內容：素材給的數字、我換算的數字、還沒跑的實驗。

## 676 題拆成 6 個子集，found@8 只要前 8 個命中出現任一 gold 就算對

先核對總量。六個子集題數相加是 `240 + 100 + 100 + 36 + 100 + 100 = 676`；語言分布 `EN: 440, ZH: 200, PT: 36`，其中 English 是 240 + 100 + 100 = 440，Chinese 是 100 + 100 = 200。

| 子集 | 題數 | 語言 | 有無工具調用 |
| --- | --- | --- | --- |
| `funes-memory` | 240 | English | 有 |
| `thomasmustier-pi-sessions` | 100 | English | 有 |
| `swe-chat` | 100 | Chinese | 有 |
| `swe-chat` | 36 | Portuguese | 有 |
| `sharegpt` | 100 | English | 無 |
| `sharegpt` | 100 | Chinese | 無 |

只有 `sharegpt` 兩個子集是對照組，共用 2,000 段聊天、6,738 則訊息，沒有工具調用。「編碼場景與普通聊天的差異」只能從這組對照看出來。

指標有 `found@8`、`hit@1`、`hit@5`、`MRR` 與 `Median Reply Size`。`found@8` 的判定是前 8 個命中出現 `gold` 列出的任一位置即算對，摘要、提交訊息這類重述答案的位置也算。只看它的話，把整段對話塞進回覆就能拿高分，所以回覆的中位數字符長度必須並排看。評分腳本 `score.py` 只依賴 Python 標準庫。

```text
BM25      : Top 8
Reranked  : BM25 Top 30 -> BAAI/bge-reranker-v2-m3 -> 8
funes     : 30 candidates -> 8 hits
```

三者最後都截成 8 個命中，差別在候選池的來源：BM25 直接取 8，Reranked 先取 30 再重排，funes 用混合搜索湊 30 再重排。

這個基準能證明的是同一題庫下，工具把答案帶進前 8 的能力。它不能證明跨工具的公平排名，因為 funes 是在這份資料上調優的，素材明說有主場優勢。素材沒有給各子集個別的 found@8，所以這裡不補任何子集分數。

## funes 的 30 個候選先按 4 種區塊類型分池、混合搜索，再由本地重排序壓成 8 個命中

funes 的資料流可以串成一條鏈。訊息先切成區塊，依 `text`、`thinking`、`tool_use`、`tool_result` 四種類型各自跑一次語義搜索加 BM25 的混合搜索，每種類型拿到均等的候選池份額。這樣分池的理由是：所有區塊搶同一個池時，`tool_result` 會擠掉對話內容。

```text
4 block types (text / thinking / tool_use / tool_result)
  -> per-type hybrid search (semantic + BM25), equal pool share
  -> merge: 30 candidates
  -> local rerank (gte-reranker-modernbert-base)
  -> 8 hits
  -> Exchange Framing: opening prompt + assistant closing message + next prompt
```

語義端的嵌入模型是 `bge-small-en-v1.5` 或 `multilingual-e5-small`，索引存在本地 `Lance` 數據集，`recall` 工具回傳帶精確來源的原文片段。筆記對應的版本是 `funes 1.14.0`。

Exchange Framing 處理的是答案位置：答案常不在討論過程，而在一句很短的用戶回覆（例如 go with the second option）或結尾摘要。把開場 prompt、助手結尾訊息與下一個 prompt 附到命中結果上，才撈得到這種分散的答案。

消融結果有四條可直接引用：

- 關掉 Reranker，僅混合搜索加 Exchange Framing，四個編碼 Agent 子集的 found@8 已有 `71% 到 86%`。
- 本地重排序在所有子集提升 found@8，並在六個子集中的五個提升 hit@1。
- 均等份額在 `funes-memory` 與 `thomasmustier-pi-sessions` 有提升，對 `swe-chat` 影響極小，對 `sharegpt` 無變化。
- Exchange Framing 在純聊天的 `sharegpt` 幾乎無提升。

素材沒有交代每種區塊各分到幾個名額，所以拿 30 除以 4 得到 7.5 沒有依據，我不推算。

## t001 的問題與 message 341 沒有共同詞彙，線索藏在它之前的 16 則工具訊息

t001 是 `thomasmustier-pi-sessions` 的題目，用來看 BM25 為什麼失手最直接。以下是素材中的原始欄位（`quote` 取其中一段）：

```json
{
  "id": "t001",
  "kind": "investigation",
  "question": "Once reasoning traces became clickable, what did the defensiveness and verbosity review of pine-of-glass PR #108 call its biggest remaining problem?",
  "gold": [{"session_id": "01a07c52-130c-769d-bafe-dae209dd616d", "message": 341}],
  "quote": "...the biggest remaining issue is test realism, not comments..."
}
```

`kind` 為 `investigation`，表示用戶要求 Agent 檢查某件事。`gold` 是 `session_id` 加 `message` 編號的清單，命中任一個就算對。`quote` 是答案原文，講的是 test realism，不是 comments。

問題裡的 `pine-of-glass`、`PR #108`、clickable、defensiveness，在 message 341 裡從未出現。這些上下文位於它之前的 16 則工具調用或結果訊息。BM25 拿問題去比對答案訊息，字面幾乎沒有交集，答案就落在候選池外。

這對應出題規則：問題與答案訊息不共享連續 4 個英文單詞或 6 個中文字符。字面捷徑是被刻意拿掉的，工具得靠語義與上下文找答案。

資料表也順便核對了兩處：`funes-memory` 的 `94 + 38 + 7 = 139`，對應 94 個 Claude Code、38 個 Codex、7 個 pi session；`swe-chat` 中文的 `527 + 108 = 635`，對應 527 個 SWE-chat 加 108 個 pi-web session。兩者都與表格吻合。

最小重跑會用到 `baseline.py` 與 `score.py`，但素材沒有給具體參數，這段指令標為待查，不編造。

## BM25 Top 30 在 100 題子集會漏掉 19 到 33 題，換 Reranker 救不回這些題

素材只給編碼 Agent 資料集整體的漏失率 `19% 到 33%`，沒有逐子集對應。下表是把區間套到各子集題數的換算，屬於推算，不是實測。

| 子集題數 | 下界 19% | 上界 33% |
| --- | --- | --- |
| 100 題 | `100 × 19% = 19` | `100 × 33% = 33` |
| 240 題（`funes-memory`） | `240 × 19% ≈ 46` | `240 × 33% ≈ 79` |
| 36 題（葡萄牙語） | `36 × 19% ≈ 7` | `36 × 33% ≈ 12` |

這些題在候選池階段就已出局，Reranker 沒有機會看到。這是素材說「換更好的 Reranker 也無法恢復」的量化意義。五個開源交叉編碼器裡，`Qwen3-Reranker-0.6B` 與 `bge-reranker-v2-m3` 整體平均排名最高，`gte-reranker-modernbert-base` 在 `funes-memory` 最佳，但這些差異都發生在候選池以內的排序。

回到開頭的衝突。funes 無 Reranker 時 found@8 為 71% 到 86%，前 8 名漏 `100 - 71 = 29`% 到 `100 - 86 = 14`%。這與 BM25 在 Top 30 的 19% 到 33% 屬於不同系統、不同截斷點，不能直接相減。能說的只有方向：混合搜索加 Exchange Framing 有可能縮小缺口，這一點要實驗才能確認。

ShareGPT 的 BM25 Top 30 幾乎都含答案，所以缺口集中在工具輸出佔大量空間的場景。下一步是固定同一份 30 個候選池與同一個 Top 8 截斷，逐子集量測 pool recall@30，以及 found@8 在有無 Reranker、有無 Exchange Framing、有無均等份額下的差異。素材沒有提供 seed，是否需要固定隨機性待驗證。

## 素材沒有任何延遲或顯存數字，funes 本機部署的耗時與硬體門檻仍待驗證

這一節列缺口。素材只說明 funes 在本地建立 Lance 索引、本地跑嵌入與重排序，並提供 macOS/Linux 的安裝命令：

```bash
curl -fsSL https://huggingface.co/buckets/huggingface/funes/resolve/install.sh | sh
```

支援平台為 Windows、macOS、Linux；支援的 Agent 有 `Claude Code`、`Codex`、`pi`、`Hermes`、`Google Antigravity`。除此之外，素材沒有索引建置時間、單次 recall 延遲、顯存或記憶體用量，也沒有程式碼裡的硬體分級門檻或原始 Log 警告。

因此基準分數不能推論成端到端等待時間，任何用量也不能當成最低硬體門檻。目前能下的取捨判斷只有一條：`Median Reply Size`（字符數）反映回覆的上下文成本，Exchange Framing 會附帶更多上下文，要與 found@8 並排看。

待驗證項目：索引建置耗時、30 取 8 重排序的單題延遲、CPU 與 GPU 的差異、各嵌入模型的資源占用，以及這幾段加總後的端到端等待時間。這些要在本機實測後才有數字可寫。

目前留在我這邊的產物是 t001 那段 JSON 與一張漏失題數換算表；換算表是區間推算，不能當實測。下次先把 `baseline.py` 與 `score.py` 的參數查清楚，在 `funes-memory` 的 240 題上固定同一份 30 個候選池，一次只改一個開關重跑：先關 Reranker，再關 Exchange Framing，最後關均等份額，每次同時記錄 pool recall@30、found@8 與 Median Reply Size。逐子集漏失率、跨工具比較、funes 的索引耗時與單次 recall 延遲，都還沒做。
