---
title: "Automata from Agent Traces: Failure and Next-Step Prediction"
date: "2026-08-24"
source: "NeurIPS 2026 (poster)"
authors: "Seonglae Cho, Franklin Cardenoso Fernandez et al."
sector: "AI Agents / Formal Methods"
tags:
  - LLM-Agent
  - Finite-State-Machine
  - Trace-Analysis
  - Failure-Prediction
  - Next-Step-Prediction
url: https://arxiv.org/abs/2608.23670v2
---

## 30 秒看懂這篇論文


![[arxiv_2608_23670_overview.png]]
*一圖看懂 Automata from Agent Traces（科普總覽圖卡）*

*   **在做什麼**:輸入 LLM Agent（大型語言模型代理）執行任務時的原始操作紀錄，輸出一個極簡的「有限狀態機」（FSM，一種描述系統狀態轉移的圖表），用來預測下一步該做什麼、以及判斷任務是否即將失敗。
*   **核心突破**:過去方法像是在雜亂無章的日記裡找規律，容易過擬合或太慢；本論文發現 Agent 的行為結構其實很固定（由工具與提示詞決定，而非模型本身），因此能用一個「最後活動合併」規則，在毫秒級內構建出極小且精確的狀態圖。
*   **最亮眼的結果**:在 SWE-agent 資料集上，用 FSM 特徵預測失敗的 AUROC（衡量分類準確性的指標）達到 0.799，比傳統統計特徵高出 7.9 個百分點；且單一 FSM 能完美重放 4 種不同 LLM 的行為（Fitness = 1.000）。

# 一、這篇想解決什麼痛點？

目前分析 Agent 行為的方法主要有兩類困境：一是「過度複雜」，如 RPNI 等演算法會產生數萬個狀態，導致每個狀態的資料太少、預測不穩且速度極慢；二是「資訊丟失」，許多方法只關注成功案例或需要人工定義規則，無法自動從原始紀錄中捕捉通用的行為結構。這使得我們難以快速監控 Agent 是否陷入死循環或即將失敗。

| 維度 | 舊做法 (如 RPNI, AWM) | 本論文 (Last-Activity FSM) |
| :--- | :--- | :--- |
| **狀態數量** | 極大 ($10^3$–$10^5$)，稀疏且過擬合 | 極小 ($|\mathcal{A}|+1$，通常 <43)，密集且穩定 |
| **構建速度** | 秒級至分鐘級 (7,000–36,000 ms) | 毫秒級 (1–110 ms) |
| **輸入需求** | 常需任務描述、成功過濾或人工規範 | 僅需原始 Trace，無需超參數調整 |
| **模型依賴性** | 行為結構隨 LLM 改變而大幅變動 | 行為結構由 Harness（工具/提示）決定，跨模型不變 |

# 二、怎麼做到的？（先看直覺，再看細節）

## 2.1 生活比喻秒懂核心思路

想像你在觀察一個咖啡師做咖啡。傳統方法會記錄他「拿杯子→洗杯子→裝水→倒水...」的每一個微小動作組合，產生無數種可能的流程圖（狀態爆炸）。本論文的方法則是發現：無論哪個咖啡師（LLM）在做，只要工具一樣（Harness），關鍵節點只有「準備」、「沖煮」、「出杯」這幾個大階段。我們只記錄「上一步做了什麼活動類型」（Last-Activity），就能把複雜的動作流壓縮成一個簡單的循環圖，既快又準。

![[arxiv_2608_23670_fig01.png]]
*圖 1：SWE-agent 資料集上的 FSM 演化過程。紅色線為狀態數增長，藍色線為測試 Fitness（重放準確率）。*
> **怎麼看這張圖**：隨著訓練 Trace 增加，狀態數從 8 緩慢增至 25，但 Fitness 極早便飽和至 ~1.000。這證明 FSM 能迅速捕捉核心行為結構，且構建過程在毫秒內完成。

## 2.2 運作流程

1.  **活動提取 (Activity Extraction)**：將原始訊息映射為有限的「活動符號」（如 `tool_call`, `user_msg`）。
    *   *為什麼*：建立有限字母表，是後續構建自動機的前提。
2.  **前綴樹構建 (Prefix Tree Construction)**：將所有活動序列插入 Trie（前綴樹），每個唯一前綴成為一個狀態。
    *   *為什麼*：確保完美捕捉訓練資料中的所有觀察到的路徑（Training Fitness = 1）。
3.  **最後活動合併 (Last-Activity Merge)**：將由相同「進入活動」到達的 Trie 狀態合併為同一個 FSM 狀態。
    *   *為什麼*：這是核心壓縮步驟，將狀態數降至 $|\mathcal{A}|+1$，並保留循環結構（如工具調用循環）。
4.  **罕見轉移過濾 (Rare-Transition Filtering)**：移除只出現一次的轉移邊（除非它是該狀態唯一的出路）。
    *   *為什麼*：去除一次性雜訊，同時保持圖的連通性與確定性。

## 2.3 關鍵技術與算力成本

*   **合併規則**：$q \sim q' \iff \kappa(q) = \kappa'(q')$，其中 $\kappa(q)$ 是進入狀態 $q$ 的活動符號。
    *   **白話說就是**：只要「上一步做了一樣的事」，就認為當前處於同一個邏輯狀態，不管之前具體走了哪條路。
*   **狀態數公式**：$|Q| = |\mathcal{A}| + 1$（活動符號數 + 初始狀態）。
    *   **白話說就是**：狀態數量完全由「有多少種不同的活動類型」決定，與 Trace 長度或複雜度無關，保證了極致的緊湊性。
*   **模型規模與算力成本**：
    *   硬體：單核 CPU。
    *   構建時間：1–110 ms（比 RPNI 快 328–10,611 倍）。
    *   重放延遲：0.003–0.015 ms/Trace，支援即時監控。

# 三、實驗證明了什麼？（主要發現與圖表解讀）

| 資料集 | 方法 | 關鍵指標 (Next-Step CE / Failure AUROC) | 對比基線 |
| :--- | :--- | :--- | :--- |
| SWE-agent | Ours (FSM) | CE: 0.638 bits / AUROC: 0.799 | Unigram (2.461), Raw Stats (0.720) |
| WebArena | Ours (FSM) | Top-1 Acc: 81.2% / AUROC: 0.903 | AWM (65.5%), RPNI (Fit 0.646) |
| tau2-bench | Ours (FSM) | Replay Fitness: 1.000 (跨4模型) | RPNI (Fit 0.491), Alergia (更多狀態) |

> **一句話讀表**：本方法在緊湊性、預測準確率與失敗偵測能力上全面超越傳統自動機學習（RPNI）與工作流記憶（AWM），且具備跨模型遷移能力。

## 3.1 緊湊狀態空間是可靠預測的關鍵，而非複雜度

*   **舊直覺**：狀態越多、圖越詳細，預測應該越準。
*   **論文發現**：RPNI 產生數萬個狀態導致每個狀態資料稀疏，預測反而比簡單的 Unigram（單字統計）還差；本方法僅用 $O(|\mathcal{A}|)$ 個狀態，因每狀態觀察密度高，估計器收斂快且穩定。
*   **關鍵數字**：SWE-agent 上，FSM 平均交叉熵 (CE) 為 0.934 bits，遠優於 Unigram (2.439) 和 RPNI (3.397)。

## 3.2 FSM 特徵能顯著提升失敗預測能力，且支持早期預警

*   **舊直覺**：任務長度或熵值等統計量足以判斷失敗。
*   **論文發現**：基於 FSM 的「每狀態行為特徵」（如訪問頻率、錯誤率）比原始 Trace 統計量更具辨識力。且在 Trace 完成 50% 時，FSM 特徵已能達到全長預測 92% 的 AUROC。
*   **關鍵數字**：SWE-agent 上，FSM 特徵 Holdout AUROC 為 0.799，比原始統計特徵 (0.720) 高 +7.9pp；50% 完成時 AUROC 達 0.726。

![[arxiv_2608_23670_fig02.png]]
*圖 2：失敗預測效能比較。(a) FSM 特徵 (紅線) vs 原始統計 (藍線)；(b) 早期預測能力，FSM 在 Trace 完成初期即展現優勢。*
- **怎麼看這張圖**：左側顯示 FSM 特徵在所有資料集上均優於原始統計量；右側顯示隨著 Trace 進度增加，FSM 的 AUROC 曲線始終高於基線，證明其結構性資訊對早期偵測失敗至關重要。
- **關鍵數字**：SWE-agent Holdout AUROC: FSM (0.799) vs Raw Stats (0.720)。
- **結論**：FSM 不僅是預測下一步的工具，更是提取高價值結構特徵的原始素材，能顯著提升下游分類任務效能。

## 3.3 Agent 行為拓撲由 Harness 決定，而非 LLM 本身

*   **舊直覺**：不同 LLM 的行為模式差異巨大，需為每個模型單獨建模。
*   **論文發現**：在 tau2-bench 上，用 4 種不同 LLM 的 Trace 構建出的單一 FSM，能對每種模型達到 1.000 的重放 Fitness。這表明行為結構主要由工具、任務與提示詞（Harness）塑造，具有跨模型不變性。
*   **關鍵數字**：tau2-bench (tel) 上，Ours Replay Fitness = 1.000，而 RPNI 僅為 0.491；80–92% 的轉移骨架在模型間共享。

## 3.4 極簡上下文格式勝過冗長結構描述

*   **舊直覺**：給 LLM Agent 提供完整的狀態圖或工作流記憶，有助於其決策。
*   **論文發現**：將 FSM 轉化為「ASG-minimal」格式（僅含自然語言下一步機率 + Top-15 延續）作為上下文，效果遠優於提供完整圖結構（ASG-full）或傳統 AWM。冗長資訊反而淹沒了關鍵訊號。
*   **關鍵數字**：tau2-bench (ret) 上，FSM-minimal Top-1 Acc = 65.1%，優於 AWM (52.9%) 和 ASG-full (52.2%)。

![[arxiv_2608_23670_fig04.png]]
*圖 4：執行時間比較。左側為構建時間（Ours vs RPNI），右側為單 Trace 重放延遲。*
- **怎麼看這張圖**：左側柱狀圖顯示 Ours 的構建時間在毫秒級，比 RPNI 快兩個數量級；右側顯示 Ours 的重放延遲極低（0.003ms），適合即時監控場景。
- **關鍵數字**：Ours 構建時間 1–110 ms vs RPNI 7,000–36,000 ms；Speedup 達 328–10,611×。
- **結論**：計算效率的極致優化使得 FSM 可以作為即時監控與線上預測的基礎設施，而非僅限於離線分析。

# 四、限制、風險與使用前要注意的事

> [!warning] 實務注意事項
> *   **活動提取函數 $\phi$ 需領域知識**：目前方法依賴將原始訊息映射為有限活動符號（如 `tool_call`）。若新任務的活動類型定義不當或粒度过細，會導致字母表 $|\mathcal{A}|$ 膨脹，進而增加狀態數並降低估計穩定性。完全自動化的活動發現仍是未來工作。
> *   **正例學習的理論極限**：本方法恢復的是「直接跟隨」(Directly-Follows) 自動機，而非真正的最小 DFA（確定有限自動機）。它接受觀察到的前綴超集，因此對未見過的、結構上合理但訓練中未出現的路徑可能過度拒絕或錯誤接受。
> *   **罕見轉移過濾的風險**：移除只出現一次的轉移邊雖能去噪，但若某些合法但極少見的行為模式被誤刪，會導致重放 Fitness 下降（Replay-fitness cost）。在高度多變的任務中需謹慎調整此閾值。

# 五、對研究與工程的啟發

1.  **結構化特徵工程的新範式**：FSM 不僅是預測模型，更是一個「結構特徵提取器」。將 FSM 的每狀態統計量（訪問頻率、錯誤率）作為特徵輸入給 GBDT 或 NN，能顯著提升下游任務（如失敗預測、異常檢測）的效能。這招可借鑑於任何具有序列行為的系統監控。
2.  **跨模型遷移與 Harness 設計**：既然行為拓撲由 Harness 決定，開發者可以通過優化工具定義與提示詞來「塑造」Agent 的行為結構，使其更緊湊、更可預測。這為 Agent 系統的標準化與可移植性提供了新視角——一個好的 Harness 能產生通用的 FSM，無需針對每個 LLM 重新調適。
3.  **即時監控的低成本實現**：由於構建與重放均在毫秒級完成且僅需 CPU，FSM 可直接嵌入 Agent 執行迴圈中作為「看門狗」。當偵測到高驚喜值（Surprise）或循環率異常時，可觸發早期停止或人工介入，無需訓練複雜的 ML 模型即可實現即時安全監控。

<!--fusion:start-->
# 附二、跨文獻知識融合(系統生成)

> [!note] 系統生成,非原論文內容
> 以 向量 / BM25 / tag 三路召回舊論文庫,逐篇判定關係;只收錄兩邊證據都能逐字定位的關係(prompt fusion-v1、model qwen3.8-27b)。

## 相關論文與關係

| 論文 | 關係 | 成立條件 | 關鍵證據 |
| :--- | :--- | :--- | :--- |
| Efficient Forecasting of Task Failures in LLM Agents through Adaptive Fault Injection (NeurIPS 2026) | complementary | 兩者均關注 LLM Agent 失敗預測，A 用結構化 FSM 特徵，B 用故障注入訓練的輕量模型，技術路徑互補 | B 提出從部分執行軌跡預測當前策略下繼續執行是否可能失敗的任務失敗預測問題 |
| TRACES: Proactive Safety Auditing for Multi-Turn LLM Agents via Trajectory-State Modeling (EMNLP 2026) | complementary | 兩者均針對多步驟軌跡進行風險預測，A 採用顯式 FSM 結構，B 採用基於觀察者 LLM 隱藏表示的風險狀態建模 | B 提出 TRACES，一個基於觀察者 LLM 隱藏表示學習前綴級軌跡風險狀態的表示學習主動審計器 |
| AgentForesight: Online Auditing for Early Failure Prediction in Multi-Agent Systems (NeurIPS 2026) | complementary | 兩者均關注運行時監控與早期失敗預測，A 強調 FSM 結構抽象，B 強調基於強化學習的逐步在線審計 | B 引入 AgentForesight 框架，將問題重構為在線審計，審計器僅觀察當前前綴並決定繼續或發出最早決斷性錯誤警報 |
| Language Models Can Predict Their Own Behavior (NeurIPS 2025) | complementary | 兩者均旨在部署階段實現早期預警，A 作用於 Agent 行為層（多步驟軌跡），B 作用於 LM 內部狀態層（單次生成） | B 提供證據表明在計算早期、甚至生成第一個 token 之前，即可預測 LM 的行為 |
| Failure Modes in Agentic AI: Reproducible Triggers, Trace Diagnostics, and Verified Fixes (ICML 2026) | complementary | A 提供 FSM 結構與量化指標，B 提供操作化定義、可重現觸發器與修復驗證框架，側重預測與驗證修復 | B 強調使用超越終端成功的追蹤層級診斷協議，以及可驗證的緩解與修復策略 |
| OpenClawBench: Benchmarking Process-side Anomalies in Real-world Agent Execution Trajectories (NeurIPS 2026) | complementary | A 提供即時監控方法，B 提供標註數據集與基準，兩者側重方法與數據互補 | B 將真實 Agent 執行日誌轉化為可審計且可復用的監督信號，用於研究、診斷和運行時監控 Agent 可靠性 |
| AgenTracer-v2: Agentic Failure Tracer for LLM Agentic Systems (NeurIPS 2026) | complementary | A 提供輕量 FSM 用於即時監控，B 提供基於 LLM 的自主代理用於深度歸因，側重結構預測與因果歸因 | B 指出大多數現有方法受限於被動的完整軌跡分析，限制了其在超長且動態演化軌跡歸因中的有效性 |

## 融合洞見

*   **結構化特徵與數據驅動模型的效能對比與互補**：結合使用基於 FSM 的結構化特徵（A 論文）與基於故障注入訓練的輕量模型（B 論文），可以評估在 Agent 監控中，依賴行為拓撲結構的方法與依賴合成數據端到端學習的方法在預測準確率與計算成本上的相對優勢，從而選擇最適合特定部署場景的預測範式。（依據：Efficient Forecasting, Automata from Agent Traces）
*   **宏觀結構約束與微觀風險漂移的雙層審計框架**：將 A 論文的顯式 FSM 結構（捕捉跨執行共享的宏觀行為拓撲）與 B 論文基於神經網絡隱藏表示的前綴級風險狀態演化（捕捉微觀動態風險漂移）相結合，能夠同時識別 Agent 行為的結構性違規與動態風險累積，形成比單一方法更完整的安全審計體系。（依據：TRACES, Automata from Agent Traces）
*   **從即時異常檢測到深度根因分析的閉環監控**：利用 A 論文的 FSM 結構作為快速篩選層以處理超長軌跡的即時異常檢測，並觸發 B 論文中的 LLM 自主代理進行深度的因果歸因與診斷，可以解決現有方法在超長動態軌跡中因被動全軌跡分析而導致的效率與有效性瓶頸，實現從早期預警到根因定位的完整閉環。（依據：AgenTracer-v2, Automata from Agent Traces）
*   **多層級安全監控體系的構建**：整合 A 論文在 Agent 工作流層級的結構化監控與 B 論文在 LM 內部狀態層級的早期行為預測，可以構建一個從模型內部計算狀態到外部任務執行軌跡的垂直整合安全監控體系，實現從底層模型行為異常到上層任務失敗的全鏈路早期預警。（依據：Language Models Can Predict Their Own Behavior, Automata from Agent Traces）

## 參考
- [1] Efficient Forecasting of Task Failures in LLM Agents through Adaptive Fault Injection(NeurIPS 2026) — https://openreview.net/forum?id=loCv3Kc6e6
- [2] TRACES: Proactive Safety Auditing for Multi-Turn LLM Agents via Trajectory-State Modeling(EMNLP 2026) — https://aclanthology.org/virtual/2026/poster/2026.emnlp-main.723
- [3] AgentForesight: Online Auditing for Early Failure Prediction in Multi-Agent Systems(NeurIPS 2026) — https://openreview.net/forum?id=Wdc59fvT3R
- [4] Language Models Can Predict Their Own Behavior(NeurIPS 2025) — https://openreview.net/forum?id=i8IqEzpHaJ
- [5] Failure Modes in Agentic AI: Reproducible Triggers, Trace Diagnostics, and Verified Fixes(ICML 2026) — https://openreview.net/forum?id=7nFWljtFaz
- [6] OpenClawBench: Benchmarking Process-side Anomalies in Real-world Agent Execution Trajectories(NeurIPS 2026) — https://openreview.net/forum?id=DWMn45BwZe
- [7] AgenTracer-v2: Agentic Failure Tracer for LLM Agentic Systems(NeurIPS 2026) — https://openreview.net/forum?id=HyejvL5c6c
<!--fusion:end-->
