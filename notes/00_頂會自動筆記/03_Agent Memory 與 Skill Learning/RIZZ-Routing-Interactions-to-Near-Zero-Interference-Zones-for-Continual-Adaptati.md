---
title: "RIZZ: Routing Interactions to Near Zero-Interference Zones for Continual Adaptation of Black-Box Agents"
date: "2026-06-02"
source: "NeurIPS 2026 (poster)"
authors: "Sonali Goel, Pranav Vaidhyanathan et al."
sector: "General Machine Learning -> Transfer, Multitask and Meta-learning"
tags:
  - continual-learning
  - black-box-agent
  - memory-routing
  - llm-adaptation
  - verifier-gated
url: https://arxiv.org/abs/2606.20638v1
---

## 30 秒看懂這篇論文


![[arxiv_2606_20638_overview.png]]
*一圖看懂 RIZZ（科普總覽圖卡）*

- **在做什麼**:輸入一連串不斷變化的任務請求，系統自動把每個請求分發到專屬的「記憶分支」，讓凍結的大語言模型（LLM）在不更新參數的情況下，透過外部記憶持續學習並輸出答案。
- **核心突破**:就像圖書館不再把所有書堆在同一個大架子（容易互相干擾），而是建立許多小型主題書櫃；只有相關書籍會放在同一櫃，避免「蛋白質結構」的知識污染「摘要寫作」的能力。
- **最亮眼的結果**:在 LongMemEval-S 基準測試中，準確率從凍結模型的 0.2020 大幅提升至 0.4836（提升 28.2 個百分點）；在 TRACE 基準上，相比傳統方法 ACE 的崩潰表現（0.0472），RIZZ 達到 0.7060。

# 一、這篇想解決什麼痛點？

當我們試圖讓一個無法修改內部參數的黑盒 AI（如 API 模型）在長期任務中持續進步時，傳統做法往往使用「單一全局記憶」或「動態提示詞優化」。這就像把所有筆記寫在同一張無限長的紙上：新任務的資訊會覆蓋舊任務的經驗，導致「災難性遺忘」；或者因為記憶過長，超出模型的上下文視窗限制而直接崩潰。

| 維度 | 舊做法 (ACE, AMem, Reflexion) | RIZZ (本論文) |
| :--- | :--- | :--- |
| **記憶結構** | 單一全局記憶庫或扁平網路 | 動態生成的多分支（Branches）結構 |
| **干擾處理** | 任務間互相污染，易發生災難性遺忘 | 「近零干擾區」隔離，相關知識才共享 |
| **更新機制** | 依賴參數更新或無驗證的提示詞演變 | 驗證器門控（Verifier-Gated）的外部記憶寫入 |
| **上下文管理** | 常因記憶膨脹導致 Token 溢出或崩潰 | 嚴格預算編排，超額時平滑降級至凍結狀態 |

# 二、怎麼做到的？（先看直覺，再看細節）

## 2.1 生活比喻秒懂核心思路

想像你是一位身兼數職的顧問，同時處理法律、醫療和程式碼專案。如果你把所有客戶的對話記錄都塞進同一個大腦記憶區，處理法律案時可能會不小心引用醫療術語（干擾）。RIZZ 的做法是為每類工作建立獨立的「檔案櫃」（分支），只有當新任務與某個檔案櫃高度相似時才放入該櫃；同時，通用的專業技巧可以跨櫃參考，但具體的錯誤案例只留在原櫃中。

![[arxiv_2606_20638_fig01.png]]
*圖 1：RIZZ 架構簡圖，展示輸入如何經由分層路由分配至記憶分支，並透過驗證器回饋更新記憶*
> **怎麼看這張圖**：左側是輸入流，中間是「Hierarchical Routing」（分層路由）將輸入分配到不同分支，右側是凍結的 LLM 產生輸出。下方的 Verifier（驗證器）會評分，只有高分結果才會寫回對應分支的記憶中，形成閉環學習。

## 2.2 運作流程

1. **嵌入與路由 (Embedding & Routing)**：計算輸入的向量表示，由 LLM 裁判判斷其「功能」與「應用」標籤，並透過餘弦相似度或 Jaccard 係數決定是歸入現有分支還是建立新分支。（**為什麼這樣設計**：確保語義相近的任務被隔離在獨立空間，避免跨領域干擾。）
2. **檢索與編譯 (Retrieval & Compilation)**：從選定的分支中檢索相關的成功案例、程序規則和失敗反例，並按照「範圍上下文 > episodic 範例 > 常見錯誤 > 工作記憶 > 查詢」的優先級順序，壓縮成符合 Token 預算的提示詞。（**為什麼這樣設計**：嚴格控制輸入長度，當空間不足時丟棄低優先級資訊，確保系統不會因記憶體膨脹而崩潰。）
3. **推理與驗證 (Inference & Verification)**：凍結模型生成答案，任務驗證器對輸出進行評分（0 到 1）。（**為什麼這樣設計**：提供客觀的品質訊號，作為記憶更新的唯一依據。）
4. **門控更新 (Gated Update)**：僅當獎勵分數超過閾值時，才將成功範例寫入 episodic 記憶、調整程序規則權重或儲存失敗反例；定期合併冗餘分支並剪枝低效用分支。（**為什麼這樣設計**：防止低品質資訊污染記憶庫，維持系統長期穩定性。）

## 2.3 關鍵技術與算力成本

- **路由評分公式**：
  $s_t(b) = \begin{cases} 1 & \text{if } \ell_b = \ell_t \\ 0.5 + 0.5 J(a_t, a_b) & \text{if } f_b = f_t \text{ and } J(a_t, a_b) \ge \tau_J \\ 0 & \text{otherwise} \end{cases}$
  **白話說就是**：如果功能標籤完全相同，分數為 1；如果功能相同但應用標籤有部分重疊（Jaccard 係數大於 0.40），則給予部分分數；否則不匹配。這確保了只有真正相關的任務才會共享記憶空間。

- **程序規則評分**：
  $\text{score}_{\text{proc}}(p_j; x_t) = \cos(e_t, u_j) \cdot \text{clip}(1 + 0.30(H_j - A_j), 0.30, 3.00)$
  **白話說就是**：規則的相關性由向量相似度決定，同時根據該規則過去幫助過幾次（H）或害過幾次（A）來調整權重。被證明有用的規則會被放大，無用的則被抑制。

- **模型規模與算力成本**：
  - **基礎模型**：Claude Haiku 4.5（凍結），消融實驗使用 gpt-4o-mini 和 gpt-5.1。
  - **嵌入模型**：Qwen3-VL（凍結）。
  - **訓練時間**：無傳統意義上的訓練，僅涉及路由與記憶更新，成本極低。
  - **硬體需求**：論文未公開具體 GPU 型號，但強調「Low token cost」，運行速度雖比凍結模型慢（如 StreamBench: 7.23h vs 2.68h），但仍遠低於需要大量重試的基線方法。

# 三、實驗證明了什麼？（主要發現與圖表解讀）

| 基準測試 | Frozen (無記憶) | AMem | ACE* | RIZZ | 提升幅度 (vs Frozen) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **StreamBench** (Avg Reward) | 0.6013 | 0.6234 | 0.1720 | **0.6339** | +3.3 pp |
| **TRACE** (Avg Reward) | 0.6369 | 0.6302 | 0.0472 | **0.7060** | +6.9 pp |
| **LongMemEval-S** (Avg Reward) | 0.2020 | 0.3220 | 0.0820 | **0.4836** | +28.2 pp |
| **$\tau$-Bench** (pass@1) | 0.352 | 0.303 | 0.370 | **0.400** | +4.8 pp |

> **一句話讀表**：RIZZ 在所有基準測試中均超越凍結基線，且在長記憶任務（LongMemEval-S）上表現最為突出，同時避免了 ACE 因上下文崩潰導致的災難性失敗。

## 3.1 分支路由能有效隔離干擾，複雜結構任務受益最大

- **舊直覺**：所有任務共用一個記憶池，簡單任務可能因為複雜任務的冗長資訊而受到污染。
- **論文發現**：具有內在組合結構的任務（如 ScienceQA）會自動扇出到多個專家分支，達到近乎完美的準確率；而缺乏明確結構的任務則依賴主導分支加尾部策略。

![[arxiv_2606_20638_fig02.png]]
*圖 2：TRACE 基準測試中的分支路由模式，條形長度代表查詢數量，顏色深度代表成功率*
- **怎麼看這張圖**：ScienceQA 一行顯示出多個細長分支（18 個），且顏色極深（sr=1.00），表示每個小分支都專門處理特定子問題並全對；相比之下，MeetingBank 雖然有 7 個分支，但顏色較淺（sr=0.19），顯示該任務結構較為模糊，難以通過簡單路由獲得高準確率。
- **關鍵數字**：ScienceQA 在 RIZZ 下達到 1.0000 的準確率（所有方法中僅 ACE* 為 0.0000）；C-STANCE 子任務從 Frozen 的 0.7525 提升至 RIZZ 的 0.9163。
- **結論**：RIZZ 的路由機制能自動識別任務結構，將複雜任務分解為多個低干擾的子空間，從而顯著提升準確率。

## 3.2 驗證器門控防止記憶污染，避免「垃圾進垃圾出」

- **舊直覺**：只要模型生成了答案，就將其存入記憶以供未來參考。
- **論文發現**：只有經過驗證器確認的高分答案才會寫入 episodic 記憶；低分或離群的答案會被隔離（Quarantine Guard），防止其污染分支中心。

- **關鍵數字**：在 TRACE-100 消融實驗中，移除「verified memory rendering」（驗證記憶渲染）後，獎勵從 0.5051 下降至 0.4391（-6.6 pp）。
- **結論**：驗證器不僅是評分工具，更是記憶品質的守門員。沒有它，系統會快速累積錯誤模式，導致性能下降。

## 3.3 嚴格 Token 預算確保系統穩定性，避免上下文崩潰

- **舊直覺**：記憶越多越好，只要模型能處理就行。
- **論文發現**：ACE 等單一大記憶庫方法在 StreamBench 中因 Playbook 超過 130K tokens（設定為 80K）而導致上下文崩潰，準確率跌至 0.1720；RIZZ 通過優先級編譯器嚴格控制 Token 數量，即使預算緊張也能平滑降級至凍結狀態。

- **關鍵數字**：ACE 在 StreamBench 的 Playbook 在第 290 步時超過 130K tokens，導致準確率從 Frozen 的 0.6013 暴跌至 0.1720；RIZZ 在相同條件下維持 0.6339。
- **結論**：對於黑盒模型，記憶管理的核心不是「存多少」，而是「如何在有限視窗內選擇最有價值的資訊」。RIZZ 的編譯器機制是實現長期穩定運行的關鍵。

# 四、限制、風險與使用前要注意的事

> [!warning]
> - **依賴確定性驗證器**：RIZZ 的效果高度依賴任務是否有明確的自動評分標準（如精確匹配、ROUGE-L）。對於開放式生成或主觀評價任務，缺乏可靠的驗證器將導致記憶更新失效。
> - **LLM 裁判成本與一致性**：路由過程需要 LLM 裁判進行標籤分配，這增加了推理延遲和 API 成本。若裁判模型本身不穩定，可能導致分支碎片化（Fragmentation），影響檢索效率。
> - **固定上下文預算的侷限性**：系統必須將所有檢索資訊壓縮在固定的 $B_{ctx}$ 視窗內。如果任務需要極長的歷史對話或大量背景知識，可能會因優先級丟棄關鍵資訊而導致性能下降。

# 五、對研究與工程的啟發

- **記憶架構的「分層隔離」設計**：RIZZ 證明在持續學習中，「隔離」比「共享」更重要。這啟示我們在構建 Agent 系統時，應根據任務語義動態劃分記憶空間，而非使用單一全局向量庫。
- **驗證器作為學習信號的核心地位**：將外部驗證器從「評估工具」提升為「記憶寫入門控」，是實現黑盒模型持續適配的關鍵。這提示我們在缺乏參數更新能力時，應優先投資於高品質的自動評分機制。
- **平滑降級策略的工程價值**：RIZZ 的 Prompt Compiler 在 Token 不足時丟棄低優先級資訊而非報錯崩潰，這種「優雅降級」設計對於生產環境中的 Agent 系統至關重要，確保了系統在資源受限時的可用性。

<!--fusion:start-->
# 附二、跨文獻知識融合(系統生成)

> [!note] 系統生成,非原論文內容
> 以 向量 / BM25 / tag 三路召回舊論文庫,逐篇判定關係;只收錄兩邊證據都能逐字定位的關係(prompt fusion-v1、model qwen3.8-27b)。

## 相關論文與關係

| 論文 | 關係 | 成立條件 | 關鍵證據 |
| :--- | :--- | :--- | :--- |
| PRISM: Primitive Routing via In-context Skill Mixing for Retentive VLA Adaptation | complementary | 兩者皆解決持續適應中的技能干擾，但 RIZZ 採用黑盒外部記憶路由，PRISM 採用白盒參數級 LoRA 適配器路由。 | PRISM 將可重用技能表示為參數級原語，每個技能家族存儲為原語庫中專用的低秩動作專家適配器。 |
| Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models | builds_on | RIZZ 明確引用 ACE 並繼承其生成-反思-策展工作流，但將單一演化 playbook 細化為多層級分支結構以解決干擾。 | ACE 是一個將上下文視為演化 playbook 的框架，透過生成、反思和策展的模組化過程來累積、精煉和組織策略。 |
| Meta-RL Induces Exploration in Language Agents | complementary | 兩者皆針對 LLM 代理測試時適應，RIZZ 側重黑盒記憶管理與干擾控制，LaMer 側重透過 Meta-RL 誘發探索與反思調整策略。 | LaMer 包含兩個關鍵組件：(i) 鼓勵探索和長期獎勵優化的跨集數訓練框架；(ii) 透過反思進行上下文策略適應，允許代理從任務反饋信號中適應策略而無需梯度更新。 |
| CoPE: Continual Probe-guided Expansion for Large Vision-Language Models | complementary | 兩者皆處理持續學習中的路由與專家/記憶管理，RIZZ 採用非參數化記憶體分支路由，CoPE 採用參數化 MoE 專家擴充。 | 混合專家架構最近推進了大型語言模型在持續多模態學習中的可擴展性和適應性，但將這些模型擴展以適應順序任務仍然具有挑戰性。 |
| Words & Weights: Streamlining Multi-Turn Interactions via Co-Adaptation | complementary | 兩者皆關注 LLM 推論階段適應性，RIZZ 專注黑盒記憶路由與提示編譯，Words & Weights 專注白盒提示與權重聯合優化。 | 我們認為這兩條優化路徑不僅是相加的，而且是協同的：語義清晰度是有效參數更新的前置條件。 |

## 融合洞見

*   **架構同構性驗證**：無論採用黑盒的外部記憶分支（RIZZ）還是白盒的參數級 LoRA 適配器（PRISM），「隔離式存儲 + 動態路由」被證實為維持多任務性能、防止災難性遺忘的關鍵架構模式，顯示該機制獨立於模型權重可訪問性而存在（RIZZ, PRISM）。
*   **上下文結構的層級演進**：從 ACE 的單一演化 playbook 到 RIZZ 的多層級分支結構（branch-local, family, global），顯示解決連續適應中知識干擾的核心路徑在於將上下文從「單一優化目標」細化為「結構化路由目標」，以實現更精細的粒度控制（RIZZ, ACE）。
*   **探索與隔離的互補機制**：LaMer 提供的 Meta-RL 探索機制與 RIZZ 的記憶隔離機制結合，可構建完整的適應框架；前者解決「如何發現新策略」，後者解決「如何保留舊策略而不衝突」，兩者共同覆蓋了測試時適應的探索與利用兩端（RIZZ, LaMer）。
*   **語義清晰度作為通用前置條件**：RIZZ 證明在黑盒環境下結構化記憶路由（優化 Words）的有效性，而 Words & Weights 證明在白盒環境下語義清晰度能顯著降低參數更新成本；合看可知，無論是否擁有權重訪問權，「上下文結構/語義清晰度」都是提升 LLM 適應性的必要前置條件，且兩者在技術路徑上互為補充（RIZZ, Words & Weights）。

## 參考
- [1] PRISM: Primitive Routing via In-context Skill Mixing for Retentive VLA Adaptation(NeurIPS 2026) — https://openreview.net/forum?id=DwiSjXGZ79
- [2] Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models(ICLR 2026) — https://openreview.net/forum?id=eC4ygDs02R
- [3] Meta-RL Induces Exploration in Language Agents(ICLR 2026) — https://openreview.net/forum?id=4GiBscHW1k
- [4] CoPE: Continual Probe-guided Expansion for Large Vision-Language Models(ICML 2026) — https://openreview.net/forum?id=ssUgzVTtkB
- [5] Words & Weights: Streamlining Multi-Turn Interactions via Co-Adaptation(ICML 2026) — https://openreview.net/forum?id=rEpmIPMftW
<!--fusion:end-->
