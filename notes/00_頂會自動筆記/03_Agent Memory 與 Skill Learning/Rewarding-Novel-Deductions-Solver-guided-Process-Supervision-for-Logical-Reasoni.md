---
title: "Rewarding Novel Deductions: Solver-guided Process Supervision for Logical Reasoning"
date: "2026-09-28"
source: "NeurIPS 2026 (poster)"
authors: "Muhammad Asif Ali, Wenqing Wang et al."
sector: "General Machine Learning"
tags:
  - logical-reasoning
  - process-supervision
  - reinforcement-learning
  - neurosymbolic-ai
  - smt-solver
url: https://arxiv.org/abs/2609.34660v3
---

## 30 秒看懂這篇論文


![[arxiv_2609_34660_overview.png]]
*一圖看懂 Rewarding Novel Deductions（科普總覽圖卡）*

*   **在做什麼**：輸入一道邏輯謎題（如「誰住哪間房」），讓 AI 模型一步步推導，並用數學求解器即時檢查每一步是否真的推進了推理進度，最後輸出正確答案。
*   **核心突破**：過去只考「最終答案對不對」（像只看考試總分），現在改成「每道步驟題給分」（像老師批改作業時，不僅看結果，還獎勵那些真正帶來新資訊的推導步驟，懲罰重複廢話或自相矛盾）。
*   **最亮眼的結果**：在 ZebraLogic 謎題上，小模型（1.7B）準確率從 11% 飆升至 54%；在 Knights and Knaves（騎士與無賴）任務中，8B 模型準確率高達 93.14%。

# 一、這篇想解決什麼痛點？

目前訓練 AI 做邏輯推理時，大多只根據「最終答案是否正確」來給獎勵。這就像讓學生做數學題，老師只看最後答案對不對，完全不管中間過程是瞎猜還是嚴謹推導。結果導致小模型（≤4B）容易產生冗長、重複甚至自相矛盾的推理路徑，因為它們學會了「只要最終蒙對就有分」，卻沒學會如何有效地累積資訊。

| 維度 | 舊做法 (Outcome-only) | 本論文 (Spring) |
| :--- | :--- | :--- |
| **獎勵依據** | 僅看最終答案正確性 | 逐步檢查中間推導的「新穎性」與「一致性」 |
| **對重複步驟的態度** | 無感（只要最後對就行） | 懲罰（視為無資訊量的廢話） |
| **驗證工具** | 通常無或僅事後驗證 | 訓練時即時使用 SMT 求解器 (Z3) 驗證 |
| **推理品質** | 易產生冗長、矛盾路徑 | 生成更短、乾淨且邏輯一致的路徑 |

# 二、怎麼做到的？（先看直覺，再看細節）

## 2.1 生活比喻秒懂核心思路

想像你在解一個「誰殺了人」的偵探謎題。舊做法是：只要最後指認兇手對，過程隨便寫。新做法（Spring）是：每寫一句推論，偵探長（求解器）就檢查一次——這句話是不是已知事實的重複？（如果是，扣分）；這句話有沒有帶來新的線索？（如果有，加分）；這句話跟之前的線索矛盾嗎？（如果矛盾，重罰）。這樣訓練出來的 AI，會學會像優秀偵探一樣，每一步都必須推進案情。

![[arxiv_2609_34660_fig01.png]]
*圖 1：Spring 框架流程示意圖，展示如何將自然語言線索轉為可驗證步驟並計算過程獎勵*
> **怎麼看這張圖**：左側是輸入謎題，中間是 AI 生成的交替推理步驟（自然語言+形式化語句），右側是求解器對每個步驟的判定（有效、新穎、矛盾）以及最終如何映射成訓練用的獎勵分數。

## 2.2 運作流程

1.  **問題形式化**：將自然語言謎題轉為符號約束系統（例如：「A 不住在紅色房子」變成邏輯變數關係），建立基礎理論 $\Gamma_{\text{base}}$。（為什麼這樣設計？讓求解器能理解並驗證後續步驟。）
2.  **策略生成**：LLM 模型生成推理軌跡，包含自然語言解釋 $u_t$ 和形式化推導 $z_t$。（為什麼這樣設計？雙軌制確保人類可讀且機器可驗。）
3.  **求解器逐步驗證**：Z3 求解器檢查每個 $z_t$ 是否「有效」（邏輯上成立）、是否「新穎」（未被之前步驟涵蓋）或是否「矛盾」。（為什麼這樣設計？區分「對但廢話」與「對且有用」的步驟。）
4.  **強化學習更新**：根據驗證結果計算獎勵，使用 GRPO（Group Relative Policy Optimization，群組相對策略優化）算法更新模型參數。（為什麼這樣設計？讓模型學會最大化「新穎推導」的比例，減少矛盾。）

## 2.3 關鍵技術與算力成本

*   **新穎性判定公式**：
    $P_{t-1} \not\Rightarrow_{\Gamma_{\text{dom}}} z_t$
    **白話說就是**：之前所有已接受的步驟合起來，推不出來當前這一步。如果推得出來，說明這步是重複的，不給新穎獎勵。

*   **過程獎勵計算**：
    $r_{\mathrm{proc}} = 0.40 r_{\mathrm{novel}} + 0.30 r_{\mathrm{consistency}} - 0.15 r_{\mathrm{contra}}$
    **白話說就是**：總過程分數由「新穎度」佔 40%、「一致性」佔 30%，並扣除「矛盾」懲罰 15%。這確保模型不僅要對，還要穩且有新意。

*   **模型規模與算力成本**：
    *   硬體：4 × NVIDIA H200 GPUs。
    *   訓練時間：Qwen3-4B-Thinking 每 epoch 約 45 分鐘。
    *   框架：VERL，求解器為 Z3。

# 三、實驗證明了什麼？（主要發現與圖表解讀）

| 資料集 | 模型 | Spring (Puzzle Acc) | Base LLM (Puzzle Acc) | 提升幅度 |
| :--- | :--- | :--- | :--- | :--- |
| ZebraLogic | Qwen3-1.7B | 54.00% | 11.14% | +42.86 pts |
| ZebraLogic | Qwen3-4B-Thinking | 73.71% | 24.00% | +49.71 pts |
| AR-LSAT | Qwen3-4B-Thinking | 72.17% | ~8% (推算) | +64.43 pts (vs Base) |
| Knights and Knaves | Qwen3-8B | 93.14% | N/A | - |

> **一句話讀表**：Spring 在所有測試的模型規模和任務類型上，都顯著優於僅依賴最終答案獎勵的基線方法，且小模型受益最大。

## 3.1 新穎性獎勵是關鍵，移除後性能崩盤

*   **舊直覺**：只要步驟邏輯正確（Valid）就該給分，因為錯誤的步驟會被懲罰。
*   **論文發現**：如果只獎勵「有效」而不獎勵「新穎」，模型會陷入重複已知事實的死循環，導致推理路徑極長且無法收斂到答案。

![[arxiv_2609_34660_fig02.png]]
*圖 2：訓練過程中 Z3 求解器的 SAT-rate（滿足率）變化曲線*
- **怎麼看這張圖**：橫軸是訓練輪次，縱軸是模型生成的推理軌跡能被求解器判定為「邏輯一致」的比例。曲線顯示在早期快速上升，中期有波動，最終穩定在高水準。
- **關鍵數字**：SAT-rate 從初始的 ~0.32 上升至穩定期的 ~0.86（ZebraLogic, Qwen3-4B-Thinking）。
- **結論**：模型確實學會了生成邏輯一致的推理，但僅靠一致性不夠，必須結合新穎性才能解決複雜謎題。

## 3.2 Spring 產生更短、更乾淨的推理軌跡

*   **舊直覺**：更多步驟意味著更多資訊，應該更好。
*   **論文發現**：Spring 生成的成功軌跡平均步數遠少於基線，且矛盾率極低。這表明模型學會了「高效推導」而非「暴力嘗試」。

- **關鍵數字**：在 ZebraLogic (Qwen3-4B-Thinking) 上，Spring 的成功軌跡平均步數為 22.37 步，而移除新穎性獎勵的 Spring (-N) 失敗軌跡平均步數高達 49.10 步；矛盾率從 6.77/100 步降至 0.46/100 步。
- **結論**：過程監督不僅提高準確率，還顯著提升了推理的效率和結構品質。

## 3.3 跨模型與跨任務的泛化能力

*   **舊直覺**：這種方法可能只對特定架構或簡單邏輯有效。
*   **論文發現**：Spring 在 Qwen (1.7B-8B) 和 Phi4 系列模型上均有效，且在結構不同的 ZebraLogic（網格謎題）、AR-LSAT（文字推理）和 Knights and Knaves（真值條件推理）上都表現優異。

- **關鍵數字**：Qwen3-1.7B 在 AR-LSAT 上的 Overall Accuracy 從基線的 13.04% 提升至 47.04%；Knights and Knaves 上 Qwen3-8B 達到 93.14% Puzzle Acc。
- **結論**：該框架具有強魯棒性，不依賴特定模型規模或任務類型，是通用的邏輯推理增強方法。

# 四、限制、風險與使用前要注意的事

> [!warning]
> *   **求解器相容性問題**：如果 LLM 生成的形式化語句無法被 Z3 解析（Parsability 低），該軌跡會被視為「solver-incompatible」，獎勵大幅降低。這要求模型必須嚴格遵循特定的輸出格式，增加了提示工程的複雜度。
> *   **複雜度瓶頸**：在 Extra-Large 規模的 ZebraLogic 謎題上，性能急劇下降（Puzzle Acc 僅 0.204）。這表明當約束系統過於龐大時，目前的過程監督仍難以維持全局一致性，可能受限于求解器的計算時間或模型的上下文視窗。
> *   **領域限制**：目前僅驗證於離散邏輯推理任務。對於連續空間、代數證明或程式碼生成等需要不同形式化語言的領域，其有效性尚未被證實。

# 五、對研究與工程的啟發

1.  **過程獎勵設計範式**：在訓練任何多步驟決策系統（如 Agent 規劃、數學證明）時，不應僅關注最終結果，而應設計「資訊增量」指標。Spring 的「新穎性」概念可借鑑於其他領域，例如獎勵那些減少搜索空間的動作，而非僅僅合法的動作。
2.  **神經符號結合的新路徑**：傳統神經符號方法多將求解器用於推理時（Inference-time）驗證或生成後處理。Spring 展示了將求解器嵌入訓練迴圈（Training-loop）作為即時獎勵信號的巨大潛力，這為解決 LLM「幻覺」和「邏輯不一致」提供了工程化解決方案。
3.  **小模型的高效增強**：實驗顯示小模型（1.7B-4B）從 Spring 中受益最大。這暗示在資源受限場景下，通過引入輕量級符號驗證器進行過程監督，可能比單純擴大模型參數量更具成本效益，特別是在需要高可靠邏輯推理的任務中。

<!--fusion:start-->
# 附二、跨文獻知識融合(系統生成)

> [!note] 系統生成,非原論文內容
> 以 向量 / BM25 / tag 三路召回舊論文庫,逐篇判定關係;只收錄兩邊證據都能逐字定位的關係(prompt fusion-v1、model qwen3.8-27b)。

## 相關論文與關係

| 論文 | 關係 | 成立條件 | 關鍵證據 |
| :--- | :--- | :--- | :--- |
| LogicReward (ICLR 2026) | builds_on | A 在 B 的步驟級邏輯正確性監督基礎上，引入「新穎推理步驟」概念以獎勵推論進展，並使用 SMT solver 替代 B 的 theorem prover。 | B 提出 LogicReward，透過定理證明器強制執行步驟級邏輯正確性來引導模型訓練。 |
| Reasoning Structure of LLMs (ICML 2026) | complementary | A 提供改進推理過程的訓練方法，B 提供評估推理結構的診斷工具，B 的指標可量化 A 所聲稱的「更乾淨、更少矛盾」的推理軌跡。 | B 的分析顯示結構化測量能區分被 token 數量和準確率混淆的行為，提供診斷失敗模式的實用工具。 |
| LogicTree (NeurIPS 2025) | complementary | A 採用訓練時的過程監督與獎勵機制，B 採用數據合成策略，兩者分別解決「如何學習」與「學什麼」的問題。 | B 指出合成大規模高品質邏輯推理數據集是有前景的方向，但現有方法依賴預定義模板限制了適應性。 |
| LogicSAGE (ICML 2026) | complementary | A 側重訓練階段的過程獎勵以優化新穎性，B 側重推論階段的迭代修正以解決語義歧義，兩者結合構建完整框架。 | B 的框架採用蘇格拉底式錯誤修正機制，將求解器反饋視為教學信號而非終端失敗，進行迭代精煉。 |
| Enhancing LM Reasoning with Structured Multi-Level Modeling (ICLR 2026) | complementary | 兩者皆針對長程推理中的信用分配問題，A 依賴外部 SMT solver，B 依賴 TSMC 進行統計偏好優化，目標一致但路徑不同。 | B 引入迭代 Step-DPO，利用扭曲序貫蒙特卡洛（TSMC）提供可擴展的步驟級監督。 |
| Beyond Accuracy: Dissecting Mathematical Reasoning (NeurIPS 2025) | complementary | A 側重邏輯推理的具體過程獎勵方法，B 側重數學推理的機制分析，兩者結合揭示 RL 訓練需同時關注外部獎勵與內部機制。 | B 引入 SPARKLE 框架，從計劃遵循、知識整合和子問題鏈三個維度細分 RL 對推理的影響。 |

## 融合洞見

*   僅驗證中間步驟的邏輯正確性（如 LogicReward 所示）不足以避免冗餘或無信息量的推理，必須額外獎勵「新穎性」才能顯著提升小模型的性能，這表明過程監督需從「正確性」擴展至「進展性」。(LogicReward)
*   結合求解器引導的訓練方法（SPRING）與結構化推理圖分析，可以從「如何生成更優推理」與「如何精確度量推理結構差異」兩個維度，完整評估 LLM 邏輯推理能力的提升，並驗證推理軌跡是否真正變得「更乾淨、更少矛盾」。(Reasoning Structure of LLMs)
*   有效的 RL 推理訓練需同時關注外部過程獎勵設計（如 SPRING 的新穎性獎勵）與內部策略機制的理解（如 SPARKLE 揭示的計劃遵循與知識整合），因為單純優化最終答案或中間步驟有效性無法全面解決長程推理中的信用分配問題。(Beyond Accuracy: Dissecting Mathematical Reasoning)
*   神經符號推理的完整強化框架需整合訓練時的過程獎勵（SPRING 使用 SMT solver 驗證中間步驟）與推論時的迭代修正（LogicSAGE 使用蘇格拉底式錯誤修正），以分別解決「如何監督中間步驟」與「如何修正錯誤」的不同面向。(LogicSAGE)

## 參考
- [1] LogicReward: Incentivizing LLM Reasoning via Step-Wise Logical Supervision(ICLR 2026) — https://openreview.net/forum?id=IRhYVOKFe0
- [2] Reasoning Structure of Large Language Models(ICML 2026) — https://openreview.net/forum?id=SX7LSFG4IH
- [3] LogicTree: Improving Complex Reasoning of LLMs via Instantiated Multi-step Synthetic Logical Data(NeurIPS 2025) — https://openreview.net/forum?id=z4AMrCOetn
- [4] LogicSAGE: Neuro-Symbolic Reasoning with Socratic-Guided Enhancement(ICML 2026) — https://openreview.net/forum?id=GxSB5ZYfM4
- [5] Enhancing Language Model Reasoning with Structured Multi-Level Modeling(ICLR 2026) — https://openreview.net/forum?id=PlkzZhqBCd
- [6] Beyond Accuracy: Dissecting Mathematical Reasoning for LLMs Under Reinforcement Learning(NeurIPS 2025) — https://openreview.net/forum?id=vTWNVYuvuF
<!--fusion:end-->
