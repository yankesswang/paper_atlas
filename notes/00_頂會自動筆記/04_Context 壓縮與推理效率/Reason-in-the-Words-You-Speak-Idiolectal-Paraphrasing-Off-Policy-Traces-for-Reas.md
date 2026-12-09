---
title: "Reason in the Words You Speak: Idiolectal Paraphrasing Off-Policy Traces for Reasoning Distillation in VideoLLMs"
date: "2026-08-27"
source: "NeurIPS 2026"
authors: "Ji Soo Lee, Jinyoung Park et al."
sector: "Computer Vision"
tags:
  - VideoLLM
  - Reasoning-Distillation
  - GRPO
  - Off-Policy
  - Dual-Reference-Decoding
url: https://arxiv.org/abs/2608.26684v4
---

## 30 秒看懂這篇論文


![[arxiv_2608_26684_overview.png]]
*一圖看懂 Reason in the Words You Speak（科普總覽圖卡）*

- **在做什麼**: 輸入一段影片和問題，以及一個「強老師」寫出的高品質推理過程；輸出是一個經過「改寫」的推理過程，讓學生模型能用自己的語言習慣學會這個推理邏輯，而不是死記硬背老師的原文。
- **核心突破**: 就像把一本外語教科書翻譯成你母語的「口語化版本」，而不是逐字翻譯。這樣學生讀起來不費力（符合模型原本的詞彙分布），才能真正吸收其中的邏輯，而不是因為讀不懂而放棄學習。
- **最亮眼的結果**: 在 Qwen3-VL-4B 模型上，相比直接混入老師答案的舊方法（Mixed-Policy GRPO），平均分數從 39.5 提升到 57.2（+17.7 分）；在數學推理任務上，平均分數從 31.1 提升到 41.1（+10.0 分）。

# 一、這篇想解決什麼痛點？

當我們試圖讓小型影片理解模型（VideoLLM）學會複雜推理時，通常會請一個強大的「老師模型」生成標準答案（Privileged Traces）。過去的做法是直接把这些「老師的答案」混進訓練資料裡（稱為 Mixed-Policy GRPO）。但問題是，老師的說話方式（用詞、句式）跟學生模型原本的習慣差異太大，導致學生模型在學習時，很多關鍵詞被系統判定為「太奇怪、機率太低」而直接忽略（Clipping）。結果就是：模型雖然猜對了答案，卻沒學會「為什麼」對，因為解釋答案的關鍵推理詞被丟棄了。

| 維度 | 舊做法 (Mixed-Policy GRPO) | 本論文 (Echo-GRPO) |
| :--- | :--- | :--- |
| **推理來源** | 直接使用老師模型的原始推理文本 | 將老師文本改寫成學生模型的「口語習慣」(Idiolect) |
| **分布匹配** | 分布不匹配 (Out-of-Distribution)，關鍵詞機率低 | 分布匹配 (In-Distribution)，關鍵詞機率高 |
| **訓練穩定性** | 大量關鍵詞被 Clipping 忽略，學習信號中斷 | 減少 Clipping，梯度能流過關鍵推理詞 |
| **學習效果** | 學會猜答案，但推理鏈條斷裂 | 學會完整的、基於視覺證據的推理邏輯 |

# 二、怎麼做到的？（先看直覺，再看細節）

## 2.1 生活比喻秒懂核心思路

想像你在學外語，老師給你一篇完美的英文作文。如果你直接背這篇英文，你會覺得很彆扭，因為很多詞彙不是你日常會用的。但如果你把這篇作文「翻譯」成你平時說話的習慣（比如把正式用語換成口語），同時保留原本的邏輯意思，你就更容易理解並吸收其中的道理。Echo-GRPO 做的就是這件事：它不改變推理的「意思」（語義），但改變了表達的「方式」（分布），讓它變成學生模型「聽得懂、學得進」的話。

![[arxiv_2608_26684_fig01.png]]
*圖 1：Token 層級的對數機率比較。上方顯示舊方法（Mixed-Policy）讓關鍵詞（如 "school of fish"）落在低機率區域（紅色），下方顯示本方法（Echo-GRPO）將相同意思改寫為高機率區域（綠色/白色）的詞彙（如 "several fish"）。*
> **怎麼看這張圖**：紅色代表模型覺得這個詞「很罕見、不太可能出現」。舊方法強迫模型學習罕見詞，導致學習失敗；本方法把罕見詞換成常見詞，模型就能順利學習。

## 2.2 運作流程

1. **生成老師答案**：使用強模型（如 Seed1.5-VL）針對影片問題生成高品質的推理過程 $\tilde{y}$。（為什麼：確保推理邏輯的正確性和深度。）
2. **雙參考改寫 (DRD)**：使用「雙參考解碼」將 $\tilde{y}$ 改寫為 $y_{\text{rewrite}}$。
   - **語義參考**：確保改寫後的內容意思跟老師答案一致（例如：把 "bag" 改成 "box" 如果老師說的是箱子）。
   - **分布參考**：確保改寫後的詞彙是學生模型原本就愛用的（例如：把 "shown" 改成 "visible"）。
   - （為什麼：同時滿足「意思對」和「讀起來自然」兩個條件，避免分布偏移。）
3. **GRPO 訓練**：將改寫後的 $y_{\text{rewrite}}$ 與其他隨機生成的回答一起，進行群組相對策略優化（GRPO）。（為什麼：因為 $y_{\text{rewrite}}$ 符合學生模型的分布，所以不會被 Clipping 機制丟棄，梯度能正常更新。）
4. **評估與迭代**：在多個影片理解基準上測試，並觀察訓練過程中的 Clipping 比例變化。（為什麼：驗證方法是否真的減少了關鍵詞的丟棄，並提升了最終準確率。）

## 2.3 關鍵技術與算力成本

**雙參考解碼 (Dual-Reference Decoding, DRD)**
核心公式結合了兩個條件分布：
$$ \pi_{\text{rewrite}}(y_t | \dots) \propto \pi_{\theta_0}(y_t | \dots, \tilde{y}) \cdot \mathbb{I}(y_t \in \mathcal{V}_k) $$
其中 $\mathcal{V}_k$ 是學生模型原生分布下機率最高的 $k$ 個詞彙集合。
**白話說就是**：只允許選擇那些「既符合老師意思」又「是學生模型常用詞」的選項。如果一個詞很符合老師意思但學生模型從不用，就被排除；如果一個詞學生模型常用但意思不對，也被排除。

**GRPO 目標函數**
$$ J_{\text{GRPO}}(\theta) = \mathbb{E} \left[ \frac{1}{G} \sum_{i=1}^{G} \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \min(\hat{r}_{i,t}(\theta)\hat{A}_i, \text{clip}(\hat{r}_{i,t}(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_i) \right] $$
**白話說就是**：這是一個強化學習目標，它比較模型生成的回答與參考回答的相似度，並根據獎勵（Reward）調整參數。關鍵在於，因為我們用了改寫後的參考回答，$\hat{r}_{i,t}$（重要性採樣比率）不會偏離 1 太多，所以不會觸發 Clipping，學習信號得以保留。

**模型規模與算力成本**
- **模型**：InternVL3.5-4B, Qwen3-VL-4B, Qwen3-VL-8B。
- **硬體**：NVIDIA RTX PRO 6000 Blackwell Max-Q GPUs。
- **DRD 成本**：離線預處理階段，每個 token 耗時約 163.9 ms（相比無 DRD 的 9.4 ms）。這是一次性成本，推理時無額外開銷。
- **訓練資料**：2.4K 樣本（來自 OneThinker-SFT-340K）。

# 三、實驗證明了什麼？（主要發現與圖表解讀）

| 模型 | 方法 | VideoMMMU | MMVU (MC) | Video-Holmes | VSI-Bench | VideoMME | 平均分數 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Qwen3-VL-4B | Mixed-Policy GRPO | - | - | - | - | - | 39.5 |
| Qwen3-VL-4B | **Echo-GRPO** | 59.1 | 68.8 | 46.7 | 50.9 | 60.7 | **57.2** |
| Qwen3-VL-4B | GRPO (Baseline) | - | - | - | - | - | 55.9 |
| Qwen3-VL-8B | **Echo-GRPO** | - | - | - | - | - | **58.2** |

> **一句話讀表**：Echo-GRPO 在 4B 模型上比舊方法高出 17.7 分，甚至超越了純 GRPO 基線，證明「改寫」比「直接混入」更有效。

## 3.1 關鍵詞被 Clipping 是舊方法失敗的主因

舊直覺認為，只要把老師的答案混進去，模型就能學會。但論文發現，舊方法中高達 71.8% 被 Clipping（忽略）的詞都是語義上非常重要的詞（如名詞、關鍵動詞）。這意味著模型雖然猜對了答案，但解釋答案的邏輯鏈條被切斷了。

![[arxiv_2608_26684_fig02.png]]
*圖 2：Clipping 比例比較。左圖顯示 Mixed-Policy GRPO 在訓練後期 Clipping 的樣本數遠高於 Echo-GRPO；右圖顯示 Mixed-Policy GRPO 中 71.8% 的 Clipping 詞是語義關鍵詞，而 Echo-GRPO 僅為 67.5%。*
- **怎麼看這張圖**：右側長條圖顯示，舊方法丟棄的詞裡，大部分是「重要詞」。這就像你聽課時，老師講的關鍵點你因為聽不懂而跳過，最後只記得結論，忘了過程。
- **關鍵數字**：Mixed-Policy GRPO 的語義關鍵詞 Clipping 比例為 71.8%，Echo-GRPO 為 67.5%（降低 4.3 個百分點）。
- **結論**：減少關鍵詞的 Clipping 是提升推理學習效果的關鍵。

## 3.2 改寫必須同時考慮「語義」和「分布」

舊直覺認為，只要把老師的答案翻譯成自然語言就行。但論文發現，如果只考慮語義（意思對）或只考慮分布（讀起來自然），效果都不如兩者兼顧。

![[arxiv_2608_26684_fig04.png]]
*圖 3：Echo-GRPO 概覽。展示 DRD 如何結合語義參考（黃色）和分布對齊（藍色）來生成改寫後的推理軌跡。*
- **怎麼看這張圖**：圖中顯示，DRD 在選擇每個詞時，會同時檢查兩個條件：1) 是否符合老師的意思（語義參考）；2) 是否是學生模型常用的詞（分布參考）。只有兩者都滿足的詞才會被選中。
- **關鍵數字**：在 Qwen3-VL-4B 上，DRD 平均分數為 58.2，僅用語義參考為 56.8，僅用分布參考為 54.9。
- **結論**：雙參考解碼（DRD）是必要的，單獨使用任一參考都會導致性能下降。

## 3.3 Echo-GRPO 能作為「插拔式」模組提升其他方法

舊直覺認為，這種改寫方法只能用於特定的訓練框架。但論文發現，它可以作為一個模組，插入到其他強化學習或監督微調框架中，並帶來提升。

![[arxiv_2608_26684_fig06.png]]
*圖 6：Echo 作為插拔模組的訓練動態。比較了基線 LUFFY 與整合了 Echo 的 LUFFY 及 RL w/ SFT。*
- **怎麼看這張圖**：圖中顯示，整合了 Echo 的方法（如 "RL w/ SFT + Echo"）在準確率和獎勵上都高於基線，且信心度（Confidence）更穩定。
- **關鍵數字**：在 Qwen3-VL-4B 上，LUFFY + Echo 平均分數為 52.2，比 LUFFY 基線高 0.3 分；RL w/ SFT + Echo 平均分數為 53.0，比 RL w/ SFT 基線高 2.6 分。
- **結論**：Echo-GRPO 的改寫策略具有通用性，可以增強其他推理蒸餾框架的效果。

## 3.4 在數學推理任務上同樣有效

舊直覺認為，這種方法只適用於影片理解。但論文發現，它在純文本數學推理任務上也能帶來顯著提升。

![[arxiv_2608_26684_fig07.png]]
*圖 7：分布內與分布外泛化能力。Echo-GRPO 在分布內（In-Distribution）準確率為 78.3%，分布外（Out-of-Distribution）準確率為 57.2%，均優於其他方法。*
- **怎麼看這張圖**：圖中顯示，Echo-GRPO 在分布內和分布外任務上都表現最佳，特別是在分布外任務上，比 Mixed-Policy GRPO 高出 17.7 分（57.2 vs 39.5）。
- **關鍵數字**：在 Qwen3-4B 數學推理任務上，Echo-GRPO 平均分數為 41.1，比 Mixed-Policy GRPO 的 31.1 高 10.0 分。
- **結論**：Echo-GRPO 的核心思想（將離策略軌跡改寫為策略內軌跡）具有跨領域的通用性，不僅限於影片理解。

# 四、限制、風險與使用前要注意的事

> [!warning]
> - **依賴初始策略的「口語習慣」建模**：DRD 假設初始策略 $\pi_{\theta_0}$ 能準確代表學生模型的「口語習慣」。如果模型在訓練過程中快速改變了用詞風格，DRD 的改寫可能不再匹配，導致效果下降。
> - **離線預處理成本**：DRD 需要在訓練前對所有樣本進行離線改寫，每個 token 耗時約 163.9 ms。對於大規模資料集，這可能帶來顯著的預處理時間和計算資源開銷。
> - **不改變底層目標函數**：Echo-GRPO 僅改寫輸入的推理軌跡，不修改 GRPO 的目標函數或獎勵結構。如果底層獎勵設計有問題，改寫無法解決根本性的學習偏差。

# 五、對研究與工程的啟發

1. **「分布對齊」是離策略學習的關鍵**：在強化學習或蒸餾中，直接混入高品質但分布不匹配的資料會導致學習信號中斷。將資料改寫為符合學生模型分布的形式，可以顯著提升學習效率。
2. **雙參考解碼可作為通用模組**：DRD 的「語義 + 分布」雙參考機制可以應用於其他需要將離策略資料轉化為策略內資料的場景，如程式碼生成、數學推理等。
3. **關注「關鍵詞 Clipping」作為診斷指標**：在訓練過程中，監控被 Clipping 的詞是否為語義關鍵詞，可以幫助診斷模型是否真正學會了推理邏輯，而僅僅是猜對了答案。

<!--fusion:start-->
# 附二、跨文獻知識融合(系統生成)

> [!note] 系統生成,非原論文內容
> 以 向量 / BM25 / tag 三路召回舊論文庫,逐篇判定關係;只收錄兩邊證據都能逐字定位的關係(prompt fusion-v1、model qwen3.8-27b)。

## 相關論文與關係

| 論文 | 關係 | 成立條件 | 關鍵證據 |
| :--- | :--- | :--- | :--- |
| WS-GRPO (ICML 2026) | complementary | 兩者皆針對 GRPO 在推理任務中的局限性提出改進；A 解決知識/能力邊界問題（通過離策略數據的風格對齊來學習新技能）；B 解決計算效率/冗餘問題（通過弱監督信號來減少不必要的推理長度） | WS-GRPO 訓練偏好模型從僅結果正確性產生前綴級信號，以指示何時額外延續是有利的。 |
| Probing to Refine (ICLR 2026) | complementary | 兩者皆針對 LLM 推理蒸餾中學生模型難以內化教師推理邏輯的問題；A 側重於解決 off-policy 數據與學生策略分布不匹配問題，通過改寫文本風格（idiolect）來對齊策略；B 側重於解決表面模式記憶問題，通過生成解釋性探測問句來強制學生闡述邏輯 | 解釋性反轉（EI）生成針對性的「解釋性探測」，迫使學生闡述答案背後的底層邏輯，而非僅僅記憶它。 |
| Rationale-Guided Policy Optimization (NeurIPS 2026) | same_problem_diff_method | 兩篇論文都針對 on-policy RL 在推理任務中因模型自身能力不足而導致的學習瓶頸，提出引入外部推理軌跡的解決方案；A 強調透過「idiolectal paraphrasing」消除分布差異以穩定梯度，B 則強調透過「adaptive scaffolding」動態調整輔助程度以保留探索自由 | 現有方法通過納入離策略示範、專家軌跡或模型生成的解決方案來緩解此問題，但通常要求輔助數據與強化學習任務的格式相匹配。 |
| VOLD (CVPR 2026) | builds_on | A 明確指出 B 所代表的先前工作（inject privileged reasoning traces）存在 off-policy mismatch 問題；A 提出的 Echo-GRPO 旨在解決 B 中未充分處理的分布不一致問題，通過 idiolectal paraphrasing 對齊學生策略 | VOLD 結合了通過群組相對策略優化（GRPO）進行的強化學習與在策略蒸餾，允許學生推理軌跡由教師模型引導。 |
| BREAD (NeurIPS 2025) | builds_on | A 論文明確將 B 論文（或同類 Mixed-Policy GRPO 方法）視為解決 on-policy GRPO 限制的先前工作；A 論文指出 B 類方法（注入專家軌跡）存在 off-policy mismatch 問題，並提出 Echo-GRPO 作為改進方案 | 為了解決這些問題，我們引入了 BREAD，一種通過部分專家指導和分支滾出來橋接 SFT 和 RL 的 GRPO 變體。 |
| DeepVideo-R1 (NeurIPS 2025) | complementary | 兩篇論文均針對 VideoLLM 中的 GRPO 訓練進行改進；A 關注 off-policy 數據分布不匹配導致的梯度裁剪問題，B 關注 on-policy 訓練中的 advantage 消失及對 safeguard 的依賴；兩者解決的是 GRPO 在視頻推理中不同方面的失效模式 | Reg-GRPO 將 GRPO 損失函數重新表述為回歸任務，直接預測 GRPO 中的優勢，消除了對裁剪和最小函數等保護措施的需求。 |
| Learning to Reason under Off-Policy Guidance (NeurIPS 2025) | builds_on | A 明確引用 B (LUFFY) 作為 prior work；A 指出 B 的方法存在 off-policy mismatch 導致 gradient clipping 的問題；A 提出 Echo-GRPO 作為改進方案，解決 B 中未解決的分布不匹配問題 | LUFFY 通過在訓練期間結合離策略示範與在策略滾出來動態平衡模仿與探索，具體而言，LUFFY 結合了具有理論保證收斂率的混合策略 GRPO 框架，以及通過常規化重要性採樣進行策略塑形，以避免混合策略訓練中的表面化和僵化模仿。 |

## 融合洞見

*   在視頻推理蒸餾中，單純依賴混合策略（如 LUFFY 或 BREAD）或回歸損失（如 DeepVideo-R1）不足以解決離策略數據與學生策略的分布錯位問題；必須結合「idiolectal paraphrasing」將教師軌跡改寫為學生自身的語言風格，才能避免關鍵推理 token 被梯度裁剪，從而實現推理邏輯的有效內化（依據：Learning to Reason under Off-Policy Guidance, BREAD, DeepVideo-R1）。
*   推理蒸餾的最優解需同時處理「表達形式對齊」與「邏輯結構內化」兩個維度：前者通過 idiolect 改寫解決分布偏移，後者通過解釋性探測問句（Explanatory Probes）防止表面模式記憶，單一維度的優化可能導致泛化能力不足（依據：Probing to Refine, Rationale-Guided Policy Optimization）。
*   針對 GRPO 在視頻模型中的局限性，可同時應用「能力邊界擴展」與「計算效率優化」：利用 idiolectal paraphrasing 引入離策略數據以突破學生模型的能力天花板，同時結合弱監督信號（如 WS-GRPO 的前綴級信號）來減少不必要的推理長度，從而同時提升推理的深度與效率（依據：WS-GRPO, VOLD）。
*   相比於 VOLD 依賴冷啟動對齊的在策略蒸餾，引入 idiolectal paraphrasing 可將方法從「需要預先對齊」推進到「自動對齊」階段，解決即使在使用在策略框架時，教師軌跡與學生策略分布不匹配仍會導致學習失敗的問題（依據：VOLD, Rationale-Guided Policy Optimization）。

## 參考
- [1] WS-GRPO: Weakly-Supervised Group-Relative Policy Optimization for Rollout-Efficient Reasoning(ICML 2026) — https://openreview.net/forum?id=KsvEE4OFzR
- [2] Probing to Refine: Reinforcement Distillation of LLM Reasoners via Explanatory Inversion(ICLR 2026) — https://openreview.net/forum?id=rkIw2GqYEt
- [3] Rationale-Guided Policy Optimization: Learning to Reason with Adaptive Rationale Scaffolding(NeurIPS 2026) — https://openreview.net/forum?id=vitmYGWw3g
- [4] VOLD: Reasoning Transfer from LLMs to Vision-Language Models via On-Policy Distillation(CVPR 2026) — https://cvpr.thecvf.com/virtual/2026/poster/36362
- [5] BREAD: Branched Rollouts from Expert Anchors Bridge SFT & RL for Reasoning(NeurIPS 2025) — https://openreview.net/forum?id=NUDaln2vCe
- [6] DeepVideo-R1: Video Reinforcement Fine-Tuning via Difficulty-aware Regressive GRPO(NeurIPS 2025) — https://openreview.net/forum?id=2YPypUwWIv
- [7] Learning to Reason under Off-Policy Guidance(NeurIPS 2025) — https://openreview.net/forum?id=vO8LLoNWWk
<!--fusion:end-->
