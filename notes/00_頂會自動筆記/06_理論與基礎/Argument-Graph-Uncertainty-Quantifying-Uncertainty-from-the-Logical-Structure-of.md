---
title: "Argument Graph Uncertainty: Quantifying Uncertainty from the Logical Structure of Reasoning Chains"
date: "2026-10-14"
source: "NeurIPS 2026 (poster)"
authors: "Simon Baur, Sumire Honda et al."
sector: "AI Safety & Interpretability"
tags:
  - Uncertainty-Quantification
  - Reasoning-Chains
  - NLI
  - Bayesian-Methods
  - LLM-Evaluation
url: https://arxiv.org/abs/2610.20328v1
---

## 30 秒看懂這篇論文


![[arxiv_2610_20328_overview.png]]
*一圖看懂 Argument Graph Uncertainty（科普總覽圖卡）*

- **在做什麼**:輸入模型生成的一條推理鏈（Chain-of-Thought），輸出該答案的「邏輯結構可信度分數」，用來判斷模型是否真的想清楚了。
- **核心突破**:過去像看「天氣預報準確率」（多次抽樣一致性）或「語氣自信程度」（Token 熵值），本論文改為檢查「論證邏輯是否自相矛盾」（Argument Graph），捕捉內部邏輯衝突。
- **最亮眼的結果**:在 GPQA Diamond 等基準測試中，將此方法與傳統一致性分數結合後，預測拒絕率（PRR）平均提升 0.10，且計算成本遠低於多次抽樣法。

# 一、這篇想解決什麼痛點？

當大型語言模型（LLM）進行複雜推理時，我們很難判斷它給出的答案到底是「深思熟慮」還是「胡說八道」。現有的不確定性量化方法主要有兩大缺陷：一是「一致性方法」（Consistency-based），需要對同一問題多次抽樣並比較結果，計算成本暴增且丟失了單次推理過程中的邏輯細節；二是「Token 級熵值」（Token-level Entropy），在長上下文或經過強化學習訓練的模型中，往往因為輸出分佈過於尖銳而失效，無法區分真正的語義不確定與單純的用詞變化。

| 維度 | 舊做法（一致性 / Token 熵） | 本論文（AGU） |
| :--- | :--- | :--- |
| **訊號來源** | 多次抽樣的結果差異 / 單個 Token 的機率分佈 | 單次推理鏈中步驟間的邏輯支持與矛盾關係 |
| **計算成本** | 高（需 $N$ 倍推理解析）/ 低但訊號雜訊大 | 低（僅需輕量 NLI 模型分析結構，無需額外調用主模型） |
| **捕捉能力** | 無法區分「邏輯錯誤」與「隨機波動」 | 能識別推理鏈內部的自相矛盾（Internal Logical Conflict） |
| **適用場景** | 通用任務，但對深度推理效果遞減 | 特別適合需要嚴謹邏輯推導的多選題（MCQA） |

# 二、怎麼做到的？（先看直覺，再看細節）

## 2.1 生活比喻秒懂核心思路

想像你在審閱一份法律辯護書。傳統方法像是問律師：「你講了十次，有幾次說法一樣？」（一致性），或者聽他說話時語氣是否堅定（Token 熵）。但本論文的方法是請一位邏輯學家，把辯護書拆成一句句論點，檢查這些論點之間是否有互相打架的地方（例如前文說 A 導致 B，後文卻說 B 導致非 A）。如果論點間邏輯緊密且無矛盾，可信度就高；若充滿自相矛盾，即使語氣再堅定，也不確定性也極高。

![[arxiv_2610_20328_fig01.png]]
*圖 1：AGU 管線概覽。推理鏈被分割為節點，透過 NLI 模型構建「段-段」與「段-選項」兩張圖，最終匯聚為 Dirichlet 參數以計算不確定性。*
> **怎麼看這張圖**：左側是原始推理文本被切分為 $v_1$ 到 $v_4$ 的節點；中間顯示 NLI 模型如何判斷節點間的關係（支持/矛盾）以及節點對答案選項的支持度；右側則是這些結構訊號如何轉化為最終的不確定性分數 $H_{\text{norm}}$。

## 2.2 運作流程

1. **推理分割（Reasoning Segmentation）**：將單條推理鏈切分為 $n$ 個語義完整的命題片段（使用輕量 LLM 或簡單段落規則）。
   *（為什麼這樣設計：將連續文本轉化為可分析的原子邏輯單元，避免長句干擾。）*
2. **NLI 邊評分（NLI Edge Scoring）**：對每對片段 $(v_i, v_j)$ 及片段與選項 $(v_i, h_k)$ 使用預訓練 NLI 模型計算「支持」（Entailment）、「中立」（Neutral）、「矛盾」（Contradiction）的機率。
   *（為什麼這樣設計：用機率化的邏輯關係取代二元的對錯判斷，保留不確定性資訊。）*
3. **圖構建與證據匯聚（Graph Construction & Aggregation）**：建立「段-段圖」捕捉全局一致性與衝突，以及「段-選項承諾圖」映射每個步驟對答案的支持度；將這些邊分數加權匯聚為各選項的 Dirichlet 濃度參數 $\alpha_k$。
   *（為什麼這樣設計：Dirichlet 分佈能自然地將離散的邏輯證據轉化為連續的不確定性度量。）*
4. **不確定性計算（Uncertainty Calculation）**：從 Dirichlet 後驗分佈計算正規化預測熵 $H_{\text{norm}}$。
   *（為什麼這樣設計：熵值越高代表模型對哪個選項越猶豫，即邏輯結構越混亂。）*

## 2.3 關鍵技術與算力成本

核心公式將 NLI 的機率輸出轉化為證據強度：
$$ e_{i,k} = \max(0, p_E(v_i, h_k) - p_C(v_i, h_k)) $$
**白話說就是**：一個步驟對某個選項的支持度，等於它「支持該選項」的機率減去「反對該選項」的機率（若為負則視為 0）。

全局衝突指標用於懲罰自相矛盾的推理鏈：
$$ \text{Conflict} = \frac{1}{n(n-1)} \sum_{i \neq j} p_C(v_i, v_j) $$
**白話說就是**：計算所有步驟對之間「互相矛盾」的平均機率，衝突越高，整體可信度越低。

最終的不確定性分數為 Dirichlet 預測均值的正規化香農熵：
$$ U_{\text{AGU}}(R) = \frac{-\sum_{k=1}^K \hat{p}_k \log \hat{p}_k}{\log K} $$
**白話說就是**：如果模型對四個選項的證據分佈很平均（例如 0.25, 0.25, 0.25, 0.25），熵值最高，代表最不確定；若集中在某一個選項，熵值低，代表較確定。

**模型規模與算力成本**：
- **輔助模型**：使用 DeBERTa（小型 NLI 模型）進行邏輯評分，分割可使用 Qwen-8B Instruct 或零成本的段落切分。
- **額外推理解析**：**無**。不需要對被評估的主模型進行多次抽樣。
- **複雜度**：若使用滑動視窗（Windowed, $w=10$），NLI 評分成本為線性 $\mathcal{O}(L)$；若全對全（All-to-all）則為二次方 $\mathcal{O}(L^2)$。論文建議使用滑動視窗以平衡效率與效果。

# 三、實驗證明了什麼？（主要發現與圖表解讀）

| 資料集 | $U_{\text{AGU}}$ (PRR) | $U_{\text{Cons}}$ (PRR) | $U_{\text{Token}}$ (PRR) | $U_{\text{AGU}} + U_{\text{Cons}}$ (PRR) |
| :--- | :---: | :---: | :---: | :---: |
| **GPQA Diamond** | 0.45 | ~0.30-0.46* | < 0.10 | **~0.55-0.68** |
| **MMLU-Pro** | 0.46 | 0.52 | 0.06 | **0.64** |
| **TruthfulQA MC4** | 0.36 | 0.41 | 0.21 | **0.53** |

> **一句話讀表**：單獨使用 AGU 已優於 Token 熵，且與一致性方法結合後（等權重混合），在所有測試模型上均達到最佳表現，證明兩者捕捉的是不同維度的不確定性。
*(註：GPQA Diamond 的 $U_{\text{Cons}}$ 因模型而異，部分模型如 DeepSeek-R1-Llama-70B 為 0.46，但整體平均低於 AGU+Cons)*

![[arxiv_2610_20328_fig03.png]]
*圖 2：PRR 比較。結合 $U_{\text{AGU}}$ 與 $U_{\text{Cons}}$ 的曲線（最上方）在所有模型和資料集上均優於單獨使用任一方法。*
- **怎麼看這張圖**：橫軸為拒絕率，縱軸為準確率。曲線越靠左上角代表效能越好。結合方法的曲線明顯高於其他兩條，顯示它能更精準地識別出「該拒絕的低置信度預測」。
- **關鍵數字**：在 MMLU-Pro 上，結合方法的平均 PRR 為 0.64，比最佳單項方法（$U_{\text{Cons}}$ 的 0.52）高出 0.12。
- **結論**：邏輯結構不確定性與抽樣一致性是正交訊號，合併使用可顯著提升選擇性拒絕（Selective Abstention）的能力。

## 3.1 Token 熵值在深度推理中幾乎失效

![[arxiv_2610_20328_fig04.png]]
*圖 3：不確定性分數分佈對比。上方 Token Entropy 集中在接近 0 處；下方 Consistency 呈雙峰分佈；中間 AGU 廣泛分佈於 [0, 1]。*
- **怎麼看這張圖**：Token Entropy 的直方圖幾乎全部堆疊在左側（低熵），意味著模型對每個 Token 都很「自信」，無法區分正確與錯誤答案。AGU 則呈現平滑的分佈，能細微地區分不同程度的不確定性。
- **關鍵數字**：Token Entropy 的 PRR 平均僅為 0.06（MMLU-Pro），接近隨機猜測；而 AGU 達到 0.46。
- **結論**：依賴單個 Token 的機率分佈來判斷推理鏈整體可信度是不可靠的，特別是對於經過強化學習訓練、輸出分佈尖銳的模型。

## 3.2 邏輯結構具有局部性，滑動視窗足以捕捉訊號

![[arxiv_2610_20328_fig05.png]]
*圖 4：NLI 邊統計與穩健性。左側顯示 NLI 預測類別分佈（中立佔多數），右側顯示對 NLI 錯誤的容忍度。*
- **怎麼看這張圖**：雖然此圖主要展示穩健性，但結合正文資料可知，遠距離片段間的關係多為「中立」。因此，只需關注鄰近片段（Window $w=10$）即可捕捉大部分邏輯衝突訊號。
- **關鍵數字**：使用 Window $w=10$ 時，PRR 與 All-to-all 幾乎相同（平均 0.42 vs 0.42），但計算的邊對數量從 2681 萬減少到 146 萬（約 18 倍效率提升）。
- **結論**：推理鏈中的邏輯矛盾主要發生在相鄰步驟之間，無需進行昂貴的全局 pairwise 比較。

## 3.3 AGU 訊號獨立於推理長度

![[arxiv_2610_20328_fig06.png]]
*圖 5：計算成本與效能權衡。左側為解析式成本，右側為實際牆鐘時間。AGU 的額外開銷極小。*
- **怎麼看這張圖**：雖然此圖主要展示成本，但論文資料指出 $U_{\text{AGU}}$ 與推理鏈長度（Segment Count）有中等相關性（$\rho=0.43$）。然而，當回歸去除長度影響後，殘差 PRR 仍達 0.33。
- **關鍵數字**：單純使用「片段數量」作為不確定性指標的 PRR 為 0.33，而 $U_{\text{AGU}}$ 為 0.45。去除長度依賴後，AGU 仍保留顯著訊號。
- **結論**：AGU 不僅僅是「推理越長越不確定」的代理指標，它確實捕捉到了與長度無關的內部邏輯品質資訊。

# 四、限制、風險與使用前要注意的事

> [!warning] 實務應用注意事項
> - **僅限多選題（MCQA）**：目前的 AGU 框架依賴「段-選項承諾圖」來計算對特定答案的支持度。若要應用於開放式生成（Open-ended Generation），必須重新設計如何將邏輯結構映射到連續空間或自由文本的不確定性，目前尚未驗證。
> - **NLI 模型的領域偏差**：DeBERTa 等通用 NLI 模型在處理高度專業化的科學語言（如 GPQA 中的物理/化學符號）時可能誤判「支持」與「矛盾」。雖然論文顯示對雜訊有穩健性，但在極端專業領域仍需謹慎。
> - **輔助模型依賴**：效能取決於分割模型和 NLI 模型的品質。若使用過小的 NLI 模型，邏輯關係判斷錯誤率上升，會直接導致不確定性分數失真。

# 五、對研究與工程的啟發

1. **正交訊號融合策略**：在構建 LLM 評估系統時，不應只依賴單一維度的指標（如僅看一致性或僅看熵值）。將「結構邏輯訊號」（AGU）與「行為統計訊號」（Consistency）結合，能顯著提升對模型失敗模式的覆蓋率。
2. **輕量級後置分析架構**：AGU 證明可以在不增加主模型推理解析次數的前提下，透過小型輔助模型（NLI/Segmenter）提取高價值資訊。這為構建低成本的「推理品質監控器」提供了範本，特別適合需要即時評估大量推理鏈的場景。
3. **局部性假設的工程應用**：既然邏輯衝突主要發生在鄰近步驟，未來的推理增強技術（如 Self-Correction）可以優先檢查相鄰步驟的一致性，而非全鏈重驗，從而大幅降低計算開銷。

<!--fusion:start-->
# 附二、跨文獻知識融合(系統生成)

> [!note] 系統生成,非原論文內容
> 以 向量 / BM25 / tag 三路召回舊論文庫,逐篇判定關係;只收錄兩邊證據都能逐字定位的關係(prompt fusion-v1、model qwen3.8-27b)。

## 相關論文與關係

| 論文 | 關係 | 成立條件 | 關鍵證據 |
| :--- | :--- | :--- | :--- |
| CHAIN: Complementary Signed Graph Propagation for Uncertainty Quantification in Large Language Models (NeurIPS 2026) | complementary | 兩篇均針對 LLM 不確定性量化且採用圖結構；A 聚焦單一推理鏈內部邏輯，B 聚焦多回應間的集合結構 | B 提出 CHAIN 構建語義圖，將每個回應視為節點，邊來自富集關係與矛盾關係等互補視角。 |
| Complementing Self-Consistency with Cross-Model Disagreement for Uncertainty Quantification (ICLR 2026) | complementary | 兩篇均針對 LLM 不確定性量化；A 基於單次推理鏈邏輯結構，B 基於跨模型分歧；兩者信號正交且互補 | B 進一步通過一致性與互補性診斷來特徵化 EU（跨模型分歧）在何時最為有用。 |
| Diagnostic Analysis for Large Language Model Reasoning (EMNLP 2026) | complementary | 兩篇均關注利用推理結構進行不確定性估計或診斷；A 側重從單個 CoT 構建圖獲得正交信號，B 側重評估圖結構本身的可靠性 | B 的黃金圖實驗顯示，圖結構僅作為提示上下文時效益有限，但能通過置信分數改善正確與錯誤答案的分離並啟用節點級診斷。 |
| Mining Logic under Uncertainty: Probabilistic Soft Logic with Energy-Based Inference for Chain-of-Thought Verification (NeurIPS 2026) | complementary | 兩篇均關注 CoT 推理中的不確定性處理與驗證；A 側重從邏輯結構提取不確定性估計，B 側重使用概率軟邏輯進行形式化驗證 | B 提出 ProbVeri，一個基於能量最小化的概率軟邏輯框架，將標記不確定性的推理步驟表示為連續真值分配上的加權軟邏輯約束。 |
| TokUR: Token-Level Uncertainty Estimation for Large Language Model Reasoning (ICLR 2026) | complementary | A 明確指出其方法與現有方法（包括 token-based）具有正交性並作為補充；B 是典型的 token-level 不確定性估計方法 | B 引入低秩隨機權重擾動，在 LLM 解碼期間生成預測分佈以進行 token 級不確定性估計。 |
| Localizing Input Uncertainty Quantification for Large Language Models via Shapley Values (NeurIPS 2026) | complementary | 兩篇均關注 LLM 不確定性量化；A 聚焦基於推理鏈邏輯結構的輸出端/過程端不確定性，B 聚焦基於 Shapley 值的輸入端不確定性歸因 | B 指出當前不確定性量化方法主要運作於輸出層級，往往無法區分不確定性是源於模型知識缺乏還是用戶輸入的歧義。 |
| Sampling Less, Knowing More: Contradiction-aware Adaptive Spectral and Entropic Uncertainty Quantification for LLMs (EMNLP 2026) | complementary | 兩篇均針對 LLM 不確定性量化；A 使用單次推理鏈的邏輯結構，B 使用多次採樣的語義分歧與熵；兩者均捕捉其他方法遺漏的正交信號 | B 的 CASE 方法納入 token 級預測熵作為互補不確定性信號，以緩解圖結構在一致錯誤下的失效問題。 |
| Evidential Semantic Uncertainty Decomposition for Large Language Models (NeurIPS 2026) | complementary | A 針對多選題的鏈式推理結構，B 針對自由形式生成的語義多樣性；兩者均採用 Evidential Deep Learning (EDL) 框架來量化不確定性 | B 提出證據探測框架 (EPN) 進行語義不確定性分解，對每個提示，採樣回應定義不同輸出語義的語義框架並為每個語義類別提供初始支持。 |

## 融合洞見

*   **多層級正交信號的集成必要性**：結合基於單次推理鏈內部邏輯結構的不確定性（AGU）與基於多次採樣語義分歧或跨模型分歧的不確定性（如 CHAIN、EU、CASE），可以構建一個同時捕捉「局部邏輯錯誤」與「全局一致性錯誤」的健壯 UQ 系統，因為單一維度的信號無法覆蓋所有錯誤模式（AGU, CHAIN, EU, CASE）。
*   **輸入歧義與內部邏輯崩潰的區分機制**：將基於推理鏈邏輯結構的輸出端不確定性（AGU）與基於 Shapley 值的輸入端不確定性歸因（Shapley UQ）結合，能夠有效區分不確定性的來源是「模型內部推理邏輯的崩潰」還是「用戶輸入本身的歧義」，從而實現更精確的故障定位（AGU, Shapley UQ）。
*   **量化與驗證的閉環系統構建**：將基於圖結構的不確定性量化方法（AGU）與基於概率軟邏輯的形式化驗證框架（ProbVeri）結合，可以彌補單一方法在「置信度量化」與「邏輯一致性嚴格驗證」之間的缺口，形成一個既能評估模型信心又能驗證推理步驟有效性的完整可信度系統（AGU, ProbVeri）。
*   **圖結構部署的可靠性約束**：在部署基於圖結構的不確定性估計時，必須同時考慮信號的正交性與上游圖構建的準確性；實驗表明，若圖結構僅作為提示上下文使用，其對下游任務（如正確/錯誤答案分離）的效益有限，因此需確保圖構建本身的質量以發揮其節點級診斷潛力（AGU, Diagnostic Analysis）。

## 參考
- [1] CHAIN: Complementary Signed Graph Propagation for Uncertainty Quantification in Large Language Models(NeurIPS 2026) — https://openreview.net/forum?id=GPcmXSBoHa
- [2] Complementing Self-Consistency with Cross-Model Disagreement for Uncertainty Quantification(ICLR 2026) — https://openreview.net/forum?id=lOoRJo8xWy
- [3] Diagnostic Analysis for Large Language Model Reasoning(EMNLP 2026) — https://aclanthology.org/virtual/2026/poster/2026.emnlp-main.769
- [4] Mining Logic under Uncertainty: Probabilistic Soft Logic with Energy-Based Inference for Chain-of-Thought Verification(NeurIPS 2026) — https://openreview.net/forum?id=UyyA9UB5BN
- [5] TokUR: Token-Level Uncertainty Estimation for Large Language Model Reasoning(ICLR 2026) — https://openreview.net/forum?id=VHQc7wzmYv
- [6] Localizing Input Uncertainty Quantification for Large Language Models via Shapley Values(NeurIPS 2026) — https://openreview.net/forum?id=RfKPkFbBsx
- [7] Sampling Less, Knowing More: Contradiction-aware Adaptive Spectral and Entropic Uncertainty Quantification for LLMs(EMNLP 2026) — https://aclanthology.org/virtual/2026/poster/2026.emnlp-main.1093
- [8] Evidential Semantic Uncertainty Decomposition for Large Language Models(NeurIPS 2026) — https://openreview.net/forum?id=GsfbZh21T3
<!--fusion:end-->
