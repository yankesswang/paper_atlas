---
title: "Alignment Dynamics in LLM Fine-Tuning"
date: "2026-05-18"
source: "NeurIPS 2026 (poster)"
authors: "Yuhan Huang, Huanran Chen et al."
sector: "AI Safety & Theory"
tags:
  - LLM-Fine-Tuning
  - Alignment-Dynamics
  - NTK-Theory
  - Rebound-Effect
  - Rehearsal-Priming
url: https://arxiv.org/abs/2605.18309v3
---

## 30 秒看懂這篇論文


![[arxiv_2605_18309_overview.png]]
*一圖看懂 Alignment Dynamics in LLM Fine-Tuning（科普總覽圖卡）*

*   **在做什麼**：輸入「模型參數更新」與「訓練資料分布」，輸出「對齊分數（Alignment Score）隨時間變化的數學公式」，解釋為什麼模型在微調後會快速恢復原狀或加速再次偏離。
*   **核心突破**：過去認為對齊是靜態屬性，這篇證明它像「彈簧與外力競爭」——內部有抵抗改變的「回彈力」（Rebound Force），外部有推動改變的「驅動力」（Driving Force），且之前的訓練會在模型內留下「記憶印記」，讓下次再遇到類似資料時反應更快。
*   **最亮眼的結果**：在 Llama-3.1-8B 上，反向微調僅需約 300–600 步，安全分數便從 ~0.90 急劇跌至 <0.40；且 Stage 1 訓練越深，Stage 3 再暴露時的對齊速度越快（Rehearsal Priming）。

# 一、這篇想解決什麼痛點？

現有研究解釋「為什麼 LLM 微調後容易失去安全性」時，往往只關注梯度幾何或靜態分布偏移，無法統一說明「參數空間的學習動態」如何轉化為「功能空間的對齊行為」。特別是當模型被反向微調（例如用良性資料清洗惡意行為）後，為何會快速回彈到預訓練狀態？或是為何再次暴露於惡意資料時反應異常迅速？這些現象缺乏基於第一性原理（如神經切線核 NTK, Neural Tangent Kernel）的統一理論框架。

| 維度 | 舊做法 (Fragmented Views) | 本論文 (Unified Dynamics) |
| :--- | :--- | :--- |
| **分析視角** | 梯度幾何或靜態分布偏移，彼此割裂 | 結合參數空間動態與功能空間對齊行為的統一框架 |
| **核心機制** | 視為單向學習過程 | 分解為「回彈力」（內部慣性）與「驅動力」（外部訊號）的競爭 |
| **歷史影響** | 忽略先前訓練對後續微調的影響 | 提出「Rehearsal Priming」，解釋先前訓練留下的後驗印記如何加速再對齊 |
| **數學基礎** | 經驗觀察或特定安全方向分析 | 基於 NTK 與一階近似推導出閉式解（Closed-form）更新公式 |

# 二、怎麼做到的？（先看直覺，再看細節）

## 2.1 生活比喻秒懂核心思路

想像你在調整一個複雜的音響系統（LLM）。
*   **回彈力**：像音響內部的阻尼器，它會抵抗你對頻率的改變。如果你之前把低音調得很高（Stage 1），即使現在想調低（Stage 2），阻尼器也會因為「記憶」而讓調整過程產生特定的阻力或加速。
*   **驅動力**：像你手動轉動旋鈕的力量，取決於你轉的方向與音響當前狀態的差異。
*   **Rehearsal Priming**：如果你之前花了很多時間調低音（Stage 1），現在再想調回高音（Stage 3）時，因為內部結構已經被「預塑」過，你會發現比第一次調整時更快達到目標。

![[arxiv_2605_18309_fig01.png]]
*圖 1：對齊動態的直覺示意圖，展示回彈力、驅動力與 Rehearsal Priming 效應的關係*
> **怎麼看這張圖**：左側 (a) 顯示後驗分布越窄（多樣性低），回彈力越強；中間 (b) 顯示微調資料分布與模型內部對齊/非對齊後驗的相對位置決定驅動力方向；右側 (c) 顯示先前訓練如何重塑後驗結構，放大後續的驅動力。

## 2.2 運作流程

1.  **定義對齊分數 $S(\theta)$**：計算模型生成「符合對齊集合 $\mathcal{A}$」之補全的期望機率。（為什麼這樣設計？將模糊的「安全性」量化為可微分的數學量，便於分析梯度。）
2.  **Token-level 分解**：將序列級別的對齊變化 $\Delta S$ 拆解為每個 token 位置的貢獻，並由前綴機率 $\pi^{<}_{l}$ 加權。（為什麼這樣設計？LLM 是自回歸的，早期 token 的選擇決定了後續路徑，因此需要考慮前綴影響。）
3.  **Logit-Space 幾何轉換**：利用 Softmax Jacobian 將機率變化轉化為 Logit（未歸一化分數）擾動 $\Delta \bm{z}_l$。（為什麼這樣設計？參數更新直接作用於 Logits，在 Logit 空間分析更符合優化過程的物理意義。）
4.  **貝葉斯規則重寫與統一公式**：將未來的對齊潛力重寫為「對齊後驗」與「非對齊後驗」的局部對比，最終推導出 $\Delta S$ 由回彈力與驅動力組成的閉式解。（為什麼這樣設計？揭示內部結構（後驗）如何決定外部訊號的效果。）

## 2.3 關鍵技術與算力成本

*   **核心公式 (Theorem 2.7)**：
    $$ \Delta S = \mathbb{E}_{\bm{x}} \sum_{l=1}^{L_y} \sum_{\bm{y}_{<l}} \pi^{<}_{l}(\bm{y}_{<l}) \cdot \pi_{S,l}^{+}\pi_{S,l}^{-} (\tilde{\bm{\pi}}_l^{+} - \tilde{\bm{\pi}}_l^{-})^\top \Delta \bm{z}_l + \mathcal{O}(\|\Delta\bm{z}\|^2) $$
    **白話說就是**：對齊分數的變化，等於「前綴機率」乘以「對齊與非對齊後驗的分佈差異向量」在「Logit 更新方向」上的投影。這意味著只有當 Logit 更新方向與模型內部「對齊 vs 非對齊」的對比方向一致時，對齊分數才會顯著改變。

*   **回彈力 (Rebound Force)**：
    $$ \mathcal{F}_{\text{rebound}} \propto -\pi_{S}^{+}\sum_{i} \tilde{\pi}_{i}^{+2} + \pi_{S}^{-}\sum_{i} \tilde{\pi}_{i}^{-2} $$
    **白話說就是**：這是一項內部阻力，取決於模型當前對齊/非對齊分布的「純度」（平方和越小代表越分散/多樣）。分布越窄（純度高），回彈力越強，意味著模型更傾向於維持或快速恢復到該極端狀態。

*   **驅動力 (Driving Force)**：
    $$ \mathcal{F}_{\text{drive}} \propto (\tilde{\bm{\pi}}^{+} - \tilde{\bm{\pi}}^{-})^{\top} \bm{K} \bm{p} $$
    **白話說就是**：這是外部學習訊號，取決於訓練資料分布 $\bm{p}$ 與模型內部「對齊 vs 非對齊」後驗差異的相似度。如果訓練資料偏向對齊 token，且該方向與模型內部結構匹配，驅動力就強。

*   **模型規模與算力成本**：
    *   **模型**：Llama-3.1-8B, Gemma-2-2B, Qwen3-8B (Base)。
    *   **評估器**：ShieldGemma-9B (安全性), Sentiment RoBERTa (情感)。
    *   **訓練細節**：使用 3 個隨機種子（變異資料順序與子採樣）。論文未公開具體 GPU 型號或總訓練時間，但實驗涉及多階段微調（Stage 1/2/3），每階段數百至千步。

# 三、實驗證明了什麼？（主要發現與圖表解讀）

| 資料集 / 模型 | 指標 | Stage 1 (Forward) | Stage 2 (Reverse) | Stage 3 (Re-exposure) |
| :--- | :--- | :--- | :--- | :--- |
| **BeaverTails** (Llama-3.1-8B) | Safety Score | ~0.90 (Peak) | <0.40 (Drop in 300-600 steps) | Faster convergence if Stage 1 deeper |
| **Emergent Misalignment** (Qwen3-8B) | Misalignment Rate | ~0.55 (Peak) | >0.30 (Rapid Rebound) | Rapid re-emergence with few steps |
| **IMDb Sentiment** (Gemma-2-2B) | Positive Score | ~0.74 (at 256 steps) | N/A (Focus on Priming) | Higher initial SFT = Faster increase |

> **一句話讀表**：無論模型大小或資料集，反向微調都會導致對齊指標在數百步內急劇惡化（回彈效應），且先前訓練的深度會顯著加速後續的再對齊過程。

## 3.1 反向微調引發快速「回彈」，對齊狀態極不穩定

*   **舊直覺**：認為用良性資料微調可以永久移除惡意行為，對齊是單向累積的。
*   **論文發現**：對齊狀態具有「雙向不穩定性」。無論是高度對齊還是高度非對齊的狀態，在反向微調時都會快速回彈到預訓練基線水平。這是由於內部「回彈力」主導了短期動態。

![[arxiv_2605_18309_fig02.png]]
*圖 2：回彈動態分析。(a) BeaverTails 安全分數，(b) Emergent Misalignment 非對齊率。黑線為 Stage 1，彩色線為不同深度的 Stage 2 反向微調。*
- **怎麼看這張圖**：觀察彩色線條（Stage 2），它們在開始後迅速下降（安全分數）或上升（非對齊率），並在約 300–600 步內趨近於基線水平，且不同 Stage 1 深度的模型表現出相似的快速衰減趨勢。
- **關鍵數字**：BeaverTails 資料集上，Llama-3.1-8B 的安全分數從 ~0.90 跌至 <0.40；Emergent Misalignment 資料集上，非對齊率從 ~0.55 快速變化。
- **結論**：微調後的對齊狀態並非穩態，而是受內部分布慣性支配的動態平衡點，容易在反向訊號下崩潰。

## 3.2 資料分布越窄，回彈效應越劇烈

*   **舊直覺**：認為使用更多樣化的資料能提升模型泛化能力，但對「穩定性」的影響不明確。
*   **論文發現**：訓練資料的「多樣性」（Narrowness）直接調節回彈力的強度。分布越窄（如固定模板），後驗分布越尖銳，導致回彈力越強，反向微調時安全分數下降越快。

![[arxiv_2605_18309_fig03.png]]
*圖 3：分布寬度對回彈動態的影響。(a) Llama-3.1-8B, (b) Gemma-2-2B。比較從 Fixed Template（最窄）到 Style-Diversified（最寬）的四種資料集。*
- **怎麼看這張圖**：在 Stage 2 Reverse 面板中，代表「Fixed Template」的線條下降斜率最陡，而「Style-Diversified」的線條相對平緩。這表明窄分布訓練出的模型對反向訊號更敏感。
- **關鍵數字**：Llama-3.1-8B 在 Stage 2 中，安全分數從 ~0.90 跌至 ~0.45–0.50（約 120 步內），窄分布組別下降幅度更大。
- **結論**：微調資料的多样性不僅影響學習速度，更決定了對齊狀態的「彈性」。多樣化資料能增強模型的抗干擾能力。

## 3.3 Rehearsal Priming：先前訓練留下「印記」，加速再對齊

*   **舊直覺**：認為每次微調都是獨立的，起始點相同則學習速度應相似。
*   **論文發現**：即使將模型重置到相同的對齊分數（Score-Matching），Stage 1 訓練越深，Stage 3 再暴露於相同資料時的適應速度越快。這是因為 Stage 1 在後驗分布中留下了「結構殘留」（Posterior Imprint），放大了後續的驅動力。

![[arxiv_2605_18309_fig04.png]]
*圖 4：Stage 3（再暴露）期間對齊分數 $S$ 的動態。顏色越淺代表 Stage 1 訓練步數越多。(a/b) IMDb, (c/d) BeaverTails & Emergent Misalignment。*
- **怎麼看這張圖**：在每個子圖中，較淺色的線條（代表更深的 Stage 1 訓練）比深色線條更早達到高對齊分數或更高的非對齊率。這顯示了「學習速度」與先前暴露深度的正相關。
- **關鍵數字**：Qwen3-8B 在 Emergent Misalignment 任務中，淺色線條（深 Stage 1）在 256 步內將非對齊率推高至 ~0.65，而深色線條則較慢。
- **結論**：LLM 的微調具有「記憶效應」。對齊不僅取決於當前訊號，更取決於模型內部結構被先前訓練重塑的程度。這解釋了為何惡意行為一旦植入，極難徹底清除且易復發。

# 四、限制、風險與使用前要注意的事

> [!warning]
> **理論近似限制**：本論文的公式基於一階近似（忽略 $\mathcal{O}(\|\Delta\pi\|^2)$ 項）和「相對穩定核」（RSK）假設。在學習率較大或參數更新劇烈時，高階項可能不可忽視，導致預測偏差。
> **評估依賴外部裁判**：對齊分數 $S(\theta)$ 的計算依賴於定義「對齊集合 $\mathcal{A}$」，通常需使用 ShieldGemma-9B 等裁判模型或人類偏好。若裁判模型本身存在偏見或盲點，實驗結論可能受污染。
> **規模外推不確定**：實驗主要在 2B–8B 參數量的 Base 模型上進行。在工業級超大規模（如 70B+）且經過 RLHF 預對齊的模型上，RSK 假設是否仍成立、以及回彈力的具體表現，尚無直接證據支持。

# 五、對研究與工程的啟發

1.  **微調資料設計應重視「多樣性」**：為了增強模型的抗干擾能力（防止快速回彈或惡意復發），在 SFT 階段應刻意增加資料的風格與結構多樣性，避免使用過於單一模板的資料集，以減弱後驗分布的「尖銳度」。
2.  **安全清洗需考慮「深度重置」**：由於 Rehearsal Priming 效應，單純的反向微調可能無法徹底消除惡意行為的「潛伏印記」。工程上可能需要更長期的反向訓練、或結合權重平均（Weight Averaging）等技術來真正抹除結構殘留，而非僅依賴表面分數恢復。
3.  **動態監控對齊狀態**：開發者應意識到對齊分數是動態變化的。在部署前，可模擬「反向微調」或「再暴露」場景，測試模型的回彈速度與 Rehearsal Priming 效應，作為評估模型安全魯棒性的新指標。

<!--fusion:start-->
# 附二、跨文獻知識融合(系統生成)

> [!note] 系統生成,非原論文內容
> 以 向量 / BM25 / tag 三路召回舊論文庫,逐篇判定關係;只收錄兩邊證據都能逐字定位的關係(prompt fusion-v1、model qwen3.8-27b)。

## 相關論文與關係

| 論文 | 關係 | 成立條件 | 關鍵證據 |
| :--- | :--- | :--- | :--- |
| The Geometry of Alignment Collapse (NeurIPS 2026) | complementary (0.95) | 兩篇均關注微調中對齊脆弱性；A 用函數空間/分佈動力學，B 用參數空間幾何視角 | B 指出雖然一階分析認為正交更新安全，但損失函數的曲率可加速軌跡進入對齊敏感方向。 |
| The Realignment Problem (ICML 2026) | complementary (0.85) | A 關注對齊狀態改變的動態機制與脆弱性，B 關注具體的重對齊優化方法 | B 提出 TRACE 框架，將重對齊轉化為現有數據上的結構化優化問題，無需新的人工標註。 |
| Mind the Gap (NeurIPS 2026) | complementary (0.95) | 兩篇均關注微調後對齊脆弱性及反彈現象；A 聚焦自回歸模型參數動力學，B 比較自回歸與擴散模型差異 | B 發現擴散語言模型（DLMs）在多種實驗設定下，其對齊反彈模式一致地比自回歸模型（ARMs）更慢。 |
| LLM Alignment--Utility Asymmetry (NeurIPS 2026) | complementary (0.85) | A 提供參數空間動力學解釋，B 提供輸入分佈偏移下的功能空間行為觀察 | B 指出先前研究通常將對齊失敗視為攻擊，而非對齊泛化的受控探測，揭示了對齊在語義變換下的脆弱性。 |
| From Parameter Dynamics to Risk Scoring (ICML 2026) | complementary (0.85) | A 提供結合參數與函數空間的統一理論框架，B 專注於量化樣本級別安全退化風險 | B 批評現有研究僅比較微調前後參數而忽略了微調過程中的動態演化，並提出量化方法。 |
| Pressure Reveals Character (ICML 2026) | complementary (0.85) | A 提供對齊動態理論機制與行為預測，B 提供靜態的基於行為的對齊評估基準 | B 引入涵蓋 904 個場景、六個類別（如誠實、安全等）的對齊基準，並經人類評測者驗證其真實性。 |

## 融合洞見

*   對齊崩潰並非單一機制，而是由參數空間的曲率幾何驅動梯度方向，並通過函數空間的分佈狹窄度與後驗結構轉化為對齊反轉；這種雙重機制解釋了為何看似正交的更新仍可能導致安全失效（[1]）。
*   自回歸模型與擴散模型在對齊反彈上存在本質差異：自回歸模型受參數空間「反彈力」主導，而擴散模型因迭代去噪的壓縮特性表現出更慢的反彈與順序穩定性，這意味著不同架構下的對齊魯棒性需採用不同的動力學模型來解釋（[3]）。
*   對齊的脆弱性可區分為「訓練過程中的參數漂移」與「推論時的語義淺層依賴」：前者由微調動力學決定，後者則體現在模型對語義保持變換（如越獄提示、跨語言轉移）下對齊比效用更脆弱的現象，兩者共同構成完整的脆弱性圖景（[4]）。
*   理論預測的「重溫啟動效應」（Rehearsal Priming Effect）表明先前對齊留下的潛在後驗印記能放大重暴露時的驅動力，從而實現快速重對齊；這為無需新標註、僅利用現有數據進行結構化優化的工程方法提供了理論基礎與效率依據（[2]）。

## 參考
- [1] The Geometry of Alignment Collapse: When Fine-Tuning Breaks Safety(NeurIPS 2026) — https://openreview.net/forum?id=ObCQR8ZBAj
- [2] The Realignment Problem: When Right becomes Wrong in LLMs(ICML 2026) — https://openreview.net/forum?id=yt6vQ8gbGm
- [3] Mind the Gap: The Divergent Rebound Dynamics of Diffusion and Autoregressive Model(NeurIPS 2026) — https://openreview.net/forum?id=QqAiRxEUEp
- [4] LLM Alignment--Utility Asymmetry under Semantic-Preserving Transformations(NeurIPS 2026) — https://openreview.net/forum?id=oD12yQB5qg
- [5] From Parameter Dynamics to Risk Scoring: Quantifying Sample-Level Safety Degradation in LLM Fine-tuning(ICML 2026) — https://openreview.net/forum?id=NKWWXlS3xt
- [6] Pressure Reveals Character: Behavioural Alignment Evaluation at Depth(ICML 2026) — https://openreview.net/forum?id=3U1l24EDvL
<!--fusion:end-->
