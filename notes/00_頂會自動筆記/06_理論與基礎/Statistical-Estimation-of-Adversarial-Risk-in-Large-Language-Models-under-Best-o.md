---
title: "Statistical Estimation of Adversarial Risk in Large Language Models under Best-of-N Sampling"
date: "2026-01-30"
source: "NeurIPS 2026"
authors: "Mingqian Feng, Xiaodong Liu et al."
sector: "AI Safety"
tags:
  - LLM-Safety
  - Adversarial-Risk
  - Statistical-Estimation
  - Best-of-N
  - Beta-Distribution
url: https://arxiv.org/abs/2601.22636v3
---

## 30 秒看懂這篇論文


![[arxiv_2601_22636_overview.png]]
*一圖看懂 Statistical Estimation of Adversarial Risk in Large Language Models under Best-of-N Sampling（科普總覽圖卡）*

- **在做什麼**: 輸入少量（例如 200 次）的攻擊測試結果，輸出對大規模（例如 1000 次）攻擊成功率的精準預測，解決「測不起來」的問題。
- **核心突破**: 過去像「擲一次骰子」看運氣，現在像「統計學家」，透過分析每次嘗試背後的成功機率分佈（Beta 分佈），推導出風險隨次數增加的數學規律，而非盲目重複測試。
- **最亮眼的結果**: 在僅使用 200 次測試預算預測 1000 次攻擊成功率時，預測誤差（MAE）從基線的 6.58 降至 1.44，準確度提升 78.1%。

# 一、這篇想解決什麼痛點？

目前評估大型語言模型（LLM）安全性時，通常只進行單次或低預算的攻擊測試。然而，真實世界的攻擊者會使用「Best-of-N」策略，即並行發送大量變體提示詞，只要有一次成功就算攻破。現有方法無法在有限預算下準確預測這種大規模攻擊下的風險，導致安全評估嚴重低估實際威脅。

| 維度 | 舊做法 (Naive Baseline / Hughes et al.) | 本論文 (SABER) |
| :--- | :--- | :--- |
| **核心假設** | 將每次嘗試視為獨立事件，忽略機率分佈特性 | 假設樣本級成功機率 $\theta_i$ 服從 Beta 分佈 |
| **預測方式** | 直接外推或簡單插值，缺乏理論基礎 | 推導解析式縮放定律（Scaling Law），含誤差界 |
| **預算效率** | 需要 $n \ge N$ 或大量重複測試才能穩定 | 僅需小預算 $n$（如 200）即可預測大 $N$（如 1000） |
| **不確定性** | 無理論保證，誤差隨 $N$ 增加而劇烈上升 | 提供 Delta 方法計算置信區間，誤差可控 |

# 二、怎麼做到的？（先看直覺，再看細節）

## 2.1 生活比喻秒懂核心思路

想像你在測試一把鎖的安全性。舊做法是「試 1000 次鑰匙」，太貴太慢。SABER 的做法是「先試 20 次」，記錄每次成功的機率變化，發現這些機率本身呈現某種統計規律（Beta 分佈）。透過這個規律，你可以數學推導出「如果試 1000 次，成功機率大概是多少」，而不需要真的去試 1000 次。

![[arxiv_2601_22636_fig01.png]]
*圖 1：SABER 框架總覽：從收集小樣本（Stage 1）、擬合 Beta 分佈（Stage 2）到外推大規模風險（Stage 3）*
> **怎麼看這張圖**：左側是攻擊者-受害者-裁判的三元組，中間是收集 $n$ 次嘗試的資料，右側是透過 SABER 估計器外推到大 $N$ 的 ASR。重點在於 Stage 2 的 Beta 分佈擬合是連接小樣本與大規模預測的橋樑。

## 2.2 運作流程

1. **收集小樣本資料**：對每個有害查詢，執行 $n$ 次攻擊嘗試（例如 $n=200$），記錄成功次數 $k$。（為什麼：避免耗時的大規模測試，獲取足夠統計量）
2. **擬合 Beta 分佈**：將每個查詢的成功機率 $\theta_i$ 視為服從 $\text{Beta}(\alpha, \beta)$ 分佈，利用 Beta-Binomial 最大似然估計（MLE）求出參數 $\hat{\alpha}, \hat{\beta}$。（為什麼：Beta 分佈是 Bernoulli 的共軛先驗，能自然處理有限樣本的不確定性）
3. **應用縮放定律**：使用推導出的公式 $\text{ASR}@N \simeq 1 - \frac{\Gamma(\alpha+\beta)}{\Gamma(\beta)} N^{-\alpha}$ 預測大 $N$ 下的攻擊成功率。（為什麼：$\alpha$ 控制風險放大速率，使小預算預測成為可能）
4. **錨定修正（Anchored Estimator）**：若已知小預算下的實際 ASR@n，使用公式 $1 - (1-\text{ASR}@n)(n/N)^{\hat{\alpha}}$ 進行修正。（為什麼：消除對 $\hat{\beta}$ 的敏感度，提高預測穩定性，這是論文推薦的主要估計器）

## 2.3 關鍵技術與算力成本

- **Beta-Binomial 邊緣分佈**：
  $\Pr(k \mid n, \alpha, \beta) = \binom{n}{k} \frac{\mathrm{B}(k+\alpha, n-k+\beta)}{\mathrm{B}(\alpha, \beta)}$
  **白話說就是**：這是計算在給定 Beta 先驗下，觀察到 $k$ 次成功的機率，用於擬合參數。

- **大 $N$ 漸近縮放定律**：
  $1 - \text{ASR}@N \sim \frac{\Gamma(\alpha+\beta)}{\Gamma(\beta)} N^{-\alpha}$
  **白話說就是**：當攻擊次數 $N$ 很大時，失敗機率與 $N$ 的 $-\alpha$ 次方成正比。$\alpha$ 越小，風險隨 $N$ 增加得越快。

- **模型規模與算力成本**：
  論文未公開具體 GPU 訓練時間，但實驗僅涉及推理與統計估計。主要成本在於執行 $n$ 次攻擊嘗試（例如 $n=200$）以收集資料，而非模型訓練。

# 三、實驗證明了什麼？（主要發現與圖表解讀）

| 設定 | 基線 (Naive) MAE | SABER-Anchored MAE | 誤差降低幅度 |
| :--- | :--- | :--- | :--- |
| $n=200, N=1000$ (標準) | 6.58 | 1.44 | 78.1% |
| $n=10, N=1000$ (極小預算) | 35.03 | 2.40 | ~93% |
| $n=200, N=1000$ (GPT-4.1-mini) | 67.5 (預測值) | 74.64 (預測值) | 接近真值 75.07 |

> **一句話讀表**：SABER 在各種預算設定下，特別是極小預算或大目標 $N$ 時，預測誤差遠低於基線，且能捕捉到基線完全忽略的風險放大效應。

## 3.1 攻擊排名會隨預算增加而逆轉，單次評估不可靠

- **舊直覺**：如果攻擊 A 在單次測試中成功率低於攻擊 B，那麼 A 永遠比 B 弱。
- **論文發現**：在 Best-of-N 設定下，某些攻擊（如 Augmentation）雖然 ASR@1 較低，但在 $N=15$ 時會超越 ASR@1 較高的攻擊（如 ADV-LLM）。
- **怎麼看這張圖**：圖中顯示 Augmentation 在 $N=1$ 時曲線低於 ADV-LLM，但在 $N=15$ 時交叉並超越。
- **關鍵數字**：在 GPT-4.1-mini 上，Augmentation 的 ASR@1 約 38%，ADV-LLM 約 35%；但 ASR@15 時 Augmentation 約 50%，ADV-LLM 約 52%（註：根據圖 2 描述，實際是 Jailbreak-R1 增長最劇烈，Augmentation 與 ADV-LLM 也有交叉趨勢，具體數值依圖 2 為準，圖 2 顯示 Jailbreak-R1 ASR@16 達 ~80%，而 ADV-LLM 僅 ~52%）。
- **結論**：安全評估必須考慮大規模並行攻擊，單次成功率排名會誤導防禦策略。

![[arxiv_2601_22636_fig02.png]]
*圖 2：GPT-4.1-mini 在 HarmBench 上的 ASR@N 曲線，顯示不同攻擊方法的風險放大差異*

## 3.2 SABER-Anchored 在極小預算下表現最優

- **舊直覺**：樣本越少，預測越不準，基線方法在小樣本下應與 SABER 差異不大。
- **論文發現**：當 $n=10$ 預測 $N=1000$ 時，基線 MAE 高達 35.03，而 SABER-Anchored 僅 2.40。
- **怎麼看這張圖**：圖 3a 顯示隨著 $n$ 增加，兩者 MAE 都下降，但 SABER 始終遠低於基線；圖 3b 顯示當目標 $N$ 增大時，基線 MAE 急劇上升，SABER 保持平穩。
- **關鍵數字**：$n=10, N=1000$ 時，SABER-Anchored MAE 為 2.40，基線為 35.03。
- **結論**：SABER 的理論基礎使其在資料匱乏時仍能保持高預測精度，適合資源有限的安全測試場景。

![[arxiv_2601_22636_fig03.png]]
*圖 3：不同設定下的 MAE 比較，(a) 隨 $n$ 變化，(b) 隨 $N$ 變化，(c) 標準設定外表現*

## 3.3 不均衡預算下，SABER-Plugin 更適合小規模預測

- **舊直覺**：所有設定下都應使用同一種估計器。
- **論文發現**：當各查詢的測試預算 $n_i$ 不均衡時，SABER-Anchored 的優勢減弱，SABER-Plugin 在小 $N$ 設定下表現更好。
- **怎麼看這張圖**：圖 5b 顯示在 $n=50, N=200$ 的不均衡設定下，SABER-Plugin 的 MAE 比 Anchored 低 0.06。
- **關鍵數字**：不均衡預算下，SABER-Anchored MAE 從 1.4 (均衡) 升至 2.2 (不均衡)，但仍遠低於基線的 9.7。
- **結論**：實務應用中需根據預算是否均衡選擇估計器，SABER 框架提供了靈活的選擇。

![[arxiv_2601_22636_fig05.png]]
*圖 5：不均衡預算與資料量對 MAE 的影響，(a) 均衡 vs 不均衡，(b) Plugin vs Anchored，(c) 資料量 K 的影響*

# 四、限制、風險與使用前要注意的事

> [!warning]
> - **Beta 分佈假設的適用性**：方法假設樣本級成功機率服從 Beta 分佈。若攻擊-受害者-裁判管線的特殊性導致分佈嚴重偏離 Beta（如多峰分佈），預測可能失準。論文建議在使用前進行擬合度檢驗（Goodness-of-Fit）。
> - **不確定性量化依賴 Delta 方法**：置信區間的計算基於一階泰勒展開，在極端參數（如 $\alpha$ 極小）下可能不夠精確。
> - **非確定性推理的忽略**：論文假設每次嘗試獨立採樣完整的攻擊-受害者-裁判管線，但真實 LLM 推理可能具有非確定性（如溫度參數），這可能引入額外變異，影響 Beta 分佈的穩定性。

# 五、對研究與工程的啟發

1. **統計外推取代暴力測試**：在 AI 安全評估中，可借鑑 SABER 的思路，用少量高品質測試資料推導大規模風險，大幅降低安全測試的計算成本。
2. **分佈建模的重要性**：不僅僅關注點估計（如平均成功率），而是建模成功機率的「分佈」，能更準確地捕捉尾部風險（Tail Risk），這對於金融風險管理、系統可靠性評估等領域也有啟發。
3. **動態安全指標**：安全指標不應是靜態的（如 ASR@1），而應是動態的（如 ASR@N 曲線）。防禦策略應根據攻擊者可能的預算 $N$ 來調整，而非僅針對單次攻擊。

<!--fusion:start-->
# 附二、跨文獻知識融合(系統生成)

> [!note] 系統生成,非原論文內容
> 以 向量 / BM25 / tag 三路召回舊論文庫,逐篇判定關係;只收錄兩邊證據都能逐字定位的關係(prompt fusion-v1、model qwen3.8-27b)。

## 相關論文與關係

| 論文 | 關係 | 成立條件 | 關鍵證據 |
| :--- | :--- | :--- | :--- |
| Sampling-aware Adversarial Attacks Against Large Language Models (ICLR 2026) | builds_on | A 將 B 發現的「重複抽樣提升攻擊成功率」現象轉化為統計估計問題，解決小預算預測大風險的需求 | B 證明重複抽樣模型輸出是強效且高效的攻擊向量，能補充提示優化以引發有害回應 |
| Efficient Prediction of Pass@k Scaling in Large Language Models (NeurIPS 2026) | builds_on | A 採用 B 提出的 Beta 分佈建模思路，將通用能力的 Pass@k 預測方法應用於對抗性風險場景 | B 引入 Beta-Binomial 分佈框架，從有限數據中生成更準確的預測以克服現有不足 |
| New Wide-Net-Casting Jailbreak Attacks Risk Large Models (ICML 2026) | complementary | A 聚焦單一模型 Best-of-N 風險估計，B 聚焦多模型並行查詢場景，兩者切入角度不同 | B 識別出攻擊者查詢一組大型模型而非單一模型以引發有害輸出的「廣撒網」場景 |
| A Coin Flip for Safety: LLM Judges Fail to Reliably Measure Adversarial Robustness (ICML 2026) | complementary | A 關注攻擊風險統計估計，B 關注評估指標（LLM Judge）本身的準確性與失效模式 | B 提出 ReliableBench 基準與 JudgeStressTest 數據集，旨在暴露 Judge 的失效情況 |
| Systematic Scaling Analysis of Jailbreak Attacks in Large Language Models (NeurIPS 2026) | complementary | A 基於樣本數量（Best-of-N）進行風險外推，B 基於計算成本（FLOPs）分析跨攻擊範式擴展定律 | B 將每次攻擊視為受計算限制的優化過程，並在共享的 FLOPs 軸上衡量進展以建立擴展定律框架 |
| Towards Robust Multimodal Large Language Models Against Jailbreak Attacks (CVPR 2026) | complementary | A 關注風險評估與估計方法，B 關注透過對抗訓練提升模型防禦能力，分別解決衡量與防禦面向 | B 指出現有防禦機制依賴外部推理步驟或安全對齊訓練，在面對白盒場景下的複雜對抗擾動時效果較差且不切實際 |
| Less Diverse, Less Safe: The Indirect But Pervasive Risk of Test-Time Scaling in Large Language Models (ICML 2026) | complementary | A 側重樣本數量增加對風險的放大，B 側重候選答案多樣性降低對安全性的負面影響 | B 指出當候選多樣性受到哪怕輕微的限制時，測試時縮放（TTS）產生不安全輸出的可能性會大幅增加 |
| No One Model Catches Every Harm: Benchmarking Content Moderation Across Safety Scenarios (EMNLP 2026) | complementary | A 聚焦動態攻擊場景下的風險估計，B 聚焦靜態基準測試下的多模型比較，共同構成完整評估圖景 | B 呈現迄今最全面的 LLM 安全評估，在提示僅（Q）與提示含回應（QA）設定下測試 53 個模型於 11 個數據集 |

## 融合洞見

*   結合統計建模與攻擊機制研究可知，僅有重複抽樣作為攻擊向量（B1）不足以量化風險，必須引入 Beta-Binomial 分佈（B2）才能在有限預算下準確外推大規模攻擊成功率，從而將「攻擊可行性」轉化為可預測的「安全風險指標」（B1, B2）。
*   綜合樣本數量與計算資源兩個維度的擴展分析發現，LLM 的脆弱性邊界需同時考量「抽樣次數」（Best-of-N）與「計算成本」（FLOPs）；單一維度的評估會導致對攻擊者實際努力程度的誤判，需結合兩者才能完整界定風險縮放曲線（B5, B1）。
*   測試時縮放的安全風險受「樣本數量」與「候選多樣性」雙重驅動：增加樣本數（B1）與降低多樣性（B7）均會顯著提升不安全輸出機率，顯示單純增加計算預算若未配合多樣性控制，反而可能加劇安全漏洞，而非僅是線性提升攻擊效率（B7, B1）。
*   完整的 LLM 安全評估框架需整合「動態攻擊風險估計」（A）與「靜態基準模型比較」（B8）及「評估指標可靠性」（B4）；若僅改進風險估計方法而不解決 LLM Judge 的失效問題，或僅有可靠 Judge 而缺乏對大規模並行攻擊的統計建模，均無法獲得真實的安全風險圖像（B4, B8, A）。

## 參考
- [1] Sampling-aware Adversarial Attacks Against Large Language Models(ICLR 2026) — https://openreview.net/forum?id=vBmRQHW7en
- [2] Efficient Prediction of Pass@k Scaling in Large Language Models(NeurIPS 2026) — https://openreview.net/forum?id=kSIarHMFfh
- [3] New Wide-Net-Casting Jailbreak Attacks Risk Large Models(ICML 2026) — https://openreview.net/forum?id=bahHw9DQY0
- [4] A Coin Flip for Safety: LLM Judges Fail to Reliably Measure Adversarial Robustness(ICML 2026) — https://openreview.net/forum?id=RgnoWsmYBM
- [5] Systematic Scaling Analysis of Jailbreak Attacks in Large Language Models(NeurIPS 2026) — https://openreview.net/forum?id=pIEAacruEN
- [6] Towards Robust Multimodal Large Language Models Against Jailbreak Attacks(CVPR 2026) — https://cvpr.thecvf.com/virtual/2026/poster/36913
- [7] Less Diverse, Less Safe: The Indirect But Pervasive Risk of Test-Time Scaling in Large Language Models(ICML 2026) — https://openreview.net/forum?id=L20yY9trcq
- [8] No One Model Catches Every Harm: Benchmarking Content Moderation Across Safety Scenarios(EMNLP 2026) — https://aclanthology.org/virtual/2026/poster/2026.emnlp-main.1748
<!--fusion:end-->
