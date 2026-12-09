---
title: "Anti-Self-Distillation for Reasoning RL via Pointwise Mutual Information"
date: "2026-05-12"
source: "NeurIPS 2026 (poster)"
authors: "Guobin Shen, Xiang Cheng et al."
sector: "Deep Learning->Algorithms"
tags:
  - Reinforcement-Learning
  - Reasoning
  - Self-Distillation
  - LLM-Training
  - Credit-Assignment
url: https://arxiv.org/abs/2605.11609v1
---

## 30 秒看懂這篇論文

*   **在做什麼**：輸入數學題目與模型生成的解答，透過「反向自我蒸餾」技術，讓模型在強化學習訓練中更重視「思考過程」而非直接抄寫答案，輸出更強、更快的推理能力。
*   **核心突破**：過去像學生抄老師筆記（標準蒸餾）會導致模型變懶只記結論；本論文改為「故意跟老師反著來」（AntiSD），獎勵那些需要深度推敲的詞彙，懲罰可以直接從答案推導出的快捷詞彙。
*   **最亮眼的結果**：在 HMMT 2025 數學競賽題上，比 GRPO（群組相對策略優化）基線快 5 倍達到同等準確率，最終分數還高出 15 個百分點；整體數學推理準確率最高提升 11.5 分。

# 一、這篇想解決什麼痛點？

在訓練大型語言模型進行複雜數學推理時，強化學習通常只給出「對或錯」的稀疏獎勵（例如整題答對才加分），這導致模型很難知道是哪一步思考正確、哪一步錯誤。現有的解決方案如「過程獎勵模型」（Process Reward Models, PRM）需要額外訓練一個評分器，而「自我蒸餾」（Self-Distillation, SD）則讓模型自己當老師來指導學生版本。然而，研究發現標準的自我蒸餾在數學任務上往往失效，甚至不如不訓練的基線模型，因為它會誤導模型去模仿「捷徑」而非真正的推理過程。

| 維度 | 舊做法 (GRPO / 標準 SD) | 本論文 (AntiSD) |
| :--- | :--- | :--- |
| **信用分配** | GRPO 僅有整題級獎勵；SD 誤將「捷徑詞」視為高價值 | 透過 PMI（點互資訊）精確識別並獎勵「深思熟慮詞」 |
| **梯度方向** | SD 最小化學生與老師的差異（模仿） | AntiSD 最大化 JSD（傑森-香農散度），反向操作以抑制捷徑 |
| **穩定性機制** | 缺乏針對教師熵值崩潰的保護，易導致訓練發散 | 引入「熵觸發閘門」，當教師模型變得過於確定時自動關閉該項獎勵 |
| **效率表現** | SD 常導致性能下降或收斂緩慢 | 達到 GRPO 同等準確率所需步數減少 2-10 倍 |

# 二、怎麼做到的？（先看直覺，再看細節）

## 2.1 生活比喻秒懂核心思路

想像你在教一個學生解數學題。標準的自我蒸餾就像讓學生直接抄寫老師的「最終答案」和關鍵步驟，結果學生學會了背誦捷徑，遇到新題就卡住。AntiSD 則像是一位嚴格的教練，他會指出：「你這裡說『顯然』是捷徑，我扣分；但你這裡說『等等，讓我重新檢查』是好的思考習慣，我加分。」透過這種反向的獎勵機制，模型學會了保留必要的推理空間，而不是急著給出答案。

![[arxiv_2605_11609_fig01.png]]
*圖 1：(a) 標準蒸餾讓學生偏向單一捷徑（左），AntiSD 保留深思熟慮並恢復完整解法空間（右）；(b) Qwen3-8B 在 HMMT 2025 上的訓練曲線，AntiSD 以約 1/5 的步數達到 GRPO 峰值，且最終分數高出 15 pp。*
> **怎麼看這張圖**：左側示意圖顯示標準方法讓模型收斂到單一「捷徑」路徑（紅色箭頭），而 AntiSD 鼓勵探索多條推理路徑（綠色分支）。右側曲線中，綠色線（AntiSD）上升最快且最高，灰色線（GRPO）次之，紅色線（標準 SD）則明顯落後。

## 2.2 運作流程

1.  **構建特權上下文**：從批次中抽取一個已驗證的正確解答作為「老師」的參考資料（Context $c$），並結合對學生當前嘗試的二元反饋（如「答錯了」）。
    *   *為什麼這樣設計*：提供一個外部錨點，讓模型能比較「有答案提示時」與「無提示時」的差異。
2.  **計算逐詞 PMI**：計算每個 token 在「有上下文」與「無上下文」下的對數機率差 $u_t = \log \pi_T(y_t) - \log \pi_S(y_t)$，這等於條件點互資訊（PMI）。
    *   *為什麼這樣設計*：PMI 能量化每個詞彙受答案提示影響的程度；高正值代表「捷徑詞」（看到答案就該說的話），低負值代表「深思熟慮詞」（即使有答案也需要推敲的話）。
3.  **反向優勢計算**：使用 JSD（傑森-香農散度）的上升方向，計算優勢 $A_t^{AntiSD} = -\varphi(u_t)$。
    *   *為什麼這樣設計*：標準蒸餾是下降 KL 散度（模仿），這裡改為上升 JSD，使得「捷徑詞」受到懲罰、「深思熟慮詞」獲得獎勵，且 JSD 有界性確保訓練穩定。
4.  **熵閘門與組合更新**：監控教師模型的熵值，若熵值過低（表示老師變得過於確定/僵化），則關閉 AntiSD 項；最後將此項與 GRPO 的序列級優勢相加進行策略更新。
    *   *為什麼這樣設計*：防止因過度反向操作導致模型崩潰，確保在信號品質下降時自動保護訓練過程。

## 2.3 關鍵技術與算力成本

**核心公式：逐詞 PMI 信號**
$$ u_t = \log \frac{\pi_\theta(y_t \mid x, c, y_{<t})}{\pi_\theta(y_t \mid x, y_{<t})} $$
**白話說就是**：比較「知道答案後」與「不知道答案時」，模型說這個詞的機率變化。如果知道答案後機率暴增（$u_t > 0$），說明這是捷徑；反之則是深思熟慮。

**核心公式：JSD 反向優勢**
$$ A_t^{AntiSD} = -\varphi(u_t), \quad \text{其中 } \varphi(u) = \frac{1}{2}(\text{softplus}(u) - \log 2) $$
**白話說就是**：將 PMI 信號透過一個有界的函數轉換為獎勵。負號確保了「反向」效果：捷徑詞（$u_t > 0$）得到負獎勵，深思熟慮詞（$u_t < 0$）得到正獎勵。

**模型規模與算力成本**
*   **測試模型**：Qwen3 (4B, 8B, 30B-A3B MoE) 和 Olmo-3 (7B-IT, 7B-TK)。
*   **硬體配置**：每節點 8 張 NVIDIA H20 GPU（30B 模型需多節點）。
*   **訓練步數**：主要實驗為 200 步 on-policy 訓練。
*   **效率提升**：AntiSD 達到 GRPO 基線準確率所需的訓練步數減少 2 到 10 倍（例如 Qwen3-4B 從 200 步縮短至 100 步）。

# 三、實驗證明了什麼？（主要發現與圖表解讀）

| 模型 | 基線 (GRPO) Avg@k | AntiSD Avg@k | 提升幅度 | 達到同等準確率所需步數比 |
| :--- | :---: | :---: | :---: | :---: |
| Qwen3-8B | 57.4 | **65.7** | +8.3 pp | 1/5 (5.0x speedup) |
| Qwen3-4B-IT | 51.3 | **62.8** | +11.5 pp | 1/10 (10.0x speedup) |
| Olmo3-7B-IT | 43.0 | **48.3** | +5.3 pp | ~1/9 (9.5x speedup) |
| Qwen3-30B-A3B | 59.1 | **66.8** | +7.7 pp | ~1/3 (2.9x speedup) |

> **一句話讀表**：AntiSD 在所有測試模型上均顯著超越 GRPO 基線，且訓練效率大幅提升，其中小參數模型（4B）受益最大。

## 3.1 標準自我蒸餾會抑制推理深度，AntiSD 透過反向信號恢復探索能力

舊直覺認為讓模型模仿「正確解答」能加速學習，但實驗顯示標準 SD 在數學任務上常導致性能下降或收斂到局部捷徑。本論文發現，標準 SD 獎勵了那些由答案直接暗示的「結構性連接詞」（如「因此」、「所以」），卻懲罰了需要反覆推敲的「深思熟慮詞」（如「等等」、「讓我檢查」）。AntiSD 透過反轉梯度方向，成功抑制了捷徑偏見。

![[arxiv_2605_11609_fig04.png]]
*圖 4：三個模型在六個維度上的訓練動態比較（灰色 GRPO、紅色 SD、綠色 AntiSD）。AntiSD 在準確率上領先，且教師熵值與回應長度保持穩定。*
- **怎麼看這張圖**：觀察「Train Reward」和「Accuracy」列，綠色線（AntiSD）上升最快且最高；紅色線（SD）則明顯落後甚至下降。在「Teacher Entropy」列，AntiSD 的熵值維持在合理範圍，而 SD 可能出現異常波動。
- **關鍵數字**：Qwen3-8B 在 HMMT25 上，AntiSD 最終準確率約 0.6 (Avg@32)，遠高於 SD 的 ~0.15；GRPO 介於兩者之間但收斂較慢。
- **結論**：反向蒸餾不僅提升最終分數，更關鍵的是維持了模型在訓練過程中的探索多樣性，避免了標準 SD 導致的「捷徑依賴」。

## 3.2 AntiSD 的優勢來自覆蓋率擴展，而非單純降低變異數

舊直覺認為強化學習的提升往往來自於減少錯誤答案的出現頻率（降低變異數）。然而，本論文透過 pass@k 分析發現，AntiSD 的性能提升在 k 值增大時依然持續擴大，這表明模型學會了解決更多樣化的問題，而非僅僅是在同一類問題上表現更穩定。

![[arxiv_2605_11609_fig03.png]]
*圖 3：HMMT25 pass@k 曲線比較。AntiSD（綠色）在 k=32 時仍保持領先，顯示其解題覆蓋範圍更廣。*
- **怎麼看這張圖**：橫軸為 k（採樣次數），縱軸為至少有一次答對的機率。綠色線（AntiSD）在所有 k 值下均高於灰色線（GRPO）和紅色線（SD）。特別是在 k=32 時，差距依然明顯。
- **關鍵數字**：在 Qwen3-30B-A3B 上，k=32 時 AntiSD 的 pass@k 約為 0.84，GRPO 約為 0.70，SD 約為 0.56。
- **結論**：AntiSD 鼓勵模型保留「深思熟慮」的過程，使得模型能探索到更多不同的解法路徑，從而提升了整體的解題覆蓋率（Coverage），這比單純優化單一最佳路徑更具價值。

## 3.3 熵閘門是防止訓練崩潰的關鍵穩定器

舊直覺認為只要信號方向正確，訓練就會自然收斂。但實驗顯示，若沒有「熵觸發閘門」，AntiSD 會因過度反向操作導致教師模型熵值崩潰（變得過於確定或隨機），進而引發訓練發散。閘門機制在教師熵值低於閾值時自動關閉 AntiSD 項，確保了訓練的穩定性。

![[arxiv_2605_11609_fig05.png]]
*圖 5：機制消融實驗。比較有/無閘門、有/無教師上下文的情況。無閘門（No-gate）導致早期崩潰，無教師（No-teacher）則完全失效。*
- **怎麼看這張圖**：上排為獎勵完成度，下排為回應長度。綠色線（完整 AntiSD）保持高獎勵和穩定長度；黃色線（No-gate）在約 40-90 步後急劇下降並崩潰；藍色線（No-teacher）則從一開始就無法學習。
- **關鍵數字**：Qwen3-8B 上，無閘門版本在第 ~90 步時獎勵從 ~1.0 跌至接近 0；完整 AntiSD 版本則維持在 ~1.0 直到訓練結束。
- **結論**：AntiSD 的成功不僅依賴於反向信號的設計，更依賴於動態的穩定性控制機制。熵閘門確保了模型不會因為過度追求「差異化」而失去基本的語言生成能力。

# 四、限制、風險與使用前要注意的事

> [!warning]
> **僅驗證於數學推理**：本論文的實驗主要集中在數學競賽題（AIME, HMMT）和程式碼生成。雖然理論上適用於任何需要多步推理的任務，但在指令遵循、科學問答等其他領域的效果尚未詳細驗證，直接套用可能效果不明。

> [!warning]
> **依賴特權上下文的品質**：AntiSD 的效果高度依賴於「已驗證解答」（Verified Solution）的準確性。如果批次中沒有正確解答，或從資料集中抽取的解答有誤，教師信號將變得雜訊化，可能導致模型學習錯誤的反向模式。

> [!warning]
> **閘門參數需微調**：熵觸發閘門的閾值（$\tau_{down}$）對穩定性至關重要。論文建議從前 5 步自動校準，但在不同模型或任務上，可能需要手動調整閾值以平衡探索與穩定性，否則可能出現早期崩潰或收斂緩慢。

# 五、對研究與工程的啟發

1.  **反向蒸餾作為通用信用分配工具**：AntiSD 的核心思想——利用「有/無上下文」的差異來識別關鍵推理步驟——可以推廣到其他需要細粒度信用分配的任務，如多輪對話中的關鍵資訊提取或長文本摘要中的重點標記。
2.  **JSD 作為穩定的散度選擇**：在涉及反向操作（Ascent）的訓練中，KL 散度可能導致不穩定，而 JSD 的有界性和對稱性提供了更好的數值穩定性。這提示我們在設計其他「反模仿」或「對抗式」學習算法時，應優先考慮有界散度度量。
3.  **動態閘門機制的重要性**：在強化學習中引入基於模型內部狀態（如熵值）的動態開關，可以有效防止訓練發散。這種「自適應保護機制」可以借鑑於其他容易出現模式崩潰（Mode Collapse）的生成式模型訓練中，例如 GAN 或 Diffusion Model 的微調階段。

<!--fusion:start-->
# 附二、跨文獻知識融合(系統生成)

> [!note] 系統生成,非原論文內容
> 以 向量 / BM25 / tag 三路召回舊論文庫,逐篇判定關係;只收錄兩邊證據都能逐字定位的關係(prompt fusion-v1、model qwen3.8-27b)。

## 相關論文與關係

| 論文 | 關係 | 成立條件 | 關鍵證據 |
| :--- | :--- | :--- | :--- |
| Self-Distilled Reasoner (ICML 2026) | builds_on | A 針對 B 提出的 OPSD 框架在數學推理中表現不穩定（gains are inconsistent）的問題進行改進，並指出特權上下文導致教師模型在結構性 token 上過度自信。 | B 提出 On-Policy Self-Distillation (OPSD) 框架，讓單一模型透過條件化不同上下文同時扮演教師與學生。 |
| Rebellious Student (NeurIPS 2026) | same_problem_diff_method | 兩篇均針對標準自蒸餾抑制自主探索的問題，A 採用全局散度方向反轉，B 採用基於成功 rollout 的局部信號反轉。 | B 提出反向解讀自蒸餾信號：當學生在教師未預測的路徑上成功時，這些 token 反映了其自主推理能力。 |
| AVSD (NeurIPS 2026) | same_problem_diff_method | 兩篇均使用 Qwen3-8B 並在數學/代碼基準上對比 GRPO，A 解決單一視角的置信度扭曲，B 解決單一視角資訊的不穩定性。 | B 識別跨視角的共識信號作為可靠更新方向，並選擇性地添加視角特定的殘差信號以調整更新幅度。 |
| Speculative Self-Distillation (NeurIPS 2026) | builds_on | A 針對 B 確立的 Self-Distillation 基礎框架，揭示其在推理任務中因特權上下文導致的信心偏差，並提出相反梯度解法。 | B 指出自蒸餾是知識內化的自然方法，條件化於源材料的模型作為教師，未條件化的學生閉卷重現教師行為。 |
| Rethinking On-Policy Self-Distillation (NeurIPS 2026) | builds_on | 兩篇均針對 OPSD 在數學推理中的失效，B 診斷出特權上下文在高熵分叉點破壞自我修正，A 進一步用 PMI 解釋並提出 AntiSD。 | B 的診斷建議特權教師上下文重塑了高熵分叉位置（rollout positions）的學習，這些位置有多種可能的延續。 |
| When Are Teacher Tokens Reliable? (NeurIPS 2026) | complementary | 兩篇均解決 OPSD 在推理中的失效，A 識別為梯度符號錯誤（信用分配偏差），B 識別為特定位置教師 token 不可靠。 | B 提出 Position-Weighted On-Policy Self-Distillation (PW-OPSD)，應用遞增的位置權重，同時保持相同的學生 rollout 和特權教師通道。 |
| Self-Distilled RLVR (NeurIPS 2026) | builds_on | A 直接改進 B 提出的 OPSD 方法，識別出其失敗原因（PMI 分析顯示特權上下文扭曲置信度），AntiSD 是 OPSD 的直接替代方案。 | B 指出近期社群探索了 On-Policy Self-Distillation (OPSD)，同一模型作為教師和學生，教師接收額外特權資訊以實現自我進化。 |
| Seirênes (NeurIPS 2026) | complementary | 兩篇均針對 LLM 推理改進，A 聚焦內部訊號品質（修正自蒸餾偏差），B 聚焦外部環境魯棒性（對抗自博弈處理干擾）。 | B 在七個數學推理基準和 4B 至 30B 模型規模上，Seirênes 實現了平均 +10.2、+9.1 和 +7.2 分的增益。 |

## 融合洞見

*   標準 On-Policy Self-Distillation (OPSD) 在數學推理任務中的失效並非單一原因，而是源於「特權上下文」對 token 級置信度的雙向扭曲：它既會膨脹結構性連接詞（如 verifiable claims）的置信度，也會壓縮猶豫/思考類 token（如 Wait, Let, Maybe）的信號，導致模型在高熵分叉點失去自我修正能力，因此單純的權重調整或過濾不足以解決問題，必須從優化目標方向（如 AntiSD 的反向散度）或資訊來源結構（如 AVSD 的多視角共識）入手進行根本性修正（Self-Distilled Reasoner, Rethinking On-Policy Self-Distillation, AVSD）。
*   「反向利用教師信號」是提升 LLM 推理自主性的有效範式，但存在兩種互補的實現路徑：一是全局性地反轉散度方向以獲得自然有界的優勢（AntiSD），二是基於成功 rollout 選擇性地強化那些教師未預測但學生成功的 token（Rebellious Student），兩者共同證實了標準自蒸餾信號在推理探索中可能產生負面作用，需通過反轉機制來釋放模型的自主推理潛力（Anti-Self-Distillation, Rebellious Student）。
*   自蒸餾在推理任務中的效能取決於如何處理特權資訊與學生狀態之間的「不對稱性」，這需要同時考慮信號方向與權重分配：AntiSD 解決了對關鍵決策 token 的錯誤懲罰（信用分配偏差），而 PW-OPSD 解決了對不可靠 token 的過度信任（位置權重），合看可知標準 OPSD 的缺陷既來自於梯度符號錯誤，也來自於位置特定的可靠性問題，需綜合運用反向優化與位置加權策略（Anti-Self-Distillation, When Are Teacher Tokens Reliable?）。
*   LLM 推理的自我改進需要構建「內部訊號品質」與「外部環境魯棒性」的完整圖景：AntiSD 確保模型在乾淨數據上通過修正自蒸餾偏差學對，而 Seirênes 確保模型在雜訊數據上通過對抗自博弈學穩，兩者在 4B-30B 模型規模上均展現出對 GRPO 基線的顯著優勢，表明單一維度的改進（僅內部或僅外部）不足以實現全面的推理能力提升（Anti-Self-Distillation, Seirênes）。

## 參考
- [1] Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models(ICML 2026) — https://openreview.net/forum?id=Jpxfof0EaS
- [2] Rebellious Student: Reversing Teacher Signals for Reasoning Exploration with Self-Distilled RLVR(NeurIPS 2026) — https://openreview.net/forum?id=fPPlV9ktuR
- [3] AVSD: Adaptive-View Self-Distillation by Balancing Consensus and Teacher-Specific Privileged Signals(NeurIPS 2026) — https://openreview.net/forum?id=fRtcETLCZ2
- [4] Speculative Self-Distillation enables Efficient Knowledge Internalization(NeurIPS 2026) — https://openreview.net/forum?id=6DlaA6eBt7
- [5] Rethinking On-Policy Self-Distillation for Thinking Models(NeurIPS 2026) — https://openreview.net/forum?id=TQYJEnjfUC
- [6] When Are Teacher Tokens Reliable? Position-Weighted On-Policy Self-Distillation for Reasoning(NeurIPS 2026) — https://openreview.net/forum?id=wPMiko3NFZ
- [7] Self-Distilled RLVR(NeurIPS 2026) — https://openreview.net/forum?id=TAt6jrbMb8
- [8] Seirênes: Adversarial Self-Play with Evolving Distractions for LLM Reasoning(NeurIPS 2026) — https://openreview.net/forum?id=MSi0qsfsNZ
<!--fusion:end-->
