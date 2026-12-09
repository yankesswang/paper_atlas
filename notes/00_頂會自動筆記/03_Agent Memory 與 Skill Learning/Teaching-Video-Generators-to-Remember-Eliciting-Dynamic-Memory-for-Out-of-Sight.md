---
title: "Teaching Video Generators to Remember: Eliciting Dynamic Memory for Out-of-Sight State Evolution"
date: "2026-05-25"
source: "NeurIPS 2026 (poster)"
authors: "Tianshuo Xu, Yichen Xie et al."
sector: "Computer Vision->Image and Video Generation"
tags:
  - video-generation
  - dynamic-memory
  - kv-cache
  - out-of-sight-recovery
  - pm-rope
url: https://arxiv.org/abs/2605.25333v3
---

## 30 秒看懂這篇論文


![[arxiv_2605_25333_overview.png]]
*一圖看懂 Teaching Video Generators to Remember（科普總覽圖卡）*

- **在做什麼**:輸入一段被遮擋或中斷的影片（例如物體被牆壁擋住、燈光突然關閉），輸出恢復後的影片，且物體的狀態（如沙漏的沙量、氣球的膨脹程度）必須符合時間流逝的物理邏輯。
- **核心突破**:過去模型像「健忘症患者」，只看得到最近幾秒；本論文讓模型學會像「偵探」一樣，主動翻閱記憶庫中「最後一次清晰看到物體時」的快照（錨點），而不是依賴被遮擋後的模糊畫面來猜測。
- **最亮眼的結果**:在專為測試此能力設計的 STEVO-Bench 基準上，ReMind 總分達到 300.9 分，遠超基線模型 InSpatio-World（253.4 分）與 Gen-3C（261.2 分），且成功解決了「狀態凍結」問題。

# 一、這篇想解決什麼痛點？

目前的影片生成模型在處理長時程或中斷場景時，常出現「失憶症」。當鏡頭轉開、物體被遮擋或燈光關閉時，模型無法正確推演這段「看不見的時間」內物體的變化。例如，沙漏在黑暗中流沙，模型恢復後可能顯示沙子沒動（狀態凍結），或者隨機亂猜一個錯誤的沙量。現有方法多專注於畫面連續性或幾何一致性，卻忽略了「隱藏狀態隨時間演化」這一核心物理邏輯。

| 維度 | 舊做法 (Unidirectional Chain / Spatial Memory) | 本論文 (ReMind Dynamic Memory) |
| :--- | :--- | :--- |
| **記憶策略** | 僅依賴最近幾幀的上下文，或固定的幾何參考點 | 主動檢索歷史中「乾淨且可靠」的狀態錨點 |
| **位置編碼** | 標準 RoPE（旋轉位置編碼），無法區分遮擋前後 | PM-RoPE：結合相機姿態與時間，建立聯合地址 |
| **訓練目標** | 優化整體畫面連續性或幾何重訪一致性 | 專門針對「中斷-恢復」場景，強制依賴歷史錨點 |
| **失敗模式** | 遮擋後狀態凍結、隨機跳變、或忽略時間流逝 | 能推演隱藏期間的狀態變化（如沙量減少） |

# 二、怎麼做到的？（先看直覺，再看細節）

## 2.1 生活比喻秒懂核心思路

想像你在看一場足球賽，鏡頭突然切到廣告（遮擋）。當鏡頭切回球場時，你不會只看廣告結束前的最後一幀來猜球在哪裡，而是會回想「我上次清楚看到球是在哪」以及「這段時間大概過了多久」。ReMind 就是教模型這種能力：它不依賴被遮擋的模糊畫面，而是從記憶庫中找出「最後一次清晰觀察到的狀態」（錨點），並結合相機移動資訊來推演當前狀態。

![[arxiv_2605_25333_fig02.png]]
*圖 1：三種記憶策略的概念對比。左為單向鏈（只看最近），中為結構化空間記憶（看幾何參考），右為 ReMind 動態記憶（同時關注近期上下文與歷史錨點）。*
> **怎麼看這張圖**：注意右側「Dynamic Memory」的注意力分佈，它不僅關注最近的幀（6, 7），還對早期的關鍵幀（1, 2）有顯著的高注意力權重（約 0.6），這代表模型成功檢索了歷史錨點。

## 2.2 運作流程

1. **資料建構與中斷增強**：將影片切分為「錨點」（清晰狀態）、「中斷區間」（遮擋/黑暗）和「恢復區間」的圖結構。（為什麼這樣設計？為了讓模型學會在缺乏近期資訊時，依賴遠端歷史資訊。）
2. **PM-RoPE 位置編碼注入**：計算每幀的相機姿態描述子，並通過零初始化 MLP（多層感知機）生成相位偏移 $\delta_i$，加到標準 RoPE 上。（為什麼這樣設計？讓注意力機制能「看懂」相機相對位置，區分同一空間地址下的不同時間狀態。）
3. **課程式訓練 (Curriculum)**：使用四種訓練模式，包括節點丟棄（Node-drop）、雜訊記憶、V2V 前沿和參考快取訓練。（為什麼這樣設計？強制模型在近期上下文被破壞時，必須從非連續的歷史快取中檢索正確錨點。）
4. **推論與恢復**：使用原生 KV-cache（鍵值快取），保留原始幀索引而非壓縮，利用 PM-RoPE 偏移量檢索歷史狀態。（為什麼這樣設計？避免將舊參考與近期鄰居混淆，確保能精確定位「乾淨」的歷史狀態。）

## 2.3 關鍵技術與算力成本

**PM-RoPE 公式**：
$\tilde{q}_i = \operatorname{RoPE}_{\theta_i+\delta_i}(q_i), \quad \delta_i=h(c_i)$
其中 $c_i$ 是相機姿態描述子，$h(\cdot)$ 是零初始化 MLP。
**白話說就是**：在標準的時間位置編碼上，額外加了一個「相機視角」的修正值，讓模型知道「這個記憶是從哪個角度、什麼時候看到的」。

**動態時間差損失 (Dynamic Temporal-Delta Loss)**：
$\mathcal{L}_{\Delta}=\mathbb{E}_{t,\epsilon}\left[\|(\hat{x}_{0,i}-\hat{x}_{0,i-1})-(x_{0,i}-x_{0,i-1})\|^{2}\right]$
**白話說就是**：專門懲罰模型在「物體變化」上的錯誤，而不是只關注背景重建，確保模型學會推演狀態的演化。

**模型規模與算力成本**：
- **參數量**：主要實驗使用 5B（50 億）和 1.3B（13 億）參數的 Wan 模型。
- **硬體**：訓練使用 64 張 A100 GPU；推論基準測試使用單張 A100。
- **效率優勢**：PM-RoPE 保持原生 KV-cache 大小，而雙注意力機制（Dual Attention）需要 $2\times$ 快取空間和更高延遲。例如在 5B 模型上，PM-RoPE 推論時間為 4.88s，而 Dual Attention 為 6.05s；峰值記憶體 PM-RoPE 為 14.42 GB，Dual Attention 為 16.97 GB。

# 三、實驗證明了什麼？（主要發現與圖表解讀）

| 模型 | State Progress (狀態進展) | Physical Plausibility (物理合理性) | Coherence (連貫性) | Observation Control (觀察控制) | Total Score (總分) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ReMind (1.3B)** | **14.5** | 71.5 | 96.4 | 41.6 | **300.9** |
| InSpatio-World | 4.5 | 79.6 | **99.6** | 0.0 | 253.4 |
| Gen-3C | 0.0 | 30.6 | 82.4 | **90.6** | 261.2 |
| HY-WorldPlay | 0.0 | 72.2 | 88.2 | 55.4 | 280.7 |
| WAN 2.2 (基線) | 7.7 | 52.0 | 58.4 | 46.2 | 240.8 |

> **一句話讀表**：ReMind 是唯一在「狀態進展」和「觀察控制」上同時取得高分的模型，證明它既能推演隱藏變化，又能正確響應中斷指令。

## 3.1 ReMind 成功解決了「狀態凍結」與「隨機跳變」的兩難

舊直覺認為，提高連貫性（Coherence）通常意味著忽略中斷事件（避免錯誤），或者執行控制但凍結狀態。ReMind 發現，通過 PM-RoPE 和課程訓練，模型可以同時保持高連貫性和正確的狀態演化。

![[arxiv_2605_25333_fig04.png]]
*圖 2：與近期方法的定性比較。左為遮擋後汽車位置恢復，右為相機平移時沙漏積沙預測。ReMind（最右列）成功維持物體連續性和狀態演化，而其他方法出現幻覺或狀態錯誤。*
- **怎麼看這張圖**：在沙漏任務中，Gen-3C 和 InSpatio-World 的沙子位置幾乎沒變或隨機跳動，而 ReMind 顯示出合理的積沙增加。
- **關鍵數字**：STEVO-Bench I2V 協議下，ReMind 的 State Progress 為 14.5，遠高於 Gen-3C 和 HY-WorldPlay 的 0.0。
- **結論**：動態記憶機制讓模型能區分「乾淨錨點」與「近期遮擋上下文」，從而正確推演隱藏期間的狀態變化。

## 3.2 PM-RoPE 比雙注意力機制更高效且效果更佳

舊直覺認為，要實現空間和時間的聯合檢索，需要添加獨立的空間注意力分支（如 WorldPlay）。ReMind 證明，通過修改 RoPE 相位即可實現類似效果，且計算成本更低。

![[arxiv_2605_25333_fig05.png]]
*圖 3：KV-importance 熱力圖。顯示查詢塊（行）與歷史塊（列）的注意力權重。ReMind 模型對特定歷史錨點有明確的高注意力峰值，而非均勻分佈。*
- **怎麼看這張圖**：熱力圖顯示注意力集中在特定的歷史塊上（如 Query C6 對 History C5 的權重達 0.77），證明模型確實檢索了關鍵的歷史狀態，而非隨機關注。
- **關鍵數字**：在 1.3B 模型的消融實驗中，Full PM-RoPE 的 LPIPS（感知相似度）為 0.403，優於 VO only (0.452) 和 QK only (0.508)。推論延遲方面，PM-RoPE (9.00s) 遠低於 Dual Attention (12.67s)。
- **結論**：PM-RoPE 提供了有效的歸納偏置（Inductive Bias），在單一自注意力路徑中實現了聯合時空地址，避免了雙分支的計算開銷。

## 3.3 動態損失函數防止背景主導梯度

舊直覺認為，標準流匹配損失（Flow-matching Loss）足以訓練影片生成。ReMind 發現，由於靜態背景佔據大部分像素，梯度會被背景重建主導，導致模型忽略局部動態事件（如沙漏流沙）。

![[arxiv_2605_25333_fig07.png]]
*圖 4：V2V 恢復示例。比較真實值（綠框）與生成恢復值（藍框），包括抽屜開啟、沙漏流沙、光影移動和液體傾倒。ReMind 成功恢復了物體的物理狀態。*
- **怎麼看這張圖**：在沙漏案例中，生成的恢復幀顯示沙子位置與真實值高度一致，證明模型捕捉到了細微的狀態變化。
- **關鍵數字**：動態損失的超參數 $\alpha=0.2, \gamma=5.0$。當場景靜態時（$\sigma_{\text{batch}}$ 小），$\lambda_{\text{adapt}}$ 增大，強化對狀態演化的關注；當場景劇烈變化時，權重衰減以優先保證結構穩定性。
- **結論**：引入自適應加權的動態時間差損失，確保模型在訓練中平衡背景重建與局部狀態演化，避免「只看大圖不看細節」。

# 四、限制、風險與使用前要注意的事

> [!warning]
> - **相機姿態依賴性**：PM-RoPE 的效果高度依賴於準確的相機姿態估計。對於網路影片（缺乏原生幾何資訊），使用 Depth Anything 3 等工具估計的深度和相機參數可能存在誤差，這會削弱 PM-RoPE 的监督信號，導致模型偏向於訓練資料中軌跡可靠的序列。
> - **同位置遮擋的識別性限制**：在極端情況下（如物體被完全遮擋且空間地址相同），即使使用聯合地址，如果內容特徵模糊或資訊不足，模型仍可能難以區分「乾淨錨點」與「遮擋物」。這需要足夠的微調來推斷邊界。
> - **資料集偏差與倫理風險**：ReMind 繼承了訓練資料集的潛在偏差和誤導性媒體風險。雖然論文提到了安全過濾和非商業研究許可，但在實際應用中仍需注意生成內容的真實性和版權問題。

# 五、對研究與工程的啟發

1. **KV-cache 作為動態記憶庫**：傳統上 KV-cache 僅用於加速推論或保持短期上下文。ReMind 展示了如何通過訓練課程和位置編碼修改，將 KV-cache 轉化為可檢索的長期動態記憶庫。這為其他需要長時程狀態追蹤的任務（如機器人規劃、互動式遊戲）提供了範本。
2. **零初始化殘差連接的穩定性**：PM-RoPE 使用零初始化的 MLP 和殘差投影，確保訓練初期模型行為與標準 RoPE 一致，逐漸學習幾何資訊。這種「從簡單到複雜」的初始化策略在引入新機制時非常有效，可借鑑於其他架構修改中。
3. **針對性損失函數設計**：動態時間差損失展示了如何通過自適應加權來解決梯度不平衡問題。在其他多任務或細粒度預測任務中，可以參考這種根據場景變異程度動態調整損失權重的策略，以平衡全局結構與局部細節的學習。

<!--fusion:start-->
# 附二、跨文獻知識融合(系統生成)

> [!note] 系統生成,非原論文內容
> 以 向量 / BM25 / tag 三路召回舊論文庫,逐篇判定關係;只收錄兩邊證據都能逐字定位的關係(prompt fusion-v1、model qwen3.8-27b)。

## 相關論文與關係

| 論文 | 關係 | 成立條件 | 關鍵證據 |
| :--- | :--- | :--- | :--- |
| Addressable Memory for Video World Models (NeurIPS 2026) | builds_on | A 針對 B 指出的 RoPE 位置編碼在長程推論中失效的問題，提出了 PM-RoPE 作為解決方案；A 的訓練策略旨在解決 B 中提到的模型無法可靠檢索存儲內容的問題 | B 透過為每個摘要槽位分配獨特的、分佈內的虛擬位置，使壓縮記憶保持可尋址性。 |
| Learning-to-Memorize: Dynamic Context Management for Long-Horizon Autoregressive Video Generation (NeurIPS 2026) | complementary | 兩篇均針對自回歸視頻生成中的長程上下文管理問題；A 側重於利用 KV cache 進行非局部狀態恢復，B 側重於基於重要性預測的動態上下文保留與淘汰機制 | B 提出 L2M 框架，根據預測的重要性動態保留、淘汰並演化歷史幀。 |
| Memory forcing: Spatio-temporal Memory for Long-Horizon Interactive Video Generation (NeurIPS 2026) | complementary | A 聚焦於時間維度的狀態演化，利用 KV-cache 進行非局部時間檢索；B 聚焦於空間維度的幾何一致性，利用 3D 幾何索引進行空間檢索 | B 整合點到幀檢索與由 VGGT 生成的增量 3D 緩存，實現與序列長度無關的常數時間相關歷史上下文檢索。 |
| Attend Locally, Remember Linearly: Linear Attention as Cross-Frame Memory for Autoregressive Video Diffusion (NeurIPS 2026) | complementary | 兩篇均針對自回歸視頻生成中的長程記憶與狀態維護問題；A 側重於激發現有 KV 緩存的非局部檢索能力（動態記憶），B 側重於通過架構替換解決 KV 緩存的計算和存儲擴展性問題 | B 提出 ARL² 混合注意力模組，以固定大小的循環狀態取代二次方跨幀注意力，用於流式上下文維護。 |

## 融合洞見

*   長程視頻生成的記憶機制需從「靜態存儲」轉向「動態檢索」，這要求模型不僅要解決 RoPE 位置編碼在長序列中的失效問題（如 PM-RoPE 所示），還必須透過特定的訓練課程（如 node-drop 或 noisy memory）強制模型在存在干擾項時，能主動從 KV 緩存中檢索非局部歷史錨點，而非僅依賴時間相鄰性（Addressable Memory, ReMind）。
*   高效的長視頻生成需同時平衡「狀態恢復的準確性」與「上下文資源的分配效率」；單純依靠 KV 緩存進行非局部狀態恢復（ReMind）可能面臨計算瓶頸，而結合基於重要性預測的動態淘汰機制（L2M）或固定大小的線性循環狀態（ARL²），可在維持關鍵歷史狀態可恢復性的同時，將跨幀注意力的計算複雜度從二次方降低至線性或常數級（L2M, ARL²）。
*   完整的視頻世界模型記憶體系必須解耦時間與空間維度的檢索邏輯：時間維度需透過非局部 KV 緩存檢索來處理「視線外狀態演化」（ReMind），而空間維度則需依賴 3D 幾何索引（如 VGGT 生成的增量緩存）來確保幾何一致性；單一維度的記憶機制無法獨立應對複雜互動場景中的狀態推演需求（Memory forcing, ReMind）。

## 參考
- [1] Addressable Memory for Video World Models(NeurIPS 2026) — https://openreview.net/forum?id=TCL6m7hsBg
- [2] Learning-to-Memorize: Dynamic Context Management for Long-Horizon Autoregressive Video Generation(NeurIPS 2026) — https://openreview.net/forum?id=CfeDlcqmdj
- [3] Memory forcing: Spatio-temporal Memory for Long-Horizon Interactive Video Generation(NeurIPS 2026) — https://openreview.net/forum?id=57vx3F2jgX
- [4] Attend Locally, Remember Linearly: Linear Attention as Cross-Frame Memory for Autoregressive Video Diffusion(NeurIPS 2026) — https://openreview.net/forum?id=BScHl5MZ8h
<!--fusion:end-->
