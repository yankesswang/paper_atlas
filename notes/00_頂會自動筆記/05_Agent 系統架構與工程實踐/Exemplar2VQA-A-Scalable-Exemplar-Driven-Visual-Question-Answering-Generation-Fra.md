---
title: "Exemplar2VQA: A Scalable Exemplar-Driven Visual Question Answering Generation Framework via Multi-Agent Coding"
date: "2026-09-29"
source: "NeurIPS 2026 (poster)"
authors: "Jiayu Ying, Qijian Tian et al."
sector: "Computer Vision->Vision Models & Multimodal"
tags:
  - Multi-Agent
  - VQA
  - Spatial-Reasoning
  - Data-Synthesis
  - Code-Generation
url: https://arxiv.org/abs/2609.37655v1
---

## 30 秒看懂這篇論文


![[arxiv_2609_37655_overview.png]]
*一圖看懂 Exemplar2VQA（科普總覽圖卡）*

*   **在做什麼**：輸入「空間問題範例」與「3D 模擬環境」，透過多智能體編寫 Python 程式碼執行幾何計算，輸出高品質的視覺問答（VQA）訓練資料集。
*   **核心突破**：過去讓 AI 直接「猜」空間關係容易出錯，現在改成讓 AI 當「總指揮」，寫下精確的數學程式碼去模擬器裡跑，確保答案絕對正確且可無限擴充。
*   **最亮眼的結果**：僅用約 6K-10K 條合成資料微調小模型（3B/7B），在 VSI-Bench 上達到 42.9% 準確率，超越 GPT-4o（34.6%）與 Gemini-1.5 Pro（42.1%）。

# 一、這篇想解決什麼痛點？

目前多模態大模型（MLLMs）在處理複雜的 3D 空間推理時表現不佳，主要卡在「資料稀缺」與「標註困難」。人工標註 3D 空間關係既昂貴又無法規模化；若直接讓大型語言模型（LLM）生成問答，由於其缺乏精確的幾何計算能力，常產生「空間幻覺」（例如誤判物體距離或方向）。此外，現有的自動化管線往往硬編碼嚴重，難以適應使用者自定義的空間查詢意圖。

| 維度 | 舊做法（人工/直接 LLM 生成） | 本論文（Exemplar2VQA） |
| :--- | :--- | :--- |
| **答案來源** | 人類標註或 LLM 隱式推理（易出錯） | Python 程式碼執行幾何計算（確定性正確） |
| **擴充性** | 受限于人力與固定場景，難以規模化 | 結合模擬器可無限生成新場景與問答對 |
| **一致性** | 跨視圖常缺乏一致性，易重複或矛盾 | 基於物理模擬器元資料，確保多視圖邏輯一致 |
| **靈活性** | 規則硬編碼，難以自定義查詢類型 | 透過「範例驅動」，可程式化控制問答比例與類型 |

# 二、怎麼做到的？（先看直覺，再看細節）

## 2.1 生活比喻秒懂核心思路

想像你要製作一本「空間推理教科書」。舊做法是請一位數學老師（LLM）憑記憶寫答案，他可能算錯距離；新做法是請一位總編（Architect）、幾位程式設計師（Coder/Refiner）和一位審稿人（Reviewer），他們不直接寫答案，而是寫下「如何計算距離」的 Python 腳本。這些腳本在一個虛擬房間模擬器（AI2-THOR）中執行，由電腦精確算出物體座標與角度，從而生成絕對正確的問答對。

![[arxiv_2609_37655_fig01.png]]
*圖 1：相機生成軌道（Camera Generation Track）。展示四個智能體協作規劃路徑並捕捉多視圖觀察結果的流程。*
> **怎麼看這張圖**：左側是自然語言指令，經過 Architect 解析為結構化任務，Coder 寫成 Python 腳本，在模擬器中執行。若發生碰撞或越界錯誤（Reviewer 診斷），Refiner 會修正程式碼並重新執行，直到成功捕捉到符合要求的視角圖片。

## 2.2 運作流程

1.  **語義解析與任務結構化**：CameraArchitect/QA Architect 將自然語言指令或空間查詢範例轉化為結構化的 JSON 任務描述（定義過濾條件、角度約束等）。（為什麼這樣設計：將模糊的自然語言轉為精確的參數，避免後續程式碼生成的歧義。）
2.  **程式碼生成與執行**：CameraCoder/QA Coder 根據結構化任務生成可執行的 Python 腳本。相機軌道計算 $SE(3)$ 位姿，QA 軌道調用幾何工具庫計算距離/角度。（為什麼這樣設計：將空間推理轉化為確定性的數學運算，杜絕 LLM 的幾何幻覺。）
3.  **執行與迭代修正**：腳本在 AI2-THOR 模擬器或 Python 運行時中執行。若出現錯誤（如碰撞、越界、語法錯），Reviewer 診斷原因，Refiner 自動修補程式碼並重新執行。（為什麼這樣設計：閉環反饋機制確保最終生成的資料是物理上有效且數學上正確的。）
4.  **資料規模化與平衡**：驗證通過的腳本可重複執行於不同場景元資料中，批量生成問答對。系統內建啟發式檢查（如角度模糊度過濾）並程式化維持各類空間問題的均勻分佈。（為什麼這樣設計：解決現有資料集類別不平衡問題，並實現近乎無限的資料擴充。）

## 2.3 關鍵技術與算力成本

*   **多智能體角色分離**：使用 Qwen3-Coder-30B-A3B-Instruct 作為底層模型，透過不同的系統提示詞（System Prompts）和工具訪問權限區分 Architect、Coder、Reviewer、Refiner 的角色。
    *   **白話說就是**：不是訓練四個不同的模型，而是讓同一個大模型扮演不同職位，各司其職以避免「認知過載」。
*   **幾何工具庫（Geometric Utilities）**：提供確定性的 Python API，如 `calculate_planar_angles`、`is_spatial_relation_satisfied`（閾值 $th=0.15$）、`cal_3d_bbox_distance_between_categories`。
    *   **白話說就是**：LLM 只負責決定「要調用哪個數學函數」，實際的三角函數和向量運算由這些精確的程式碼完成。
*   **適應性半徑公式**：$r(o) = r_{base} + \frac{1}{2}\max(D_o)$，其中 $D_o$ 為物體邊界框尺寸。
    *   **白話說就是**：根據物體大小自動調整相機安全距離，防止相機穿模或過近導致視角失真。

*   **模型規模與算力成本**：
    *   **生成端**：Qwen3-Coder-30B-A3B-Instruct（30B 參數）。資料合成使用 2 張 NVIDIA RTX A6000 GPU。平均每個任務耗時約 2-3 分鐘。
    *   **訓練端**：微調 Qwen2.5-VL-3B/7B。使用 4 張 NVIDIA H200 GPU。資料規模控制在 6K-10K 對以節省資源，但框架支持無限生成。

# 三、實驗證明了什麼？（主要發現與圖表解讀）

| 基準測試 | 模型/方法 | 整體準確率 (Overall) | 關鍵子任務提升 |
| :--- | :--- | :--- | :--- |
| **VSI-Bench** | Qwen2.5-VL-3B (Base) | 35.3% | - |
| | **Exemplar2VQA (Ours)** | **42.9%** (+7.6%) | Rel. Dir: +9.5%, Route Plan: +6.2% |
| | GPT-4o / Gemini-1.5 Pro | 34.6% / 42.1% | Ours 超越兩者 |
| **MMSI-Bench** | Qwen2.5-VL-7B (Base) | 25.9% | - |
| | **Exemplar2VQA (LoRA)** | **28.2%** (+2.3%) | Cam.-Cam.: +8.6%, Appr.*: +9.1% |
| **OSR-Bench** | Qwen2.5-VL-7B (Base) | 28.3% | - |
| | **Exemplar2VQA (LoRA)** | **36.5%** (+8.2%) | Obj Count: +12.7%, Rel Dist: +10.0% |

> **一句話讀表**：僅用少量高品質合成資料微調的小模型，在多個空間推理基準上超越了參數量更大（如 72B）或專有 API（GPT-4o）的基線模型。

![[arxiv_2609_37655_fig03.png]]
*圖 2：MMSI-Bench 性能對比氣泡圖。橫軸為 Route Plan (Zero-Shot)，縱軸為 Average Performance，氣泡大小代表模型參數量。*
- **怎麼看這張圖**：Exemplar2VQA (3B) 位於右上角，顯示其在保持小參數量的同時，取得了最高的平均性能和零樣本路徑規劃能力，遠超同級別的開源模型。
- **關鍵數字**：Exemplar2VQA (3B) 平均性能約 42.8%，顯著高於 Base Qwen2.5-VL-7B 的 35.1% 和 LLaVA-OneVision-72B 的 40%。
- **結論**：資料品質（確定性幾何正確）比模型規模或資料數量更重要，小模型也能達到 SOTA 空間推理水平。

## 3.1 直接讓 LLM 標註會「越學越差」，程式碼生成則能穩定提升

*   **舊直覺**：用強大的 LLM（如 Gemini）直接看圖寫問答，應該比人工標註更便宜且準確。
*   **論文發現**：在 VSI-Bench 多選子集上，使用 Gemini3.5-Flash 直接標註的資料微調後，平均準確率從 Base 的 35.3% 下降到 28.2%，其中「接近順序」（Appr. Order）暴跌至 6.3%。這證明 LLM 生成的局部合理答案缺乏跨視圖的空間一致性。
*   **支撐證據**：

![[arxiv_2609_37655_fig06.png]]
*圖 3：錯誤類型分佈對比（附錄 Figure A3）。比較單智能體（Monolithic）與多智能體（Multi-Agent）在 QA 生成和相機生成任務中的錯誤來源。*
- **怎麼看這張圖**：左側圓餅圖顯示單智能體模式下，「預期 QA 對缺失」佔比高達 47.0%，且程式碼執行失敗率高；右側多智能體模式顯著降低了這些結構性錯誤，使錯誤更集中於可修復的語義偏差。
- **關鍵數字**：在 VSI-Bench 上，LLM 直接標註組的 Appr. Order 準確率僅 6.3%，而 Exemplar2VQA 達到 40.5%；整體平均從 28.2% 提升至 42.9%。
- **結論**：空間推理需要確定性的幾何約束，LLM 的「語義合理性」無法替代「數學正確性」。

## 3.2 多智能體分工顯著提高程式碼生成成功率，單智能體易崩潰

*   **舊直覺**：讓一個全能型 LLM 同時負責理解指令、寫程式碼和除錯，效率最高。
*   **論文發現**：消融實驗顯示，將任務拆分為 4 個角色（Architect, Coder, Reviewer, Refiner）後，QA 生成成功率從單智能體的 34.0% 提升至 92.0%，相機軌道成功率從 60.0% 提升至 84.0%。
*   **支撐證據**：

![[arxiv_2609_37655_fig01.png]]
*圖 4：相機生成軌道的四智能體協作流程（重複引用以強調架構重要性，此處側重於其對成功率的貢獻）。*
- **怎麼看這張圖**：每個智能體只關注特定階段（如 Coder 只管寫程式碼，Reviewer 只管找錯），這種「認知隔離」防止了上下文污染和錯誤累積。
- **關鍵數字**：4-Agent 配置下 QA 成功率 92.0%，Camera 成功率 84.0%；若將底層模型從 Qwen3-Coder-30B 降級為 Qwen3.5-9B，QA 成功率暴跌至 48.0%。
- **結論**：複雜的程式碼生成任務需要「角色分離」來管理認知負載，且對底層模型的編程能力有較高門檻（需 30B 級別）。

## 3.3 室內合成資料可零樣本遷移至室外場景，展現強泛化性

*   **舊直覺**：在模擬的室內環境訓練的空間模型，無法應用於真實的室外街道或複雜場景。
*   **論文發現**：僅使用 AI2-THOR 室內資料微調的模型，在室外的 ViewSpatial-Bench 和 SpaCE-10 上表現優異。ViewSpatial-Bench 整體提升 +8.5%，SpaCE-10 整體提升 +8.9%。
*   **支撐證據**：

![[arxiv_2609_37655_fig04.png]]
*圖 5：多樣化空間問答對與對應的 3D 場景視覺示例（附錄 Figure A1）。展示框架如何從單一模板擴展到不同環境。*
- **怎麼看這張圖**：展示了物體計數、相對距離、相對方向等任務在不同佈局房間中的生成結果，證明資料的多樣性足以支撐泛化學習。
- **關鍵數字**：在 SpaCE-10 上，Size Assessment（尺寸評估）準確率從 Base 的 36.9% 提升至 55.1% (+18.2%)；Function Reasoning（功能推理）從 27.6% 提升至 45.9%。
- **結論**：空間幾何關係（如距離、角度）是跨場景通用的，高品質的室內合成資料能有效遷移至室外，無需額外室外標註。

# 四、限制、風險與使用前要注意的事

> [!warning]
> *   **模擬器依賴與 Sim-to-Real Gap**：方法嚴重依賴 AI2-THOR 的物理約束和元資料。雖然展示了零樣本遷移能力，但真實世界的雜訊（光照變化、非剛性物體）可能導致幾何計算失效，實作時需評估真實場景的適用性。
> *   **底層模型門檻高**：生成端必須使用 Qwen3-Coder-30B 級別的模型。若使用較小的模型（如 9B），程式碼生成成功率會從 92% 暴跌至 48%，導致資料品質無法保證，不適合資源受限的環境直接複製此架構。
> *   **靜態偏見風險**：實驗發現僅在靜態空間配置上訓練會損害動態時間追蹤任務（Obj.* 指標從 39.5% 降至 25.0%）。若應用於影片理解或動態場景，需額外補充動態資料以平衡此偏見。

# 五、對研究與工程的啟發

1.  **「程式碼即標註」的範式轉移**：在需要精確計算的領域（如物理模擬、金融計價、醫療影像測量），不應讓 LLM 直接輸出數值，而應讓其生成驗證邏輯或調用確定性 API。這不僅提高準確率，還使資料生成過程可審計、可重現。
2.  **多智能體的「認知隔離」設計**：在複雜的自動化管線中，將「規劃」、「執行」、「審查」分離為不同角色（即使底層模型相同），能顯著降低錯誤累積。這啟示我們在構建 Agent 系統時，應優先考慮任務分解與上下文隔離，而非單純堆疊提示詞長度。
3.  **小資料、高品質的微調策略**：僅用 6K-10K 條高品質合成資料即可超越大規模人工標註資料的效果，證明「資料品質 > 資料數量」。這為資源有限的團隊提供了一種高效能訓練路徑：專注於生成確定性正確的少量核心樣本，而非盲目擴充資料集規模。

<!--fusion:start-->
# 附二、跨文獻知識融合(系統生成)

> [!note] 系統生成,非原論文內容
> 以 向量 / BM25 / tag 三路召回舊論文庫,逐篇判定關係;只收錄兩邊證據都能逐字定位的關係(prompt fusion-v1、model qwen3.8-27b)。

(融合洞見生成失敗:empty content (finish=length))

## 參考
- [1] Spatial Reasoning with Vision-Language Models in Ego-Centric Multi-View Scenes(ICLR 2026) — https://openreview.net/forum?id=fqehqG4WvL
- [2] SpaCE-10: A Comprehensive Benchmark for Multimodal Large Language Models in Compositional Spatial Intelligence(ICLR 2026) — https://openreview.net/forum?id=Df7UjwEgIx
- [3] MineAnyBuild: Benchmarking Spatial Planning for Open-world AI Agents(NeurIPS 2025) — https://openreview.net/forum?id=UlwaJPzLs2
- [4] MARBLE: an Agent Benchmark for Spatial Reasoning and Visual Abstraction(NeurIPS 2026) — https://openreview.net/forum?id=Ke4tOr2Cva
- [5] Inter-3D VQA: A Roadside Multimodal Benchmark for 3D Spatiotemporally Grounded Visual Question Answering(EMNLP 2026) — https://aclanthology.org/virtual/2026/poster/2026.emnlp-main.1518
- [6] Towards Comprehensive Scene Understanding: Integrating First and Third-Person Views for LVLMs(NeurIPS 2025) — https://openreview.net/forum?id=m5wrqqcWbN
- [7] AIVE: Active Imagined View Exploration for Visual Spatial Reasoning(EMNLP 2026) — https://aclanthology.org/virtual/2026/poster/2026.emnlp-main.967
<!--fusion:end-->
