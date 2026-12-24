# 論文圖片稽核（2026-12-18）

## 已確認原因

抽圖使用非遞迴正規表示式解析 `<figure>`，遇到巢狀子圖會在第一個 `</figure>` 提早結束，把 `(a)/(b)/(c)` 當作各自獨立圖並重新編號。PDF 裁圖則未把子圖標籤作為圖片與主圖說之間的橋接，導致 18pt 間距判斷漏掉完整圖；漏圖後連續編號又使圖號錯位。

已改用結構解析保留父圖、依主圖說配對 PDF、加入標籤橋接並保留原圖號。新增迴歸測試，11 個抽圖測試全部通過。

## 已修復指定論文

[Tessellations of Semi-Discrete Flow Matching](http://localhost:5173/paper/neurips2026/153677)：用原圖 1、4、5、6 的完整裁圖修正 5 處插圖，校正對應圖說及「怎麼看」，原筆記與 5 張舊子圖已備份。原文 PDF 可正確抽出 8 張完整圖。

備份：`cache/figure_repairs/20261218-neurips2026-153677/manifest.json`。其他論文僅稽核，尚未重寫筆記。

## 全庫範圍與抽樣結果

- 排除隱藏備份後掃描 12,917 份 Markdown、37,115 處 arXiv 圖片引用。
- 850 份筆記（844 個 arXiv ID）含疑似孤立子圖說；這些是候選，不能視為全部已錯配。
- 抽查 25 篇原文：20 篇有巢狀多子圖結構；其中 5 篇的本地圖片與原文子圖 SHA-256 完全一致，確認保存的是子圖；另 1 篇缺少父圖主圖說，保留為待查。未命中雜湊的樣本不代表沒有問題。
- 未逐張人工覆核全庫圖片語義，也未驗證所有自動生成的 overview 圖卡。

## 已確認抽出子圖的論文

| 論文 | 本地圖 | 原文父圖 | 狀態 |
| --- | --- | --- | --- |
| [Tessellations of Semi-Discrete Flow Matching](http://localhost:5173/paper/neurips2026/153677) | `arxiv_2605_07513_fig01.png` | Figure 1 | 已修復 |
| [Learning Randomized Reductions](http://localhost:5173/paper/icml2026/62376) | `arxiv_2412_18134_fig06.png` | Figure 4 | 已確認，尚未修復 |
| [Preference Leakage: A Contamination Problem in LLM-as-a-judge](http://localhost:5173/paper/iclr2026/10008112) | `arxiv_2502_01534_fig04.png` | Figure 3 | 已確認，尚未修復 |
| [DeepAnalyze: Agentic Large Language Models for Autonomous Data Science](http://localhost:5173/paper/icml2026/61106) | `arxiv_2510_16872_fig05.png` | Figure 5 | 已確認，尚未修復 |
| [Enhancing Visual Representation with Textual Semantics: Textual Semantics-Powered Prototypes for Heterogeneous Federated Learning](http://localhost:5173/paper/cvpr2026/39142) | `arxiv_2503_13543_fig01.png` | Figure 1 | 已確認，尚未修復 |

逐筆候選、原圖 URL 與比對證據見 [audit.json](audit.json)。
