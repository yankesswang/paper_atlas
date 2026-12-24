# recall-eval：候選池漏掉比排序更致命

記憶工具的 Reranker 再強也沒用：BM25 先撈 30 名，有 19% 到 33% 的題目，正確答案根本沒被撈進來。

範例題問 pine-of-glass PR #108 的 review 結論，答案那則只寫 test realism, not comments，關鍵字全躲在前 16 則 tool 輸出裡。純聊天的 ShareGPT 反而幾乎都撈得到。

池子裡沒有，Reranker 排再準也白搭。我會先量候選池漏多少，再決定要不要換模型。這是 HF 自己跑的數字，我們的記錄還沒跑過 score.py。

#AIAgent #RAG
