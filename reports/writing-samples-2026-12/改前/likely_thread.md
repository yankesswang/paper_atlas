# LLM 說 very likely 其實只有 35% 信心：VOCAL

GPT-4o 跟你說「very likely」，你以為它有 85% 把握，論文算出來它實際只有 0.355。

人類心理學資料裡，very likely 落在 0.853。almost certain 也矮一截，人類 0.92，GPT-4o 只有 0.677。

very likely 差了兩倍多。這是 ICML 2026 的論文，數字都照論文，我沒自己重跑。

---

我最在意的是，直接拿人類字典去讀模型的語氣會怎樣。

GSM8K 上 GPT-4o 的 AUROC 只有 0.41，低於 0.5。我自己的白話解讀是比亂猜還差，論文沒這樣寫。

VOCAL 的做法是收集模型用過的不確定詞，配上答對答錯，反推每個詞值多少信心。換成這本專屬字典，同一批回答升到約 0.60。

---

推論時很省。不用重複抽樣，也不用拿 logits，回答裡的不確定詞查表再平均就好。

SciQ 上 VOCAL 是 0.700，單次 logits 的 G-NLL 是 0.663。GSM-Hard 的 DeepSeek-V3.1 差更多，0.715 對 0.520。

但 Semantic Entropy 這類抽樣法在部分任務還是略高，不能說取代。延遲省多少，論文沒給 GPU 跟時間，我也講不出數字。

---

如果要接進流程，我會每換一個底層模型就重新擬合一本自己的字典，不共用。Llama-3.1-8B 這類小模型用詞都擠在高信心詞，它自己說的把握先別信。

還沒驗證的有幾塊。「I think it's probably」這種混合語氣抽詞會誤判，換到法律或文學要不要重擬不知道，faint chance 這種罕見詞分數會飄。0.7 左右的 AUROC 也該用更穩健的指標再驗一次。

#LLM #UncertaintyQuantification #Calibration
