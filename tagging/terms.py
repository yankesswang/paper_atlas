"""產生中文名稱、標題與筆記時共用的專有名詞規則。

接在各管線的 system prompt 後面(`XXX_SYS += TERM_RULE`):技術術語保留英文原文,
避免模型把 Low-bit、KV Cache 之類硬翻成「低比特」「鍵值快取」。要調整規則只改這裡。
"""

TERM_RULE = """

【專有名詞】技術術語保留英文原文,不要硬翻成中文:
- 方法、架構、技術的名稱保留英文,例如 Low-bit Quantization、Mixed Precision、KV Cache、MoE、LoRA、RAG、Agent、
  Speculative Decoding、Chain-of-Thought (CoT)、Diffusion LM、LLM-as-a-Judge、Activation Steering、Sparse Autoencoder。
- 不要造出「低比特」「混合精度」「投機解碼」「思維鏈」「激活引導」「稀疏自編碼器」這類直譯;
  中文只用來描述與連接,例如寫「LLM Low-bit 量化與 Mixed Precision 策略」,不要寫「LLM 低比特量化與混合精度策略」。
- 已經是中文常用說法的一般詞照常用中文:量化、剪枝、蒸餾、檢索、推理、對齊、評估、幻覺、微調。
- 模型、資料集、基準、工具的名稱一律用原名,例如 GPT-4.1、LongMemEval、SWE-bench。"""
