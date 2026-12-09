"""Tag canonicalization pipeline(取代 note_graph.py 的自由詞表 + build_index.py 的平行 tech_tags)。

分層:
  domain  寬類別(沿用 rag/build_index.py 的 TECH_CATEGORIES,固定詞表)
  concept 細粒度技術概念(KV cache eviction、context reconstruction)
  entity  具名物件:模型 / 演算法 / 資料集 / 指標(PPO、MMLU、Llama)
  claim   論文主張 —— 不進 tag pool,存 claims collection

MongoDB(db=paper_pipeline)是唯一真實來源:
  tags             tag 本體(_id 語言無關 tag_<ULID>)
  tag_assignments  paper ↔ tag(confidence / source / evidence / status)
  tag_candidates   ① abstract 抽取結果(provisional,按 extractor_version)
  tag_review       resolver 無法高信心決定的項目
  claims           論文主張
  paper_edges      ④ 論文關係(結構化 evidence)

子命令見 `python -m tagging -h`。
"""
