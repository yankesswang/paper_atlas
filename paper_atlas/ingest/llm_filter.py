"""標記 LLM 相關論文:兩層規則 + (可選)本地 LLM 裁決邊界案例。

定義「LLM 相關」= 以(大型)語言模型為研究對象或核心工具的論文,含:
LLM 訓練/對齊/微調/評測、prompting/ICL/CoT/RAG、LLM agent、
VLM/MLLM(語言模型為骨幹的多模態)、LLM 安全/幻覺/越獄。
不含:純視覺 transformer、與語言模型無關的 diffusion/RL/理論。

輸出:
  <root>/<conf>_papers.csv 加欄 llm_related(yes/no/borderline)、llm_signal
  <root>/LLM_related.md    按形式分組的索引(標題+主題+連結)

用法:
  python -m paper_atlas.ingest.llm_filter --conf icml2026 [--adjudicate --api http://... --model ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

CONF_ROOTS = {
    "icml2026": Path.home() / "Documents/ICML2026",
    "neurips2025": Path.home() / "Documents/NeurIPS2025",
    "neurips2026": Path.home() / "Documents/NeurIPS2026",
    "iclr2026": Path.home() / "Documents/ICLR2026",
    "cvpr2026": Path.home() / "Documents/CVPR2026",
}

# Web 介面新增的會議(venues.json)
from paper_atlas.ingest import venue_registry  # noqa: E402
venue_registry.merge(CONF_ROOTS, venue_registry.roots())

# 強訊號:命中即 yes(大小寫不敏感;\b 邊界)
STRONG = [
    r"\blarge language models?\b", r"\bLLMs?\b", r"\bMLLMs?\b", r"\bVLMs?\b",
    r"\bvision[- ]language models?\b", r"\blanguage models?\b",
    r"\bGPT[-\d]", r"\bChatGPT\b", r"\bLlama[- ]?\d?\b", r"\bClaude\b",
    r"\bGemini\b", r"\bQwen\b", r"\bMistral\b", r"\bDeepSeek\b",
    r"\bin[- ]context learning\b", r"\bchain[- ]of[- ]thought\b",
    r"\binstruction[- ](?:tuning|following)\b", r"\bRLHF\b",
    r"\bretrieval[- ]augmented generation\b", r"\bRAG\b",
    r"\bprompt (?:engineering|tuning|optimization)\b",
    r"\bLLM[- ]based agents?\b", r"\bfoundation models?\b.{0,40}\blanguage\b",
    r"\bjailbreak", r"\bhallucinat", r"\btext[- ]to[- ]SQL\b",
    r"\breasoning models?\b", r"\btest[- ]time (?:scaling|compute)\b",
    r"\bspeculative decoding\b", r"\bKV[- ]cache\b", r"\btoken(?:izer|ization)\b",
    r"\bmixture[- ]of[- ]experts\b.{0,60}\blanguage\b",
]
# 弱訊號:單獨命中 → borderline(常見於非 LLM 語境的詞)
WEAK = [
    r"\bprompt(?:s|ing)?\b", r"\bagents?\b", r"\btransformers?\b",
    r"\bfoundation models?\b", r"\balignment\b", r"\bfine[- ]tun",
    r"\bmultimodal\b", r"\breasoning\b", r"\bBERT\b", r"\bCLIP\b",
]
STRONG_RE = [re.compile(p, re.I) for p in STRONG]
WEAK_RE = [re.compile(p, re.I) for p in WEAK]

ADJ_SYSTEM = (
    "Decide if this paper is LLM-related: its main subject or core tool is a "
    "(large/vision-) language model — LLM training/alignment/eval, prompting, "
    "in-context learning, RAG, LLM agents, VLM/MLLM, LLM safety. Papers about "
    "pure vision transformers, diffusion image models, classic RL, or theory "
    "unrelated to language models are NOT. Reply with only YES or NO."
)


def score(text: str) -> tuple[str, str]:
    hits = [p.pattern for p in STRONG_RE if p.search(text)]
    if hits:
        return "yes", ";".join(h[:30] for h in hits[:4])
    weak = [p.pattern for p in WEAK_RE if p.search(text)]
    if weak:
        return "borderline", ";".join(w[:30] for w in weak[:4])
    return "no", ""


def adjudicate(rows, api, model, workers=3):
    def chat(r):
        body = json.dumps({"model": model, "messages": [
            {"role": "system", "content": ADJ_SYSTEM},
            {"role": "user", "content": f"Title: {r['title']}\n\nAbstract: {r['abstract'][:1500]}"},
        ], "temperature": 0.0, "max_tokens": 600,
            # 推理模型(qwen3.x)短答會被推理吃光 token → REASONING_EFFORT=none 關閉
            **({"reasoning_effort": os.environ["REASONING_EFFORT"]}
               if os.environ.get("REASONING_EFFORT") else {})}).encode()
        req = Request(f"{api}/chat/completions", data=body,
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=120) as resp:
            text = (json.load(resp)["choices"][0]["message"]["content"] or "").strip()
        up = text.upper()
        return "yes" if up.rstrip(".").endswith("YES") or "YES" in up.split()[-3:] else \
               ("yes" if re.search(r"\bYES\b", up) and not re.search(r"\bNO\b", up) else "no")

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(chat, r): r for r in rows}
        n = 0
        for fut in as_completed(futs):
            r = futs[fut]
            n += 1
            try:
                r["llm_related"] = fut.result()
            except Exception:  # noqa: BLE001
                r["llm_related"] = "borderline"  # 裁決失敗保留原標
            if n % 100 == 0 or n == len(rows):
                rate = n / max(time.time() - t0, 1)
                print(f"  adjudicate {n}/{len(rows)} ETA {(len(rows)-n)/max(rate,.01)/60:.0f}m",
                      flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", required=True, choices=sorted(CONF_ROOTS))
    ap.add_argument("--adjudicate", action="store_true")
    ap.add_argument("--api", default="http://10.8.22.92:1234/v1")
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    args = ap.parse_args()
    root = CONF_ROOTS[args.conf]
    csv_path = root / f"{args.conf}_papers.csv"
    rows = list(csv.DictReader(csv_path.open()))

    for r in rows:
        lab, sig = score(f"{r['title']}\n{r.get('topic_sub','')}\n{r['abstract']}")
        r["llm_related"], r["llm_signal"] = lab, sig

    border = [r for r in rows if r["llm_related"] == "borderline"]
    print(f"{args.conf}: yes={sum(r['llm_related']=='yes' for r in rows)} "
          f"borderline={len(border)} no={sum(r['llm_related']=='no' for r in rows)}")
    if args.adjudicate and border:
        adjudicate(border, args.api, args.model)
        print(f"  after adjudication: yes={sum(r['llm_related']=='yes' for r in rows)} "
              f"no={sum(r['llm_related']=='no' for r in rows)} "
              f"left-borderline={sum(r['llm_related']=='borderline' for r in rows)}")

    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    llm_rows = [r for r in rows if r["llm_related"] == "yes"]
    lines = [f"# {args.conf.upper()} — LLM 相關論文({len(llm_rows)}/{len(rows)})\n"]
    for lab in ("oral", "spotlight", "highlight", "findings", "poster", "workshop"):
        grp = [r for r in llm_rows if r["type"] == lab]
        if not grp:
            continue
        lines.append(f"\n## {lab}({len(grp)})\n")
        for r in sorted(grp, key=lambda x: x["topic_top"]):
            link = r.get("openreview") or r.get("virtualsite") or ""
            lines.append(f"- [{r['topic_top']}] {r['title']} — {link}")
    (root / "LLM_related.md").write_text("\n".join(lines))
    print(f"index -> {root/'LLM_related.md'}")


if __name__ == "__main__":
    main()
