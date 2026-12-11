"""論文中文標題 → papers.title_zh(前端顯示/搜尋用)。

python -m tagging.title_zh --conf emnlp2026 [--limit N] [--api URL --model M] [--batch 20] [--redo]

來源優先序:
  1. 已有 v2 筆記 → 筆記 frontmatter 的 title(27b 寫筆記時譯的,品質較好),title_zh_src="note"
  2. 其餘 → 小模型批次翻譯(預設 .92 的 qwen3.5-4b,不佔用跑筆記的兩台),title_zh_src="mt"
已有 note 來源的不重做;--redo 會重譯 mt 來源的。之後新增筆記再跑一次即會改用筆記標題。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tagging import store  # noqa: E402
from tagging.llm import parse_json  # noqa: E402
from tagging.terms import TERM_RULE  # noqa: E402  技術術語保留英文,見 tagging/terms.py

VAULT = Path("/home/trx50/Documents/arthurwang_DB/AI Knowledge/論文筆記")
CJK = re.compile(r"[一-鿿]")

SYS = """你是科技編輯。請結合「英文標題」與「論文摘要」，為每篇論文寫一個「非領域專家也能一眼看懂這篇在做什麼」的台灣繁體中文標題（14–28 字）。

規則：
- **禁止逐字直譯抽象名詞**（例如把 Self-Programmed Execution 直譯成「自我編程執行」）；必須從摘要抓出「具體做法＋解決什麼問題」寫成白話動作句（例如：「讓 LLM Agent 自己寫程式並執行來拆解複雜任務」）
- 方法/系統專名與常見縮寫（如 BrainWorld、TSQAgent、LLM、Agent、RAG、KV Cache、fMRI）保留英文；有方法名時用「方法名：白話說清楚在做什麼」（全形冒號）
- 強制台灣用語（寫程式、Agent、影片、資訊、資料、雜訊、推論），禁止「代理、編程、視頻、信息、數據、語義」
- 精簡有力、不加引號與句號
輸入是 JSON 陣列 [{"i":編號,"t":英文標題,"a":摘要節錄}]，只輸出 JSON 物件 {"編號": "好懂中文標題", ...}。"""
SYS += TERM_RULE


def _note_title(note_path: str) -> str | None:
    f = VAULT / note_path.removeprefix("vault:")
    if not f.exists():
        return None
    m = re.search(r'^title:\s*"?(.+?)"?\s*$', f.read_text()[:2000], re.M)
    t = m.group(1).strip() if m else None
    return t if t and CJK.search(t) else None


def _chat(api: str, model: str, user: str) -> str:
    body = {"model": model, "temperature": 0.0, "max_tokens": 3000, "reasoning_effort": "none",
            "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": user}]}
    req = Request(f"{api}/chat/completions", data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=300) as r:
        return json.load(r)["choices"][0]["message"]["content"] or ""


def run(conf: str, limit: int | None, api: str, model: str, batch: int, redo: bool, workers: int) -> None:
    db = store.db()
    papers = list(db.papers.find({"conf": conf}, {"title": 1, "abstract": 1, "note_path": 1, "note_version": 1,
                                                  "title_zh": 1, "title_zh_src": 1}))
    # 1. 筆記標題
    n_note = 0
    for p in papers:
        if p.get("note_version") == "v2" and p.get("title_zh_src") != "note":
            t = _note_title(p.get("note_path") or "")
            if t:
                db.papers.update_one({"_id": p["_id"]}, {"$set": {"title_zh": t, "title_zh_src": "note"}})
                p["title_zh_src"] = "note"
                n_note += 1
    # 2. 機器翻譯
    todo = [p for p in papers if p.get("title_zh_src") != "note" and (redo or not p.get("title_zh"))]
    if limit:
        todo = todo[:limit]
    print(f"{conf}: {len(papers)} papers; from notes {n_note}; to translate {len(todo)}", flush=True)
    chunks = [todo[i:i + batch] for i in range(0, len(todo), batch)]
    done = [0]

    def work(ch: list[dict]) -> None:
        user = json.dumps([
            {"i": k, "t": p["title"], "a": (p.get("abstract") or "")[:450]}
            for k, p in enumerate(ch)
        ], ensure_ascii=False)
        for _ in range(2):
            try:
                j = parse_json(_chat(api, model, user))
                break
            except Exception as e:  # noqa: BLE001
                j, err = None, e
        if not isinstance(j, dict):
            print(f"  batch failed: {err}", flush=True)
            return
        for k, p in enumerate(ch):
            t = str(j.get(str(k)) or "").strip().strip('"「」。.')
            t = re.sub(r"\s*[:：]\s*", "：", t, count=1)
            for a, b in (("蒸馏", "蒸餾"), ("數據集", "資料集"), ("數據", "資料"),
                         ("視頻", "影片"), ("信息", "資訊"), ("語義", "語意"),
                         ("語言模型代理", "LLM Agent"), ("編程", "寫程式")):
                t = t.replace(a, b)
            if t and CJK.search(t) and len(t) < 200:
                db.papers.update_one({"_id": p["_id"]}, {"$set": {"title_zh": t, "title_zh_src": "mt"}})
                done[0] += 1
        if limit:
            for k, p in enumerate(ch):
                print(f"  {p['title'][:70]}\n    → {j.get(str(k))}")

    with ThreadPoolExecutor(workers) as ex:
        for n, _ in enumerate(ex.map(work, chunks), 1):
            if n % 10 == 0:
                print(f"  {n}/{len(chunks)} batches, {done[0]} titles", flush=True)
    print(f"TITLE_ZH_DONE translated {done[0]}/{len(todo)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", default="emnlp2026")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--api", default="http://10.8.22.92:1234/v1")
    ap.add_argument("--model", default="unsloth/qwen3.5-4b")
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    run(a.conf, a.limit, a.api, a.model, a.batch, a.redo, a.workers)
