"""論文 Key Insight 結構化抽取(給後續研究用的洞見資料庫)。

每篇一筆 JSON:{insight 核心洞見一句(反直覺優先)/ mechanism 為何成立 /
evidence 關鍵數字 / applicable 可遷移場景}。

來源分級:有深度筆記 → 用筆記的 TL;DR+主要發現(品質高);否則用 abstract。
輸出:<conf_root>/raw/insights.jsonl(resumable);之後 rag/build_index.py 會併入索引。

用法:
  python -m pipelines.ingest.extract_insights --conf cvpr2026 --scope noted     # 只跑有筆記的
  python -m pipelines.ingest.extract_insights --conf icml2026 --scope llm       # LLM 相關全跑
  python -m pipelines.ingest.extract_insights --conf icml2026 --scope all
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

CONFS = {
    "icml2026": Path.home() / "Documents/ICML2026/icml2026_papers.csv",
    "neurips2025": Path.home() / "Documents/NeurIPS2025/neurips2025_papers.csv",
    "iclr2026": Path.home() / "Documents/ICLR2026/iclr2026_papers.csv",
    "cvpr2026": Path.home() / "Documents/CVPR2026/cvpr2026_papers.csv",
}

# Web 介面新增的會議(venues.json)
from pipelines.ingest import venue_registry  # noqa: E402
venue_registry.merge(CONFS, venue_registry.csv_paths())
from pipelines.paths import CONFERENCE_NOTES as NOTES_ROOT
from tagging.terms import TERM_RULE  # noqa: E402  技術術語保留英文,見 tagging/terms.py

SYS = """你是研究洞見萃取器。讀論文素材,輸出一個 JSON(繁體中文):
{"insight": "一句話核心洞見——這篇論文『發現/證明了什麼別人不知道的事』,反直覺的優先;不是方法摘要",
 "method": "方法摘要一句——這篇論文『怎麼做』(核心技術路線,具體到機制名/流程)",
 "mechanism": "洞見為什麼成立(一句,機制層面)",
 "evidence": "最有力的關鍵數字佐證(沒有就空字串)",
 "applicable": "這個洞見可以遷移到什麼研究/工程場景(一句,具體)"}
只輸出 JSON。素材裡沒有的數字不得編造。"""
SYS += TERM_RULE


def slugify(s: str, maxlen: int = 80) -> str:
    s = re.sub(r"[\s_]+", "-", re.sub(r"[^\w\s-]", "", s)).strip()
    return s[:maxlen].rstrip("-")


def note_material(title: str) -> str | None:
    hits = list(NOTES_ROOT.rglob(f"{slugify(title)}.md"))
    if not hits:
        return None
    t = hits[0].read_text()
    tl = re.search(r"## TL;DR\n(.*?)(?=\n# )", t, re.S)
    find = re.search(r"# 五、主要發現\n(.*?)(?=\n# )", t, re.S)
    parts = [x.group(1).strip() for x in (tl, find) if x]
    return "\n\n".join(parts)[:4000] if parts else None


def chat(api: str, model: str, user: str) -> dict:
    # gpt-oss 是 reasoning model:tokens 先被思考消耗,太低會 finish=length 空輸出
    body = json.dumps({"model": model, "temperature": 0.0, "max_tokens": 2800,
                       "messages": [{"role": "system", "content": SYS},
                                    {"role": "user", "content": user}]}).encode()
    req = Request(f"{api}/chat/completions", data=body,
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=180) as r:
        text = (json.load(r)["choices"][0]["message"]["content"] or "").strip()
    m = re.search(r"\{.*\}", text, re.S)
    d = json.loads(m.group(0)) if m else {}
    return {k: str(d.get(k, ""))[:400] for k in
            ("insight", "method", "mechanism", "evidence", "applicable")}


def resolve_model(api: str, want: str) -> str:
    try:
        with urlopen(Request(f"{api}/models"), timeout=10) as r:
            ids = [m["id"] for m in json.load(r).get("data", [])]
        tail = want.split("/")[-1]
        return next((i for i in ids if i == want), None) or \
               next((i for i in ids if i.split("/")[-1] == tail), want)
    except Exception:  # noqa: BLE001
        return want


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", required=True, choices=sorted(CONFS))
    ap.add_argument("--scope", default="noted", choices=["noted", "llm", "all"])
    ap.add_argument("--apis", default="http://10.8.22.92:1234/v1,http://10.8.22.76:1234/v1")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    apis = [a.strip() for a in args.apis.split(",") if a.strip()]
    model_by_api = {a: resolve_model(a, args.model) for a in apis}
    print("endpoints:", model_by_api, flush=True)

    csvp = CONFS[args.conf]
    out_p = csvp.parent / "raw/insights.jsonl"
    out_p.parent.mkdir(exist_ok=True)
    done = set()
    if out_p.exists():
        for line in out_p.open():
            try:
                done.add(str(json.loads(line)["id"]))
            except json.JSONDecodeError:
                pass

    rows = list(csv.DictReader(csvp.open()))
    jobs = []
    for r in rows:
        if str(r["id"]) in done:
            continue
        mat = note_material(r["title"])
        if args.scope == "noted" and not mat:
            continue
        if args.scope == "llm" and r.get("llm_related") != "yes" and not mat:
            continue
        src = "note" if mat else "abstract"
        if not mat:
            mat = (r.get("abstract") or "").strip()
            if len(mat) < 200:
                continue
        jobs.append((r, mat, src))
        if args.limit and len(jobs) >= args.limit:
            break
    print(f"{args.conf}/{args.scope}: {len(jobs)} to extract ({len(done)} cached)", flush=True)

    lock = threading.Lock()
    t0 = time.time()

    def one(k, r, mat, src):
        last = {}
        for attempt in range(3):  # 端點偶發 500/空輸出 → 換端點重試
            api = apis[(k + attempt) % len(apis)]
            try:
                d = chat(api, model_by_api[api], f"標題:{r['title']}\n\n素材({src}):\n{mat}")
                if d.get("insight"):
                    return {"id": str(r["id"]), "source": src, **d}
                last = d
            except Exception:  # noqa: BLE001
                time.sleep(2)
        return {"id": str(r["id"]), "source": src, **{k2: last.get(k2, "") for k2 in
                ("insight", "method", "mechanism", "evidence", "applicable")}}

    n = ok = 0
    with out_p.open("a") as fh, ThreadPoolExecutor(max_workers=args.workers * len(apis)) as ex:
        futs = {ex.submit(one, k, r, mat, src): r for k, (r, mat, src) in enumerate(jobs)}
        for fut in as_completed(futs):
            n += 1
            try:
                rec = fut.result()
                if rec.get("insight"):
                    ok += 1
                with lock:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except Exception as e:  # noqa: BLE001
                print(f"  !! {futs[fut]['title'][:40]}: {str(e)[:80]}", flush=True)
            if n % 50 == 0 or n == len(jobs):
                rate = n / max(time.time() - t0, 1)
                print(f"  {n}/{len(jobs)} ok={ok} ({rate*60:.0f}/min "
                      f"ETA {(len(jobs)-n)/max(rate,.01)/60:.0f}m)", flush=True)
    print(f"done: {ok}/{n} insights -> {out_p}")


if __name__ == "__main__":
    main()
