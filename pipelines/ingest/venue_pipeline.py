"""通用頂會論文庫 pipeline(icml.cc 系 virtual site:neurips / iclr / icml)。

步驟(可獨立跑,均可 resume):
  --step abstracts : JSON 無 abstract 時從單篇虛擬頁抓(.abstract-text)
  --step classify  : 無官方 topic 的論文用本地 LLM 分到該會自己的頂層 taxonomy
  --step build     : 產出 <root>/<主題>/<oral|spotlight|poster>/<slug>.md + 總表 CSV

用法:
  python -m pipelines.ingest.venue_pipeline --conf neurips2025 --step build
  python -m pipelines.ingest.venue_pipeline --conf iclr2026 --step abstracts --workers 6
"""
from __future__ import annotations

import argparse
import csv
import html as htmllib
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

from pipelines.paper_dedupe import dedupe_rows

# NLP(ACL/EMNLP)與 AAAI 的專屬頂層 taxonomy(供 --step classify 使用)
_NLP_TAX = [
    "Large Language Models", "Machine Translation & Multilinguality",
    "Information Extraction & Retrieval", "Question Answering & Reasoning",
    "Dialogue & Interactive Systems", "Summarization & Generation",
    "Sentiment, Style & Discourse", "Semantics & Parsing",
    "Multimodal & Speech", "Efficiency, Distillation & Inference",
    "Interpretability & Analysis", "Ethics, Bias & Safety",
    "Resources & Evaluation", "Applications (Health, Legal, Finance)",
]
_AAAI_TAX = [
    "Machine Learning", "Natural Language Processing",
    "Computer Vision", "Knowledge Representation & Reasoning",
    "Search & Optimization", "Planning & Scheduling",
    "Multiagent Systems", "Reinforcement Learning",
    "Robotics", "Data Mining & Knowledge Graphs",
    "Human-AI Interaction", "Safety, Ethics & Trustworthy AI",
    "Speech & Audio", "Applications",
]

CONFS = {
    "neurips2025": {"site": "https://neurips.cc", "year": 2025,
                    "root": Path.home() / "Documents/NeurIPS2025"},
    "neurips2026": {"site": "https://neurips.cc", "year": 2026,
                    "root": Path.home() / "Documents/NeurIPS2026"},
    "iclr2026": {"site": "https://iclr.cc", "year": 2026,
                 "root": Path.home() / "Documents/ICLR2026"},
    "icml2026": {"site": "https://icml.cc", "year": 2026,
                 "root": Path.home() / "Documents/ICML2026"},
    # CVPR 官方 JSON 無 topic 欄 → 全部用 LLM 分到 CV 專屬 taxonomy
    "cvpr2026": {"site": "https://cvpr.thecvf.com", "year": 2026,
                 "root": Path.home() / "Documents/CVPR2026",
                 "taxonomy": [
                     "3D Vision", "Image & Video Generation",
                     "Multimodal & Vision-Language",
                     "Recognition, Detection & Segmentation",
                     "Video Understanding", "Low-level Vision & Image Processing",
                     "Embodied AI & Robotics", "Autonomous Driving",
                     "Human Pose, Face & Body", "Learning Methods & Optimization",
                     "Efficiency & Model Compression", "Datasets & Benchmarks",
                     "Medical & Scientific Imaging", "Safety, Privacy & Fairness",
                 ]},
    # --- NLP / AI 三會(raw JSON 由 fetch_nlp_ai.py 產出,格式已對齊)---
    # Anthology / OJS 皆無官方 topic → 全部走 --step classify 分到專屬 taxonomy
    "acl2025":   {"site": "https://aclanthology.org", "year": 2025,
                  "root": Path.home() / "Documents/ACL2025", "taxonomy": _NLP_TAX},
    "acl2026":   {"site": "https://aclanthology.org", "year": 2026,
                  "root": Path.home() / "Documents/ACL2026", "taxonomy": _NLP_TAX},
    "emnlp2025": {"site": "https://aclanthology.org", "year": 2025,
                  "root": Path.home() / "Documents/EMNLP2025", "taxonomy": _NLP_TAX},
    "emnlp2026": {"site": "https://aclanthology.org", "year": 2026,
                  "root": Path.home() / "Documents/EMNLP2026", "taxonomy": _NLP_TAX},
    "aaai2025":  {"site": "https://ojs.aaai.org", "year": 2025,
                  "root": Path.home() / "Documents/AAAI2025", "taxonomy": _AAAI_TAX},
    "aaai2026":  {"site": "https://ojs.aaai.org", "year": 2026,
                  "root": Path.home() / "Documents/AAAI2026", "taxonomy": _AAAI_TAX},
}

# Web 介面新增的會議(venues.json)
from pipelines.ingest import venue_registry  # noqa: E402
venue_registry.merge(CONFS, venue_registry.pipeline_confs())

UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")
_ABS_RE = re.compile(r'class="abstract-text[^"]*"[^>]*>(.*?)</div>', re.S)
_TAG_RE = re.compile(r"<[^>]+>")


def get(url: str, timeout: int = 30, retries: int = 3) -> str:
    last = None
    for i in range(retries):
        try:
            req = Request(url, headers={"User-Agent": UA})
            with urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"{url}: {last}")


def clean(fragment: str) -> str:
    return htmllib.unescape(_TAG_RE.sub(" ", fragment)).strip()


def slugify(s: str, maxlen: int = 80) -> str:
    s = re.sub(r"[^\w\s-]", "", s).strip()
    s = re.sub(r"[\s_]+", "-", s)
    return s[:maxlen].rstrip("-") or "untitled"


def safe_dir(s: str) -> str:
    return re.sub(r"[^\w\s&+-]", "", s).strip().replace(" ", "_") or "_Unclassified"


def load_main(cfg) -> list[dict]:
    return json.loads((cfg["root"] / "raw/orals-posters.json").read_text())["results"]


def jsonl_map(path: Path, key: str, val: str) -> dict:
    out = {}
    if path.exists():
        for line in path.open():
            try:
                r = json.loads(line)
                if r.get(val):
                    out[r[key]] = r[val]
            except json.JSONDecodeError:
                pass
    return out


def step_abstracts(cfg, workers: int) -> None:
    data = load_main(cfg)
    cache = cfg["root"] / "raw/abstracts.jsonl"
    done = set(jsonl_map(cache, "id", "id"))
    todo = [x for x in data
            if not (x.get("abstract") or "").strip() and x["id"] not in done]
    print(f"abstracts: {len(done)} cached, {len(todo)} to fetch")
    year = cfg["year"]

    def one(it):
        page = get(f"{cfg['site']}/virtual/{year}/poster/{it['id']}")
        m = _ABS_RE.search(page)
        return {"id": it["id"], "abstract": clean(m.group(1)) if m else ""}

    t0 = time.time()
    with cache.open("a") as fh, ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, x): x["id"] for x in todo}
        n = 0
        for fut in as_completed(futs):
            n += 1
            try:
                rec = fut.result()
            except Exception as e:  # noqa: BLE001
                rec = {"id": futs[fut], "abstract": "", "error": str(e)[:150]}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if n % 200 == 0 or n == len(todo):
                rate = n / max(time.time() - t0, 1)
                print(f"  {n}/{len(todo)} ({rate:.1f}/s ETA {(len(todo)-n)/max(rate,.01)/60:.0f}m)",
                      flush=True)


def step_classify(cfg, api: str, model: str, workers: int) -> None:
    data = load_main(cfg)
    taxonomy = sorted({(x.get("topic") or "").split("->")[0].strip()
                       for x in data} - {""}) or cfg.get("taxonomy", [])
    system = ("You are a paper classifier. Assign the paper to exactly ONE of these "
              "top-level categories:\n" + "\n".join(f"- {t}" for t in taxonomy) +
              "\nReply with ONLY the category name, nothing else.")
    abstracts = jsonl_map(cfg["root"] / "raw/abstracts.jsonl", "id", "abstract")
    out_path = cfg["root"] / "raw/llm_topics.jsonl"
    done = set(jsonl_map(out_path, "id", "id"))
    todo = [x for x in data
            if not (x.get("topic") or "").strip() and x["id"] not in done]
    print(f"classify: {len(todo)} papers, taxonomy={taxonomy}")

    def chat(title, abstract):
        body = json.dumps({"model": model, "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": f"Title: {title}\n\nAbstract: {abstract[:2000]}"},
        ], "temperature": 0.0, "max_tokens": 800,
            # 推理模型(qwen3.x)短答會被推理吃光 token → REASONING_EFFORT=none 關閉
            **({"reasoning_effort": os.environ["REASONING_EFFORT"]}
               if os.environ.get("REASONING_EFFORT") else {})}).encode()
        req = Request(f"{api}/chat/completions", data=body,
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=120) as r:
            text = (json.load(r)["choices"][0]["message"]["content"] or "").strip()
        hit = [t for t in taxonomy if t.lower() in text.lower()]
        return hit[-1] if hit else ""

    def one(it):
        ab = abstracts.get(it["id"]) or (it.get("abstract") or "")
        return {"id": it["id"], "topic": chat(str(it.get("name") or ""), ab)}

    t0 = time.time()
    with out_path.open("a") as fh, ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, x): x["id"] for x in todo}
        n = 0
        for fut in as_completed(futs):
            n += 1
            try:
                rec = fut.result()
            except Exception as e:  # noqa: BLE001
                rec = {"id": futs[fut], "topic": "", "error": str(e)[:150]}
            fh.write(json.dumps(rec) + "\n")
            if n % 50 == 0 or n == len(todo):
                rate = n / max(time.time() - t0, 1)
                print(f"  {n}/{len(todo)} ETA {(len(todo)-n)/max(rate,.01)/60:.0f}m", flush=True)


# ACL/EMNLP Anthology track id → 論文庫「形式」資料夾
_ANTH_TRACKS = {"long", "short", "main", "findings", "demo", "demos", "srw",
                "industry", "tutorials", "workshop"}


def label_of(item: dict) -> str:
    dec = str(item.get("decision", "")).lower()
    if str(item.get("eventtype")) == "Oral" or "oral" in dec:
        return "oral"
    if "spotlight" in dec:
        return "spotlight"
    if "highlight" in dec:  # CVPR
        return "highlight"
    et = str(item.get("event_type", "")).lower()
    if et in _ANTH_TRACKS:  # ACL/EMNLP:用 track 當形式(long/short/findings/...)
        return et
    if "findings" in et:  # CVPR 2026 Findings track
        return "findings"
    return "poster"


def openreview_of(item: dict) -> str:
    for m in item.get("eventmedia") or []:
        uri = str(m.get("uri") or "")
        if "openreview.net/forum" in uri:
            return uri
    return ""


def step_build(cfg, conf_name: str) -> None:
    data = load_main(cfg)
    root = cfg["root"]
    year = cfg["year"]
    abstracts = jsonl_map(root / "raw/abstracts.jsonl", "id", "abstract")
    llm_topic = jsonl_map(root / "raw/llm_topics.jsonl", "id", "topic")

    rows = []
    for it in data:
        eid = it["id"]
        title = str(it.get("name") or "").strip()
        topic = str(it.get("topic") or "").strip()
        src = "official"
        if not topic and eid in llm_topic:
            topic, src = llm_topic[eid], "llm"
        top = topic.split("->")[0].strip() if topic else "_Unclassified"
        sub = topic.split("->", 1)[1].strip() if "->" in topic else ""
        lab = label_of(it)
        orl = openreview_of(it)
        orid = orl.split("id=")[-1] if "id=" in orl else ""
        rows.append({
            "id": eid, "type": lab, "title": title,
            "authors": "; ".join(a.get("fullname", "") for a in it.get("authors") or []),
            "topic_top": top, "topic_sub": sub, "topic_source": src,
            "session": it.get("session") or "", "openreview": orl,
            "pdf_url": f"https://openreview.net/pdf?id={orid}" if orid else "",
            "virtualsite": f"{cfg['site']}/virtual/{year}/poster/{eid}",
            "abstract": (it.get("abstract") or "").strip() or abstracts.get(eid, ""),
        })

    # 官網會把同一篇 oral 同時列在 oral 與 poster 場次(不同 event id)→ 依標題+作者去重
    rows, dropped = dedupe_rows(rows)
    if dropped:
        print(f"merged {dropped} duplicate listings (same title & authors)")

    for r in rows:
        d = root / safe_dir(r["topic_top"]) / r["type"]
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{slugify(r['title'])}-{r['id']}.md").write_text(f"""---
id: {r['id']}
type: {r['type']}
topic: "{r['topic_top']}{'->' + r['topic_sub'] if r['topic_sub'] else ''}"
topic_source: {r['topic_source']}
session: "{r['session']}"
openreview: {r['openreview']}
pdf: {r['pdf_url']}
virtualsite: {r['virtualsite']}
---

# {r['title']}

**Authors:** {r['authors']}

## Abstract

{r['abstract'] or '(abstract pending)'}
""")

    out = root / f"{conf_name}_papers.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {out}")
    print("by type:", dict(Counter(r['type'] for r in rows)))
    print("by topic:", dict(Counter(r['topic_top'] for r in rows).most_common(12)))
    print("with abstract:", sum(1 for r in rows if r['abstract']), "/", len(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", required=True, choices=sorted(CONFS))
    ap.add_argument("--step", required=True, choices=["abstracts", "classify", "build"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--api", default="http://10.8.22.92:1234/v1")
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    args = ap.parse_args()
    cfg = CONFS[args.conf]
    if args.step == "abstracts":
        step_abstracts(cfg, args.workers)
    elif args.step == "classify":
        step_classify(cfg, args.api, args.model, min(args.workers, 3))
    else:
        step_build(cfg, args.conf)
