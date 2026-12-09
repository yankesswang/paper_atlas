"""把 raw/ 的抓取結果組織成分類資料庫:

  ICML2026/
    icml2026_papers.csv          # 總表(主會 6796 + workshop 44)
    <主題>/<oral|spotlight|poster>/<slug>.md   # 每篇一個 md(metadata+abstract+連結)
    Workshops/<slug>.md
    _Unclassified/...            # 無官方 topic 的論文(待 LLM 補分類)

label 規則:eventtype=Oral → oral;decision 含 spotlight → spotlight;其餘 poster。
PDF 連結:OpenReview forum id → https://openreview.net/pdf?id=<id>(下載用 download_pdfs.py)。
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "raw"


def slugify(s: str, maxlen: int = 80) -> str:
    s = re.sub(r"[^\w\s-]", "", s, flags=re.UNICODE).strip()
    s = re.sub(r"[\s_]+", "-", s)
    return s[:maxlen].rstrip("-") or "untitled"


def safe_dir(s: str) -> str:
    return re.sub(r"[^\w\s&+-]", "", s).strip().replace(" ", "_") or "_Unclassified"


def openreview_of(item: dict) -> str:
    for m in item.get("eventmedia") or []:
        uri = str(m.get("uri") or "")
        if "openreview.net/forum" in uri:
            return uri
    return ""


def label_of(item: dict) -> str:
    if str(item.get("eventtype")) == "Oral":
        return "oral"
    if "spotlight" in str(item.get("decision", "")).lower():
        return "spotlight"
    return "poster"


def main() -> None:
    data = json.loads((RAW / "icml-2026-orals-posters.json").read_text())["results"]
    abstracts: dict[int, str] = {}
    ap = RAW / "abstracts.jsonl"
    if ap.exists():
        for line in ap.open():
            try:
                r = json.loads(line)
                if r.get("abstract"):
                    abstracts[r["id"]] = r["abstract"]
            except json.JSONDecodeError:
                pass
    # LLM 補分類結果(classify_missing.py 產出,可無)
    llm_topic: dict[int, str] = {}
    lp = RAW / "llm_topics.jsonl"
    if lp.exists():
        for line in lp.open():
            try:
                r = json.loads(line)
                if r.get("topic"):
                    llm_topic[r["id"]] = r["topic"]
            except json.JSONDecodeError:
                pass

    rows = []
    n_md = 0
    for it in data:
        eid = it["id"]
        title = str(it.get("name") or "").strip()
        authors = "; ".join(a.get("fullname", "") for a in it.get("authors") or [])
        topic = str(it.get("topic") or "").strip()
        src = "official"
        if not topic and eid in llm_topic:
            topic, src = llm_topic[eid], "llm"
        top = topic.split("->")[0].strip() if topic else "_Unclassified"
        sub = topic.split("->", 1)[1].strip() if "->" in topic else ""
        lab = label_of(it)
        orl = openreview_of(it)
        orid = orl.split("id=")[-1] if "id=" in orl else ""
        pdf = f"https://openreview.net/pdf?id={orid}" if orid else ""
        abs_ = abstracts.get(eid, "")
        vurl = f"https://icml.cc/virtual/2026/poster/{eid}"

        rows.append({
            "id": eid, "type": lab, "title": title, "authors": authors,
            "topic_top": top, "topic_sub": sub, "topic_source": src,
            "session": it.get("session") or "", "openreview": orl, "pdf_url": pdf,
            "virtualsite": vurl, "abstract": abs_,
        })

        d = ROOT / safe_dir(top) / lab
        d.mkdir(parents=True, exist_ok=True)
        md = d / f"{slugify(title)}-{eid}.md"
        md.write_text(f"""---
id: {eid}
type: {lab}
topic: "{topic}"
topic_source: {src}
session: "{it.get('session') or ''}"
openreview: {orl}
pdf: {pdf}
virtualsite: {vurl}
---

# {title}

**Authors:** {authors}

## Abstract

{abs_ or '(abstract pending)'}
""")
        n_md += 1

    # workshops
    wsj = RAW / "workshops.json"
    if wsj.exists():
        wdir = ROOT / "Workshops"
        wdir.mkdir(exist_ok=True)
        for w in json.loads(wsj.read_text()):
            rows.append({
                "id": w["id"], "type": "workshop", "title": w["title"], "authors": "",
                "topic_top": "Workshops", "topic_sub": "", "topic_source": "official",
                "session": "", "openreview": next((l for l in w.get("links", []) if "openreview" in l), ""),
                "pdf_url": "", "virtualsite": w["virtualsite_url"],
                "abstract": w.get("description", ""),
            })
            (wdir / f"{slugify(w['title'])}-{w['id']}.md").write_text(f"""---
id: {w['id']}
type: workshop
virtualsite: {w['virtualsite_url']}
links: {json.dumps(w.get('links', []))}
---

# {w['title']}

{w.get('description', '')}
""")

    out = ROOT / "icml2026_papers.csv"
    with out.open("w", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wcsv.writeheader()
        wcsv.writerows(rows)

    from collections import Counter
    print(f"{len(rows)} rows -> {out}  ({n_md} paper md files)")
    print("by type:", dict(Counter(r['type'] for r in rows)))
    print("by topic_top:", dict(Counter(r['topic_top'] for r in rows).most_common(12)))
    n_abs = sum(1 for r in rows if r['abstract'])
    print(f"with abstract: {n_abs}/{len(rows)}")


if __name__ == "__main__":
    main()
