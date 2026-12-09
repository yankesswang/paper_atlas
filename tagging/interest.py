"""興趣輪廓:以 vault 中「手寫」的論文筆記為種子,為某會議的每篇論文打興趣分,挑出值得生成筆記的論文。

種子:AI Knowledge/論文筆記/<01..08>/*.md,排除 paper_notes_v2 產生的(frontmatter 有 paper_id)。
分數(各自轉成會內百分位後加權):
  knn    0.65:論文 emb(nomic,title+abstract)與手寫筆記 emb(nomic,title+sector+TL;DR)的 top-3 平均 cos
  tagsim 0.35:論文 kept 的 task/concept(① v3 抽取)與興趣 tag(手寫筆記 tags + sector)的相似度
              (每個論文 tag 取對興趣 tag 的最大 cos,再取前 2 名平均;qwen3-embedding)
  尚未抽 tag 的論文只用 knn。
輸出:tagging/reports/interest_<conf>.csv(含依據:最近的手寫筆記、命中的興趣 tag)+ interest_profile.md
"""
from __future__ import annotations

import csv
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import config, store
from . import llm
from .extract import version as extract_version

VAULT = Path.home() / "Documents/arthurwang_DB/AI Knowledge/論文筆記"
SEED_FOLDERS = ("01_", "02_", "03_", "04_", "05_", "06_", "07_", "08_")
PAPER_EMB_MODEL = "text-embedding-nomic-embed-text-v1.5"


def _embed_with(model: str, texts: list[str]) -> np.ndarray:
    saved = config.EMB_MODEL
    try:
        config.EMB_MODEL = model
        return llm.embed(texts)
    finally:
        config.EMB_MODEL = saved


def seed_notes() -> list[dict]:
    out = []
    for d in sorted(VAULT.iterdir()):
        if not d.is_dir() or not d.name.startswith(SEED_FOLDERS):
            continue
        for f in sorted(d.glob("*.md")):
            t = f.read_text(errors="ignore")
            fm = re.match(r"---\n(.*?)\n---\n", t, re.S)
            head = fm.group(1) if fm else ""
            if re.search(r"^paper_id:", head, re.M):     # paper_notes_v2 產生的,不是手寫
                continue
            title = (re.search(r"^title:\s*\"?(.+?)\"?\s*$", head, re.M) or [None, f.stem])[1]
            sector = (re.search(r"^sector:\s*\"?(.+?)\"?\s*$", head, re.M) or [None, ""])[1]
            tm = re.search(r"^tags:\n((?:\s*-\s*.*\n?)*)", head + "\n", re.M)
            tags = [x.strip()[1:].strip().strip("'\"") for x in tm.group(1).splitlines()
                    if x.strip().startswith("-")] if tm else []
            body = t[fm.end():] if fm else t
            tl = re.search(r"##\s*TL;DR\s*\n(.*?)(?=\n#)", body, re.S)
            summary = (tl.group(1) if tl else body)[:1500]
            out.append({"path": f, "folder": d.name, "title": title, "sector": sector, "tags": tags,
                        "text": f"{title}\n{sector}\n{summary}"})
    return out


def interest_tags(notes: list[dict]) -> Counter:
    c: Counter = Counter()
    for n in notes:
        for t in n["tags"]:
            c[t.replace("-", " ").strip()] += 1
        for s in re.split(r"[/／、,]", n["sector"]):
            if s.strip():
                c[s.strip()] += 1
    return c


def _pct(x: np.ndarray) -> np.ndarray:
    order = x.argsort().argsort()
    return order / max(len(x) - 1, 1)


def score(conf: str, types: list[str] | None = None) -> Path:
    t0 = time.time()
    notes = seed_notes()
    itags = interest_tags(notes)
    itag_list = [t for t, _ in itags.most_common()]
    print(f"seed notes: {len(notes)}; interest tags: {len(itag_list)}", flush=True)

    q: dict = {"conf": conf}
    if types:
        q["type"] = {"$in": types}
    papers = list(store.db().papers.find(q, {"title": 1, "type": 1, "emb": 1, "note_path": 1}))
    P = np.vstack([np.frombuffer(bytes(p["emb"]), dtype=np.float32) for p in papers])
    P /= np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-9)
    N = _embed_with(PAPER_EMB_MODEL, [n["text"] for n in notes])
    S = P @ N.T
    top3 = np.sort(S, axis=1)[:, -3:]
    knn = top3.mean(axis=1)
    nearest = S.argmax(axis=1)

    # tag 相似度(只對已有 ① 抽取結果的論文)
    cands: dict[str, dict] = {}
    for d in store.db().tag_candidates.find(   # 精簡版先、完整版後 → 兩者都有時完整版覆蓋
            {"conf": conf, "extractor_version": {"$in": [extract_version("lean"), extract_version("full")]}}).sort("extractor_version", -1):
        cands[d["paper_id"]] = d
    I = llm.embed(itag_list) if itag_list else np.zeros((0, 1))
    ptags: dict[str, list[str]] = {}
    for p in papers:
        d = cands.get(p["_id"])
        if d:
            ptags[p["_id"]] = [f"{c['surface_name']} / {c['english_name']}" for c in d["concepts"]
                               if c.get("kept") and c["type"] in ("task", "concept")]
    flat = [(pid, t) for pid, ts in ptags.items() for t in ts]
    V = llm.embed([t for _, t in flat]) if flat else np.zeros((0, 1))
    tag_sim: dict[str, float] = {}
    matched: dict[str, list[str]] = {}
    if len(V):
        TS = V @ I.T
        by: dict[str, list[int]] = {}
        for k, (pid, _) in enumerate(flat):
            by.setdefault(pid, []).append(k)
        for pid, ks in by.items():
            best = sorted((float(TS[k].max()) for k in ks), reverse=True)
            tag_sim[pid] = float(np.mean(best[:2]))
            hits = {itag_list[int(j)] for k in ks for j in np.where(TS[k] >= 0.75)[0]}
            matched[pid] = sorted(hits, key=lambda t: -itags[t])[:5]

    pk = _pct(knn)
    ts_arr = np.array([tag_sim.get(p["_id"], np.nan) for p in papers])
    has = ~np.isnan(ts_arr)
    pt = np.zeros(len(papers))
    if has.any():
        pt[has] = _pct(ts_arr[has])
    final = np.where(has, 0.65 * pk + 0.35 * pt, pk)

    out_dir = config.HERE / "reports"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"interest_{conf}.csv"
    rows = []
    for i in np.argsort(-final):
        p = papers[i]
        n = notes[nearest[i]]
        rows.append({"rank": len(rows) + 1, "paper_id": p["_id"], "type": p.get("type"), "title": p["title"],
                     "score": round(float(final[i]), 4), "knn": round(float(knn[i]), 4),
                     "tagsim": round(tag_sim[p["_id"]], 4) if p["_id"] in tag_sim else "",
                     "nearest_note": n["title"], "nearest_folder": n["folder"],
                     "matched_interest_tags": "|".join(matched.get(p["_id"], [])),
                     "paper_tags": "|".join(t.split(" / ")[0] for t in ptags.get(p["_id"], [])),
                     "has_note": bool(p.get("note_path"))})
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    folders = Counter(n["folder"] for n in notes)
    prof = ["# 興趣輪廓(由手寫筆記推得)", "", f"- 種子筆記 {len(notes)} 篇;{conf} 論文 {len(papers)} 篇,"
            f"其中 {int(has.sum())} 篇已有 tag", "", "## 資料夾分佈", "",
            *[f"- {k}:{v}" for k, v in folders.most_common()], "", "## 興趣 tag(前 40)", "",
            ", ".join(f"{t}({c})" for t, c in itags.most_common(40))]
    (out_dir / "interest_profile.md").write_text("\n".join(prof) + "\n")
    print(f"-> {out} ({time.time() - t0:.0f}s)")
    return out
