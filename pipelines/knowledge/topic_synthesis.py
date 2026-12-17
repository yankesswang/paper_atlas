"""主題整合(全會議版):把某會議所有有筆記的論文分成主題,每個主題寫一篇跨論文整合筆記。

和 tagging/knowledge.py 的 topics 差在規模:那邊是一次 LLM 呼叫把 v2 筆記分組(上限約百篇),
這裡用論文 embedding 做 KMeans 分群(數千篇也行),LLM 只負責「命名」與「寫整合」。

流程:
  1. 取 papers(_id 以 <conf>: 開頭、有 note_path、有 emb)→ 單位向量 KMeans
     過大群(>MAX)再細分、過小群(<MIN)併入最近質心
  2. 每群:LLM 看標題 → 主題名 + 一句話(為何成組)
  3. 每群:每篇筆記摘要([[連結]] + TL;DR 前段)+ 群內已驗證關係 → TOPIC_SYS 寫整合
  4. 寫 notes/00_主題整合/<CONF>/<主題>.md 與 topics collection(scope=<conf>)

續跑:分群與命名存在 cache/topics_<conf>_plan.json;已寫入 DB 的易讀版主題自動跳過。
--replan 重新分群(會清掉這個 scope 的舊主題)。

用法:
  python -m pipelines.knowledge.topic_synthesis --conf emnlp2026 [--k 55] [--workers 2] [--limit 3]

已寫入但不是易讀版(style != "read")的主題會被重寫;大主題分組與總覽見 topic_hierarchy.py。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx
import numpy as np
from sklearn.cluster import KMeans

from pipelines.paths import NOTES_DIR, ROOT
from rag.db import get_db
from tagging.knowledge import escape_table_links, _note_summary, _short
from tagging.llm import chat, chat_obj
from tagging.terms import TERM_RULE  # noqa: E402  技術術語保留英文,見 tagging/terms.py

VAULT_DIR = Path(os.environ.get("PAPER_VAULT_NOTES_DIR",
                                str(Path.home() / "Documents/arthurwang_DB/AI Knowledge/論文筆記")))
TOPIC_ROOT = "00_主題整合"
MIN_SIZE, MAX_SIZE = 6, 45

NAME_SYS = """你是研究主題策展人。給你同一群論文的高頻關鍵字與標題(已用語意相似度、關鍵字與論文關係圖分在一起),替這群論文取一個研究主題名。
- 主題名用繁體中文 6–18 字,具體到讀者一看就知道在比較什麼(如「KV Cache 壓縮與淘汰策略」,不要「LLM 效率」)
- why:一句話說明這群論文共同在處理什麼問題
- keywords:3–6 個代表這個主題的核心關鍵字（英文專詞或繁中術語，如 "KV Cache", "Speculative Decoding", "GRPO"）
- 若群內明顯混了少數離題論文,依多數論文命名即可
只輸出 JSON:{"name":"...","why":"...","keywords":["..."]}"""
NAME_SYS += TERM_RULE


# 子主題整合(易讀版):不用寬表格,論文依「方法路線」分組,每篇一行。
# 前端會解析「## 方法路線」底下的 ### 路線 → 把論文筆記卡片依路線分組。
TOPIC_SYS = """你是資深研究員,為一個研究子主題寫「整合筆記」(繁體中文、Obsidian markdown),讀者要能 3 分鐘看懂全貌。
素材:每篇論文的筆記摘要([[連結]] + TL;DR),以及論文之間已驗證的關係。
寫作規則:
- 不要用表格。用短段落與條列,每個條列最多兩句。
- 具體:帶方法名、數字、條件;不得編造素材外的事實。
- 提到論文一律用提供的 [[連結]] 原樣(含 | 後的顯示名)。
- 不要輸出 frontmatter,不要輸出 # 一級標題。
依序輸出以下章節(## 標題):
## 一句話
這個子主題在解決什麼核心問題、目前走到哪(2 句內)。
## 核心問題
2–3 個條列:這群論文共同面對的問題與前提。
## 方法路線
把所有論文分成 2–5 條路線。每條路線用「### 路線名」(路線名 4–14 字),先用 1–2 句說明這條路線的思路與代價,再逐篇列出屬於它的論文:
- [[連結]]:一句話說它做了什麼(帶關鍵數字)
每篇論文都要出現,且只出現在一條路線。
## 主要發現
3–5 個條列:多篇一致的結論,句尾標出依據的 [[連結]]。
## 分歧與取捨
2–4 個條列:看似矛盾的結果,說明是條件/指標不同還是真的衝突。
## 合看才得到的洞見
3 個條列,每點都要是單看任一篇得不到的結論,句尾標出依據的 [[連結]]。
## 尚未解決
3 個條列,具體到可以當研究題目。
## 從哪讀起
3–5 篇,依序列出 [[連結]] 並各附一句理由。"""
TOPIC_SYS += TERM_RULE
STYLE = "read"  # topics.style;不是這個值的主題(舊版寬表格)會被重寫


def tldr(path: Path) -> str:
    """論文筆記的 TL;DR 區塊(主題頁的「論文筆記」卡片用);相容舊版 ## TL;DR 與新版 ## 30 秒看懂這篇論文。"""
    t = path.read_text()
    m = re.search(r"^## (?:TL;DR|30 秒看懂這篇論文)[^\n]*\n(.*?)(?=^#{1,2} |\Z)", t, re.S | re.M)
    s = m.group(1) if m else _note_summary(path, 500)
    s = re.sub(r"!\[\[[^\]]+\]\]", "", s)
    return re.sub(r"\n{3,}", "\n\n", s).strip()[:1800]


def _sec(t: str, start: str, end: str) -> str:
    m = re.search(start + r"[^\n]*\n(.*?)(?=" + end + r"|\Z)", t, re.S | re.M)
    return m.group(1).strip() if m else ""


def _clean(s: str) -> str:
    """去掉圖片、圖說、圖片白話框、callout 標記;保留正文。"""
    s = re.sub(r"!\[\[[^\]]+\]\]", "", s)
    s = re.sub(r"^\*Figure[^\n]*\n?", "", s, flags=re.M)
    s = re.sub(r"^>\s*\[![^\]]*\][^\n]*\n?", "", s, flags=re.M)      # callout 標題列
    s = re.sub(r"^> \*{0,2}(白話解釋|重點)\*{0,2}[:：][\s\S]*?(?=\n[^>]|\Z)", "", s, flags=re.M)  # 圖片說明框
    s = re.sub(r"^>\s?", "", s, flags=re.M)
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def _items(s: str, n: int, cut: int) -> list[str]:
    out = []
    for ln in _clean(s).split("\n"):
        m = re.match(r"\s*(?:[-*]|\d+\.)\s+(.*)", ln)
        if m and m.group(1).strip():
            x = m.group(1).strip()
            out.append(x if len(x) <= cut else x[:cut].rstrip() + "…")
        if len(out) >= n:
            break
    return out


def _items_or_paras(s: str, n: int, cut: int) -> list[str]:
    """Extract bullet items; if the section is prose (no bullets), extract non-table paragraphs."""
    items = _items(s, n, cut)
    if items:
        return items
    out: list[str] = []
    for p in _clean(s).split("\n\n"):
        p = " ".join(ln.strip() for ln in p.splitlines() if ln.strip() and not ln.lstrip().startswith(("|", "```", "#")))
        if len(p) >= 12:
            out.append(p if len(p) <= cut else p[:cut].rstrip() + "…")
        if len(out) >= n:
            break
    return out


def digest(path: Path) -> dict:
    """論文筆記 → 精讀摘要(主題頁「逐篇精讀」用,不呼叫 LLM):
    problem 研究缺口、idea 核心概念(白話/類比)、findings 主要發現(舊直覺→論文發現)、limits 侷限。
    同時相容舊版(# 五、發現 / # 七、侷限)與新版(# 三、實驗證明 / # 四、限制風險,段落型 # 一、痛點)。"""
    t = path.read_text()
    idea = _clean(_sec(t, r"^## 2\.1", r"^## 2\.2|^# 三、"))
    paras = [p for p in idea.split("\n\n") if p.strip() and not p.lstrip().startswith(("|", "```"))]
    idea = ""
    for p in paras:  # 前幾段,約 700 字
        if len(idea) + len(p) > 750 and idea:
            break
        idea += ("\n\n" if idea else "") + p.strip()

    # 新版筆記把實驗發現放在 # 三、實驗證明了什麼...,舊版在 # 五、
    find_sec = _sec(t, r"^# 三、[^\n]*(?:實驗|發現|證明)", r"^# 四、") or _sec(t, r"^# 五、", r"^# 六、")
    findings = []
    for blk in re.split(r"^## ", find_sec, flags=re.M)[1:]:
        head, _, body = blk.partition("\n")
        body = _clean(body)
        before = re.search(r"\*\*舊直覺\*\*\s*[:：]\s*(.+)", body)
        after = re.search(r"\*\*論文發現\*\*\s*[:：]\s*(.+)", body)
        text = after.group(1) if after else " ".join(_items_or_paras(body, 2, 300)) or body[:300]
        findings.append({"t": re.sub(r"^\d+(\.\d+)*\s*", "", head.strip()),
                         "before": before.group(1).strip()[:200] if before else "", "after": text.strip()[:420]})

    # 新版限制在 # 四、限制/風險,舊版在 # 七、
    limit_sec = _sec(t, r"^# 四、[^\n]*(?:限制|侷限|風險|注意)", r"^# 五、") or _sec(t, r"^# 七、", r"^# 八、")
    return {"problem": _items_or_paras(_sec(t, r"^# 一、", r"^# 二、"), 3, 260), "idea": idea,
            "findings": findings[:4], "limits": _items_or_paras(limit_sec, 3, 220)}


def _norm(s: str) -> str:
    return re.sub(r"[\W_]+", "", s.lower())


def fix_links(md: str, papers: list[dict]) -> str:
    """模型有時只寫 [[顯示名]] 或 [[英文標題前段]],不是 [[stem|顯示名]] → 對回正確的筆記 stem。
    papers: [{stem, title}]。對不到的連結原樣保留。"""
    stems = {p["stem"] for p in papers}
    keys = [(_norm(p["title"]), p) for p in papers]

    def find(x: str) -> dict | None:
        k = _norm(x)
        if len(k) < 6:
            return None
        for full, p in keys:
            if k == full or k == _norm(p["stem"]) or k == _norm(_short(p["title"])) or (len(k) >= 16 and full.startswith(k)):
                return p
        return None

    def sub(m: re.Match) -> str:
        target, sep, disp = m.group(1).strip(), m.group(2) or "", m.group(3) or ""
        if target in stems:
            return m.group(0)
        p = find(target) or (find(disp) if disp else None)
        if not p:
            return m.group(0)
        return f"[[{p['stem']}{sep or '|'}{disp or _short(p['title'])}]]"

    # [[target]]、[[target|disp]]、表格內的 [[target\|disp]]
    return re.sub(r"\[\[([^\]|\\]+)(\\?\|)?([^\]]*)\]\]", sub, md)


def resolve(note_path: str) -> Path | None:
    p = (VAULT_DIR / note_path[len("vault:"):]) if note_path.startswith("vault:") else (NOTES_DIR / note_path)
    return p if p.exists() else None


GENERIC_KEYWORDS = frozenset({
    "論文筆記", "主題整合", "ai", "llm", "llms", "large language models", "large language model",
    "nlp", "deep learning", "machine learning", "artificial intelligence", "computer vision",
    "neural networks", "neural network", "foundation models", "foundation model",
})
OUTLIER_MIN_COS = 0.82
HYBRID_KNN_K = 15
HYBRID_KNN_MIN_COS = 0.80


def _norm_kw(kw: str) -> str:
    return re.sub(r"[\s_\-]+", " ", kw.strip()).lower()


def extract_note_keywords(path: Path, tech_tags: list[str] | None = None) -> list[str]:
    """Extract discriminative keywords from note YAML frontmatter `tags:` + MongoDB `tech_tags`."""
    raw: list[str] = []
    if isinstance(tech_tags, list):
        raw.extend(str(x).strip() for x in tech_tags if str(x).strip())
    try:
        head = path.read_text(encoding="utf-8", errors="ignore")[:1800]
    except OSError:
        head = ""
    fm = re.match(r"^---\n(.*?)\n---\n", head, re.S)
    if fm:
        block = fm.group(1)
        # Inline tags: [a, b]
        m_inline = re.search(r"^(?:tags|keywords)\s*:\s*\[([^\]]*)\]", block, re.M)
        if m_inline:
            for item in m_inline.group(1).split(","):
                item = item.strip().strip("'\"").strip()
                if item:
                    raw.append(item)
        # Block list tags:\n  - a\n  - b
        m_block = re.search(r"^(?:tags|keywords)\s*:\s*\n((?:[ \t]+-[ \t]+[^\n]+\n?)+)", block, re.M)
        if m_block:
            for ln in m_block.group(1).splitlines():
                m_it = re.match(r"^[ \t]+-[ \t]+(.+)$", ln)
                if m_it:
                    item = m_it.group(1).strip().strip("'\"").strip()
                    if item:
                        raw.append(item)
    out: list[str] = []
    seen: set[str] = set()
    for kw in raw:
        nk = _norm_kw(kw)
        if not nk or len(nk) < 2 or nk in GENERIC_KEYWORDS or nk in seen:
            continue
        seen.add(nk)
        out.append(kw.replace("-", " ") if kw.isascii() and "-" in kw and " " not in kw else kw)
    return out[:12]


def top_cluster_keywords(ps: list[str], N: dict[str, dict], limit: int = 10) -> list[str]:
    """Top discriminative keywords in a cluster, ranked by paper frequency."""
    counts: Counter[str] = Counter()
    display: dict[str, str] = {}
    for p in ps:
        for kw in (N.get(p) or {}).get("keywords") or []:
            nk = _norm_kw(kw)
            if not nk:
                continue
            counts[nk] += 1
            display.setdefault(nk, kw)
    return [display[nk] for nk, _ in counts.most_common(limit)]


def load(db, conf: str) -> dict[str, dict]:
    """Load noted papers with embeddings. Supports single conf, comma-separated confs, or 'all'."""
    query: dict = {"note_path": {"$nin": [None, ""]}, "emb": {"$exists": True}}
    if conf != "all":
        confs = [c.strip() for c in conf.split(",") if c.strip()]
        if len(confs) == 1:
            query["_id"] = {"$regex": f"^{re.escape(confs[0])}:"}
        elif confs:
            query["_id"] = {"$regex": "^(?:" + "|".join(re.escape(c) for c in confs) + "):"}
    out = {}
    for p in db.papers.find(query, {"title": 1, "note_path": 1, "emb": 1, "tech_tags": 1}):
        path = resolve(p["note_path"])
        if path is None:
            continue
        v = np.frombuffer(bytes(p["emb"]), dtype=np.float32)
        out[p["_id"]] = {
            "title": p["title"],
            "path": path,
            "stem": path.stem,
            "v": v / max(float(np.linalg.norm(v)), 1e-9),
            "keywords": extract_note_keywords(path, p.get("tech_tags")),
        }
    return out


def link(n: dict) -> str:
    return f"[[{n['stem']}|{_short(n['title'])}]]"


def cluster(N: dict[str, dict], k: int) -> list[list[str]]:
    ids = sorted(N)
    X = np.stack([N[i]["v"] for i in ids])
    lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
    groups = [[ids[j] for j in np.where(lab == c)[0]] for c in range(k)]
    out: list[list[str]] = []
    while groups:
        g = groups.pop()
        if len(g) <= MAX_SIZE:
            out.append(g)
            continue
        sub = KMeans(n_clusters=math.ceil(len(g) / 30), n_init=10, random_state=0).fit_predict(
            np.stack([N[i]["v"] for i in g]))
        groups += [[g[j] for j in np.where(sub == c)[0]] for c in set(sub)]
    out.sort(key=len, reverse=True)
    big = [g for g in out if len(g) >= MIN_SIZE]
    cents = [np.mean([N[i]["v"] for i in g], axis=0) for g in big]
    for g in (g for g in out if len(g) < MIN_SIZE):
        for i in g:
            big[int(np.argmax([N[i]["v"] @ c for c in cents]))].append(i)
    return sorted(big, key=len, reverse=True)


def cluster_hybrid(
    N: dict[str, dict],
    edges: list[dict] | None = None,
    *,
    outlier_min_cos: float = OUTLIER_MIN_COS,
    resolution: float = 1.6,
) -> tuple[list[list[str]], list[str]]:
    """Hybrid community clustering combining embeddings + keywords + verified paper_edges, with outlier filtering."""
    ids = sorted(N)
    if len(ids) < MIN_SIZE:
        return ([ids] if ids else []), []

    idx_of = {pid: i for i, pid in enumerate(ids)}
    X = np.stack([N[i]["v"] for i in ids])
    kw_sets = [{_norm_kw(k) for k in (N[i].get("keywords") or [])} for i in ids]

    # Build sparse weighted graph: top-K cosine neighbors + keyword Jaccard boost
    G = nx.Graph()
    G.add_nodes_from(range(len(ids)))
    # Chunked matmul so 7k+ papers stay fast and memory-light
    chunk = 512
    for start in range(0, len(ids), chunk):
        end = min(len(ids), start + chunk)
        sims = X[start:end] @ X.T
        for row_i in range(end - start):
            u = start + row_i
            row = sims[row_i]
            row[u] = -1.0
            k_eff = min(HYBRID_KNN_K, len(ids) - 1)
            top_idx = np.argpartition(row, -k_eff)[-k_eff:]
            kw_u = kw_sets[u]
            for v in top_idx:
                c = float(row[v])
                if c < HYBRID_KNN_MIN_COS:
                    continue
                w = c
                if kw_u and kw_sets[v]:
                    inter = len(kw_u & kw_sets[v])
                    if inter:
                        w += 0.25 * (inter / len(kw_u | kw_sets[v]))
                if G.has_edge(u, int(v)):
                    if w > G[u][int(v)]["weight"]:
                        G[u][int(v)]["weight"] = w
                else:
                    G.add_edge(u, int(v), weight=w)

    # Keyword co-occurrence edges for pairs sharing >= 2 specific keywords and cos >= 0.75
    kw_df: Counter[str] = Counter(k for s in kw_sets for k in s)
    kw_postings: dict[str, list[int]] = {}
    max_df = max(40, int(len(ids) * 0.05))
    for u, s in enumerate(kw_sets):
        for k in s:
            if 2 <= kw_df[k] <= max_df:
                kw_postings.setdefault(k, []).append(u)
    pair_shared: Counter[tuple[int, int]] = Counter()
    for plist in kw_postings.values():
        if len(plist) > 120:
            continue
        for i_a in range(len(plist)):
            a = plist[i_a]
            for i_b in range(i_a + 1, len(plist)):
                b = plist[i_b]
                pair_shared[(a, b) if a < b else (b, a)] += 1
    for (u, v), shared_cnt in pair_shared.items():
        if shared_cnt < 2:
            continue
        c = float(X[u] @ X[v])
        if c < 0.75:
            continue
        jacc = shared_cnt / max(1, len(kw_sets[u] | kw_sets[v]))
        w = c + 0.30 * jacc
        if G.has_edge(u, v):
            G[u][v]["weight"] = max(G[u][v]["weight"], w)
        else:
            G.add_edge(u, v, weight=w)

    # Verified paper_edges boost
    strong_rels = {"builds_on", "same_problem_diff_method", "contradicts"}
    edge_adj: dict[str, set[str]] = {}
    for e in (edges or []):
        a, b = e.get("source_paper_id"), e.get("target_paper_id")
        if a in idx_of and b in idx_of and a != b:
            u, v = idx_of[a], idx_of[b]
            boost = 0.60 if e.get("relation") in strong_rels else 0.35
            if G.has_edge(u, v):
                G[u][v]["weight"] += boost
            else:
                G.add_edge(u, v, weight=max(0.75, float(X[u] @ X[v])) + boost)
            edge_adj.setdefault(a, set()).add(b)
            edge_adj.setdefault(b, set()).add(a)

    comms = nx.community.louvain_communities(G, weight="weight", resolution=resolution, seed=0)
    groups = [[ids[u] for u in comm] for comm in comms]

    # Split oversized communities (> MAX_SIZE) via sub-KMeans
    out: list[list[str]] = []
    while groups:
        g = groups.pop()
        if len(g) <= MAX_SIZE:
            out.append(g)
            continue
        n_sub = max(2, math.ceil(len(g) / 26))
        sub = KMeans(n_clusters=n_sub, n_init=10, random_state=0).fit_predict(
            np.stack([N[i]["v"] for i in g]))
        groups += [[g[j] for j in np.where(sub == c)[0]] for c in set(sub)]

    out.sort(key=len, reverse=True)
    big = [g for g in out if len(g) >= MIN_SIZE]
    small = [g for g in out if len(g) < MIN_SIZE]
    outliers: list[str] = []

    if not big:
        return ([ids] if len(ids) >= MIN_SIZE else []), ([] if len(ids) >= MIN_SIZE else ids)

    def _centroid(g: list[str]) -> np.ndarray:
        c = np.mean([N[i]["v"] for i in g], axis=0)
        return c / max(float(np.linalg.norm(c)), 1e-9)

    cents = [_centroid(g) for g in big]
    # Small clusters: attach ONLY if close enough (>= outlier_min_cos), else mark outlier
    for g in small:
        for pid in g:
            sims = [float(N[pid]["v"] @ c) for c in cents]
            best_i = int(np.argmax(sims))
            if sims[best_i] >= outlier_min_cos:
                big[best_i].append(pid)
            else:
                outliers.append(pid)

    # Prune off-topic outliers inside each cluster (unless linked by an accepted paper_edge inside the cluster)
    cleaned: list[list[str]] = []
    for g in big:
        c = _centroid(g)
        gset = set(g)
        kept: list[str] = []
        for pid in g:
            sim = float(N[pid]["v"] @ c)
            has_in_edge = bool(edge_adj.get(pid, set()) & gset)
            if sim >= outlier_min_cos or has_in_edge:
                kept.append(pid)
            else:
                outliers.append(pid)
        if len(kept) >= MIN_SIZE:
            cleaned.append(kept)
        else:
            outliers.extend(kept)
    return sorted(cleaned, key=len, reverse=True), sorted(set(outliers))


def plan(
    db,
    conf: str,
    N: dict,
    k: int,
    replan: bool,
    workers: int,
    *,
    edges: list[dict] | None = None,
    clustering: str = "hybrid",
    outlier_min_cos: float = OUTLIER_MIN_COS,
) -> list[dict]:
    f = ROOT / "cache" / f"topics_{conf}_plan.json"
    if f.exists() and not replan:
        P = json.loads(f.read_text())
        print(f"plan: reuse {f.name} ({len(P)} topics)", flush=True)
        return P
    outliers: list[str] = []
    if clustering == "hybrid":
        groups, outliers = cluster_hybrid(N, edges, outlier_min_cos=outlier_min_cos)
        print(
            f"plan [hybrid]: {len(groups)} clusters, {len(outliers)} outliers (cos<{outlier_min_cos:.2f}), "
            f"sizes {[len(g) for g in groups]}",
            flush=True,
        )
    else:
        groups = cluster(N, k)
        print(f"plan [kmeans]: {len(groups)} clusters, sizes {[len(g) for g in groups]}", flush=True)

    def name(g: list[str]) -> dict:
        top_kw = top_cluster_keywords(g, N, limit=10)
        kw_line = ("高頻關鍵字：" + "、".join(top_kw) + "\n\n") if top_kw else ""
        titles = kw_line + "\n".join(f"- {N[i]['title']}" for i in g[:50])
        j: dict = {}
        for _ in range(3):
            try:
                j = chat_obj(NAME_SYS, titles, max_tokens=400)
                if j.get("name"):
                    break
            except Exception as e:  # noqa: BLE001
                print(f"  name retry: {str(e)[:80]}", flush=True)
        llm_kw = [str(x).strip() for x in (j.get("keywords") or []) if str(x).strip()] if isinstance(j.get("keywords"), list) else []
        merged_kw: list[str] = []
        seen_kw: set[str] = set()
        for kw in [*llm_kw, *top_kw]:
            nk = _norm_kw(kw)
            if nk and nk not in seen_kw:
                seen_kw.add(nk)
                merged_kw.append(kw)
        return {
            "name": str(j.get("name") or _short(N[g[0]]["title"])).strip(),
            "why": str(j.get("why", "")).strip(),
            "keywords": merged_kw[:10],
            "papers": g,
        }

    with ThreadPoolExecutor(workers) as ex:
        P = list(ex.map(name, groups))
    seen: dict[str, int] = {}
    for t in P:  # 主題名去重(同名加序號)
        base = re.sub(r'[\\/:*?"<>|]', "", t["name"] or "未命名主題")[:40]
        seen[base] = seen.get(base, 0) + 1
        t["name"] = base if seen[base] == 1 else f"{base}({seen[base]})"
    f.parent.mkdir(exist_ok=True)
    f.write_text(json.dumps(P, ensure_ascii=False, indent=1))
    if outliers:
        (ROOT / "cache" / f"topics_{conf}_outliers.json").write_text(
            json.dumps(outliers, ensure_ascii=False, indent=1)
        )
    db.topics.delete_many({"scope": conf})
    print("plan: " + "; ".join(f"{t['name']}({len(t['papers'])})" for t in P), flush=True)
    return P


MAP_REDUCE_THRESHOLD = 18
MAP_BATCH_SIZE = 15
REQUIRED_SECTIONS = (
    "## 一句話",
    "## 核心問題",
    "## 方法路線",
    "## 主要發現",
    "## 分歧與取捨",
    "## 合看才得到的洞見",
    "## 尚未解決",
    "## 從哪讀起",
)

ROUTE_PLAN_SYS = """你是資深研究員。給你一個研究子主題底下的所有論文清單（標題與簡短摘要），請把這些論文歸納成 2–5 條清楚的「方法路線」。
- 每條路線要有 name（繁體中文 4–14 字，具體反映方法機制）與 desc（1–2 句說明這條路線的核心思路與代價）。
- 路線之間盡量互斥且能涵蓋全部論文。
只輸出 JSON：{"routes":[{"name":"...","desc":"..."}]}"""
ROUTE_PLAN_SYS += TERM_RULE

ROUTE_MAP_SYS = """你是資深研究員。給你既有的幾條方法路線（編號 0..K-1）與一批論文筆記摘要。
請把「每一篇」輸入論文都分配到最合適的 1 條路線，並用繁體中文寫一句話說明它做了什麼（帶方法名與關鍵數字，不得編造素材外事實，50–120 字）。
規則：
- 輸入中的每個 id 都必須出現在輸出裡，且剛好出現一次。
只輸出 JSON：{"items":[{"id":"...","route":0,"summary":"..."}]}"""
ROUTE_MAP_SYS += TERM_RULE

SYNTHESIS_ONLY_SYS = """你是資深研究員，為一個研究子主題寫「整合筆記」的分析章節（繁體中文、Obsidian markdown），讀者要能 3 分鐘看懂全貌。
素材：已整理好的「方法路線與逐篇摘要（含 [[連結]]）」，以及論文之間已驗證的關係。
寫作規則：
- 不要用表格。用短段落與條列，每個條列最多兩句。
- 具體：帶方法名、數字、條件；不得編造素材外的事實。
- 提到論文一律用提供的 [[連結]] 原樣（含 | 後的顯示名）。
- 不要輸出 frontmatter，不要輸出 # 一級標題，**不要重複輸出 ## 方法路線**（系統會自動插入完整的 ## 方法路線）。
依序輸出以下 7 個章節（## 標題）：
## 一句話
這個子主題在解決什麼核心問題、目前走到哪（2 句內）。
## 核心問題
2–3 個條列：這群論文共同面對的問題與前提。
## 主要發現
3–5 個條列：多篇一致的結論，句尾標出依據的 [[連結]]。
## 分歧與取捨
2–4 個條列：看似矛盾的結果，說明是條件/指標不同還是真的衝突。
## 合看才得到的洞見
3 個條列，每點都要是單看任一篇得不到的結論，句尾標出依據的 [[連結]]。
## 尚未解決
3 個條列，具體到可以當研究題目。
## 從哪讀起
3–5 篇，依序列出 [[連結]] 並各附一句理由。"""
SYNTHESIS_ONLY_SYS += TERM_RULE


def missing_route_papers(md: str, ps: list[str], N: dict[str, dict]) -> list[str]:
    """Return paper IDs in `ps` that do not appear inside `## 方法路線`."""
    m_routes = re.search(r"^## 方法路線[^\n]*\n(.*?)(?=^## |\Z)", md or "", re.S | re.M)
    if not m_routes:
        return list(ps)
    found = {_norm(x) for x in re.findall(r"\[\[([^\]|]+)", m_routes.group(1))}
    missing: list[str] = []
    for p in ps:
        if p not in N:
            continue
        stem_k = _norm(N[p]["stem"])
        title_k = _norm(N[p]["title"])
        short_k = _norm(_short(N[p]["title"]))
        if not (stem_k in found or title_k in found or short_k in found):
            missing.append(p)
    return missing


def is_complete_topic_md(md: str) -> bool:
    """True when all required sections exist and the markdown does not end mid-sentence."""
    text = (md or "").rstrip()
    if not text:
        return False
    if any(sec not in text for sec in REQUIRED_SECTIONS):
        return False
    return text.endswith(("。", "）", ")", ".", "」", "』", "]]", "*", "!", "！", "?", "？"))


def _fallback_one_liner(path: Path) -> str:
    raw = re.sub(r"\s+", " ", _clean(tldr(path))).strip()
    raw = re.sub(r"^[-*•]\s*", "", raw)
    return (raw[:140].rstrip(" ，,;；") + "。") if raw else "見個別論文筆記。"


def _assemble_routes_md(routes: list[dict], grouped: dict[int, list[tuple[str, str]]], N: dict[str, dict]) -> str:
    blocks: list[str] = ["## 方法路線"]
    for idx, r in enumerate(routes):
        items = grouped.get(idx) or []
        if not items:
            continue
        name = str(r.get("name") or f"路線 {idx + 1}").strip()
        desc = str(r.get("desc") or "").strip()
        lines = [f"### {name}"]
        if desc:
            lines.append(desc)
        lines.append("")
        for pid, summary in items:
            clean_sum = re.sub(r"\s+", " ", summary).strip() or _fallback_one_liner(N[pid]["path"])
            lines.append(f"- {link(N[pid])}：{clean_sum}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _stitch_topic_sections(analysis_md: str, routes_md: str) -> str:
    """Insert verified `routes_md` right before `## 主要發現` (removing any duplicate `## 方法路線`)."""
    md = re.sub(r"^## 方法路線[^\n]*\n.*?(?=^## |\Z)", "", analysis_md, flags=re.S | re.M).strip()
    m = re.search(r"^## 主要發現", md, flags=re.M)
    if m:
        return (md[: m.start()].rstrip() + "\n\n" + routes_md.strip() + "\n\n" + md[m.start():].lstrip()).strip()
    return (md + "\n\n" + routes_md.strip()).strip()


def _write_topic_map_reduce(t: dict, ps: list[str], N: dict[str, dict], inside: list[dict]) -> str | None:
    """Two-stage Map-Reduce synthesis: guarantees 100% paper coverage and prevents output truncation."""
    # Stage 1: propose 2-5 routes from compact per-paper blurbs
    blurb_per = max(120, min(280, 12000 // max(len(ps), 1)))
    blurb_lines = []
    for p in ps:
        blurb = re.sub(r"\s+", " ", _clean(tldr(N[p]["path"]))).strip()[:blurb_per]
        blurb_lines.append(f"- [{p}] {N[p]['title']}：{blurb}")
    overview = "\n".join(blurb_lines)
    routes: list[dict] = []
    for _ in range(2):
        try:
            plan_obj = chat_obj(ROUTE_PLAN_SYS, f"主題：{t['name']}\n為何成組：{t['why']}\n\n{overview}", max_tokens=1000)
            cand = plan_obj.get("routes") if isinstance(plan_obj, dict) else None
            if isinstance(cand, list) and cand:
                routes = [r for r in cand if isinstance(r, dict) and r.get("name")][:5]
                if routes:
                    break
        except Exception as e:  # noqa: BLE001
            print(f"  route-plan retry {t['name']}: {str(e)[:80]}", flush=True)
    if not routes:
        routes = [{"name": t["name"][:14] or "主要方法路線", "desc": t.get("why") or "本主題核心方法路線。"}]

    routes_desc = "\n".join(f"{i}. {r['name']}：{r.get('desc', '')}" for i, r in enumerate(routes))
    assigned: dict[str, tuple[int, str]] = {}

    def _map_batch(batch_ids: list[str]) -> None:
        per = max(500, min(1000, 14000 // max(len(batch_ids), 1)))
        mats = "\n\n".join(f"### id={p} | {N[p]['title']}\n{_note_summary(N[p]['path'], per)}" for p in batch_ids)
        user = f"主題：{t['name']}\n\n=== 方法路線 ===\n{routes_desc}\n\n=== 論文摘要（共 {len(batch_ids)} 篇）===\n{mats}"
        try:
            obj = chat_obj(ROUTE_MAP_SYS, user, max_tokens=3000)
            items = obj.get("items") if isinstance(obj, dict) else None
            if isinstance(items, list):
                valid = set(batch_ids)
                for it in items:
                    if not isinstance(it, dict):
                        continue
                    pid = str(it.get("id") or "").strip()
                    if pid not in valid:
                        continue
                    try:
                        ridx = int(it.get("route", 0))
                    except (TypeError, ValueError):
                        ridx = 0
                    ridx = max(0, min(len(routes) - 1, ridx))
                    summary = str(it.get("summary") or "").strip()
                    if summary:
                        assigned[pid] = (ridx, summary)
        except Exception as e:  # noqa: BLE001
            print(f"  route-map retry {t['name']}: {str(e)[:80]}", flush=True)

    # Stage 2: Map in batches of MAP_BATCH_SIZE, then one targeted retry for any missed papers
    for i in range(0, len(ps), MAP_BATCH_SIZE):
        _map_batch(ps[i: i + MAP_BATCH_SIZE])
    missed = [p for p in ps if p not in assigned]
    if missed:
        for i in range(0, len(missed), MAP_BATCH_SIZE):
            _map_batch(missed[i: i + MAP_BATCH_SIZE])
    # Deterministic fallback guarantees 100% coverage even if LLM omits an item twice
    for p in ps:
        if p not in assigned:
            assigned[p] = (0, _fallback_one_liner(N[p]["path"]))

    grouped: dict[int, list[tuple[str, str]]] = {i: [] for i in range(len(routes))}
    for p in ps:
        ridx, summary = assigned[p]
        grouped[ridx].append((p, summary))
    routes_md = _assemble_routes_md(routes, grouped, N)

    # Stage 3: Reduce — synthesize the 7 analytical sections using complete routes + verified edges
    ins = max(80, min(260, 4000 // max(len(inside), 1)))
    rels = "\n".join(
        f"- {link(N[e['source_paper_id']])} —{e['relation']}→ {link(N[e['target_paper_id']])}：{e.get('insight', '')[:ins]}"
        for e in inside[:60]
    ) or "(無)"
    reduce_user = (
        f"主題：{t['name']}\n為何成組：{t['why']}\n\n"
        f"=== 方法路線與逐篇摘要（共 {len(ps)} 篇）===\n{routes_md}\n\n"
        f"=== 已驗證關係 ===\n{rels}"
    )
    analysis_md = None
    for max_toks in (5000, 6000):
        try:
            cand = chat(SYNTHESIS_ONLY_SYS, reduce_user, max_tokens=max_toks).strip()
            cand = escape_table_links(re.sub(r"^```(?:markdown)?\s*|\s*```$", "", cand))
            cand = re.sub(r"^# [^\n]*\n+", "", cand)
            if cand and "## 從哪讀起" in cand:
                analysis_md = cand
                break
            if cand and analysis_md is None:
                analysis_md = cand
        except Exception as e:  # noqa: BLE001
            print(f"  reduce retry {t['name']}: {str(e)[:80]}", flush=True)
    if not analysis_md:
        return None
    return _stitch_topic_sections(analysis_md, routes_md)


def write_topic(db, conf: str, t: dict, N: dict, edges: list[dict]) -> str:
    ps = [p for p in t["papers"] if p in N]
    pset = set(ps)
    inside = [e for e in edges if e["source_paper_id"] in pset and e["target_paper_id"] in pset]
    md = None
    used_mr = False
    if len(ps) > MAP_REDUCE_THRESHOLD:
        md = _write_topic_map_reduce(t, ps, N, inside)
        used_mr = bool(md)
    if not md:
        for budget in (16000, 8000):  # 失敗(多半是超出 context)就砍半重試
            per = max(250, min(1200, budget // max(len(ps), 1)))
            ins = max(60, min(260, budget // 4 // max(len(inside), 1)))
            mats = "\n\n".join(f"### {link(N[p])}\n{_note_summary(N[p]['path'], per)}" for p in ps)
            rels = "\n".join(f"- {link(N[e['source_paper_id']])} —{e['relation']}→ {link(N[e['target_paper_id']])}:"
                             f"{e.get('insight', '')[:ins]}" for e in inside[:60]) or "(無)"
            user = f"主題:{t['name']}\n為何成組:{t['why']}\n\n=== 論文筆記摘要 ===\n{mats}\n\n=== 已驗證關係 ===\n{rels}"
            try:
                md = chat(TOPIC_SYS, user, max_tokens=7000).strip()
                if md:
                    break
            except Exception as e:  # noqa: BLE001
                print(f"  retry {t['name']} (budget {budget}): {str(e)[:100]}", flush=True)
        if md:
            md_check = fix_links(escape_table_links(re.sub(r"^```(?:markdown)?\s*|\s*```$", "", md)), [N[p] for p in ps])
            if missing_route_papers(md_check, ps, N) or not is_complete_topic_md(md_check):
                mr_md = _write_topic_map_reduce(t, ps, N, inside)
                if mr_md:
                    md = mr_md
                    used_mr = True
    if not md:
        return f"  !! failed {t['name']}"
    md = escape_table_links(re.sub(r"^```(?:markdown)?\s*|\s*```$", "", md))
    md = re.sub(r"^# [^\n]*\n+", "", md)  # 模型偶爾仍輸出一級標題
    md = fix_links(md, [N[p] for p in ps])
    missed_after = missing_route_papers(md, ps, N)
    tid = f"topic:{conf}:{t['name']}"
    rel = f"{TOPIC_ROOT}/{conf}/{t['name']}.md"
    now = datetime.now(timezone.utc)
    kws = [str(k).strip() for k in (t.get("keywords") or []) if str(k).strip()] or top_cluster_keywords(ps, N, limit=10)
    kw_yaml = ("keywords:\n" + "".join(f'  - "{k.replace(chr(34), chr(39))}"\n' for k in kws)) if kws else ""
    fm = ("---\n" f'title: "{t["name"]}"\n' "type: topic\n" "generated: true\n" f"scope: {conf}\n"
          f"updated: {now:%Y-%m-%d}\n" "tags:\n  - 主題整合\n" + kw_yaml + "papers:\n" +
          "".join(f'  - "[[{N[p]["stem"]}]]"\n' for p in ps) + "---\n")
    kw_banner = (f"\n> 關鍵字：{'、'.join(kws[:8])}") if kws else ""
    body = (fm + f"# {t['name']}\n\n> [!note] 系統生成的主題整合筆記\n> {t['why']}\n> "
            f"涵蓋 {len(ps)} 篇,{len(inside)} 條已驗證關係{kw_banner}\n\n" + md + "\n")
    out = NOTES_DIR / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(body)
    # update(非 replace):保留 topic_hierarchy.py 寫入的 area 欄位
    db.topics.update_one({"_id": tid}, {"$set": {
        "name": t["name"], "summary": t["why"], "keywords": kws, "papers": ps, "scope": conf, "note_path": rel,
        "md": body, "style": STYLE, "cards": {p: tldr(N[p]["path"]) for p in ps},
        "digests": {p: digest(N[p]["path"]) for p in ps}, "updated_at": now}}, upsert=True)
    tag = " [MR]" if used_mr else ""
    cov = f", covered {len(ps) - len(missed_after)}/{len(ps)}"
    return f"  ok {t['name']} ({len(ps)} papers, {len(inside)} edges{cov}){tag}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", default="emnlp2026", help="單一會議名、逗號分隔多會議，或 'all' 跨會議統一分群")
    ap.add_argument("--k", type=int, default=55, help="KMeans 初始群數(僅 --clustering kmeans 時使用)")
    ap.add_argument("--clustering", choices=("hybrid", "kmeans"), default="hybrid",
                    help="hybrid=向量+關鍵字+paper_edges 社群分群並濾除離群雜訊；kmeans=舊版 KMeans")
    ap.add_argument("--outlier-min-cos", type=float, default=OUTLIER_MIN_COS,
                    help="hybrid 模式離群過濾門檻（低於此相似度且無群內 paper_edges 者歸入 outliers）")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="只寫前 N 個主題(試跑)")
    ap.add_argument("--replan", action="store_true")
    ap.add_argument("--rewrite-incomplete", action="store_true",
                    help="重寫已存在但漏篇或截斷的主題（涵蓋率 < 95% 或缺少必要章節）")
    a = ap.parse_args()
    db = get_db()
    N = load(db, a.conf)
    print(f"{len(N)} {a.conf} papers with notes", flush=True)
    edges = list(db.paper_edges.find({"status": "accepted"},
                                     {"source_paper_id": 1, "target_paper_id": 1, "relation": 1, "insight": 1}))
    P = plan(
        db, a.conf, N, a.k, a.replan, a.workers,
        edges=edges, clustering=a.clustering, outlier_min_cos=a.outlier_min_cos,
    )
    existing = {
        d["name"]: d
        for d in db.topics.find({"scope": a.conf, "style": STYLE}, {"name": 1, "md": 1, "papers": 1})
    }
    done = set(existing)
    if a.rewrite_incomplete:
        incomplete = set()
        for t in P:
            doc = existing.get(t["name"])
            if not doc:
                continue
            ps = [p for p in t["papers"] if p in N]
            md = doc.get("md") or ""
            missed = missing_route_papers(md, ps, N)
            if not is_complete_topic_md(md) or (ps and (len(ps) - len(missed)) / len(ps) < 0.95):
                incomplete.add(t["name"])
        done -= incomplete
        print(f"rewrite-incomplete: flagged {len(incomplete)} topics for regeneration", flush=True)
    todo = [t for t in P if t["name"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(todo)} topics to write ({len(done)} already done)", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(write_topic, db, a.conf, t, N, edges) for t in todo]
        for i, f in enumerate(as_completed(futs), 1):
            print(f"{f.result()} | {i}/{len(todo)} ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
