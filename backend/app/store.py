"""論文檢索核心 Store(從 rag/server.py 原封搬遷)。

檢索邏輯與 rag/server.py 逐行一致——問題形狀路由、hybrid RRF 融合、確定性全庫掃描、
PageIndex 樹導航、概念層合成。唯一接縫:LLM 呼叫改為透過注入的 LLMProvider
(self.llm.chat / self.llm.embed),不再自己打 HTTP。設計理由見 server.py v2 docstring。
"""
from __future__ import annotations

import os
import re
from collections import Counter
from pathlib import Path

import numpy as np

from . import db
from .llm import LLMProvider

# notes 目錄:預設 repo 根 / notes(backend/app/store.py → 上三層是 repo 根),可用 PAPER_NOTES_DIR 覆寫
NOTES_DIR = Path(os.environ.get("PAPER_NOTES_DIR", str(Path(__file__).resolve().parents[2] / "notes")))
# 新版筆記(paper_notes_v2.py,依 note-paper.md)存在 Obsidian vault;note_path 以 "vault:" 前綴標記
VAULT_PREFIX = "vault:"
VAULT_NOTES_DIR = Path(os.environ.get(
    "PAPER_VAULT_NOTES_DIR", str(Path.home() / "Documents/arthurwang_DB/AI Knowledge/論文筆記")))
NOTE_ROOTS = (NOTES_DIR, VAULT_NOTES_DIR)


def resolve_note(note_path: str) -> Path | None:
    """note_path → 實際檔案;限制在對應根目錄內(防穿越)。"""
    base, rel = ((VAULT_NOTES_DIR, note_path[len(VAULT_PREFIX):]) if note_path.startswith(VAULT_PREFIX)
                 else (NOTES_DIR, note_path))
    p = base / rel
    try:
        return p if p.resolve().is_relative_to(base.resolve()) else None
    except Exception:  # noqa: BLE001
        return None


def note_exists(note_path: str | None) -> bool:
    """note_path 有填且檔案真的存在(避免 DB 有路徑但檔案已不在時誤標「有筆記」)。"""
    if not note_path:
        return False
    p = resolve_note(note_path)
    return bool(p and p.is_file())

# 「記憶 Benchmark」facet:人工挑選的、以 LoCoMo/LongMemEval 等記憶類基準評測的
# agent-memory 論文白名單(以 note_path 檔名片段比對)。啟動時附掛 m["benchmarks"]。
MEM_BENCHMARK_TAG = "記憶 Benchmark"
MEM_BENCHMARK_NOTES = (
    "E-mem-Multi-Agent-Based-Episodic",
    "Evaluating-Memory-in-LLM-Agents-via-Incremental",
    "From-Single-to-Multi-Granularity",
    "Mem-T-Densifying-Rewards",
    "Memora-A-Harmonic-Memory",
    "PlugMem-A-Task-Agnostic",
    "RGMem-Renormalization",
    "Evoking-User-Memory",
    "SimpleMem-Efficient-Lifelong",
    "A-Mem-Agentic-Memory",
    "AMemGym-Interactive-Memory",
    "Benchmarking-Agent-Memory-in-Interdependent",
    "Learning-Query-Aware-Budget-Tier-Routing",
    "LightMem-Lightweight",
    "Memory-is-Reconstructed",
    "Neuromem-A-Granular-Decomposition",
)

ROUTER_SYS = """You are a query router for a papers database (ICML/NeurIPS/ICLR/CVPR, fields: conference, type[oral/spotlight/highlight/poster/findings/workshop], topic, llm_related, title, abstract).
Output ONLY a JSON object:
{"route": "lookup|aggregate|count",
 "query_en": "<concise English semantic search query>",
 "keywords": ["<2-5 English literal keywords/method names for exact matching>"],
 "confs": [], "types": [], "llm_only": false}
route rules: count = asks how many / 幾篇; aggregate = asks for a complete list/overview/survey of papers on a theme (有哪些/全部/總覽/列出); lookup = everything else (specific method, comparison, explanation).
confs values: icml2026/neurips2025/iclr2026/cvpr2026/akbc — fill ONLY if the user names conferences (akbc = Automated Knowledge Base Construction). types ONLY if user names oral/spotlight/poster etc. llm_only ONLY if user says LLM-related papers only."""

ASK_SYS = """你是論文助理。根據提供的檢索結果回答使用者問題(繁體中文)。
規則:引用論文時用 [編號] 標註;優先給具體(方法名/會議/數字);
檢索結果不足以回答就明說,不要編造;結尾列出最相關的 2-3 篇及一句推薦理由。"""

AGG_SYS = """你是論文助理。下面是資料庫「完整的」匹配清單(確定性關鍵詞掃描,非抽樣)。
用繁體中文回答:先給總數與分佈(依會議/形式),再依方法思路分組簡述(引用 [編號]),
清單很長時挑代表作講,但總數與分佈必須用給定的統計數字,不得自行估計。"""


def category_of(m: dict) -> str:
    """統一大類(tagging/categorize.py 寫入 papers.category);缺值歸「其他」。"""
    return m.get("category") or "其他"


def note_status_of(m: dict) -> str:
    if m["note_path"]:
        return "noted"
    if (m.get("insight") or "").strip():
        return "insight"
    return "abstract"


def norm_title(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


# 中英文常見停用詞:避免把 "the papers about" 這類詞當成 lexical keyword 造成噪音
_STOP = frozenset(
    "the a an of for and or to in on with about is are be as by from that this "
    "how what which who why paper papers method model models using use based "
    "有 的 是 在 與 和 篇 論文 什麼 如何 哪些 用 使用 方法".split()
)


def _lex_tokens(text: str) -> list[str]:
    """從使用者原始 query 抽字面 token 供 lexical 比對。
    保留連字號/斜線的方法名縮寫(BAR-RAG、T-RAG、A/B),過濾停用詞。"""
    if not text:
        return []
    toks = re.findall(r"[A-Za-z0-9][A-Za-z0-9/\-]*[A-Za-z0-9]|[A-Za-z0-9]", text)
    return [t for t in toks if t.lower() not in _STOP]


class Store:
    def __init__(self, llm: LLMProvider):
        self.llm = llm
        self.meta, emb = db.load_meta(with_emb=True)
        # 筆記檔不存在的 note_path 視同沒筆記(只改記憶體,不動 DB)
        dangling = 0
        for m in self.meta:
            if m.get("note_path") and not note_exists(m["note_path"]):
                m["note_path"] = ""
                dangling += 1
        if dangling:
            print(f"warning: {dangling} papers have note_path but the note file is missing "
                  f"(NOTES_DIR={NOTES_DIR})")
        if not self.meta:
            emb = emb.reshape(0, 0)
        self.emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
        assert len(self.meta) == len(self.emb)
        # lexical 索引:小寫 title / title+abstract
        self.lc_title = [(m["title"] + " " + (m.get("title_zh") or "")).lower() for m in self.meta]
        self.lc_all = [(m["title"] + " " + (m.get("title_zh") or "") + " " + m["abstract"] + " "
                        + m.get("insight", "") + " " + m.get("method", "") + " "
                        + m.get("applicable", "")).lower()
                       for m in self.meta]
        self._tag_benchmarks()        # 評測基準 facet:掃 note 全文附掛 m["benchmarks"]
        self.xy = self._projection()  # 研究地圖:PCA 2D(快取)
        self.by_key = {f"{m['conf']}:{m['id']}": i for i, m in enumerate(self.meta)}
        self.tax, self.tax_nodes = self._load_taxonomy()
        self.concepts, self.edges = self._load_concepts()
        print(f"loaded {len(self.meta)} papers, dim={self.emb.shape[1]}, "
              f"taxonomy nodes={len(self.tax_nodes)}, concepts={len(self.concepts)}")

    # ── LLM 接縫:委派給注入的 provider(取代原 _post/chat/_emb_query) ──
    def chat(self, system: str, user: str, max_tokens: int = 2500) -> str:
        return self.llm.chat(system, user, max_tokens)

    def _emb_query(self, q: str) -> np.ndarray:
        return self.llm.embed(q)

    def _tag_benchmarks(self):
        """依白名單 note_path 片段,把符合的論文附掛 benchmarks 標籤(供「評測基準」facet)。"""
        for m in self.meta:
            np_ = m.get("note_path") or ""
            m["benchmarks"] = (
                [MEM_BENCHMARK_TAG]
                if any(frag in np_ for frag in MEM_BENCHMARK_NOTES) else []
            )

    def _load_concepts(self):
        d = db.load_blob("concepts")
        if not d:
            return {}, []
        cmap = {c["node_id"]: c for c in d.get("concepts", []) if c.get("key_insight")}
        return cmap, d.get("edges", [])

    def _load_taxonomy(self):
        """blob "taxonomy" → (公開樹[papers→僅計數], node_id→paper idx 映射)。"""
        d = db.load_blob("taxonomy")
        if not d:
            return None, {}
        raw = d["tree"]
        nodes: dict[str, list[int]] = {}

        def strip(n):
            nodes[n["id"]] = n.get("papers") or []
            total = len(nodes[n["id"]]) + sum(strip(c) for c in n.get("children", []))
            n["count"] = total
            n.pop("papers", None)
            return total
        for r in raw:
            strip(r)
        return raw, nodes

    def node_papers(self, node_id: str, limit: int = 200) -> list[dict]:
        """節點(含所有後代)的論文卡片。"""
        def collect(n):
            out = list(self.tax_nodes.get(n["id"], []))
            for c in n.get("children", []):
                out += collect(c)
            return out

        def find(ns, nid):
            for n in ns:
                if n["id"] == nid:
                    return n
                got = find(n.get("children", []), nid)
                if got:
                    return got
            return None
        node = find(self.tax or [], node_id)
        if node is None:
            return []
        idxs = collect(node)[:limit]
        return [{**{k: self.meta[i].get(k, "") for k in
                    ("conf", "id", "title", "title_zh", "venue", "type", "topic", "insight",
                     "note_path", "url", "pdf_url", "abstract", "path")},
                 "score": ""} for i in idxs]

    def _projection(self) -> np.ndarray:
        if not self.meta:
            return np.empty((0, 2), dtype=np.float32)
        xy = db.load_array("xy")
        if xy is not None and len(xy) == len(self.emb):
            return xy
        c = self.emb - self.emb.mean(0)
        # 768x768 共變異 SVD → top-2 主成分(23k 點瞬間完成)
        _, _, vt = np.linalg.svd(c.T @ c)
        xy = (c @ vt[:2].T).astype(np.float32)
        xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0) + 1e-9) * 100
        db.save_array("xy", xy)
        return xy

    def map_points(self) -> list:
        """研究地圖點位(壓縮欄位省流量):[x,y,conf,type,topic,title,id,has_note]"""
        return [[round(float(self.xy[i][0]), 2), round(float(self.xy[i][1]), 2),
                 m["conf"], m["type"], category_of(m),
                 m["title"], m["id"], 1 if m["note_path"] else 0]
                for i, m in enumerate(self.meta)]

    # ── 篩選:browse 與 facets 共用同一套比對,facet 計數才會跟結果對得上 ──
    @staticmethod
    def _filters(confs=None, types=None, topics=None, subtopics=None, tech_tags=None, benchmarks=None,
                 llm_only=False, note_only=False, note_status="", kw="") -> dict:
        return {"confs": set(confs or ()), "types": set(types or ()),
                "topics": set(topics or ()), "subtopics": set(subtopics or ()),
                "tech_tags": set(tech_tags or ()),
                "benchmarks": set(benchmarks or ()), "llm_only": llm_only,
                "note_only": note_only, "note_status": note_status, "kw": (kw or "").lower()}

    @staticmethod
    def _match(m: dict, f: dict, skip: str = "") -> bool:
        """m 是否通過篩選 f;skip=某 facet 名時略過該維度(算該 facet 自己的計數用)。"""
        if f["confs"] and skip != "confs" and m["venue"] not in f["confs"]:
            return False
        if f["types"] and skip != "types" and m["type"] not in f["types"]:
            return False
        if f["topics"] and skip != "topics" and category_of(m) not in f["topics"]:
            return False
        if f["subtopics"] and skip != "subtopics":
            sub = m.get("subcategory") or ""
            sub_key = f"{category_of(m)}::{sub}" if sub else ""
            if sub_key not in f["subtopics"] and sub not in f["subtopics"]:
                return False
        # 技術標籤:同組多選取交集(AND)——勾越多越窄
        if f["tech_tags"] and skip != "tech_tags" and not f["tech_tags"] <= set(m.get("tech_tags") or ()):
            return False
        if f["benchmarks"] and skip != "benchmarks" and not f["benchmarks"] & set(m.get("benchmarks") or ()):
            return False
        if f["llm_only"] and m.get("llm_related") != "yes":
            return False
        if f["note_only"] and not m["note_path"]:
            return False
        ns = f["note_status"]
        if skip != "note_status" and ns in ("noted", "insight", "abstract") and ns != note_status_of(m):
            return False
        if f["kw"] and f["kw"] not in (m["title"] + " " + (m.get("title_zh") or "") + " "
                                       + m["abstract"] + " " + m.get("insight", "")).lower():
            return False
        return True

    def facets(self, **filters) -> dict:
        """篩選面板選項。計數 = 套用「其他」維度的篩選後的篇數(該維度自身不套,才能多選)。
        選項清單固定為全庫出現過的值,計數可為 0。"""
        f = self._filters(**filters)
        keys = {"confs": lambda m: [m["venue"]], "types": lambda m: [m["type"]],
                "topics": lambda m: [category_of(m)],
                "subtopics": lambda m: [f"{category_of(m)}::{m['subcategory']}"] if m.get("subcategory") else [],
                "tech_tags": lambda m: m.get("tech_tags") or [],
                "benchmarks": lambda m: m.get("benchmarks") or []}
        allv = {k: Counter() for k in keys}
        cond = {k: Counter() for k in keys}
        note_counts = Counter()
        base = [self._match(m, f, skip="__none__") for m in self.meta]
        for i, m in enumerate(self.meta):
            if self._match(m, f, skip="note_status"):
                note_counts[note_status_of(m)] += 1
            for k, get in keys.items():
                vals = get(m)
                allv[k].update(vals)
                # tech_tags 是 AND:計數套用自身已選條件,表示「再加勾這個會剩幾篇」
                if base[i] if k == "tech_tags" else self._match(m, f, skip=k):
                    cond[k].update(vals)
        out = {k: sorted(({"v": v, "n": cond[k][v]} for v in allv[k]),
                         key=lambda d: (-d["n"], -allv[k][d["v"]]))
               for k in keys}
        sub_by_topic: dict[str, list[dict]] = {}
        for item in out.pop("subtopics", []):
            cat, sub = item["v"].split("::", 1)
            sub_by_topic.setdefault(cat, []).append({"v": item["v"], "label": sub, "n": item["n"]})
        noted = sum(1 for m in self.meta if m["note_path"])
        return {
            **out,
            "subtopics_by_topic": sub_by_topic,
            "total": len(self.meta),
            "matched": sum(base),
            "llm": sum(1 for m in self.meta if m.get("llm_related") == "yes"),
            "noted": noted,
            "note_status": {
                status: note_counts[status] for status in ("noted", "insight", "abstract")
            },
        }

    def browse(self, confs=None, types=None, topics=None, subtopics=None, tech_tags=None,
               benchmarks=None, llm_only=False, note_only=False, note_status="",
               kw="", sort="conf", offset=0, limit=40) -> dict:
        """結構化篩選瀏覽(純 metadata,不呼叫 LLM)。"""
        f = self._filters(confs, types, topics, subtopics, tech_tags, benchmarks,
                          llm_only, note_only, note_status, kw)
        hits = [m for m in self.meta if self._match(m, f)]
        type_order = {"oral": 0, "spotlight": 1, "highlight": 2, "poster": 3,
                      "findings": 4, "workshop": 5}

        def year(m):
            y = re.search(r"(20\d\d)", m["venue"])
            return int(y.group(1)) if y else 0
        if sort == "type":
            hits.sort(key=lambda m: (type_order.get(m["type"], 9), m["venue"]))
        elif sort == "title":
            hits.sort(key=lambda m: m["title"].lower())
        elif sort == "year":  # 年度新→舊,同年依會議、形式
            hits.sort(key=lambda m: (-year(m), m["venue"],
                                     type_order.get(m["type"], 9)))
        else:  # conf
            hits.sort(key=lambda m: (m["venue"], type_order.get(m["type"], 9)))
        total = len(hits)
        page = hits[offset:offset + limit]
        return {"total": total, "offset": offset, "limit": limit,
                "results": [{**{k: m.get(k, "") for k in
                              ("conf", "id", "title", "title_zh", "venue", "type", "topic",
                               "insight", "note_path", "url", "pdf_url", "path",
                               "llm_related")},
                             "category": category_of(m),
                             "subcategory": m.get("subcategory") or "",
                             "tech_tags": m.get("tech_tags") or [],
                             "benchmarks": m.get("benchmarks") or [],
                             "score": ""} for m in page]}

    def stats(self) -> dict:
        by_topic: dict = {}
        for m in self.meta:
            t = category_of(m)
            d = by_topic.setdefault(t, Counter())
            d[m["venue"]] += 1
        return {
            "total": len(self.meta),
            "by_conf": dict(Counter(m["venue"] for m in self.meta)),
            "by_type": dict(Counter(m["type"] for m in self.meta)),
            "by_topic": {t: dict(c) for t, c in
                         sorted(by_topic.items(), key=lambda kv: -sum(kv[1].values()))},
            "llm_related": sum(1 for m in self.meta if m.get("llm_related") == "yes"),
            "with_note": sum(1 for m in self.meta if m["note_path"]),
        }

    def paper_detail(self, conf: str, pid: str) -> dict | None:
        i = self.by_key.get(f"{conf}:{pid}")
        if i is None:
            return None
        m = dict(self.meta[i])
        # 相關論文:向量近鄰 top-5(去重去自身)
        sims = self.emb @ self.emb[i]
        order = np.argsort(-sims)
        rel, seen = [], {norm_title(m["title"])}
        for j in order[1:50]:
            mj = self.meta[j]
            nt = norm_title(mj["title"])
            if nt in seen:
                continue
            seen.add(nt)
            rel.append({"conf": mj["conf"], "id": mj["id"], "title": mj["title"], "title_zh": mj.get("title_zh", ""),
                        "venue": mj["venue"], "type": mj["type"],
                        "score": round(float(sims[j]), 3),
                        "note": bool(mj["note_path"])})
            if len(rel) >= 5:
                break
        m["related"] = rel
        # 筆記全文(有的話)
        if m["note_path"]:
            p = resolve_note(m["note_path"])
            try:
                if p is not None:
                    m["note_md"] = p.read_text()[:80000]
            except Exception:  # noqa: BLE001
                pass
        return m

    def route(self, q: str) -> dict:
        """一次 LLM call:路由 + 轉英文檢索詞 + 抽字面關鍵詞 + 抽過濾條件。"""
        import json
        default = {"route": "lookup", "query_en": q, "keywords": [],
                   "confs": [], "types": [], "llm_only": False}
        try:
            reply = self.chat(ROUTER_SYS, q, 700)
            m = re.search(r"\{.*\}", reply, re.S)
            r = json.loads(m.group(0)) if m else {}
            return {**default, **{k: v for k, v in r.items() if v not in (None, "")}}
        except Exception:  # noqa: BLE001
            return default

    def _pass_filters(self, m: dict, confs, types, llm_only) -> bool:
        if confs and m["conf"] not in confs:
            return False
        if types and m["type"] not in types:
            return False
        if llm_only and m.get("llm_related") != "yes":
            return False
        return True

    def hybrid(self, query_en: str, keywords: list[str], confs=None, types=None,
               llm_only=False, topk: int = 10, raw_query: str = "") -> list[dict]:
        """RRF 融合 vector rank 與 lexical rank(標題命中 ×3);title 去重。
        lexical keywords = LLM 抽的 keywords ∪ 使用者原始 query 的字面 token
        (含 BAR-RAG 這類連字號方法名縮寫),故即使 router/LLM 失效仍能字面命中。"""
        kws = [k.lower() for k in list(keywords) + _lex_tokens(raw_query) if len(k) >= 3]
        kws = list(dict.fromkeys(kws))  # 去重、保序
        try:
            vscore = self.emb @ self._emb_query(query_en)
            vrank = {int(i): r for r, i in enumerate(np.argsort(-vscore))}
            vec_ok = True
        except Exception:  # noqa: BLE001 — embedding 後端掛掉時降級為純 lexical
            vscore = np.zeros(len(self.meta))
            vrank = {}
            vec_ok = bool(kws)  # 無向量又無關鍵詞 → 無從檢索
        lex = np.zeros(len(self.meta))
        if kws:
            for i in range(len(self.meta)):
                lex[i] = sum(3.0 if k in self.lc_title[i] else
                             (1.0 if k in self.lc_all[i] else 0.0) for k in kws)
        lrank = {int(i): r for r, i in enumerate(np.argsort(-lex))}
        # RRF 融合;lexical 加 1.5× 權重,讓精確方法名命中壓過模糊的向量近鄰。
        # 向量後端掛掉時(vec_ok=False)只計 lexical。
        fused = [((1.0 / (60 + vrank[i]) if vec_ok and i in vrank else 0.0)
                  + (1.5 / (60 + lrank[i]) if kws and lex[i] > 0 else 0.0), i)
                 for i in range(len(self.meta))]
        fused.sort(reverse=True)
        out, seen = [], set()
        for _, i in fused:
            m = self.meta[i]
            if not self._pass_filters(m, confs, types, llm_only):
                continue
            nt = norm_title(m["title"])
            if nt in seen:
                continue
            seen.add(nt)
            out.append({**m, "score": round(float(vscore[i]), 4),
                        "lex_hits": int(lex[i])})
            if len(out) >= topk:
                break
        return out

    def scan(self, keywords: list[str], confs=None, types=None,
             llm_only=False, mode: str = "any") -> list[dict]:
        """確定性全庫掃描(title+abstract 關鍵詞比對,title 去重)。
        mode="all":每個關鍵詞都要命中(計數題用,防「LLM agent」被拆開高估);
        mode="any":任一命中(主題總覽用,重 recall)。"""
        kws = [k.lower() for k in keywords if len(k) >= 3]
        out, seen = [], set()
        for i, m in enumerate(self.meta):
            if not self._pass_filters(m, confs, types, llm_only):
                continue
            hits = sum(1 for k in kws if k in self.lc_all[i])
            if mode == "all" and kws:
                ok = hits == len(kws)
            elif mode == "most" and len(kws) >= 2:
                ok = hits >= 2
            else:
                ok = bool(hits)
            if not kws or ok:
                nt = norm_title(m["title"])
                if nt in seen:
                    continue
                seen.add(nt)
                out.append({**m, "score": hits,
                            "lex_hits": hits})
        out.sort(key=lambda r: (-r["lex_hits"], r["conf"]))
        return out

    NAV_SYS = ("You are navigating a hierarchical topic tree of research papers to find "
               "nodes relevant to a query. Given numbered candidate nodes, reply with ONLY "
               "a JSON array of the numbers of relevant nodes (max 2), e.g. [3,7]. "
               "Reply [] if none are relevant.")

    def tree_navigate(self, query_en: str, max_calls: int = 4,
                      cap: int = 400) -> tuple[list[int], list[str]]:
        """PageIndex 式導航:LLM 逐層選節點(≤2/層,≤max_calls 次呼叫),
        回傳 (候選 paper idx 池, 走過的路徑標籤)。"""
        import json
        if not self.tax:
            return [], []

        def descendants(n):
            out = list(self.tax_nodes.get(n["id"], []))
            for c in n.get("children", []):
                out += descendants(c)
            return out

        queue = [({"name": "", "children": self.tax}, [])]  # (node, path)
        papers: list[int] = []
        paths: list[str] = []
        calls = 0
        while queue and calls < max_calls and len(papers) < cap:
            node, path = queue.pop(0)
            kids = node.get("children", [])
            if not kids:
                papers += self.tax_nodes.get(node["id"], [])
                paths.append(" / ".join(path))
                continue
            def _menu_line(i, c):
                ex = "、".join(g["name"] for g in c.get("children", [])[:3])
                return (f"{i+1}. {c['name']} ({c['count']} papers"
                        + (f"; 含: {ex}" if ex else "") + ")")
            menu = "\n".join(_menu_line(i, c) for i, c in enumerate(kids[:40]))
            calls += 1
            try:
                reply = self.chat(self.NAV_SYS,
                                  f"Query: {query_en}\n\nNodes:\n{menu}", 400)
                m = re.search(r"\[[\d,\s]*\]", reply)
                picks = json.loads(m.group(0)) if m else []
            except Exception:  # noqa: BLE001
                picks = []
            for pnum in picks[:2]:
                if isinstance(pnum, int) and 1 <= pnum <= len(kids[:40]):
                    child = kids[pnum - 1]
                    if child.get("children") and calls < max_calls:
                        queue.append((child, path + [child["name"]]))
                    else:  # 葉 or 呼叫額度盡:收整個子樹
                        papers += descendants(child)
                        paths.append(" / ".join(path + [child["name"]]))
        return papers[:cap], paths

    def concept_answer(self, query: str) -> dict | None:
        """概念型問題(路線之爭/演進/共識):向量找最相關概念,答其合成層。"""
        if not self.concepts:
            return None
        if not re.search(r"路線|之爭|分歧|共識|演進|趨勢|差異|對比|流派|哪些方[法向]|發展",
                         query):
            return None
        v = self._emb_query(query)
        cids = list(self.concepts)
        cvecs = []
        id2row = {str(m["id"]): i for i, m in enumerate(self.meta)}
        for cid in cids:
            idxs = [id2row[str(p)] for p in self.concepts[cid]["papers"] if str(p) in id2row]
            cvecs.append(self.emb[idxs].mean(0) if idxs else np.zeros(self.emb.shape[1]))
        cvecs = np.asarray(cvecs)
        cvecs = cvecs / np.maximum(np.linalg.norm(cvecs, axis=1, keepdims=True), 1e-9)
        top = np.argsort(-(cvecs @ v))[:3]
        blocks = []
        used = []
        for ti in top:
            c = self.concepts[cids[ti]]
            used.append(c["name"])
            blocks.append(f"【概念:{c['name']}({c['size']} 篇)】\n"
                          f"上位洞見:{c['key_insight']}\n共識:{c.get('consensus','')}\n"
                          f"分歧:{c.get('divergence','')}\n演進:{c.get('evolution','')}")
        ans = self.chat(
            "你是研究綜述員。根據下面已整合的概念層(共識/分歧/演進),回答使用者的"
            "『路線/趨勢/對比』型問題(繁體中文),重點呈現不同技術路線的對立與共通,"
            "引用概念名。不要只列論文。",
            f"問題:{query}\n\n" + "\n\n".join(blocks))
        return {"answer": ans, "concept_names": used, "mode": "concept"}

    def ask(self, query: str, confs=None, types=None, llm_only=False,
            topk: int = 10) -> dict:
        ca = self.concept_answer(query)
        if ca:
            return {**ca, "sources": [], "route": "concept"}
        r = self.route(query)
        confs = confs or r["confs"] or None
        types = types or r["types"] or None
        llm_only = llm_only or bool(r["llm_only"])
        kws = r.get("keywords") or []

        if r["route"] in ("count", "aggregate") and kws:
            tree_paths: list[str] = []
            hits = []
            if r["route"] == "aggregate":
                # PageIndex 優先:主題總覽題先走樹導航——分類節點=該主題的
                # 策展完整集,比關鍵詞 ANY 掃描(「LLM」一詞匹配三千篇)乾淨得多
                try:
                    pool, tree_paths = self.tree_navigate(r["query_en"], cap=600)
                except Exception:  # noqa: BLE001
                    pool = []
                # 品質守門:樹池 top10 的語意貼合度若明顯輸給全庫平面 top10,
                # 代表領航員拐錯分支 → 放棄樹,退回掃描(20B 領航會迷路)
                if pool:
                    v = self._emb_query(r["query_en"])
                    pool_top = sorted(float(self.emb[i] @ v) for i in set(pool))[-10:]
                    flat_top = np.sort(self.emb @ v)[-10:]
                    if (sum(pool_top) / len(pool_top)) < (float(flat_top.mean()) - 0.05):
                        pool, tree_paths = [], []
                if 10 <= len(pool) <= 600:
                    seen_t = set()
                    for i in pool:
                        m = self.meta[i]
                        if not self._pass_filters(m, confs, types, llm_only):
                            continue
                        nt = norm_title(m["title"])
                        if nt in seen_t:
                            continue
                        seen_t.add(nt)
                        hits.append({**m, "score": "", "lex_hits": 0})
                else:
                    tree_paths = []
            if not hits and r["route"] == "aggregate":
                # 樹被守門拒絕 → 語意池彙整:向量 top-60(cos≥0.55)當調查集。
                # 關鍵詞掃描對語意型總覽天生不合(ANY 過寬/AND 過嚴),只留給 count。
                v = self._emb_query(r["query_en"])
                scores = self.emb @ v
                order = np.argsort(-scores)
                seen_t = set()
                for i in order:
                    if float(scores[i]) < 0.55 or len(hits) >= 60:
                        break
                    m = self.meta[i]
                    if not self._pass_filters(m, confs, types, llm_only):
                        continue
                    nt = norm_title(m["title"])
                    if nt in seen_t:
                        continue
                    seen_t.add(nt)
                    hits.append({**m, "score": round(float(scores[i]), 3), "lex_hits": 0})
                query = query + "(彙整來源:語意檢索池 cos≥0.55,非完整枚舉——總數為下界)"
            if not hits:
                # count 路由:AND 嚴匹配,掛零退 ANY 並註記
                hits = self.scan(kws, confs, types, llm_only, mode="all")
                if not hits:
                    hits = self.scan(kws, confs, types, llm_only, mode="any")
                    query = query + "(注意:嚴格 AND 匹配為 0,以下是寬鬆 ANY 匹配結果)"
            by_conf = Counter(h["venue"] for h in hits)
            by_type = Counter(h["type"] for h in hits)
            table = "\n".join(
                f"[{n+1}] {h['title']}({h['venue']} {h['type']};{h['topic']})"
                for n, h in enumerate(hits[:100]))
            src_note = (f"分類樹節點:{';'.join(tree_paths)}" if tree_paths
                        else f"關鍵詞:{'、'.join(kws)}")
            stats = (f"總數:{len(hits)}({src_note})\n"
                     f"依會議:{dict(by_conf)}\n依形式:{dict(by_type)}"
                     + ("\n(清單只列前 100,統計為全量)" if len(hits) > 100 else ""))
            ans = self.chat(AGG_SYS, f"問題:{query}\n\n=== 統計 ===\n{stats}\n\n"
                                     f"=== 完整匹配清單 ===\n{table or '(無匹配)'}")
            return {"answer": ans, "sources": hits[:50], "route": r["route"],
                    "keywords": kws, "total": len(hits), "tree_paths": tree_paths}

        hits = self.hybrid(r["query_en"], kws, confs, types, llm_only,
                           topk=max(topk, 8), raw_query=query)
        # PageIndex 樹導航融合:樹選出的候選池與 hybrid 結果做 RRF
        tree_paths: list[str] = []
        try:
            pool, tree_paths = self.tree_navigate(r["query_en"])
        except Exception:  # noqa: BLE001
            pool = []
        if pool:
            v = self._emb_query(r["query_en"])
            pool_scored = sorted(((float(self.emb[i] @ v), i) for i in set(pool)),
                                 reverse=True)
            tree_hits = []
            seen_t = set()
            for s, i in pool_scored:
                m = self.meta[i]
                if not self._pass_filters(m, confs, types, llm_only):
                    continue
                nt = norm_title(m["title"])
                if nt in seen_t:
                    continue
                seen_t.add(nt)
                tree_hits.append({**m, "score": round(s, 4)})
                if len(tree_hits) >= topk:
                    break
            # RRF 融合兩個排名
            rank_h = {norm_title(h["title"]): n for n, h in enumerate(hits)}
            rank_t = {norm_title(h["title"]): n for n, h in enumerate(tree_hits)}
            by_title = {norm_title(h["title"]): h for h in hits + tree_hits}
            fused = sorted(by_title.items(),
                           key=lambda kv: -(1 / (60 + rank_h.get(kv[0], 999))
                                            + 1 / (60 + rank_t.get(kv[0], 999))))
            hits = [h for _, h in fused[:max(topk, 8)]]
        ctx = "\n\n".join(
            f"[{n+1}] {h['title']}({h['venue']} {h['type']};主題 {h['topic']})\n"
            + (f"核心洞見:{h['insight']}\n" if h.get("insight") else "")
            + f"{(h['abstract'] or '(無摘要)')[:1200]}"
            for n, h in enumerate(hits))
        ans = self.chat(ASK_SYS, f"問題:{query}\n\n=== 檢索結果 ===\n{ctx}")
        return {"answer": ans, "sources": hits, "route": r["route"],
                "keywords": kws, "tree_paths": tree_paths}
