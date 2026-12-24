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
from .llm import LLMProvider, stream_answer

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

ROUTER_SYS_TMPL = """You are a query router for a papers database (fields: conference, type[oral/spotlight/highlight/poster/findings/main/workshop], category, topic, llm_related, title, abstract).
Output ONLY a JSON object:
{{"route": "lookup|aggregate|count",
 "query_en": "<concise English semantic search query>",
 "keywords": ["<2-5 English literal keywords/method names for exact matching>"],
 "confs": [], "types": [], "llm_only": false}}
route rules: count = asks how many / 幾篇; aggregate = asks for a complete list/overview/survey of papers on a theme (有哪些/全部/總覽/列出/盤點); lookup = everything else (specific method, comparison, explanation, debate, trend, follow-up).
confs values: {confs_list} — fill ONLY if the user explicitly names conferences. types ONLY if user names oral/spotlight/poster etc. llm_only ONLY if user says LLM-related papers only."""

ROUTER_SYS = ROUTER_SYS_TMPL.format(confs_list="icml2026/neurips2026/neurips2025/iclr2026/emnlp2026/cvpr2026/akbc")

ASK_SYS = """你是頂會論文研究助理。根據提供的「檢索論文」、「跨論文關係洞見」與「主題整合摘要」，用台灣繁體中文回答使用者問題。
規則：
1. **精簡直接、切中重點**：一般問題控制在約 400–800 字，條理清楚即可，不要寫成冗長報告；
2. 引用論文時用 [編號] 標註（僅限清單中出現的編號）；
3. 優先給具體資訊（方法名、會議、核心機制、關鍵數字或侷限）；
4. 若有「跨論文關係洞見」（特別是結論相左、延伸自、不同解法），優先拿來對比；
5. 若為多輪追問，自然銜接前文並只回答追問重點，不要重複前文或扯無關論文；
6. 檢索結果不足就明說，不要編造；
7. **除非使用者主動要求推薦閱讀清單，否則不要在結尾加上「最值得先讀的 2–3 篇及推薦理由」。**"""

AGG_SYS = """你是頂會論文研究助理。下面是資料庫匹配結果的統計與代表清單（前 50 篇，與右側來源欄編號完全一致）。
用繁體中文回答：
1. 先給總數與分佈（依會議／形式），必須使用給定的統計數字，不得自行估計；
2. 再依方法思路或技術路線分組簡述（引用 [編號]，僅限 [1]–[50]）；
3. 若下方附有「跨論文關係洞見」或「主題整合摘要」，請融入說明主要共識、分歧或演進方向；
4. 清單很長時挑代表作說明即可。"""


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


_SHORT_TERMS = frozenset(
    "rl qa kv cv 3d 2d 4d mt ir ml ai dl se kg kd fp lm fm pt io os db ui ux vr ar xr ct mr".split()
)


def _keep_kw(k: str) -> bool:
    kl = k.lower().strip()
    return len(kl) >= 3 or kl in _SHORT_TERMS


def _lex_tokens(text: str) -> list[str]:
    """從使用者原始 query 抽字面 token 供 lexical 比對。
    保留連字號/斜線的方法名縮寫(BAR-RAG、T-RAG、A/B),過濾停用詞。"""
    if not text:
        return []
    toks = re.findall(r"[A-Za-z0-9][A-Za-z0-9/\-]*[A-Za-z0-9]|[A-Za-z0-9]", text)
    return [t for t in toks if t.lower() not in _STOP]



_FIG_EXT = (".png", ".jpg", ".jpeg", ".gif", ".webp")


def _unused_figs(note: Path, md: str, conf: str, pid: str) -> list[str]:
    """這篇論文抽出來、存在筆記旁 figs/ 裡,但筆記正文沒有 ![[…]] 引用的圖檔。
    v1 筆記常把「六、關鍵圖表解讀」寫成「Fig 1 → 2.1」索引行而沒真的嵌圖,圖檔都在卻看不到;
    前端會把這些圖補顯示在六、(總覽圖卡放 TL;DR 下)。檔名前綴:arXiv 圖 arxiv_<id>_*、PDF 抽圖 <conf>_<pid>_*。"""
    if "<!-- official-figures -->" in md:
        return []
    d = note.parent / "figs"
    if not d.is_dir():
        return []
    prefixes = {f"{conf}_{pid}_"}
    m = re.search(r"^url:\s*\S*?(\d{4}\.\d{4,5})", md, re.M)
    if m:
        prefixes.add("arxiv_" + m.group(1).replace(".", "_") + "_")
    embedded = set(re.findall(r"!\[\[([^\]|]+)", md))
    names = [f.name for f in d.iterdir()
             if f.suffix.lower() in _FIG_EXT and any(f.name.startswith(x) for x in prefixes) and f.name not in embedded]
    # 依圖號自然排序(fig2 在 fig10 前),總覽圖卡排最前
    key = lambda n: (0 if "_overview" in n else 1, [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", n)])  # noqa: E731
    return sorted(names, key=key)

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
        self.emb_profile = "nomic-v1.5"
        self.xy = self._projection()  # 研究地圖:PCA 2D(快取)
        self.by_key = {f"{m['conf']}:{m['id']}": i for i, m in enumerate(self.meta)}
        self.tax, self.tax_nodes = self._load_taxonomy()
        self.concepts, self.edges = self._load_concepts()
        print(f"loaded {len(self.meta)} papers, dim={self.emb.shape[1]}, "
              f"taxonomy nodes={len(self.tax_nodes)}, concepts={len(self.concepts)}")

    # ── LLM 接縫:委派給注入的 provider(取代原 _post/chat/_emb_query) ──
    def chat(self, system: str, user: str, max_tokens: int = 2500, *, model: str | None = None) -> str:
        return self.llm.chat(system, user, max_tokens, model=model)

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
                     "note_path", "url", "pdf_url", "code_url", "abstract", "path")},
                 "score": ""} for i in idxs]

    def _projection(self, blob_key: str = "xy") -> np.ndarray:
        if not self.meta:
            return np.empty((0, 2), dtype=np.float32)
        xy = db.load_array(blob_key)
        if xy is not None and len(xy) == len(self.emb):
            return xy
        c = self.emb - self.emb.mean(0)
        # 共變異 SVD → top-2 主成分
        _, _, vt = np.linalg.svd(c.T @ c)
        xy = (c @ vt[:2].T).astype(np.float32)
        xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0) + 1e-9) * 100
        db.save_array(blob_key, xy)
        return xy

    def switch_embedding(self, profile_id: str, api: str, model: str, send_task: bool = False) -> None:
        """熱切換記憶體內的論文向量矩陣、研究地圖投影與 query embedding 端點。"""
        if profile_id == "nomic-v1.5":
            _, raw_emb = db.load_meta(with_emb=True)
            if len(raw_emb) != len(self.meta):
                raise ValueError(f"nomic 索引筆數 ({len(raw_emb)}) 與論文數 ({len(self.meta)}) 不符")
            emb = raw_emb / np.maximum(np.linalg.norm(raw_emb, axis=1, keepdims=True), 1e-9)
            blob_key = "xy"
        else:
            col = db.get_db().paper_embeddings
            docs = {d["paper_id"]: np.frombuffer(bytes(d["vec"]), dtype=np.float32)
                    for d in col.find({"profile": profile_id}, {"paper_id": 1, "vec": 1})}
            if not docs:
                raise ValueError(f"尚未建立 {profile_id} 的向量索引")
            sample_dim = next(iter(docs.values())).shape[0]
            missing = 0
            rows = []
            for m in self.meta:
                pid = f"{m['conf']}:{m['id']}"
                v = docs.get(pid)
                if v is None or v.shape[0] != sample_dim:
                    rows.append(np.zeros(sample_dim, dtype=np.float32))
                    missing += 1
                else:
                    rows.append(v)
            if missing == len(self.meta):
                raise ValueError(f"{profile_id} 索引沒有對應到任何論文")
            if missing > 0:
                raise ValueError(f"{profile_id} 索引尚未完成（尚缺 {missing} / {len(self.meta)} 篇）")
            raw_emb = np.asarray(rows, dtype=np.float32)
            emb = raw_emb / np.maximum(np.linalg.norm(raw_emb, axis=1, keepdims=True), 1e-9)
            blob_key = f"xy:{profile_id}"
        self.emb = emb
        self.emb_profile = profile_id
        self.xy = self._projection(blob_key=blob_key)
        self.llm.set_embedding(api, model, send_task=send_task)

    def map_points(self) -> list:
        """研究地圖點位(壓縮欄位省流量):[x,y,conf,type,category,title,id,has_note,title_zh,subcategory]"""
        return [[round(float(self.xy[i][0]), 2), round(float(self.xy[i][1]), 2),
                 m["conf"], m["type"], category_of(m),
                 m["title"], m["id"], 1 if m["note_path"] else 0,
                 m.get("title_zh") or "", m.get("subcategory") or ""]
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
                               "insight", "note_path", "url", "pdf_url", "code_url", "path",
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
                    m["note_md"] = p.read_text(encoding="utf-8")
                    m["note_figs"] = _unused_figs(p, m["note_md"], conf, pid)
            except Exception:  # noqa: BLE001
                pass
        return m

    def route(self, q: str, *, history: list[dict] | None = None) -> dict:
        """零延遲規則路由（支援雙語 embedding + 全部會議代碼），僅在純中文計數題時用 realtime 小請求抽英文關鍵詞。"""
        import json
        confs_avail = sorted({m.get("conf", "") for m in self.meta if m.get("conf")})
        ql = q.lower()
        found_confs: list[str] = []
        for c in confs_avail:
            # 同時比對 emnlp2026 與 emnlp 2026
            m_yr = re.match(r"^([a-z]+)(20\d{2})$", c)
            pat = rf"\b{m_yr.group(1)}\s*{m_yr.group(2)}\b" if m_yr else rf"\b{re.escape(c)}\b"
            if re.search(pat, ql):
                found_confs.append(c)
        # 若只寫會議名沒寫年份（如「EMNLP」），自動對應最新一屆
        if not found_confs:
            for prefix in ("emnlp", "neurips", "icml", "iclr", "cvpr"):
                if re.search(rf"\b{prefix}\b", ql):
                    cands = sorted(c for c in confs_avail if c.startswith(prefix))
                    if cands:
                        found_confs.append(cands[-1])

        found_types = [t for t in ("oral", "spotlight", "highlight", "poster", "findings", "workshop")
                       if re.search(rf"\b{t}\b", ql)]
        llm_only = bool(re.search(r"只看\s*llm|僅\s*llm|llm\s*only|llm-related only", ql))

        if re.search(r"幾篇|多少篇|how many|count of", ql):
            r_kind = "count"
        elif re.search(r"有哪些|全部|總覽|列出|盤點|list all|overview|survey|彙整", ql) and not re.search(r"分歧|爭議|對比|比較|路線之爭|差別|差異", ql):
            r_kind = "aggregate"
        else:
            r_kind = "lookup"

        kws = [k for k in _lex_tokens(q) if _keep_kw(k) and not re.fullmatch(r"20\d{2}", k)
               and k.lower() not in {"emnlp", "neurips", "icml", "iclr", "cvpr", "akbc"}]
        kws = list(dict.fromkeys(kws))

        # 若是純中文追問（例如「第 2 篇呢」），拼接上一輪使用者問題幫助檢索
        query_en = q
        if history and len(q.strip()) <= 24:
            prev_users = [h.get("content", "") for h in history if h.get("role") == "user"][-1:]
            if prev_users:
                query_en = f"{prev_users[0]} {q}"

        out = {"route": r_kind, "query_en": query_en, "keywords": kws,
               "confs": found_confs, "types": found_types, "llm_only": llm_only}

        # 僅在 count 題沒有任何英文關鍵詞時，才呼叫一次高優先級短 LLM 抽英文詞供 scan()
        if r_kind == "count" and not kws:
            try:
                reply = self.llm.chat(
                    "Extract 1-3 concise English literal keywords/phrases from the user's paper-counting question. Output JSON only: {\"keywords\": [\"...\"]}",
                    q, 120, sla_class="realtime", priority=10, timeout_seconds=12,
                )
                m = re.search(r"\{.*\}", reply, re.S)
                parsed = json.loads(m.group(0)) if m else {}
                extra_kw = [k for k in (parsed.get("keywords") or []) if isinstance(k, str) and _keep_kw(k)]
                if extra_kw:
                    out["keywords"] = extra_kw[:5]
            except Exception:  # noqa: BLE001
                pass
        return out

    def _pass_filters(self, m: dict, confs, types, llm_only, categories=None, note_only: bool = False) -> bool:
        if confs and m["conf"] not in confs and m.get("venue") not in confs:
            return False
        if types and m["type"] not in types:
            return False
        if categories and category_of(m) not in categories:
            return False
        if note_only and not m.get("note_path"):
            return False
        if llm_only and m.get("llm_related") != "yes":
            return False
        return True

    def hybrid(self, query_en: str, keywords: list[str], confs=None, types=None,
               llm_only=False, topk: int = 10, raw_query: str = "",
               categories=None, note_only: bool = False) -> list[dict]:
        """RRF 融合 vector rank 與 lexical rank(標題命中 ×3);title 去重。
        支援 2 字元常見術語(RL/KV/QA/CV/3D 等),embedding 離線時降級為純 lexical。"""
        kws = [k.lower() for k in list(keywords) + _lex_tokens(raw_query) if _keep_kw(k)]
        kws = list(dict.fromkeys(kws))  # 去重、保序
        try:
            vscore = self.emb @ self._emb_query(query_en)
            vrank = {int(i): r for r, i in enumerate(np.argsort(-vscore))}
            vec_ok = True
        except Exception:  # noqa: BLE001 — embedding 後端掛掉時降級為純 lexical
            vscore = np.zeros(len(self.meta))
            vrank = {}
            vec_ok = False
        lex = np.zeros(len(self.meta))
        if kws:
            for i in range(len(self.meta)):
                lex[i] = sum(3.0 if k in self.lc_title[i] else
                             (1.0 if k in self.lc_all[i] else 0.0) for k in kws)
        lrank = {int(i): r for r, i in enumerate(np.argsort(-lex))}
        fused = [((1.0 / (60 + vrank[i]) if vec_ok and i in vrank else 0.0)
                  + (1.5 / (60 + lrank[i]) if kws and lex[i] > 0 else 0.0), i)
                 for i in range(len(self.meta))]
        fused.sort(reverse=True)
        out, seen = [], set()
        for score_f, i in fused:
            if not vec_ok and score_f <= 0:
                break
            m = self.meta[i]
            if not self._pass_filters(m, confs, types, llm_only, categories=categories, note_only=note_only):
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
             llm_only=False, mode: str = "any", categories=None, note_only: bool = False) -> list[dict]:
        """確定性全庫掃描(title+abstract 關鍵詞比對,title 去重)。"""
        kws = [k.lower() for k in keywords if _keep_kw(k)]
        out, seen = [], set()
        for i, m in enumerate(self.meta):
            if not self._pass_filters(m, confs, types, llm_only, categories=categories, note_only=note_only):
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

    def concept_answer(self, query: str, *, model: str | None = None) -> dict | None:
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
            f"問題:{query}\n\n" + "\n\n".join(blocks), model=model)
        return {"answer": ans, "concept_names": used, "mode": "concept"}

    @staticmethod
    def _note_excerpt(note_path: str, max_chars: int = 900) -> str:
        """讀取深度筆記前段正文（跳過 YAML frontmatter），供 RAG 補充細節。"""
        if not note_path:
            return ""
        p = resolve_note(note_path)
        if not p or not p.is_file():
            return ""
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return ""
        if txt.startswith("---"):
            end = txt.find("\n---", 3)
            if end != -1:
                txt = txt[end + 4:]
        txt = re.sub(r"\n{3,}", "\n\n", txt).strip()
        return txt[:max_chars]

    @staticmethod
    def _gather_figures(sources: list[dict], max_figs: int = 6, per_paper: int = 2) -> list[dict]:
        """從命中論文的筆記中挑出重要圖片（優先總覽圖卡 *_overview 與正文主圖 fig01/fig02，排除附錄圖）。"""
        from urllib.parse import quote
        out: list[dict] = []
        seen_names: set[str] = set()
        for idx, h in enumerate(sources[:8]):
            if len(out) >= max_figs:
                break
            np_ = h.get("note_path") or ""
            if not np_:
                continue
            note_file = resolve_note(np_)
            if not note_file or not note_file.is_file():
                continue
            figdir = note_file.parent / "figs"
            try:
                md = note_file.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            embedded = re.findall(r"!\[\[([^\]|]+)", md)
            cands: list[tuple[str, str]] = []  # (fname, caption)
            remote = {}
            for match in re.finditer(r"!\[原論文圖(?: ([\w.-]+))?\]\((https://arxiv\.org/html/(\d{4}\.\d{4,5}(?:v\d+)?)/[^\s()]+)\)", md):
                name = f"arxiv_{match[3]}_fig{(match[1] or 'x').zfill(2)}"
                if name in remote or name in seen_names:
                    continue
                remote[name] = match[2]
                cap = re.match(r"(?:\s*!\[原論文圖[^\]]*\]\([^\s()]+\))*\s*\*([^*\n]{4,120})\*", md[match.end():])  # 多面板:圖說在最後一格後面
                cands.append((name, cap[1] if cap else f"原論文圖 {match[1] or ''}".strip()))
            for raw_name in embedded:
                fname = Path(raw_name.strip()).name
                if not fname.lower().endswith(_FIG_EXT) or fname in seen_names:
                    continue
                if re.search(r"fig[_ -]?s\d", fname, re.I):
                    continue
                if not (figdir / fname).is_file():
                    continue
                # 嘗試抓緊接在圖後的斜體圖說
                cap = ""
                m_cap = re.search(re.escape(raw_name.strip()) + r"[^\n]*\]\]\s*\n\s*\*([^*\n]{4,120})\*", md)
                if m_cap:
                    cap = m_cap.group(1).strip()
                cands.append((fname, cap))
            # 若筆記沒嵌圖，補掃 _unused_figs
            if not cands:
                for fname in _unused_figs(note_file, md, h.get("conf", ""), str(h.get("id", ""))):
                    if fname not in seen_names and not re.search(r"fig[_ -]?s\d", fname, re.I):
                        cands.append((fname, ""))
            # 排序：_overview 最前，其次自然序
            cands.sort(key=lambda x: (0 if "_overview" in x[0].lower() else 1, x[0].lower()))
            short_t = re.split(r"[:：]", h.get("title_zh") or h.get("title") or "")[0].strip()[:42]
            picked = 0
            for fname, cap in cands:
                if picked >= per_paper or len(out) >= max_figs:
                    break
                seen_names.add(fname)
                kind_lbl = "總覽圖卡" if "_overview" in fname.lower() else "關鍵圖表"
                out.append({
                    "name": fname,
                    "url": remote.get(fname) or f"/figs/{quote(fname)}",
                    "paper_index": idx + 1,
                    "paper_title": short_t,
                    "conf": h.get("conf", ""),
                    "pid": str(h.get("id", "")),
                    "caption": cap or f"{short_t}（{kind_lbl}）",
                })
                picked += 1
        return out

    def _gather_edges_and_topics(self, sources: list[dict], max_edges: int = 8, max_topics: int = 3) -> tuple[list[str], list[str]]:
        """從 MongoDB 撈出與檢索結果相關的高價值跨論文關係洞見（paper_edges）與主題整合摘要（topics）。"""
        if not sources:
            return [], []
        idx_of = {f"{h['conf']}:{h['id']}": i + 1 for i, h in enumerate(sources)}
        pids = list(idx_of.keys())
        database = db.get_db()

        rel_rank = {"contradicts": 0, "builds_on": 1, "same_problem_diff_method": 2, "applies": 3, "complementary": 4}
        rel_zh = {"contradicts": "結論相左", "builds_on": "延伸自", "same_problem_diff_method": "不同解法",
                  "applies": "應用了", "complementary": "互補"}
        raw_edges = list(database.paper_edges.find(
            {"status": "accepted", "$or": [{"source_paper_id": {"$in": pids}}, {"target_paper_id": {"$in": pids}}]},
            {"source_paper_id": 1, "target_paper_id": 1, "relation": 1, "insight": 1, "confidence": 1},
        ).limit(200))
        # 優先保留兩端都在來源內的邊，其次按關係重要度
        raw_edges.sort(key=lambda e: (
            0 if (e["source_paper_id"] in idx_of and e["target_paper_id"] in idx_of) else 1,
            rel_rank.get(e.get("relation", ""), 9),
            -(e.get("confidence") or 0.0),
        ))
        other_ids = {x for e in raw_edges[:max_edges * 2]
                     for x in (e["source_paper_id"], e["target_paper_id"]) if x not in idx_of}
        other_meta = {p["_id"]: p.get("title_zh") or p.get("title") or p["_id"]
                      for p in database.papers.find({"_id": {"$in": list(other_ids)}}, {"title": 1, "title_zh": 1})} if other_ids else {}

        def _ref(pid: str) -> str:
            if pid in idx_of:
                return f"[{idx_of[pid]}]"
            return f"《{other_meta.get(pid, pid)}》"

        edge_lines: list[str] = []
        seen_e: set[tuple[str, str, str]] = set()
        for e in raw_edges:
            if len(edge_lines) >= max_edges:
                break
            r = e.get("relation", "")
            # 非爭議/延伸/不同解法的純互補邊僅在兩端都在來源內時納入
            if r == "complementary" and not (e["source_paper_id"] in idx_of and e["target_paper_id"] in idx_of):
                continue
            key = (e["source_paper_id"], e["target_paper_id"], r)
            if key in seen_e:
                continue
            seen_e.add(key)
            ins = (e.get("insight") or "").strip().replace("\n", " ")
            if ins:
                edge_lines.append(f"- ({rel_zh.get(r, r)}) {_ref(e['source_paper_id'])} ↔ {_ref(e['target_paper_id'])}：{ins[:280]}")

        topic_docs = list(database.topics.find(
            {"scope": "all", "papers": {"$in": pids}},
            {"name": 1, "summary": 1, "papers": 1},
        ))
        pid_set = set(pids)
        topic_docs.sort(key=lambda t: -len(pid_set.intersection(t.get("papers") or [])))
        topic_lines: list[str] = []
        topic_names: list[str] = []
        for t in topic_docs[:max_topics]:
            if len(pid_set.intersection(t.get("papers") or [])) < 1:
                continue
            sm = (t.get("summary") or "").strip().replace("\n", " ")
            if sm:
                topic_names.append(t["name"])
                topic_lines.append(f"- 【{t['name']}】{sm[:260]}")
        return edge_lines, topic_lines

    def prepare_ask(
        self,
        query: str,
        confs=None,
        types=None,
        categories=None,
        note_only: bool = False,
        llm_only: bool = False,
        topk: int = 10,
        model: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> dict:
        """完成路由、檢索、跨論文關係與深度筆記組裝，回傳 (system, messages, meta) 供 chat / stream 共用。"""
        eff_model = (model or "").strip() or getattr(self.llm, "chat_model", "") or None
        hist = [h for h in (history or []) if h.get("role") in ("user", "assistant") and h.get("content")][-6:]
        r = self.route(query, history=hist)
        eff_confs = confs or r["confs"] or None
        eff_types = types or r["types"] or None
        eff_llm_only = llm_only or bool(r["llm_only"])
        kws = [k for k in (r.get("keywords") or []) if _keep_kw(k)]
        embed_warning: str | None = None

        if r["route"] in ("count", "aggregate") and (kws or r.get("query_en")):
            hits: list[dict] = []
            q_note = query
            if r["route"] == "aggregate":
                # 語意池彙整：改用相對分位門檻（適配 EmbeddingGemma 2 與 nomic 等不同相似度分布）
                try:
                    v = self._emb_query(r["query_en"] or query)
                    scores = self.emb @ v
                    order = np.argsort(-scores)
                    if len(order) > 0:
                        top_val = float(scores[order[0]])
                        p98 = float(np.percentile(scores, 98.5)) if len(scores) >= 100 else top_val - 0.14
                        cutoff = max(p98, top_val - 0.14)
                        seen_t: set[str] = set()
                        for i in order:
                            sc = float(scores[i])
                            if sc < cutoff or len(hits) >= 60:
                                break
                            m = self.meta[i]
                            if not self._pass_filters(m, eff_confs, eff_types, eff_llm_only,
                                                      categories=categories, note_only=note_only):
                                continue
                            nt = norm_title(m["title"])
                            if nt in seen_t:
                                continue
                            seen_t.add(nt)
                            hits.append({**m, "score": round(sc, 3), "lex_hits": 0})
                        q_note = f"{query}（彙整來源：語意檢索 top-{len(hits)}，總數為下界）"
                except Exception:  # noqa: BLE001
                    embed_warning = "Embedding 服務暫時無法連線，已自動降級為關鍵詞檢索。"
            if not hits:
                hits = self.scan(kws or _lex_tokens(query), eff_confs, eff_types, eff_llm_only,
                                 mode="all", categories=categories, note_only=note_only)
                if not hits:
                    hits = self.scan(kws or _lex_tokens(query), eff_confs, eff_types, eff_llm_only,
                                     mode="any", categories=categories, note_only=note_only)
                    q_note = f"{query}（注意：嚴格 AND 匹配為 0，以下為寬鬆 ANY 匹配結果）"
            by_conf = Counter(h["venue"] for h in hits)
            by_type = Counter(h["type"] for h in hits)
            shown = hits[:50]  # 與右側欄 sources 數量完全一致，避免出現斷頭引用
            table = "\n".join(
                f"[{n+1}] {h['title']}（{h['venue']} {h['type']}；{category_of(h)}）"
                + (f" — {h['insight'][:120]}" if h.get("insight") else "")
                for n, h in enumerate(shown)
            )
            stats = (
                f"總數：{len(hits)}（關鍵詞：{'、'.join(kws) or '語意檢索'}）\n"
                f"依會議：{dict(by_conf)}\n依形式：{dict(by_type)}"
                + ("\n（清單與右側引用欄僅列前 50 篇，統計為全量）" if len(hits) > 50 else "")
            )
            edge_lines, topic_lines = self._gather_edges_and_topics(shown[:20], max_edges=6, max_topics=2)
            figures = self._gather_figures(shown[:8], max_figs=4, per_paper=1)
            extra = ""
            if topic_lines:
                extra += "\n\n=== 相關主題整合摘要 ===\n" + "\n".join(topic_lines)
            if edge_lines:
                extra += "\n\n=== 跨論文關係洞見 ===\n" + "\n".join(edge_lines)
            user_prompt = f"問題：{q_note}\n\n=== 統計 ===\n{stats}\n\n=== 匹配清單（共列 {len(shown)} 篇） ===\n{table or '(無匹配)'}{extra}"
            messages = [*hist, {"role": "user", "content": user_prompt}]
            return {
                "system": AGG_SYS,
                "messages": messages,
                "model": eff_model,
                "meta": {
                    "sources": shown,
                    "route": r["route"],
                    "model": eff_model,
                    "keywords": kws,
                    "total": len(hits),
                    "tree_paths": [],
                    "edges_used": len(edge_lines),
                    "topics_used": [ln.split("】", 1)[0].lstrip("- 【") for ln in topic_lines],
                    "embed_warning": embed_warning,
                    "figures": figures,
                },
            }

        # lookup 路徑：hybrid 融合（精簡上下文以降低 prefill 延遲）
        search_q = r.get("query_en") or query
        try:
            hits = self.hybrid(search_q, kws, eff_confs, eff_types, eff_llm_only,
                               topk=max(min(topk, 8), 6), raw_query=query,
                               categories=categories, note_only=note_only)
        except Exception:  # noqa: BLE001
            hits = []
        edge_lines, topic_lines = self._gather_edges_and_topics(hits, max_edges=6, max_topics=2)
        figures = self._gather_figures(hits, max_figs=6, per_paper=2)
        blocks = []
        for n, h in enumerate(hits):
            parts = [f"[{n+1}] {h['title']}（{h['venue']} {h['type']}；{category_of(h)}"
                     + (f" / {h['subcategory']}" if h.get("subcategory") else "") + "）"]
            if h.get("insight"):
                parts.append(f"核心洞見：{h['insight']}")
            if h.get("method"):
                parts.append(f"方法：{h['method'][:300]}")
            if h.get("evidence"):
                parts.append(f"證據：{h['evidence'][:200]}")
            excerpt = self._note_excerpt(h.get("note_path", ""), 600) if n < 3 else ""
            if excerpt:
                parts.append(f"筆記摘錄：\n{excerpt}")
            else:
                parts.append(f"摘要：{(h['abstract'] or '(無摘要)')[:650]}")
            blocks.append("\n".join(parts))
        ctx = "\n\n".join(blocks)
        if topic_lines:
            ctx += "\n\n=== 相關主題整合 ===\n" + "\n".join(topic_lines)
        if edge_lines:
            ctx += "\n\n=== 跨論文關係洞見 ===\n" + "\n".join(edge_lines)
        user_prompt = f"問題：{query}\n\n=== 檢索論文 ===\n{ctx or '(無匹配論文)'}"
        messages = [*hist, {"role": "user", "content": user_prompt}]
        return {
            "system": ASK_SYS,
            "messages": messages,
            "model": eff_model,
            "meta": {
                "sources": hits,
                "route": r["route"],
                "model": eff_model,
                "keywords": kws,
                "tree_paths": [],
                "edges_used": len(edge_lines),
                "topics_used": [ln.split("】", 1)[0].lstrip("- 【") for ln in topic_lines],
                "embed_warning": embed_warning,
                "figures": figures,
            },
        }

    def ask(
        self,
        query: str,
        confs=None,
        types=None,
        categories=None,
        note_only: bool = False,
        llm_only: bool = False,
        topk: int = 10,
        model: str | None = None,
        history: list[dict[str, str]] | None = None,
        reasoning_effort: str | None = None,
    ) -> dict:
        prep = self.prepare_ask(
            query, confs=confs, types=types, categories=categories,
            note_only=note_only, llm_only=llm_only, topk=topk, model=model, history=history,
        )
        prep["reasoning_effort"] = reasoning_effort
        ans = "".join(stream_answer(self.llm, prep))
        return {"answer": ans, **prep["meta"]}
