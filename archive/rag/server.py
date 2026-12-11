"""論文 RAG 伺服器 v2(問題形狀路由 + hybrid 檢索 + 彙整表編譯)。

v1(naive topk RAG)實測失效模式與對策——沿用 KG 研究的三條教訓:
  1. 統計/彙整題走向量檢索必死 → 「路由」:count/aggregate 題改走全庫確定性
     掃描(關鍵詞過濾 + 分組計數),把完整清單編譯成表給 LLM(ledger 思想)
  2. 方法名/窄條件是字面 span,向量會漏 → 「hybrid」:lexical 命中(標題×3 加權)
     與向量餘弦做 RRF 融合;router 順便抽 conf/type/llm 過濾條件(metadata-aware)
  3. 官方資料同篇多 event 條目 → title 正規化去重

API:
  GET  /            前端
  POST /api/search  {query,...} → hybrid 檢索
  POST /api/ask     {query,...} → 路由後作答 {answer, sources, route}

啟動:python server.py [--port 8777] [--api http://10.8.22.76:1234/v1]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))
from rag import db  # noqa: E402
EMB_MODEL = "text-embedding-nomic-embed-text-v1.5"
CHAT_MODEL = "gpt-oss-20b"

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

_lock = threading.Lock()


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
    def __init__(self, api: str):
        self.api = api
        self.meta, emb = db.load_meta(with_emb=True)
        self.emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
        assert len(self.meta) == len(self.emb)
        # lexical 索引:小寫 title / title+abstract
        self.lc_title = [m["title"].lower() for m in self.meta]
        self.lc_all = [(m["title"] + " " + m["abstract"] + " "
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
                    ("conf", "id", "title", "venue", "type", "topic", "insight",
                     "note_path", "url", "pdf_url", "abstract", "path")},
                 "score": ""} for i in idxs]

    def _projection(self) -> np.ndarray:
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
                 m["conf"], m["type"], m["topic"].split("->")[0] or "?",
                 m["title"], m["id"], 1 if m["note_path"] else 0]
                for i, m in enumerate(self.meta)]

    def facets(self) -> dict:
        """篩選面板選項(附各值計數)。"""
        from collections import Counter
        tag_counter: Counter = Counter()
        bench_counter: Counter = Counter()
        for m in self.meta:
            for t in (m.get("tech_tags") or []):
                tag_counter[t] += 1
            for b in (m.get("benchmarks") or []):
                bench_counter[b] += 1
        return {
            "benchmarks": [{"v": k, "n": n} for k, n in bench_counter.most_common()],
            "confs": [{"v": k, "n": n} for k, n in
                      Counter(m["venue"] for m in self.meta).most_common()],
            "types": [{"v": k, "n": n} for k, n in
                      Counter(m["type"] for m in self.meta).most_common()],
            "topics": [{"v": k, "n": n} for k, n in
                       Counter((m["topic"].split("->")[0] or "(未分類)")
                               for m in self.meta).most_common()],
            "tech_tags": [{"v": k, "n": n} for k, n in tag_counter.most_common()],
            "total": len(self.meta),
            "llm": sum(1 for m in self.meta if m.get("llm_related") == "yes"),
            "noted": sum(1 for m in self.meta if m["note_path"]),
            "note_status": {
                "noted": sum(1 for m in self.meta if m["note_path"]),
                "insight": sum(1 for m in self.meta
                               if not m["note_path"] and (m.get("insight") or "").strip()),
                "abstract": sum(1 for m in self.meta
                                if not m["note_path"] and not (m.get("insight") or "").strip()),
            },
        }

    def browse(self, confs=None, types=None, topics=None, tech_tags=None,
               benchmarks=None, llm_only=False, note_only=False, note_status="",
               kw="", sort="conf", offset=0, limit=40) -> dict:
        """結構化篩選瀏覽(純 metadata,不呼叫 LLM)。"""
        kw = kw.lower()
        conf_set = set(confs) if confs else None
        type_set = set(types) if types else None
        topic_set = set(topics) if topics else None
        tag_set = set(tech_tags) if tech_tags else None
        bench_set = set(benchmarks) if benchmarks else None
        hits = []
        for m in self.meta:
            if conf_set and m["venue"] not in conf_set:
                continue
            if type_set and m["type"] not in type_set:
                continue
            if topic_set and (m["topic"].split("->")[0] or "(未分類)") not in topic_set:
                continue
            if tag_set and not tag_set.intersection(m.get("tech_tags") or []):
                continue
            if bench_set and not bench_set.intersection(m.get("benchmarks") or []):
                continue
            if llm_only and m.get("llm_related") != "yes":
                continue
            if note_only and not m["note_path"]:
                continue
            if note_status:
                has_note = bool(m["note_path"])
                has_ins = bool((m.get("insight") or "").strip())
                # abstract=純abstract無洞見; insight=有洞見無筆記; noted=有完整筆記
                if note_status == "noted" and not has_note:
                    continue
                if note_status == "insight" and (has_note or not has_ins):
                    continue
                if note_status == "abstract" and (has_note or has_ins):
                    continue
            if kw and kw not in (m["title"] + " " + m["abstract"]
                                 + " " + m.get("insight", "")).lower():
                continue
            hits.append(m)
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
                              ("conf", "id", "title", "venue", "type", "topic",
                               "insight", "note_path", "url", "pdf_url", "path",
                               "llm_related")},
                             "tech_tags": m.get("tech_tags") or [],
                             "benchmarks": m.get("benchmarks") or [],
                             "score": ""} for m in page]}

    def stats(self) -> dict:
        by_topic: dict = {}
        for m in self.meta:
            t = m["topic"].split("->")[0] or "(未分類)"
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
            rel.append({"conf": mj["conf"], "id": mj["id"], "title": mj["title"],
                        "venue": mj["venue"], "type": mj["type"],
                        "score": round(float(sims[j]), 3),
                        "note": bool(mj["note_path"])})
            if len(rel) >= 5:
                break
        m["related"] = rel
        # 筆記全文(有的話)
        if m["note_path"]:
            p = REPO_ROOT / "notes" / m["note_path"]
            try:
                if p.resolve().is_relative_to(
                        (REPO_ROOT / "notes").resolve()):
                    m["note_md"] = p.read_text()[:60000]
            except Exception:  # noqa: BLE001
                pass
        return m

    def _post(self, path: str, body: dict, timeout: int = 300) -> dict:
        req = Request(f"{self.api}{path}", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=timeout) as r:
            return json.load(r)

    def chat(self, system: str, user: str, max_tokens: int = 2500) -> str:
        d = self._post("/chat/completions", {
            "model": CHAT_MODEL, "temperature": 0.0, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]})
        return (d["choices"][0]["message"]["content"] or "").strip()

    def route(self, q: str) -> dict:
        """一次 LLM call:路由 + 轉英文檢索詞 + 抽字面關鍵詞 + 抽過濾條件。"""
        default = {"route": "lookup", "query_en": q, "keywords": [],
                   "confs": [], "types": [], "llm_only": False}
        try:
            reply = self.chat(ROUTER_SYS, q, 700)
            m = re.search(r"\{.*\}", reply, re.S)
            r = json.loads(m.group(0)) if m else {}
            return {**default, **{k: v for k, v in r.items() if v not in (None, "")}}
        except Exception:  # noqa: BLE001
            return default

    def _emb_query(self, q: str) -> np.ndarray:
        v = np.asarray(self._post("/embeddings", {"model": EMB_MODEL, "input": [q]},
                                  timeout=60)["data"][0]["embedding"], dtype=np.float32)
        return v / max(np.linalg.norm(v), 1e-9)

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


STORE: Store | None = None

NOTES_DIR = REPO_ROOT / "notes"
_FIG_CACHE: dict[str, Path] = {}  # 檔名 → 實際路徑(rglob 結果快取)
_FIG_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
              ".gif": "image/gif", ".webp": "image/webp"}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # noqa: A003
        print(f"[{self.address_string()}] {fmt % args}", flush=True)

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        from urllib.parse import parse_qs, urlparse
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            body = (HERE / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif u.path == "/api/map":
            self._json({"points": STORE.map_points()})
        elif u.path == "/api/stats":
            self._json(STORE.stats())
        elif u.path == "/api/tree":
            self._json({"tree": STORE.tax or []})
        elif u.path == "/api/node":
            q = parse_qs(u.query)
            self._json({"papers": STORE.node_papers(q.get("id", [""])[0])})
        elif u.path == "/api/facets":
            self._json(STORE.facets())
        elif u.path == "/api/browse":
            q = parse_qs(u.query)
            def _ml(k):
                v = q.get(k, [""])[0]
                return [x for x in v.split(",") if x] if v else None
            self._json(STORE.browse(
                confs=_ml("confs"), types=_ml("types"), topics=_ml("topics"),
                tech_tags=_ml("tech_tags"), benchmarks=_ml("benchmarks"),
                llm_only=q.get("llm_only", ["0"])[0] == "1",
                note_only=q.get("note_only", ["0"])[0] == "1",
                note_status=q.get("note_status", [""])[0],
                kw=q.get("kw", [""])[0].strip(),
                sort=q.get("sort", ["conf"])[0],
                offset=int(q.get("offset", ["0"])[0]),
                limit=int(q.get("limit", ["40"])[0])))
        elif u.path == "/api/debates":
            # 領域活躍爭論點:competes/refutes 邊(研究選題金礦)
            deb = [e for e in STORE.edges if e["type"] in ("competes", "refutes")]
            self._json({"debates": deb})
        elif u.path == "/api/concepts":
            self._json({"concepts": [
                {k: c[k] for k in ("node_id", "name", "path", "size", "key_insight")}
                for c in sorted(STORE.concepts.values(), key=lambda x: -x["size"])]})
        elif u.path == "/api/concept":
            q = parse_qs(u.query)
            c = STORE.concepts.get(q.get("id", [""])[0])
            if not c:
                self._json({"error": "not found"}, 404)
            else:
                nid = c["node_id"]
                rel = [e for e in STORE.edges if e["a"] == nid or e["b"] == nid]
                self._json({**c, "relations": rel,
                            "papers_detail": STORE.node_papers(nid, limit=100)})
        elif u.path == "/api/paper":
            q = parse_qs(u.query)
            d = STORE.paper_detail(q.get("conf", [""])[0], q.get("id", [""])[0])
            self._json(d or {"error": "not found"}, 200 if d else 404)
        elif u.path.startswith("/figs/"):
            self._serve_fig(u.path[len("/figs/"):])
        else:
            self._json({"error": "not found"}, 404)

    def _serve_fig(self, name: str):
        """筆記內嵌圖檔:依檔名在論文筆記樹的 figs/ 下找(結果快取)。"""
        from urllib.parse import unquote
        name = Path(unquote(name)).name  # 取 basename,防路徑穿越
        p = _FIG_CACHE.get(name)
        if p is None or not p.exists():
            p = next(NOTES_DIR.rglob(f"figs/{name}"), None)
            if p:
                _FIG_CACHE[name] = p
        if p is None or p.suffix.lower() not in _FIG_TYPES:
            self._json({"error": "not found"}, 404)
            return
        data = p.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", _FIG_TYPES[p.suffix.lower()])
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "max-age=86400")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):  # noqa: N802
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n) or b"{}")
            q = str(req.get("query", "")).strip()
            if not q:
                return self._json({"error": "empty query"}, 400)
            confs = req.get("confs") or None
            types = req.get("types") or None
            llm_only = bool(req.get("llm_only"))
            topk = int(req.get("topk") or 10)
            with _lock:
                if self.path == "/api/search":
                    r = STORE.route(q)
                    hits = STORE.hybrid(r["query_en"], r.get("keywords") or [],
                                        confs or r["confs"] or None,
                                        types or r["types"] or None,
                                        llm_only or bool(r["llm_only"]), topk,
                                        raw_query=q)
                    return self._json({"results": hits, "route": r})
                if self.path == "/api/ask":
                    return self._json(STORE.ask(q, confs, types, llm_only, topk))
            return self._json({"error": "unknown endpoint"}, 404)
        except Exception as e:  # noqa: BLE001
            return self._json({"error": str(e)[:300]}, 500)


def main() -> None:
    global STORE
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8777)
    ap.add_argument("--api", default="http://10.8.22.76:1234/v1")
    args = ap.parse_args()
    STORE = Store(args.api)
    print(f"serving on http://0.0.0.0:{args.port}")
    ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
