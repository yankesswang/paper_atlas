"""② Canonicalization:候選概念 → 沿用 / 新增 / 進 review。

  正規化名稱
    → 唯一 alias 完全命中且類型相容 → 沿用(alias_exact)
    → type-compatible 召回:向量 top20 ∪ lexical(BM25,中英混合 token)top20
    → RRF rerank,取前 JUDGE_K
    → [已校準且非縮寫] cos ≥ auto_same_cos → 沿用(vector_auto)
    → LLM 判 same / broader / narrower / related / new
    → 保守決策(見 decide)

Pool 是記憶體索引,可從 DB 載入,也可在 dry run 時純記憶體增長(不寫 DB)。
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from . import config
from .llm import chat_obj
from .textnorm import is_acronym, normalize, tokens

# 候選類型 → 可比對的 pool 類型(domain 只會成為 parent,不會被判 same)
COMPAT = {"concept": ("concept", "entity", "domain"),
          "entity": ("entity", "concept", "domain"),
          "task": ("task", "domain"),
          "domain": ("domain",)}


class BM25:
    """可增量加文件的 BM25(rank_bm25 每次加文件都要整個重建)。"""

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs: list[Counter] = []
        self.lens: list[int] = []
        self.df: Counter = Counter()
        self.post: dict[str, list[int]] = defaultdict(list)

    def add(self, toks: list[str]) -> None:
        i = len(self.docs)
        c = Counter(toks)
        self.docs.append(c)
        self.lens.append(len(toks))
        for t in c:
            self.df[t] += 1
            self.post[t].append(i)

    def top(self, q: list[str], k: int) -> list[tuple[int, float]]:
        if not self.docs:
            return []
        n, avg = len(self.docs), (sum(self.lens) / len(self.lens)) or 1
        sc: dict[int, float] = defaultdict(float)
        for t in set(q):
            if t not in self.df:
                continue
            idf = math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))
            for i in self.post[t]:
                tf = self.docs[i][t]
                sc[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lens[i] / avg))
        return sorted(sc.items(), key=lambda x: -x[1])[:k]


@dataclass
class Candidate:
    surface_name: str
    english_name: str = ""
    type: str = "concept"
    definition: str = ""
    evidence: str = ""
    confidence: float = 1.0
    centrality: str = "core"
    vec: np.ndarray | None = None
    aliases: list[str] = field(default_factory=list)   # 原始寫法 / 縮寫:參與 exact 與 lexical 比對

    @property
    def names(self) -> list[str]:
        return list(dict.fromkeys(n for n in (self.surface_name, self.english_name, *self.aliases) if n))


@dataclass
class Decision:
    action: str                      # reuse | new | review
    method: str                      # alias_exact | vector_auto | llm_judge | no_recall | ...
    target: str | None = None        # 沿用 / 關係對象的 tag _id
    relation: str = "new"
    confidence: float = 0.0
    parents: list[str] = field(default_factory=list)
    related: list[str] = field(default_factory=list)
    propose_alias: bool = False      # 沿用時有新寫法 → 進 review,不自動寫 alias
    reason: str = ""
    shortlist: list[dict] = field(default_factory=list)


class Pool:
    def __init__(self):
        self.tags: list[dict] = []
        self.by_id: dict[str, int] = {}
        self.alias_ix: dict[str, set[str]] = defaultdict(set)
        self.vecs: list[np.ndarray] = []
        self.bm25 = BM25()
        self._mat: np.ndarray | None = None

    @classmethod
    def from_db(cls) -> "Pool":
        from . import store
        p = cls()
        for t in store.live_tags():
            v = store.emb_of(t)
            if v is None:
                raise RuntimeError(f"tag {t['_id']} 沒有 {config.EMB_MODEL}/{config.EMB_VERSION} 向量,先跑 reembed")
            p.add(t, v)
        return p

    def add(self, tag: dict, vec: np.ndarray) -> None:
        self.by_id[tag["_id"]] = len(self.tags)
        self.tags.append(tag)
        self.vecs.append(np.asarray(vec, np.float32))
        self._mat = None
        for a in tag["aliases"]:
            self.alias_ix[a["normalized"]].add(tag["_id"])
        self.bm25.add([tok for a in tag["aliases"] for tok in tokens(a["text"])])

    def add_alias(self, tag_id: str, alias: dict) -> None:
        self.tags[self.by_id[tag_id]]["aliases"].append(alias)
        self.alias_ix[alias["normalized"]].add(tag_id)

    def ancestors(self, tid: str) -> set[str]:
        seen, stack = set(), list(self.tags[self.by_id[tid]].get("parents", [])) if tid in self.by_id else []
        while stack:
            p = stack.pop()
            if p in seen or p not in self.by_id:
                continue
            seen.add(p)
            stack += self.tags[self.by_id[p]].get("parents", [])
        return seen

    def reduce_parents(self, parents: list[str]) -> list[str]:
        """transitive reduction:若 p 已是另一個 parent 的祖先,就不必直接掛 p。"""
        ps = list(dict.fromkeys(p for p in parents if p in self.by_id))
        anc = {p: self.ancestors(p) for p in ps}
        return [p for p in ps if not any(p in anc[q] for q in ps if q != p)]

    def map_to_domain(self, c: Candidate, min_conf: float = 0.8) -> Decision | None:
        """寬泛詞(RL、Multimodal、memory)不進 concept 層,但不直接丟:找得到對應 domain 就掛上去。"""
        keys = {normalize(n) for n in c.names}
        dom = [t for t in self.tags if t["type"] == "domain"]
        for t in dom:
            if keys & {a["normalized"] for a in t["aliases"]}:
                return Decision("reuse", "alias_exact:domain", t["_id"], "same", 1.0)
        if c.vec is None or not dom:
            return None
        short = sorted(({"i": self.by_id[t["_id"]], "tag": t, "cos": float(self.vecs[self.by_id[t["_id"]]] @ c.vec),
                         "lex": 0.0, "rrf": 0.0} for t in dom), key=lambda x: -x["cos"])[:config.JUDGE_K]
        d = self._judge(c, short, {**config.thresholds(), "judge_same_conf": 0.0})
        tgt = d.target or (d.parents[0] if d.parents else None)
        if d.relation in ("same", "narrower") and tgt and d.confidence >= min_conf:
            return Decision("reuse", f"domain_map:{d.relation}", tgt, d.relation, d.confidence, reason=d.reason)
        return None

    @property
    def mat(self) -> np.ndarray:
        if self._mat is None:
            self._mat = np.vstack(self.vecs) if self.vecs else np.zeros((0, 1), np.float32)
        return self._mat

    # ── 召回 ──
    def recall(self, c: Candidate) -> list[dict]:
        ok = set(COMPAT.get(c.type, ("concept",)))
        idx_ok = [i for i, t in enumerate(self.tags) if t["type"] in ok]
        if not idx_ok:
            return []
        cos = self.mat @ c.vec if c.vec is not None else np.zeros(len(self.tags))
        vec_rank = sorted(idx_ok, key=lambda i: -cos[i])[:config.RECALL_VECTOR_K]
        q = [tok for n in c.names for tok in tokens(n)]
        lex = [(i, s) for i, s in self.bm25.top(q, config.RECALL_LEXICAL_K * 3)
               if self.tags[i]["type"] in ok][:config.RECALL_LEXICAL_K]
        rrf: dict[int, float] = defaultdict(float)
        for r, i in enumerate(vec_rank):
            rrf[i] += 1 / (60 + r)
        for r, (i, _) in enumerate(lex):
            rrf[i] += 1 / (60 + r)
        lex_s = dict(lex)
        out = [{"i": i, "tag": self.tags[i], "cos": float(cos[i]), "lex": float(lex_s.get(i, 0.0)),
                "rrf": s} for i, s in rrf.items()]
        # rerank:RRF 為主,cos 為次 —— 兩路都命中的排前面
        out.sort(key=lambda x: (-x["rrf"], -x["cos"]))
        return out

    # ── 決策 ──
    def resolve(self, c: Candidate, th: dict | None = None, judge: bool = True) -> Decision:
        th = th or config.thresholds()
        ok = set(COMPAT.get(c.type, ("concept",)))
        keys = {normalize(n) for n in c.names}
        hits = {tid for k in keys for tid in self.alias_ix.get(k, ())
                if self.tags[self.by_id[tid]]["type"] in ok}
        if len(hits) == 1:
            tid = next(iter(hits))
            known = {a["normalized"] for a in self.tags[self.by_id[tid]]["aliases"]}
            return Decision("reuse", "alias_exact", tid, "same", 1.0,
                            propose_alias=bool(keys - known))
        if len(hits) > 1:
            return Decision("review", "alias_ambiguous", reason=f"alias 命中多個 tag: {sorted(hits)}",
                            shortlist=[{"tag_id": t} for t in sorted(hits)])

        rec = self.recall(c)
        if not rec:
            return Decision("new", "no_recall")
        short = rec[:config.JUDGE_K]
        top = short[0]
        thr = th.get("auto_same_cos")
        if (thr is not None and top["cos"] >= thr and top["tag"]["type"] == c.type
                and not any(is_acronym(n) for n in c.names)):
            return Decision("reuse", "vector_auto", top["tag"]["_id"], "same", top["cos"],
                            propose_alias=True, shortlist=_brief(short))
        if not judge:
            return Decision("review", "judge_disabled", shortlist=_brief(short))
        return self._judge(c, short, th)

    def _judge(self, c: Candidate, short: list[dict], th: dict) -> Decision:
        opts = "\n".join(
            f"[{k}] ({s['tag']['type']}) {_display(s['tag'])}"
            f"{' | 別名: ' + ', '.join(a['text'] for a in s['tag']['aliases'][:5]) if s['tag']['aliases'] else ''}"
            f"{' | 定義: ' + s['tag']['definition'] if s['tag'].get('definition') else ''}"
            for k, s in enumerate(short))
        user = (f"新概念:\n  名稱: {' / '.join(c.names)}\n  類型: {c.type}\n"
                f"  定義: {c.definition or '(無)'}\n"
                + (f"  原文: {c.evidence}\n" if c.evidence else "")
                + f"\n既有 tag:\n{opts}")
        try:
            j = chat_obj(JUDGE_SYS, user, max_tokens=600)
        except Exception as e:  # noqa: BLE001
            return Decision("review", "judge_error", reason=str(e)[:200], shortlist=_brief(short))
        rel = str(j.get("relation", "new")).lower()
        conf = float(j.get("confidence") or 0)
        tgt_i = j.get("target")
        tgt = short[tgt_i]["tag"] if isinstance(tgt_i, int) and 0 <= tgt_i < len(short) else None
        pick = lambda key: [short[i]["tag"]["_id"] for i in (j.get(key) or [])  # noqa: E731
                            if isinstance(i, int) and 0 <= i < len(short)]
        parents, related = pick("parents"), pick("related")
        base = dict(method="llm_judge", confidence=conf, reason=str(j.get("reason", ""))[:300],
                    shortlist=_brief(short))
        if rel == "related" and tgt is None and related:
            tgt = self.tags[self.by_id[related[0]]]
        if rel not in config.RELATIONS or (rel in ("same", "narrower", "broader") and tgt is None):
            return Decision("review", **{**base, "method": "judge_invalid", "reason": f"invalid: {j}"[:300]})
        if rel == "same":
            if tgt["type"] == "domain" and c.type != "domain":
                # 細概念被判與寬類別「相同」:可能真同義(檢索增強生成 = RAG),也可能是過度合併
                # (LoRA ≈ LoRA/PEFT)。兩種錯誤代價都高 → 一律 review,不自動合併也不自動新建。
                return Decision("review", **{**base, "method": "llm_judge:domain_same"},
                                relation="same", target=tgt["_id"],
                                parents=self.reduce_parents([tgt["_id"], *parents]), related=related)
            if conf >= th["judge_same_conf"]:
                known = {a["normalized"] for a in tgt["aliases"]}
                return Decision("reuse", **base, target=tgt["_id"], relation="same",
                                propose_alias=bool({normalize(n) for n in c.names} - known))
            return Decision("review", **{**base, "method": "judge_low_conf"}, target=tgt["_id"],
                            relation="same")
        if rel == "narrower":   # 新概念比 target 窄 → target 當 parent(DAG,可多 parent)
            return Decision("new", **base, relation=rel, target=tgt["_id"],
                            parents=self.reduce_parents([tgt["_id"], *parents]), related=related)
        if rel == "broader":    # 新概念比既有的寬 → 改既有 tag 的 parent 需 review
            return Decision("new", **base, relation=rel, target=tgt["_id"],
                            parents=self.reduce_parents([p for p in parents if p != tgt["_id"]]),
                            related=related)
        return Decision("new", **base, relation=rel, target=tgt["_id"] if tgt else None,
                        parents=self.reduce_parents(parents), related=list(dict.fromkeys(
                            ([tgt["_id"]] if tgt and rel == "related" else []) + related)))


JUDGE_SYS = """你是學術概念詞表的維護者。判斷「新概念」與「既有 tag」清單的關係,避免造同義詞,也避免把不同概念錯誤合併。

tag 類型:domain=寬類別(固定詞表);task=研究任務/應用場景(旅遊規劃、訂房代理);
concept=細粒度技術概念;entity=具名模型/演算法/資料集。

relation 定義(新概念相對於 target):
- same:同一概念,只是寫法、語言、縮寫或簡繁不同(例:KV cache compression = KV快取壓縮)
- narrower:新概念是 target 的特例/子類(例:KV cache eviction ⊂ KV cache compression)
- broader:新概念是 target 的上位
- related:有關但不同(例:KV cache 量化 vs KV cache 剔除)
- new:清單中沒有相同或上下位的概念

嚴格規則:
- task 的 same 只限同一任務(旅遊規劃 = Travel Planning);旅遊規劃 vs 行程推薦 是 related,不是 same
- 名稱相近但機制不同 → 不是 same(例:LoRA vs QLoRA;DPO vs PPO;RAG vs GraphRAG 是 narrower)
- 縮寫有歧義時以定義判斷;無法確定時 confidence 要低
- 誤合併比多一個 tag 嚴重:不確定是否 same 時,選 related 或 new
- parents:清單中所有可作為新概念上位類別的編號(可多個,含寬類別 domain)
- related:其他相關但不同的編號

只輸出 JSON:
{"relation": "same|narrower|broader|related|new", "target": <編號或 null>, "confidence": <0-1>,
 "parents": [<編號>], "related": [<編號>], "reason": "<一句話>"}"""


def _display(t: dict) -> str:
    return " / ".join(x for x in (t.get("canonical_zh"), t.get("canonical_en")) if x) or t["_id"]


def _brief(short: list[dict]) -> list[dict]:
    return [{"tag_id": s["tag"]["_id"], "name": _display(s["tag"]), "type": s["tag"]["type"],
             "cos": round(s["cos"], 4), "lex": round(s["lex"], 3)} for s in short]
