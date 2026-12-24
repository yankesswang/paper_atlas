"""主題整合(agent 版):讓 LLM agent 實際閱讀同一子主題的論文筆記,再寫跨論文整合。

舊版(topic_synthesis.py)是把每篇筆記截前幾百字塞進一個 prompt → 只看得到 TL;DR,整合很淺。
這版分四段:

  ① read   精讀:每篇筆記全文 → 結構化「閱讀卡」(問題/做法/機制/設定/帶條件的數字結果/限制)
             cache/agent_cards/<paper>.json,跨主題共用,只讀一次
  ② agent  調查:context 只放每篇一行摘要,agent 用工具決定要讀什麼
             get_cards / read_section / search / relations → set_routes(方法路線,須涵蓋每篇)
             → record_finding(帶引用的發現)→ finish
  ③ write  撰寫:「方法路線」由 set_routes 直接生成(保證每篇都在、連結正確);
             其餘章節由 LLM 依 agent 的發現撰寫,章節格式與前端 TopicDigest 相容
  ④ verify 驗證:句子裡的數字必須出現在它引用的論文筆記中;不符的句子交給 LLM 修一次

寫入 topics(style="agent", agent={...統計})、notes/00_主題整合/<conf>/<主題>.md;
完整過程(工具呼叫、發現、驗證)存 cache/agent_runs/<conf>/<主題>.json。

用法:
  python -m pipelines.knowledge.topic_agent read --conf emnlp2026 [--topic 名稱 | --all] [--workers 3]
  python -m pipelines.knowledge.topic_agent run  --conf emnlp2026 --topic "LLM-as-a-Judge 評估機制與基準"
  python -m pipelines.knowledge.topic_agent run  --conf emnlp2026 --all [--workers 2] [--force]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

from pipelines.paths import ROOT
from tagging import config
from tagging.llm import parse_json
from rag.db import get_db
from pipelines.knowledge.synthesis_critic import critique_topic_markdown
from pipelines.knowledge.topic_snapshots import save_topic_snapshot
from pipelines.knowledge.topic_synthesis import (NOTES_DIR, TOPIC_ROOT, _clean, _short, digest, escape_table_links,
                             fix_links, load, tldr)
from tagging.terms import TERM_RULE  # noqa: E402  技術術語保留英文,見 tagging/terms.py

CARD_DIR = ROOT / "cache" / "agent_cards"
RUN_DIR = ROOT / "cache" / "agent_runs"
STYLE = "agent"
INVESTIGATE_STEPS = 16    # 調查階段輪數上限
FILL_STEPS = 6            # 補齊階段輪數上限
CROSS_KINDS = frozenset({"consensus", "conflict", "insight"})
CTX_CHARS = 10500         # 對話累積超過就把較早的工具結果截短（適配 8192/slot 與多併發環境）
SECTIONS = {"TL;DR": r"^## TL;DR", "背景": r"^# 一、", "直覺": r"^# 二、", "方法": r"^# 三、", "實驗": r"^# 四、",
            "發現": r"^# 五、", "圖表": r"^# 六、", "侷限": r"^# 七、", "應用": r"^# 八、"}


# ───────────────────────── 共用 ─────────────────────────
def note_text(path: Path) -> str:
    """筆記正文:去 frontmatter、系統生成的融合/連結區塊、圖片與圖說。"""
    t = path.read_text()
    t = re.sub(r"^---\n.*?\n---\n", "", t, flags=re.S)
    t = re.sub(r"<!--fusion:start-->.*", "", t, flags=re.S)
    t = re.sub(r"<!--links:start-->.*?<!--links:end-->", "", t, flags=re.S)
    return _clean(t)


def section(path: Path, name: str) -> str:
    t = note_text(path)
    pat = SECTIONS.get(name)
    if not pat:
        return ""
    m = re.search(pat + r"[^\n]*\n(.*?)(?=^# |\Z)" if name != "TL;DR" else pat + r"[^\n]*\n(.*?)(?=^#{1,2} |\Z)",
                  t, re.S | re.M)
    return m.group(1).strip() if m else ""


def _complete(messages: list[dict], max_tokens: int, tools: list[dict] | None = None, tries: int = 7) -> dict:
    """POST chat/completions,回傳 message。
    LM Studio 的 context 是所有同時進行的請求共用的 KV 快取:別的請求佔滿或節點上下文較小時會回
    「Context size / Context Length / 上下文上限」—— 等一下重試;若因 length 截斷導致空回應也自動放大上限重試。"""
    cur_max = max_tokens
    headers = {
        "Content-Type": "application/json",
        "X-GCC-Source": os.environ.get("TAG_GCC_SOURCE", "paper-atlas"),
        "X-GCC-Priority": os.environ.get("GCC_PRIORITY", "10"),
    }
    for i in range(tries):
        # Qwen3 推理模型在 temperature=0.0 貪婪解碼下容易在 <think> 陷入反覆猶豫的死循環，需微溫＋輕量 presence_penalty
        body = {"model": config.CHAT_MODEL, "temperature": 0.35 if tools else 0.45,
                "presence_penalty": 0.4, "max_tokens": cur_max, "messages": messages}
        if tools:
            body["tools"] = tools
        if config.REASONING_EFFORT:
            body["reasoning_effort"] = config.REASONING_EFFORT
            if config.REASONING_EFFORT.strip().lower() in ("off", "none"):
                body["think"] = False
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        try:
            req = Request(f"{config.CHAT_API}/chat/completions", data=data, headers=headers)
            with urlopen(req, timeout=300) as r:
                choice = json.load(r)["choices"][0]
            msg = choice["message"]
            if (not (msg.get("content") or "").strip() and not msg.get("tool_calls")
                    and choice.get("finish_reason") == "length" and i < tries - 1):
                cur_max = min(int(cur_max * 1.4), 9000)
                print(f"    LLM empty on length limit, retry with max_tokens={cur_max}", flush=True)
                continue
            return msg
        except HTTPError as e:
            msg = e.read().decode(errors="replace")[:300]
            low = msg.lower()
            busy = ("context size" in low) or ("context length" in low) or ("上下文上限" in msg) or e.code >= 500
            if not busy or i == tries - 1:
                raise RuntimeError(f"HTTP {e.code}: {msg}") from None
            wait = min(20 * (i + 1), 90)
            print(f"    LLM busy/ctx ({e.code}), retry in {wait}s", flush=True)
            time.sleep(wait)
        except (URLError, TimeoutError, ConnectionError) as e:
            if i == tries - 1:
                raise
            time.sleep(15 * (i + 1))
    raise RuntimeError("unreachable")


def chat_tools(messages: list[dict], tools: list[dict], max_tokens: int = 4000) -> dict:
    return _complete(messages, max_tokens, tools)


def chat_text(system: str, user: str, max_tokens: int) -> str:
    return (_complete([{"role": "system", "content": system}, {"role": "user", "content": user}],
                      max_tokens).get("content") or "").strip()


def chat_json(system: str, user: str, max_tokens: int) -> dict:
    parsed = parse_json(chat_text(system, user, max_tokens))
    if isinstance(parsed, list):
        parsed = next((x for x in parsed if isinstance(x, dict)), {})
    return parsed if isinstance(parsed, dict) else {}


# ───────────────────────── ① 精讀 ─────────────────────────
CARD_SYS = """你是研究助理,精讀一篇論文的完整筆記,整理成「閱讀卡」供之後跨論文比較使用。
只根據筆記內容,不得編造;數字要逐字抄自筆記,並寫清楚它成立的條件(模型、資料集、設定)。
只輸出 JSON:
{"one_line":"≤60 字:這篇做了什麼、最關鍵的結果(帶數字)",
 "problem":"它要解決的具體問題(≤80 字)",
 "approach":"方法類型標籤(4–12 字,如「統計校準」「Rubric 結構化」「新基準」)",
 "mechanism":"核心做法怎麼運作(≤160 字,白話)",
 "setup":"用了哪些模型、資料集、基準(≤80 字)",
 "results":[{"claim":"結論","number":"關鍵數字","condition":"成立條件"}],
 "limits":["≤60 字的限制"],
 "keywords":["英文或中文關鍵詞"]}
results 最多 4 條、limits 最多 2 條、keywords 最多 6 個。"""
CARD_SYS += TERM_RULE


def read_card(pid: str, n: dict, force: bool = False) -> dict:
    f = CARD_DIR / (re.sub(r"[^\w.-]", "_", pid) + ".json")
    if f.exists() and not force:
        return json.loads(f.read_text())
    text = note_text(n["path"])[:6500]  # 控制在 ~3.5k tokens 內，避免在 8k context 節點被 thinking 吃光額度
    card: dict = {}
    for _ in range(3):
        try:
            card = chat_json(CARD_SYS, f"論文:{n['title']}\n\n=== 筆記正文 ===\n{text}", max_tokens=3200)
            if card.get("one_line"):
                break
        except Exception as e:  # noqa: BLE001
            print(f"    card retry {pid}: {str(e)[:80]}", flush=True)
    if not card.get("one_line"):  # 退回:用筆記的 TL;DR / 精讀摘要
        d = digest(n["path"])
        card = {"one_line": re.sub(r"\s+", " ", tldr(n["path"]))[:120], "problem": " ".join(d["problem"])[:200],
                "approach": "", "mechanism": d["idea"][:300], "setup": "", "results": [], "limits": d["limits"][:2],
                "keywords": [], "fallback": True}
    card["title"] = n["title"]
    CARD_DIR.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(card, ensure_ascii=False, indent=1))
    return card


def read_all(pids: list[str], N: dict, workers: int, force: bool = False) -> dict[str, dict]:
    out, t0 = {}, time.time()
    todo = [p for p in pids if force or not (CARD_DIR / (re.sub(r"[^\w.-]", "_", p) + ".json")).exists()]
    for p in pids:
        if p not in todo:
            out[p] = read_card(p, N[p])
    if todo:
        print(f"  read: {len(todo)} notes to read ({len(pids) - len(todo)} cached)", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(read_card, p, N[p], force): p for p in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            out[futs[fu]] = fu.result()
            if i % 10 == 0 or i == len(todo):
                print(f"  read {i}/{len(todo)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return out


# ───────────────────────── ② agent 調查 ─────────────────────────
AGENT_SYS = """你是資深研究員,要為研究子主題「{name}」寫跨論文整合。這個子主題有 {n} 篇論文(代號 P1–P{n}),
下方只給每篇的一行極簡摘要;**你必須實際呼叫工具閱讀完整閱讀卡與原文章節後才能記錄發現**。

工具:
- get_cards(papers):看幾篇的完整閱讀卡(含設定、所有結果、限制)。一次最多 8 篇。
- read_section(paper, section):讀某篇筆記原文的一個章節(TL;DR/背景/直覺/方法/實驗/發現/圖表/侷限/應用)。
- search(query):在這個子主題所有筆記全文搜尋關鍵詞。
- relations():這些論文之間已驗證的關係(延伸、互補、結論相左…)。
- set_routes(routes, outliers?):把相關論文分成 2–5 條方法路線,每條 {{name, idea, papers}}(每條不可超過 40%);
  若發現有明顯被誤分群、不屬於本主題的離群論文,請放進 outliers:[{{"paper":"P9","reason":"為何不屬本主題"}}],不要硬塞進路線!
- record_finding(kind, text, papers):記下一條發現。kind:
  core(共同的核心問題)/ consensus(≥2 篇跨論文一致結論)/ conflict(≥2 篇真衝突或同目標的不同路線取捨:必須先用 read_section 查核實驗條件!)/
  insight(≥2 篇合看才浮現的具體機制或因果關聯,禁止「兩者互補」式空話)/ open(尚未解決、具體可當研究題目)。
  **硬性門檻**:
  1. consensus / conflict / insight 必須至少引用 2 篇不同論文,不可寫單篇摘要。
  2. 引用的論文必須先用 get_cards 或 read_section 讀過;conflict 至少需對其中 1 篇呼叫過 read_section 查核條件。
  3. 禁止引用已標記為 outliers 的離群論文。
  4. 數字必須來自閱讀卡或你讀到的原文。
- finish():完成調查(若本主題確實無真正衝突,在讀完主要論文並完成其他類發現後即可呼叫)。

工作分三階段,系統會提示你目前在哪一階段:
1. 分路線:呼叫 set_routes(必要時標記 outliers)。
2. 調查:先讀關鍵論文的完整閱讀卡(get_cards),再針對最值得對比的 2–3 個焦點張力用 read_section 查實驗設定與侷限;查到就立刻 record_finding。可以一次呼叫多個工具。
3. 補齊:補足缺漏的跨論文發現,然後 finish。"""
AGENT_SYS += TERM_RULE

TOOLS = [
    {"type": "function", "function": {"name": "get_cards", "description": "看幾篇論文的完整閱讀卡(最多 8 篇)",
     "parameters": {"type": "object", "properties": {"papers": {"type": "array", "items": {"type": "string"},
                                                                 "description": "代號,如 [\"P1\",\"P2\"]"}},
                    "required": ["papers"]}}},
    {"type": "function", "function": {"name": "read_section", "description": "讀某篇筆記原文的一個章節",
     "parameters": {"type": "object", "properties": {
         "paper": {"type": "string"},
         "section": {"type": "string", "enum": list(SECTIONS)}}, "required": ["paper", "section"]}}},
    {"type": "function", "function": {"name": "search", "description": "在子主題所有筆記全文搜尋關鍵詞",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "relations", "description": "列出這些論文之間已驗證的關係",
     "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "set_routes", "description": "把相關論文分成 2–5 條方法路線;明顯誤分群的論文放進 outliers",
     "parameters": {"type": "object", "properties": {
         "routes": {"type": "array", "items": {"type": "object", "properties": {
             "name": {"type": "string"}, "idea": {"type": "string"},
             "papers": {"type": "array", "items": {"type": "string"}}}, "required": ["name", "idea", "papers"]}},
         "outliers": {"type": "array", "description": "可選:明顯不屬於本主題的誤分群論文",
                      "items": {"type": "object", "properties": {
                          "paper": {"type": "string"}, "reason": {"type": "string"}},
                          "required": ["paper", "reason"]}}},
         "required": ["routes"]}}},
    {"type": "function", "function": {"name": "record_finding", "description": "記下一條有依據的跨論文發現",
     "parameters": {"type": "object", "properties": {
         "kind": {"type": "string", "enum": ["core", "consensus", "conflict", "insight", "open"]},
         "text": {"type": "string"}, "papers": {"type": "array", "items": {"type": "string"}}},
         "required": ["kind", "text", "papers"]}}},
    {"type": "function", "function": {"name": "finish", "description": "完成調查",
     "parameters": {"type": "object", "properties": {}}}},
]


class TopicAgent:
    def __init__(self, t: dict, N: dict, cards: dict, edges: list[dict]):
        self.t = t
        self.ps = [p for p in t["papers"] if p in N]
        self.N, self.cards = N, cards
        self.alias = {f"P{i + 1}": p for i, p in enumerate(self.ps)}
        self.rev = {p: a for a, p in self.alias.items()}
        pset = set(self.ps)
        self.edges = [e for e in edges if e["source_paper_id"] in pset and e["target_paper_id"] in pset]
        self.routes: list[dict] = []
        self.outliers: list[dict] = []      # [{"paper": pid, "reason": str}]
        self.routes_ok = False
        self.findings: list[dict] = []
        self.trace: list[dict] = []
        self.cards_read: set[str] = set()   # 呼叫過 get_cards 的論文
        self.deep_read: set[str] = set()    # 呼叫過 read_section 的論文
        self.seen: set[str] = set()         # cards_read | deep_read
        self.done = False
        self.phase = ""

    def _pid(self, a: str) -> str | None:
        a = str(a).strip().upper()
        return self.alias.get(a if a.startswith("P") else f"P{a}")

    def _papers(self, xs) -> list[str]:
        return list(dict.fromkeys(p for p in (self._pid(x) for x in (xs or [])) if p))

    def _outlier_set(self) -> set[str]:
        return {o["paper"] for o in self.outliers}

    def _routed_papers(self) -> list[str]:
        out_set = self._outlier_set()
        return [p for p in self.ps if p not in out_set]

    # ---- 工具實作 ----
    def get_cards(self, papers=None, **_) -> str:
        out = []
        for p in self._papers(papers)[:8]:
            c = self.cards.get(p, {})
            self.cards_read.add(p)
            self.seen.add(p)
            res = "; ".join(f"{r.get('claim', '')}({r.get('number', '')};{r.get('condition', '')})"
                            for r in c.get("results") or [])
            out.append(f"[{self.rev[p]}] {_short(self.N[p]['title'])}\n問題:{c.get('problem', '')}\n"
                       f"做法({c.get('approach', '')}):{c.get('mechanism', '')}\n設定:{c.get('setup', '')}\n"
                       f"結果:{res}\n限制:{';'.join(c.get('limits') or [])}")
        return "\n\n".join(out) or "找不到這些代號"

    def read_section(self, paper="", section="", **_) -> str:
        p = self._pid(paper)
        if not p:
            return "找不到這個代號"
        self.deep_read.add(p)
        self.seen.add(p)
        s = globals()["section"](self.N[p]["path"], section)
        return (s[:2500] + ("\n…(截斷)" if len(s) > 2500 else "")) or f"這篇沒有「{section}」章節"

    def search(self, query="", **_) -> str:
        terms = [w for w in re.split(r"[\s,，、]+", str(query).lower()) if len(w) >= 2]
        if not terms:
            return "請給關鍵詞"
        hits = []
        for p in self.ps:
            t = note_text(self.N[p]["path"])
            low = t.lower()
            score = sum(low.count(w) for w in terms)
            if score:
                i = min((low.find(w) for w in terms if w in low), default=0)
                hits.append((score, p, re.sub(r"\s+", " ", t[max(0, i - 120): i + 220])))
        hits.sort(reverse=True)
        return "\n".join(f"[{self.rev[p]}] (命中 {s}) …{snip}…" for s, p, snip in hits[:6]) or "沒有命中"

    def relations(self, **_) -> str:
        return "\n".join(f"{self.rev[e['source_paper_id']]} —{e['relation']}→ {self.rev[e['target_paper_id']]}:"
                         f"{str(e.get('insight', ''))[:160]}" for e in self.edges[:40]) or "這些論文之間沒有已驗證的關係"

    def set_routes(self, routes=None, outliers=None, **_) -> str:
        rs, used = [], set()
        for r in routes or []:
            ps = [p for p in self._papers(r.get("papers")) if p not in used]
            used.update(ps)
            if ps and r.get("name"):
                rs.append({"name": str(r["name"]).strip(), "idea": str(r.get("idea", "")).strip(), "papers": ps})
        outs: list[dict] = []
        for o in outliers or []:
            if isinstance(o, str):
                p, reason = self._pid(o), "與本子主題關聯較弱"
            elif isinstance(o, dict):
                p = self._pid(o.get("paper") or "")
                reason = str(o.get("reason") or "與本子主題關聯較弱").strip()
            else:
                continue
            if p and p not in used:
                used.add(p)
                outs.append({"paper": p, "reason": reason})

        max_out = max(1, int(len(self.ps) * 0.3)) if len(self.ps) >= 4 else 0
        too_many_out = len(outs) > max_out or (len(self.ps) - len(outs)) < min(2, len(self.ps))
        self.routes = rs
        self.outliers = outs
        routed_n = sum(len(r["papers"]) for r in rs)
        miss = [self.rev[p] for p in self.ps if p not in used]
        cap = max(8, int(max(routed_n, 1) * 0.45))
        big = [f"{r['name']}({len(r['papers'])} 篇)" for r in rs if len(r["papers"]) > cap]
        min_routes = 1 if routed_n <= 2 else 2
        self.routes_ok = not miss and not big and not too_many_out and min_routes <= len(rs) <= 6
        msg = f"已設定 {len(rs)} 條路線" + (f"、標記 {len(outs)} 篇離群論文。" if outs else "。")
        if miss:
            msg += f"尚未分配:{', '.join(miss)}。"
        if big:
            msg += f"這些路線太大(上限 {cap} 篇),請依做法差異拆開:{'、'.join(big)}。"
        if too_many_out:
            msg += f"outliers 過多(上限 {max_out} 篇),請只放真正誤分群的論文。"
        return msg + ("全部論文都已分配。" if self.routes_ok else "請重新呼叫 set_routes。")

    def record_finding(self, kind="", text="", papers=None, **_) -> str:
        ps = self._papers(papers)
        text = str(text or "").strip()
        if not text or not ps:
            return "需要 text 與至少一篇依據論文"
        routed_n = len(self._routed_papers())
        # 1. 禁止把已標記為離群的論文混入跨論文發現
        out_set = self._outlier_set()
        bad_out = [self.rev[p] for p in ps if p in out_set]
        if bad_out and kind != "open":
            return f"拒絕：{', '.join(bad_out)} 已標記為 outliers（離群論文），不可納入「{kind}」發現。"
        # 2. 跨論文類型必須至少引用 2 篇不同論文（避免單篇摘要冒充綜合）
        if kind in CROSS_KINDS and routed_n >= 2 and len(ps) < 2:
            return f"拒絕：kind={kind} 是跨論文綜合，必須至少依據 2 篇不同論文（目前僅 {len(ps)} 篇）；單篇細節已由方法路線呈現。"
        # 3. 調查階段硬性閱讀閘門：必須先用 get_cards 或 read_section 讀過才允許記錄
        unread = [self.rev[p] for p in ps if p not in self.seen]
        if unread and self.phase == "investigate":
            return (f"拒絕：你還沒讀過 {', '.join(unread)} 的完整閱讀卡或章節。"
                    f"請先呼叫 get_cards({json.dumps(unread)}) 或 read_section 查核細節，再記錄此發現。")
        # 4. 衝突/分歧發現必須至少對其中 1 篇讀過原文章節，避免拿一行摘要臆測矛盾
        if kind == "conflict" and self.phase == "investigate" and not any(p in self.deep_read for p in ps):
            return (f"拒絕：記錄 conflict 前，必須先對 {', '.join(self.rev[p] for p in ps)} 至少一篇呼叫 "
                    "read_section(section='實驗' 或 '方法' 或 '侷限') 查核條件是否真的相左。")

        self.findings.append({"kind": kind, "text": text, "papers": ps})
        cnt = {k: sum(f["kind"] == k for f in self.findings) for k in ("core", "consensus", "conflict", "insight", "open")}
        warn = f"(注意:{', '.join(unread)} 尚未細讀,請確認依據)" if unread else ""
        return f"已記錄。目前:{cnt}{warn}"

    def finish(self, **_) -> str:
        miss = self._missing(strict_conflict=False)
        min_read = min(len(self._routed_papers()), max(3, int(len(self._routed_papers()) * 0.4)))
        if self.phase == "investigate" and len(self.seen) < min_read:
            return f"尚未達最低閱讀覆蓋率（目前僅細讀 {len(self.seen)}/{min_read} 篇），請先用 get_cards / read_section 閱讀更多關鍵論文。"
        if self.phase == "investigate" and miss:
            return f"還缺少必要發現 {miss}，請補足後再 finish。"
        self.done = True
        return "完成"

    # ---- 迴圈 ----
    QUOTA = {"core": 2, "consensus": 3, "conflict": 2, "insight": 3, "open": 3}

    def _quota(self) -> dict[str, int]:
        n = len(self._routed_papers())
        if n <= 6:
            return {"core": 2, "consensus": 2, "conflict": 1, "insight": 2, "open": 2}
        if n <= 12:
            return {"core": 2, "consensus": 3, "conflict": 1, "insight": 3, "open": 2}
        return dict(self.QUOTA)

    def _brief(self, p: str) -> str:
        c = self.cards.get(p, {})
        r = c.get("results") or []
        compact = len(self.ps) > 25
        res = ";".join(f"{x.get('claim', '')}({x.get('number', '')})" for x in r[:(1 if compact else 2)])
        p_cap, r_cap = (45, 75) if compact else (80, 160)
        return (f"{self.rev[p]}. {_short(self.N[p]['title'])}|{c.get('approach', '')[:40]}|{str(c.get('one_line', ''))[:70]}"
                f"|問題:{str(c.get('problem', ''))[:p_cap]}|結果:{res[:r_cap]}")

    def _step(self, msgs: list[dict], step: int, only: str | None = None) -> bool:
        """一輪:呼叫模型、執行工具。only=只開放這個工具(例如路線階段只能 set_routes)。回傳模型是否有呼叫工具。"""
        self._trim(msgs)
        tools = [t for t in TOOLS if not only or t["function"]["name"] == only]
        try:
            m = chat_tools(msgs, tools)
        except Exception as e:  # noqa: BLE001
            self.trace.append({"step": step, "error": str(e)[:200]})
            return False
        calls = m.get("tool_calls") or []
        msgs.append({"role": "assistant", "content": m.get("content") or "", **({"tool_calls": calls} if calls else {})})
        names = {t["function"]["name"] for t in TOOLS}
        for c in calls:
            fn = c["function"]["name"]
            try:
                args = json.loads(c["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            try:
                res = getattr(self, fn)(**args) if fn in names else f"沒有工具 {fn}"
            except TypeError as e:
                res = f"參數錯誤:{e}"
            self.trace.append({"step": step, "phase": self.phase, "tool": fn, "args": args, "result": str(res)[:300]})
            msgs.append({"role": "tool", "tool_call_id": c.get("id", ""), "content": str(res)})
        return bool(calls)

    def _missing(self, strict_conflict: bool = True) -> dict[str, int]:
        q_map = self._quota()
        have = {k: sum(f["kind"] == k for f in self.findings) for k in q_map}
        out = {k: q - have[k] for k, q in q_map.items() if have[k] < q}
        if not strict_conflict:
            out.pop("conflict", None)
        return out

    def run(self) -> None:
        name = self.t["name"]
        cards = "\n".join(self._brief(p) for p in self.ps)
        msgs = [{"role": "system", "content": AGENT_SYS.format(name=name, n=len(self.ps))},
                {"role": "user", "content": f"子主題:{name}\n分組理由:{self.t.get('why', '')}\n\n"
                                            f"=== 一行極簡摘要(代號|標題|做法|摘要|問題|結果) ===\n{cards}\n\n"
                                            "【階段 1:分路線】請呼叫 set_routes,把相關論文分成 2–5 條方法路線;明顯誤分群不屬本主題的放進 outliers。"}]
        step = 0
        # 階段 1:路線
        self.phase = "routes"
        for _ in range(4):
            self._step(msgs, step, only="set_routes")
            step += 1
            if self.routes_ok:
                break
            if not self.routes_ok:
                msgs.append({"role": "user", "content": "路線還不合格,請依上面的提示重新呼叫 set_routes。"})
        # 階段 2:調查（預先注入已驗證跨論文關係，並強制先讀卡片與章節再記發現）
        self.phase = "investigate"
        rel_block = self.relations() if self.edges else "（尚無預先驗證的論文關係）"
        min_read = min(len(self._routed_papers()), max(3, int(len(self._routed_papers()) * 0.4)))
        msgs.append({"role": "user", "content": (
            f"【階段 2:調查】先看下方既有跨論文關係提示，再針對最關鍵的 2–3 個焦點張力用 get_cards（至少讀 {min_read} 篇）"
            f"與 read_section 查證實驗條件與侷限，查到就 record_finding。\n"
            f"目標配額:{self._quota()}（consensus/conflict/insight 必須各引用 ≥2 篇；若確實無真衝突可改記路線取捨）。\n\n"
            f"=== 既有已驗證論文關係 ===\n{rel_block[:1500]}"
        )})
        since = 0
        for _ in range(INVESTIGATE_STEPS):
            n0 = len(self.findings)
            if not self._step(msgs, step):
                msgs.append({"role": "user", "content": "請用工具（get_cards / read_section / record_finding）繼續調查或記錄發現。"})
            step += 1
            since = 0 if len(self.findings) > n0 else since + 1
            if self.done or (not self._missing() and len(self.seen) >= min_read):
                break
            if since >= 4:
                msgs.append({"role": "user", "content": f"你已經 {since} 輪沒有成功記錄發現。請先用 get_cards/read_section 讀完關鍵論文並呼叫 record_finding。"
                                                        f"還缺:{self._missing()}"})
                since = 0
        # 階段 3:補齊
        self.phase = "fill"
        for _ in range(FILL_STEPS):
            miss = self._missing()
            if not miss:
                break
            msgs.append({"role": "user", "content": f"【階段 3:補齊】還缺這些跨論文發現:{miss}。請直接呼叫 record_finding 補上"
                                                    "(consensus/conflict/insight 仍須至少引用 2 篇；依據要來自你讀過的閱讀卡或原文)。"})
            self._step(msgs, step)
            step += 1

    @staticmethod
    def _trim(msgs: list[dict]) -> None:
        total = sum(len(str(m.get("content") or "")) for m in msgs)
        for m in msgs[2:]:
            if total <= CTX_CHARS:
                break
            if m["role"] == "tool" and len(m["content"]) > 200:
                total -= len(m["content"]) - 120
                m["content"] = m["content"][:120] + "…(較早的結果已截短)"


# ───────────────────────── ③ 撰寫（拆成兩段輕量呼叫，避免推理模型單次思考超時） ─────────────────────────
WRITE_PART1_SYS = """你是資深研究員,把 agent 已經查核好的調查發現潤飾為前半段整合筆記(繁體中文、Obsidian markdown)。
規則:
- 只用素材中的事實與數字,不得編造;提到論文用短代號 [P1]、[P2](系統會自動展開成連結)。
- 條列格式一律「- **粗體重點**：1–2 句說明 [P1]、[P2]」。不用表格,不輸出「方法路線」。
- 「主要發現」每條綜合 ≥2 篇;同一數字不要跨節重複抄寫。

依序輸出(不要其他標題):
## 一句話
(1–2 句總結本主題解決什麼與進展)
## 核心問題
(2–3 條)
## 主要發現
(3–4 條,每條 ≥2 篇)
## 分歧與取捨
(1–3 條,區分真衝突、條件差異或工程取捨)"""
WRITE_PART1_SYS += TERM_RULE

WRITE_PART2_SYS = """你是資深研究員,把 agent 已經查核好的洞見與開放問題潤飾為後半段整合筆記(繁體中文、Obsidian markdown)。
規則:
- 只用素材中的事實與數字,不得編造;提到論文用短代號 [P1]、[P2](系統會自動展開成連結)。
- 「合看才得到的洞見」與「尚未解決」條列格式「- **粗體重點**：1–2 句說明 [P1]、[P2]」;洞見必須講具體機制,禁寫「兩者互補」。
- 「從哪讀起」選 3–5 篇,格式「- [P?]：一句具體閱讀理由」。

依序輸出(不要其他標題):
## 合看才得到的洞見
(2–3 條)
## 尚未解決
(2–3 條,具體可當研究題目)
## 從哪讀起
(3–5 條)"""
WRITE_PART2_SYS += TERM_RULE

# 保留相容別名
WRITE_SYS = WRITE_PART1_SYS

FIX_SYS = """你是嚴謹的編輯。下面這些句子引用的數字,在它引用的論文筆記中找不到。
參考提供的論文閱讀卡,逐句修正:數字改成卡片中正確的值;找不到依據就刪掉該數字、改成定性描述。
保留 [[連結]] 原樣與條列格式。只輸出 JSON:{"fixes":[{"old":"原句","new":"修正後的句子"}]}"""


def link(n: dict) -> str:
    return f"[[{n['stem']}|{_short(n['title'])}]]"


def _expand_aliases(md: str, agent: TopicAgent) -> str:
    """把撰寫階段使用的短代號 [P1] / [P1, P2] 確定性展開為 [[stem|short_title]]。"""
    def repl_group(m: re.Match) -> str:
        inner = m.group(1)
        codes = re.findall(r"P\d+", inner)
        links = [link(agent.N[agent.alias[c]]) for c in codes if c in agent.alias]
        return "、".join(links) if links else m.group(0)

    # 先展開 [P1, P2] / [P1、P2] / [P1]
    md = re.sub(r"\[(P\d+(?:\s*[,，、]\s*P\d+)*)\]", repl_group, md)
    # 補展開未加方括號但獨立出現的 P1（避開 [[...]] 內部）
    parts = re.split(r"(\[\[[^\]]+\]\])", md)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(
            r"(?<![A-Za-z0-9_\[])(P\d+)(?![A-Za-z0-9_\]])",
            lambda m: link(agent.N[agent.alias[m.group(1)]]) if m.group(1) in agent.alias else m.group(0),
            parts[i],
        )
    return "".join(parts)


def write(agent: TopicAgent) -> str:
    N, cards = agent.N, agent.cards
    al = lambda p: link(N[p])  # noqa: E731
    byk: dict[str, list[str]] = {}
    for f in agent.findings:
        byk.setdefault(f["kind"], []).append(f"- {f['text']} (依據:{'、'.join(f'[{agent.rev[p]}]' for p in f['papers'])})")
    label = {"core": "核心問題", "consensus": "多篇一致", "conflict": "看似矛盾", "insight": "合看才有的洞見", "open": "尚未解決"}
    out_set = agent._outlier_set()
    routed_ps = [p for p in agent.ps if p not in out_set]
    briefs = "\n".join(f"- [{agent.rev[p]}] {_short(N[p]['title'])}:{cards.get(p, {}).get('one_line', '')[:100]}" for p in routed_ps)
    routes = "\n".join(f"- {r['name']}:{r['idea'][:120]}({len(r['papers'])} 篇)" for r in agent.routes)

    mats1 = "\n\n".join(f"### {label[k]}\n" + "\n".join(byk[k]) for k in ("core", "consensus", "conflict") if k in byk)
    user1 = f"子主題:{agent.t['name']}\n\n=== 方法路線 ===\n{routes}\n\n=== 調查發現（前半） ===\n{mats1}"
    part1 = ""
    for _ in range(2):
        part1 = chat_text(WRITE_PART1_SYS, user1[:8000], max_tokens=5000)
        if "## 主要發現" in part1 or "## 一句話" in part1:
            break

    mats2 = "\n\n".join(f"### {label[k]}\n" + "\n".join(byk[k]) for k in ("insight", "open") if k in byk)
    user2 = f"子主題:{agent.t['name']}\n\n=== 調查發現（後半） ===\n{mats2}\n\n=== 路線論文一覽（供從哪讀起挑選） ===\n{briefs}"
    part2 = ""
    for _ in range(2):
        part2 = chat_text(WRITE_PART2_SYS, user2[:8000], max_tokens=5000)
        if "## 合看才得到的洞見" in part2 or "## 尚未解決" in part2:
            break

    def _clean_part(s: str) -> str:
        s = re.sub(r"^```(?:markdown)?\s*|\s*```$", "", (s or "").strip())
        s = re.sub(r"^# [^\n]*\n+", "", s)
        s = re.sub(r"^## 方法路線.*?(?=^## |\Z)", "", s, flags=re.S | re.M)
        return s.strip()

    md = "\n\n".join(p for p in (_clean_part(part1), _clean_part(part2)) if p)
    md = _expand_aliases(md, agent)
    # 方法路線:直接由 agent 的 set_routes 生成,沒被分配且非離群的論文補到最相近的路線
    rts = [dict(r, papers=list(r["papers"])) for r in agent.routes] or [{"name": "相關論文", "idea": "", "papers": []}]
    placed = {p for r in rts for p in r["papers"]} | out_set
    for p in agent.ps:
        if p in placed:
            continue
        cents = [np.mean([N[q]["v"] for q in r["papers"]], axis=0) if r["papers"] else None for r in rts]
        sims = [-9 if c is None else float(N[p]["v"] @ c) for c in cents]
        rts[int(np.argmax(sims))]["papers"].append(p)
    blocks = []
    for r in rts:
        rows = "\n".join(f"- {al(p)}:{cards.get(p, {}).get('one_line', '').strip()}" for p in r["papers"])
        idea_clean = re.sub(
            r"(?<![A-Za-z0-9_])(P\d+)(?![A-Za-z0-9_])",
            lambda m: _short(N[agent.alias[m.group(1)]]["title"], 28) if m.group(1) in agent.alias else m.group(0),
            r["idea"],
        )
        blocks.append(f"### {r['name']}\n{idea_clean}\n{rows}")
    route_md = "## 方法路線\n\n" + "\n\n".join(blocks) + "\n\n"
    m = re.search(r"^## 主要發現", md, re.M)
    md = md[:m.start()] + route_md + md[m.start():] if m else md + "\n\n" + route_md
    if agent.outliers:
        out_rows = "\n".join(f"- {al(o['paper'])}：{o['reason']}" for o in agent.outliers if o["paper"] in N)
        if out_rows:
            md = md.rstrip() + "\n\n## 關聯較弱／建議重分類論文\n\n" + out_rows
    return fix_links(md, [N[p] for p in agent.ps])


# ───────────────────────── ④ 驗證 ─────────────────────────
NUM = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(%|×|x|倍|分|點|pp)?")


def _nums(s: str) -> set[str]:
    s = re.sub(r"\[\[[^\]]*\]\]", "", s)
    return {m.group(1) for m in NUM.finditer(s) if not re.fullmatch(r"[1-9]|20\d\d", m.group(1))}


def unsupported(md: str, agent: TopicAgent) -> list[dict]:
    """含數字、且帶 [[連結]] 的句子:數字必須出現在被引用論文的筆記全文中。"""
    by_stem = {agent.N[p]["stem"]: p for p in agent.ps}
    texts: dict[str, str] = {}
    out = []
    body = re.sub(r"^## 方法路線.*?(?=^## |\Z)", "", md, flags=re.S | re.M)  # 路線列來自閱讀卡,另外處理
    for ln in body.split("\n"):
        stems = [s.strip() for s in re.findall(r"\[\[([^\]|\\]+)", ln)]
        ps = [by_stem[s] for s in stems if s in by_stem]
        nums = _nums(ln)
        if not ps or not nums:
            continue
        src = "".join(texts.setdefault(p, note_text(agent.N[p]["path"])) for p in ps)
        bad = sorted(n for n in nums if n not in src)
        if bad:
            out.append({"line": ln, "bad": bad, "papers": ps})
    return out


def repair(md: str, bad: list[dict], agent: TopicAgent) -> str:
    if not bad:
        return md
    ref = "\n".join(f"- {_short(agent.N[p]['title'])}:" + json.dumps(agent.cards.get(p, {}).get("results", []),
                                                                     ensure_ascii=False)[:600]
                    for p in {p for b in bad for p in b["papers"]})
    user = "=== 有問題的句子 ===\n" + "\n".join(f"- 句子:{b['line']}\n  找不到的數字:{'、'.join(b['bad'])}" for b in bad[:20]) + \
           f"\n\n=== 論文閱讀卡(結果) ===\n{ref}"
    try:
        j = chat_json(FIX_SYS, user[:12000], max_tokens=6000)
    except Exception as e:  # noqa: BLE001
        print(f"    repair failed: {str(e)[:80]}", flush=True)
        return md
    for fx in j.get("fixes") or []:
        old, new = str(fx.get("old", "")).strip(), str(fx.get("new", "")).strip()
        if old and new and old in md:
            md = md.replace(old, new, 1)
    return md


# ───────────────────────── 主流程 ─────────────────────────
def run_topic(db, conf: str, t: dict, N: dict, edges: list[dict], workers: int) -> str:
    t0 = time.time()
    ps = [p for p in t["papers"] if p in N]
    cards = read_all(ps, N, workers)
    agent = TopicAgent({**t, "papers": ps}, N, cards, edges)
    agent.run()
    tools_used = [x["tool"] for x in agent.trace if "tool" in x]
    if not agent.findings:
        return f"  !! {t['name']}: agent 沒有記錄任何發現({len(tools_used)} 次工具呼叫),未寫入"
    md = write(agent)
    if "## 主要發現" not in md or "## 合看才得到的洞見" not in md:
        return f"  !! {t['name']}: 撰寫不完整（缺少核心章節），保留舊版未寫入以便續跑"
    # 對抗式審稿 + Surgical Patch（抓假洞見、假衝突、漏反例、重複車軲轆，再做數字驗證）
    critic_cards = [
        {
            "title": _short(N[p]["title"]),
            "results": "; ".join(f"{r.get('claim', '')}({r.get('number', '')};{r.get('condition', '')})"
                                 for r in (cards.get(p, {}).get("results") or [])),
            "limits": "; ".join(cards.get(p, {}).get("limits") or []),
        }
        for p in agent._routed_papers()
    ]
    md, critic_report = critique_topic_markdown(
        t["name"], md, critic_cards, {N[p]["stem"] for p in ps}, chat_json
    )
    bad0 = unsupported(md, agent)
    md = fix_links(repair(md, bad0, agent), [N[p] for p in ps])
    bad1 = unsupported(md, agent)
    md = escape_table_links(md)

    now = datetime.now(timezone.utc)
    tid = f"topic:{conf}:{t['name']}"
    rel = f"{TOPIC_ROOT}/{conf}/{t['name']}.md"
    stats = {"steps": len({x['step'] for x in agent.trace}), "tool_calls": len(tools_used),
             "papers_read": len(agent.seen), "cards_read": len(agent.cards_read), "deep_read": len(agent.deep_read),
             "papers": len(ps), "outliers": len(agent.outliers), "findings": len(agent.findings),
             "routes": len(agent.routes), "critic": critic_report,
             "unsupported_before": len(bad0), "unsupported_after": len(bad1),
             "model": config.CHAT_MODEL, "seconds": round(time.time() - t0), "ran_at": now.isoformat()}
    why = t.get("why") or t.get("summary", "")
    fm = ("---\n" f'title: "{t["name"]}"\n' "type: topic\n" "generated: true\n" f"generator: agent\n" f"scope: {conf}\n"
          f"updated: {now:%Y-%m-%d}\n" "tags:\n  - 主題整合\n" "papers:\n" +
          "".join(f'  - "[[{N[p]["stem"]}]]"\n' for p in ps) + "---\n")
    body = (fm + f"# {t['name']}\n\n> [!note] 系統生成的主題整合筆記(agent 閱讀)\n> {why}\n> "
            f"涵蓋 {len(ps)} 篇（路線 {len(agent._routed_papers())} 篇"
            + (f"、離群 {len(agent.outliers)} 篇" if agent.outliers else "")
            + f"）；agent 細讀 {len(agent.seen)} 篇（深讀章節 {len(agent.deep_read)} 篇）、{len(tools_used)} 次工具呼叫\n\n"
            + md + "\n")
    out = NOTES_DIR / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(body)
    prev_doc = db.topics.find_one({"_id": tid})
    save_topic_snapshot(db, prev_doc, new_md=body, reason="topic_agent_upgrade")
    db.topics.update_one({"_id": tid}, {"$set": {
        "name": t["name"], "summary": why, "papers": ps, "scope": conf, "note_path": rel, "md": body,
        "style": STYLE, "agent": stats, "cards": {p: tldr(N[p]["path"]) for p in ps},
        "digests": {p: digest(N[p]["path"]) for p in ps}, "updated_at": now}}, upsert=True)
    rd = RUN_DIR / conf
    rd.mkdir(parents=True, exist_ok=True)
    (rd / f"{t['name']}.json").write_text(json.dumps({
        "topic": t["name"], "stats": stats, "alias": agent.alias, "routes": agent.routes, "outliers": agent.outliers,
        "findings": agent.findings, "critic": critic_report, "trace": agent.trace,
        "unsupported_before": bad0, "unsupported_after": bad1}, ensure_ascii=False, indent=1))
    return (f"  ok {t['name']}: read {len(agent.seen)}/{len(ps)} (deep {len(agent.deep_read)}), {len(tools_used)} tools, "
            f"{len(agent.findings)} findings, {len(agent.routes)} routes/{len(agent.outliers)} out, "
            f"critic {critic_report.get('applied', 0)}/{critic_report.get('proposed', 0)}, "
            f"unsupported {len(bad0)}→{len(bad1)} ({stats['seconds']}s)")


def topics_of(db, conf: str, name: str | None) -> list[dict]:
    plan = json.loads((ROOT / "cache" / f"topics_{conf}_plan.json").read_text())
    ts = [t for t in plan if not name or t["name"] == name]
    if name and not ts:
        raise SystemExit(f"找不到子主題:{name}")
    return ts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["read", "run"])
    ap.add_argument("--conf", default="emnlp2026")
    ap.add_argument("--topic", help="只處理這個子主題(名稱)")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=2, help="read:同時精讀幾篇;run:同時跑幾個主題")
    ap.add_argument("--force", action="store_true", help="read:重讀已有閱讀卡;run:重跑已是 agent 版的主題")
    a = ap.parse_args()
    if not (a.topic or a.all):
        raise SystemExit("請指定 --topic 名稱 或 --all")
    db = get_db()
    N = load(db, a.conf)
    ts = topics_of(db, a.conf, a.topic)
    if a.cmd == "read":
        read_all(sorted({p for t in ts for p in t["papers"] if p in N}), N, a.workers, a.force)
        return
    if not a.force:
        done = {d["name"] for d in db.topics.find({"scope": a.conf, "style": STYLE}, {"name": 1})}
        ts = [t for t in ts if t["name"] not in done]
    edges = list(db.paper_edges.find({"status": "accepted"},
                                     {"source_paper_id": 1, "target_paper_id": 1, "relation": 1, "insight": 1}))
    print(f"{len(ts)} topics to run", flush=True)
    # 每個主題內的精讀平行數:單一主題用 workers(至少 2);多主題平行時每個主題 2 路(總共約 workers×2 個請求)
    inner = 2  # 主題內精讀 2 路;主題之間預設不平行(LM Studio 的 context 由同時進行的請求共用)
    with ThreadPoolExecutor(1 if len(ts) == 1 else a.workers) as ex:
        futs = [ex.submit(run_topic, db, a.conf, t, N, edges, inner) for t in ts]
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                print(f"{fu.result()} | {i}/{len(ts)}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"  !! error: {e} | {i}/{len(ts)}", flush=True)


if __name__ == "__main__":
    main()
