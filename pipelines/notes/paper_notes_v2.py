"""新版論文筆記流程:① abstract tag → ② tag 比對 → ③ 筆記(note-paper.md 規範)→ ④ 知識融合。

  ① tagging.extract:title+abstract 抽候選概念(0–6,含 evidence_span / centrality),存 tag_candidates
  ② tagging.resolver:對 tag pool 比對(alias 完全命中 → 向量∪BM25 召回 → LLM 判定)。
     門檻尚未校準、pool 尚未正式遷移 → 結果為 provisional,不寫 tags / tag_assignments,
     決策記在 tag_candidates.resolution(之後正式遷移時可重放)
  ③ 全文:Anthology PDF(有頁碼,evidence 可定位)優先,arXiv HTML 補圖與 caption;
     全文抽取事實 → 驗證 abstract tag(移除只在 related work 出現的、補全文才看得到的方法)
     → 依 note-paper.md 組稿
  ④ 三路召回舊論文:向量(papers.emb, nomic)∪ BM25(title+abstract+insight)∪ tag 重疊(IDF,parent 0.25)
     → RRF top30 → 相似度門檻 + MMR → ≤8 篇;逐篇判關係(O(k),只比新 vs 舊)
     → evidence 必須逐字出自兩邊原文才 accepted;contradicts 需同問題/指標/條件,否則降為 complementary
     → 寫 paper_edges(結構化 evidence)+ 筆記尾端 managed block「附二、跨文獻知識融合(系統生成)」

用法:
  python -m pipelines.notes.paper_notes_v2 --ids emnlp2026:2026.emnlp-industry.62,emnlp2026:2026.emnlp-industry.57
  python -m pipelines.notes.paper_notes_v2 --title "TripScore" --pool-report tagging/reports/migrate_xxx
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from pipelines.notes import paper_notes as pn
from tagging import config as tcfg
from tagging import store
from tagging.extract import _domains, extract_one
from pipelines.notes import note_progress
from tagging.llm import chat_obj, embed as tag_embed, parse_json
from tagging.resolver import BM25, Candidate, Pool
from tagging.textnorm import evidence_in, evidence_ok, fuzzy_find, normalize, tokens

from pipelines.paths import ROOT
from rag import db
from tagging.terms import TERM_RULE  # noqa: E402  技術術語保留英文,見 tagging/terms.py

NOTE_ROOT = Path(os.environ.get("PAPER_VAULT_NOTES_DIR",
                                str(Path.home() / "Documents/arthurwang_DB/AI Knowledge/論文筆記")))
FOLDERS = [
    ("01_Long-Horizon Agent 與自主研究", "長視野任務、自主研究 agent、multi-step planning、embodied agent"),
    ("02_Multi-Agent 系統與評估", "多智能體協作 / 辯論 / 路由、MAS 評估、agent 組織架構"),
    ("03_Agent Memory 與 Skill Learning", "agent 記憶、skill 學習 / 表示 / 庫管理、知識遷移"),
    ("04_Context 壓縮與推理效率", "KV cache、context 壓縮、RAG、推理效率、token 節省"),
    ("05_Agent 系統架構與工程實踐", "agent harness、框架設計、工程實踐、工具整合、coding agent"),
    ("06_理論與基礎", "理論分析、scaling law、alignment、interpretability、benchmark"),
    ("07_模型研究", "模型架構、預訓練、fine-tuning、RLHF、推理模型(o1 / R1 類)"),
]
PAPER_EMB_MODEL = "text-embedding-nomic-embed-text-v1.5"   # papers.emb 的模型(rag/build_index.py)
PAPER_EMB_API = "http://10.8.22.92:1234/v1"
FUSION_PROMPT_VERSION = "fusion-v1"
FUSE_S, FUSE_E = "<!--fusion:start-->", "<!--fusion:end-->"

# ───────────────────────── ③ 組稿 prompt(依 note-paper.md)─────────────────────────
COMPOSE_SYS = """你是 Arthur 的論文筆記助手。用繁體中文(台灣用語),依下列規範寫一篇完整論文筆記(Obsidian markdown)。
核心原則:先說清楚問題是什麼,再說方法,再說實驗,最後說發現與意義。

第一行輸出:FOLDER: <從下列選一個,以論文「最主要的貢獻」為準,橫跨多類選最核心的>
{folders}
然後空一行,輸出完整筆記,章節順序嚴格如下(不可調換、不可跳過一~八):

1. YAML frontmatter(只用一對 --- 包住):title(中文標題)/ date(arXiv 發布日 YYYY-MM-DD)/ source / authors(第一作者, 第二作者 et al.(機構))/ sector(研究領域)/ tags(多行 dash list)/ url
2. `## TL;DR`(frontmatter 正下方,列點):
   - **核心主張**:[方法名] 用「[核心做法]」解決 [問題]
   - **關鍵機制**:為什麼有效(可展開子列點)
   - **核心數字**:具體數字(如 Pass@3 從 0.523 → 0.560,+3.7%);純理論論文改寫 **核心貢獻**
   - **適用條件 / 限制**
3. `# 一、研究背景與動機`:≤4 個 gap,每個一行 `- **Gap N:標題**:一句話說明為何是缺口`;再說明本文要解的具體痛點、現有方法為何解不了
4. `# 二、核心演算法直覺`:只准三個子節,名稱固定:
   - `## 2.1 白話解釋`:2–4 段,假設讀者是工程師、沒看過論文;用生活比喻打底;說清楚「跟直接做有什麼不一樣」
   - `## 2.2 演算法流程`:code block 寫端到端資料流,每步一行,括號內寫「為什麼這樣做」;若有架構圖,緊接在 code block 之後嵌入(`![[檔名]]` 換行 `*Figure N: 原始英文 caption*`)
   - `## 2.3 與舊方法最大的不同`:對比表 `| | 舊方法 | 本文方法 |`,1–3 列
   Case study、應用啟發一律不放在二、
5. `# 三、方法細節`:超參數、公式、變體;每個公式後一句白話解釋;數學式用 $...$
6. `# 四、實驗結果`:表格呈現主要對比(含 baseline、主要指標、與 SOTA 差距),每張表下一行 `> 重點:...`;數字層次多時改用 code block,重要結果後加 `← 原因`
7. `# 五、主要發現`:3–5 個子節,子節標題=發現本身(如 `## 5.1 更強模型 ≠ 更多元想法`),反直覺的放前面;每個發現先給對比表 `| | 舊直覺 | 論文發現 |` 再說明原因
8. `# 六、關鍵圖表解讀`:「可用圖檔」清單中**每一張**都要有條目,格式:
   `### Figure N:圖表標題` 換行 `![[檔名]]` 換行 `*Figure N: 原始英文 caption*` 換行 一段白話說明(在比較什麼、最重要的 takeaway、關鍵數字)
   (圖在其他章節最多嵌入一次;六、一律集中解讀全部圖)
9. `# 七、侷限與風險`:`> [!warning]` callout,至少 2 點(假設不成立的情境、工程落地挑戰、效果有限的任務/資料集)
10. `# 八、延伸應用`:**短期** / **中期** / **長期**
11. `# 附:關鍵數據速查表`:所有關鍵數字集中一張表
(不要寫「九、落地設計」—— 那是 Arthur 自己的延伸)

品質:2 分鐘可判讀;所有主張帶具體數字;有批判性(說清楚假設邊界);工程視角(開源與否、落地難度)。
嚴禁編造抽取素材中沒有的數字。只寫本篇論文自己的內容,不要引入其他論文的比較(跨文獻比較由系統另外生成)。
格式硬規則:title/source/authors/sector 值用雙引號;tags 每個不含空格;不要用 ```yaml 圍欄包 frontmatter;行尾不留空白。"""
COMPOSE_SYS += TERM_RULE

VALIDATE_SYS = """你是論文標籤審核員。給你:(a) 只讀摘要抽出的候選概念,(b) 全文抽取的事實,(c) 原文段落。
逐一判斷候選概念是否真的是本篇的核心或實際使用的方法:
- keep:是本篇核心貢獻/研究問題/實際用到的方法
- drop:只在 related work / 比較對象出現,或摘要誇大而全文沒有實質內容
- type=task(研究任務/應用場景)的候選,只要論文確實以該場景為研究或評測對象就 keep
並補上 0–2 個「摘要沒寫清楚、但全文顯示是核心方法」的概念;
evidence_span 必須從「(c) 原文段落」逐字複製連續片段(10–40 個英文詞),不要從 (b) 複製(那是改寫過的)。
只輸出 JSON:
{"verdicts": [{"i": <候選編號>, "action": "keep|drop", "centrality": "core|supporting|mentioned", "reason": "<一句>"}],
 "additions": [{"surface_name": "<繁中>", "english_name": "<英文>", "type": "concept|entity",
                "definition": "<一句繁中定義>", "evidence_span": "<全文原句片段,逐字>", "centrality": "core|supporting"}]}"""

EDGE_SYS = """你是研究文獻關係分析師。判斷「新論文 A」與「舊論文 B」的關係,並給出可逐字定位的證據。

relation(A 相對於 B):
- builds_on:A 直接延伸/改進 B 的方法或設定
- contradicts:兩者對「同一問題、同一指標、可比條件」得出相反結論
- complementary:解決同一具體問題的不同環節,且兩者結合有實質技術互補（禁止用「A 宏觀、B 微觀，兩者互補」這類泛泛套話硬湊；若只是同大領域但沒有具體互補機制，請選 none）
- same_problem_diff_method:同一具體問題,不同解法（若兩篇針對同一具體任務提出不同架構或演算法，優先選此項而非 complementary）
- applies:A 把 B 類的方法應用到新場景(或反之)
- none:只是表面相關,沒有值得記錄的關係

規則:
- 判 contradicts 前先填 comparable:兩篇是否同問題、同指標、同條件(dataset、模型規模、推論預算)。任一不同就不是 contradicts
- evidence_a.text 必須是「A 原文段落」中逐字複製的連續片段(15–60 個英文詞);evidence_b.text 必須逐字出自「B 原文」
- 找不到可逐字支持的證據 → relation 選 none
- insight:一句繁中,說明兩篇合看能得到、單看任一篇得不到的結論;沒有就留空
- keywords:2–4 個精準技術關鍵字（英文術語或繁中專詞，如 "KV Cache", "GRPO", "Speculative Decoding"），描述兩篇共同涉及的核心機制

只輸出 JSON:
{"relation": "...", "direction": "source_to_target|target_to_source|symmetric", "confidence": <0-1>,
 "comparable": {"same_problem": <bool>, "same_metric": <bool>, "same_conditions": <bool>},
 "evidence_a": {"text": "..."}, "evidence_b": {"text": "..."},
 "conditions": ["<關係成立的條件>"], "keywords": ["..."], "insight": "..."}"""

FUSION_SYS = """你是研究綜述寫手。根據「已驗證的論文關係」(每條都附逐字證據),為新論文寫一段跨文獻知識融合(繁體中文)。
輸出 markdown,只含兩個子節:
## 相關論文與關係
一張表 `| 論文 | 關係 | 成立條件 | 關鍵證據 |`(證據用 B 論文的一句話摘述,不要長引文)
## 融合洞見
2–4 個列點。每點是「合看這些論文才得到的結論」,要具體(帶條件與數字),並在句尾標出依據的論文簡稱。
不得引入關係清單以外的論文或數字;不要重述新論文自己的內容。"""
FUSION_SYS += TERM_RULE


# ───────────────────────── 全文:頁碼可定位的文字 ─────────────────────────
class SourceText:
    """pdftotext 全文(\\f 分頁)→ 正規化空白後保留每頁 offset,evidence 可回推 page / section。"""

    # 只認「編號 + 常見章節名」:任意大寫詞組會把作者機構(3 Stanford)誤當章節
    SEC_RE = re.compile(
        r"(?:^|\s)((?:\d{1,2}(?:\.\d{1,2}){0,2})|[A-H](?:\.\d{1,2})?)\s+((?:Introduction|Related Work|Background|"
        r"Preliminar(?:y|ies)|Problem (?:Formulation|Setup|Definition)|Method(?:ology|s)?|Approach|Framework|"
        r"Dataset|Data|Benchmark|Experiment(?:s|al Setup)?|Results?|Evaluation|Analysis|Ablations?|Discussion|"
        r"Case Stud(?:y|ies)|Conclusions?|Limitations|Ethic\w*|Appendix|Implementation Details|"
        r"Reward \w+|Training|Setup)(?: [A-Za-z][a-z]+){0,4})(?=\s)")

    def __init__(self, raw: str, source: str = "anthology_pdf"):
        self.source = source
        # 每頁:接回斷行連字號(trans-\nformer)→ 換行轉空白 → 壓縮空白;頁間以單一空白相接
        norm_pages = [re.sub(r"\s+", " ", re.sub(r"-\n(?=[a-z])", "", p).replace("\n", " "))
                      for p in raw.split("\f")]
        self.starts, acc = [], 0
        self.text = " ".join(norm_pages)
        for p in norm_pages:
            self.starts.append(acc)
            acc += len(p) + 1
        self.hash = hashlib.sha1(self.text.encode()).hexdigest()[:16]
        # 保留全文供查證與頁碼定位，事實擷取則避開參考文獻列表。
        references = re.search(r"(?mi)^[ \t]*References[ \t]*$", raw)
        if references and references.start() >= 8000:
            prefix = re.sub(r"-\n(?=[a-z])", "", raw[:references.start()])
            self.main_text = re.sub(r"\s+", " ", prefix).strip()
        else:
            self.main_text = self.text


    def locate(self, span: str) -> dict | None:
        """逐字優先;失敗則模糊定位(≥85% 詞覆蓋)。回傳 {page, section, match: exact|fuzzy} 或 None。"""
        match = "exact"
        if evidence_in(span, self.text):
            sp = re.sub(r"\s+", " ", span).strip(" .").lower()
            pos = self.text.lower().find(sp)
        else:
            pos = fuzzy_find(span, self.text)
            match = "fuzzy"
            if pos is None:
                return None
        if pos < 0:
            return {"page": None, "section": None, "match": match}
        page = max(i for i, s in enumerate(self.starts) if s <= pos) + 1
        secs = [m for m in self.SEC_RE.finditer(self.text[:pos]) if len(m.group(0)) < 70][-1:]
        return {"page": page, "section": (secs[0].group(1) + " " + secs[0].group(2)).strip() if secs else None,
                "match": match}

    def passages(self, query: str, k: int = 3, size: int = 900) -> list[str]:
        """BM25 取與 query 最相關的 k 段(給關係判定當「A 原文段落」)。"""
        segs = [self.text[i:i + size] for i in range(0, len(self.text), size // 2)]
        bm = BM25()
        for s in segs:
            bm.add(tokens(s))
        return [segs[i] for i, _ in bm.top(tokens(query), k)]


# ───────────────────────── 論文 / 全文取得 ─────────────────────────
def load_paper(pid: str) -> dict:
    p = db.get_db().papers.find_one({"_id": pid}, {"emb": 0})
    if not p:
        raise SystemExit(f"paper not found: {pid}")
    return p


def get_fulltext(p: dict) -> tuple[SourceText, dict, list[dict], str]:
    """回傳 (SourceText, arxiv_meta, figs, url)。文字以 Anthology PDF 為主(有頁碼),圖以 arXiv HTML 為主。"""
    import_url = p.get("import_source_url") or (p.get("url") if p["conf"] == "single-paper" else "")
    if import_url:
        from backend.app.paper_import import download, parse_source, read_pdf

        source = parse_source(import_url)
        raw, pdf = read_pdf(source)
        figs = []
        if source.arxiv_id:
            figs = pn.fetch_figures(
                source.arxiv_id,
                fetch=lambda url, **_: download(url, 8 * 1024 * 1024),
                pdf_fallback=False,
            )
        if not figs:
            figs = pn._figs_from_pdf_bytes(pdf, f"import_{source.id}")
        ax = {"arxiv_id": source.arxiv_id, "date": p.get("date", "")}
        return SourceText(raw, source=source.pdf), ax, figs, source.page

    ax = pn.arxiv_lookup(p["title"]) or {}
    raw, pdf = "", None
    got = pn.anthology_pdf_text({"id": p["id"]})
    if got:
        raw, pdf = got
    if len(raw) < 8000 and ax.get("arxiv_id"):
        pdf = pn.get(f"https://arxiv.org/pdf/{ax['arxiv_id'].split('v')[0]}", timeout=120)
        raw = pn._pdftotext(pdf)
    if len(raw) < 8000:
        raise RuntimeError("no usable fulltext")
    figs = pn.fetch_figures(ax["arxiv_id"]) if ax.get("arxiv_id") else []
    if not figs and pdf:
        figs = pn._figs_from_pdf_bytes(pdf, f"{p['conf']}_{p['id']}")
    url = f"https://arxiv.org/abs/{ax['arxiv_id']}" if ax.get("arxiv_id") else f"https://aclanthology.org/{p['id']}"
    return SourceText(raw, source="anthology_pdf" if got and pdf is got[1] else "arxiv_pdf"), ax, figs, url


# ───────────────────────── ①② tag ─────────────────────────
def stage_tags(p: dict, pool: Pool) -> dict:
    col = store.db().tag_candidates
    cid = f"{p['_id']}|{tcfg.EXTRACTOR_VERSION}"
    doc = col.find_one({"_id": cid})
    if not doc:
        doc = extract_one(p, _domains(), tcfg.thresholds())
        col.replace_one({"_id": cid}, doc, upsert=True)
    return doc


def resolve_concepts(concepts: list[dict], pool: Pool) -> list[dict]:
    th = tcfg.thresholds()
    kept = [c for c in concepts if c.get("kept", True)]
    if not kept:
        return []
    # area(應用領域)先解,同篇的具體 task 以它為 parent(旅遊規劃、飯店預訂 → 旅遊)
    kept.sort(key=lambda c: 0 if c.get("level") == "area" else 1)
    vecs = tag_embed([f"{c['surface_name']} / {c['english_name']}: {c['definition']}" for c in kept])
    out, area_id = [], None
    for c, v in zip(kept, vecs):
        cand = Candidate(c["surface_name"], c["english_name"], c["type"], c["definition"],
                         c.get("evidence_span", ""), c.get("confidence", 1), c.get("centrality", "core"), v)
        d = pool.resolve(cand, th)
        tgt = pool.tags[pool.by_id[d.target]] if d.target in pool.by_id else None
        if c.get("level") == "task" and area_id and d.action == "new" and area_id not in d.parents:
            d.parents = pool.reduce_parents([area_id, *d.parents])
        if d.action == "new":
            t = store.new_tag(canonical_zh=c["surface_name"], canonical_en=c["english_name"],
                              definition=c["definition"], type_=c["type"], status="candidate",
                              created_by="notes-v2-dry", parents=d.parents)
            pool.add(t, v)
            if c.get("level") == "area":
                area_id = t["_id"]
        elif c.get("level") == "area" and d.action == "reuse":
            area_id = d.target
        display = (tgt.get("canonical_zh") or tgt.get("canonical_en")) if (d.action == "reuse" and tgt) \
            else (c["surface_name"] or c["english_name"])
        out.append({"surface_name": c["surface_name"], "english_name": c["english_name"], "type": c["type"],
                    "level": c.get("level"),
                    "centrality": c.get("centrality"), "action": d.action, "method": d.method,
                    "relation": d.relation, "confidence": round(d.confidence, 3),
                    "target": d.target, "target_name": (tgt.get("canonical_zh") or tgt.get("canonical_en"))
                    if tgt else "", "persisted": bool(tgt and store.db().tags.find_one({"_id": d.target}, {"_id": 1})),
                    "parents": [pool.tags[pool.by_id[x]].get("canonical_en") or pool.tags[pool.by_id[x]].get(
                        "canonical_zh") for x in d.parents], "display": display, "reason": d.reason})
    return out


def validate_tags(doc: dict, facts: str, src: SourceText) -> tuple[list[dict], list[dict]]:
    """全文驗證 abstract tag:回傳 (保留的 concepts, 驗證紀錄)。"""
    cs = [c for c in doc["concepts"] if c["kept"]]
    if not cs:
        return [], []
    listing = "\n".join(f"{i}. {c['surface_name']} / {c['english_name']}({c['type']},{c['centrality']}):"
                        f"{c['definition']}" for i, c in enumerate(cs))
    # (c) 原文段落:方法/貢獻相關段落(BM25 依候選名稱取),讓補充概念可逐字引用
    excerpt = "\n---\n".join(src.passages(" ".join(f"{c['english_name']} {c['surface_name']}" for c in cs)
                                         + " we propose method framework approach contribution", k=6))
    try:
        j = chat_obj(VALIDATE_SYS, f"候選概念:\n{listing}\n\n(b) 全文抽取事實:\n{facts[:18000]}\n\n"
                                   f"(c) 原文段落:\n{excerpt}", max_tokens=2000)
    except (note_progress.NoteCancelled, note_progress.NoteTrackingError):
        raise
    except Exception as e:  # noqa: BLE001
        print(f"  .. validate failed ({e}); keep abstract tags as-is")
        return cs, [{"error": str(e)[:200]}]
    log, keep = [], []
    verdict = {v.get("i"): v for v in j.get("verdicts", []) if isinstance(v, dict)}
    for i, c in enumerate(cs):
        v = verdict.get(i, {"action": "keep", "reason": "(no verdict)"})
        if c["type"] == "task" and v.get("action") == "drop":   # task 層只在明顯錯誤時才該刪 → 記錄但保留
            v = {**v, "action": "keep", "reason": f"(task 保留;模型原判 drop:{v.get('reason')})"}
        log.append({"name": c["surface_name"], **{k: v.get(k) for k in ("action", "centrality", "reason")}})
        if v.get("action") != "drop":
            keep.append({**c, "centrality": v.get("centrality") or c["centrality"], "validated": "fulltext"})
    for a in (j.get("additions") or [])[:2]:
        loc = src.locate(str(a.get("evidence_span", "")))
        if loc is None and evidence_ok("", src.text, [a.get("english_name") or ""]):
            loc = {"page": None, "section": None, "match": "name"}   # 概念名本身出現在全文
        ok = loc is not None
        log.append({"name": a.get("surface_name"), "action": "add", "evidence_ok": ok, "where": loc})
        if ok and (a.get("surface_name") or a.get("english_name")):
            keep.append({"surface_name": a.get("surface_name", ""), "english_name": a.get("english_name", ""),
                         "type": a.get("type") if a.get("type") in ("concept", "entity") else "concept",
                         "definition": a.get("definition", ""), "evidence_span": a["evidence_span"],
                         "evidence_ok": True, "centrality": a.get("centrality") or "supporting",
                         "confidence": 0.8, "kept": True, "validated": "fulltext_addition", "where": loc})
    return keep, log


# ───────────────────────── ④ 召回 ─────────────────────────
class Corpus:
    _inst = None
    _lock = threading.Lock()

    def __init__(self):
        t0 = time.time()
        self.meta, self.emb = db.load_meta(with_emb=True)
        self.emb /= np.maximum(np.linalg.norm(self.emb, axis=1, keepdims=True), 1e-9)
        self.ids = [f"{m['conf']}:{m['id']}" for m in self.meta]
        self.ix = {k: i for i, k in enumerate(self.ids)}
        self.bm = BM25()
        for m in self.meta:
            self.bm.add(tokens(f"{m.get('title', '')} {m.get('title', '')} {m.get('abstract', '')} "
                               f"{m.get('insight', '')}"))
        # tag channel:tag_candidates 中各篇 kept 概念(正規化名)+ domains
        self.tag_docs: dict[str, set[str]] = {}
        self.dom_docs: dict[str, set[str]] = {}
        for d in store.db().tag_candidates.find({}, {"paper_id": 1, "concepts": 1, "domains": 1}):
            self.tag_docs[d["paper_id"]] = {normalize(c["english_name"] or c["surface_name"])
                                            for c in d["concepts"] if c.get("kept")}
            self.dom_docs[d["paper_id"]] = set(d.get("domains") or [])
        self.df = Counter(t for s in self.tag_docs.values() for t in s)
        self.ddf = Counter(t for s in self.dom_docs.values() for t in s)
        print(f"  corpus: {len(self.meta)} papers, {len(self.tag_docs)} tagged ({time.time() - t0:.0f}s)")

    @classmethod
    def get(cls) -> "Corpus":
        if cls._inst is None:
            with cls._lock:
                if cls._inst is None:
                    cls._inst = cls()
        return cls._inst

    def related(self, p: dict, concepts: list[dict], domains: list[str], k_rrf: int = 30,
                k_final: int = 8, min_cos: float = 0.55, lam: float = 0.7) -> list[dict]:
        me = p["_id"]
        if me in self.ix:
            q = self.emb[self.ix[me]]
        else:
            q = tag_embed_model(f"{p['title']}\n{p.get('abstract', '')}")
        cos = self.emb @ q
        same_title = {i for i, m in enumerate(self.meta) if normalize(m.get("title", "")) == normalize(p["title"])}
        if me in self.ix:
            same_title.add(self.ix[me])
        vec = [int(i) for i in np.argsort(-cos)[:k_rrf + 5] if int(i) not in same_title][:k_rrf]
        # BM25:標題 + 概念英文名(entity / 方法名重複一次 = exact-token boost)
        qt = tokens(p["title"]) + [t for c in concepts for t in tokens(c["english_name"]) *
                                   (2 if c["type"] == "entity" else 1)]
        lex = [i for i, _ in self.bm.top(qt, k_rrf + 5) if i not in same_title][:k_rrf]
        # tag 重疊:Σ log((N+1)/(df+1)),domain(parent 層)權重 0.25
        mine = {normalize(c["english_name"] or c["surface_name"]) for c in concepts}
        n = max(len(self.tag_docs), 1)
        tsc = {}
        for pid, s in self.tag_docs.items():
            if pid == me or pid not in self.ix:
                continue
            sc = sum(math.log((n + 1) / (self.df[t] + 1)) for t in mine & s)
            sc += 0.25 * sum(math.log((n + 1) / (self.ddf[d] + 1)) for d in set(domains) & self.dom_docs.get(pid, set()))
            if sc > 0:
                tsc[self.ix[pid]] = sc
        tag = [i for i, _ in sorted(tsc.items(), key=lambda x: -x[1]) if i not in same_title][:k_rrf]
        rrf: dict[int, float] = defaultdict(float)
        src: dict[int, list[str]] = defaultdict(list)
        for name, lst in (("vector", vec), ("bm25", lex), ("tag", tag)):
            for r, i in enumerate(lst):
                rrf[i] += 1 / (60 + r)
                src[i].append(f"{name}#{r + 1}")
        cand = [i for i, _ in sorted(rrf.items(), key=lambda x: -x[1])[:k_rrf] if cos[i] >= min_cos]
        # MMR 去重(避免 8 篇都是同一子題)
        picked: list[int] = []
        while cand and len(picked) < k_final:
            best = max(cand, key=lambda i: lam * cos[i] - (1 - lam) * max(
                (float(self.emb[i] @ self.emb[j]) for j in picked), default=0.0))
            picked.append(best)
            cand.remove(best)
        return [{"paper_id": self.ids[i], "meta": self.meta[i], "cos": round(float(cos[i]), 4),
                 "rrf": round(rrf[i], 5), "channels": src[i]} for i in picked]


def tag_embed_model(text: str) -> np.ndarray:
    """papers.emb 用 nomic(title\\nabstract,無 prefix)→ 查詢必須用同模型同格式。"""
    saved = tcfg.EMB_MODEL, tcfg.EMB_API
    try:
        tcfg.EMB_MODEL, tcfg.EMB_API = PAPER_EMB_MODEL, PAPER_EMB_API
        return tag_embed([text])[0]
    finally:
        tcfg.EMB_MODEL, tcfg.EMB_API = saved


def old_text(m: dict) -> str:
    return " ".join(str(m.get(k) or "") for k in ("title", "abstract", "insight", "method", "evidence"))


def _chat_obj_via(api: str | None, model: str | None, system: str, user: str,
                  max_tokens: int = 1200, chat_fn=None) -> dict:
    if not api or not model:
        return chat_obj(system, user, max_tokens=max_tokens)
    _chat = chat_fn or pn.chat
    out = _chat(api, model, system, user, max_tokens=max_tokens)
    try:
        j = parse_json(out)
    except ValueError:
        out = _chat(api, model, system,
                    user + "\n\n上次輸出不是合法 JSON。只輸出 JSON,不要任何其他文字。",
                    max_tokens=max_tokens)
        j = parse_json(out)
    if isinstance(j, list):
        j = next((x for x in j if isinstance(x, dict)), None)
    if not isinstance(j, dict):
        raise ValueError(f"expected JSON object, got {type(j).__name__}")
    return j


def judge_edges(p: dict, src: SourceText, rel: list[dict],
                api: str | None = None, model: str | None = None, chat_fn=None) -> list[dict]:
    edges = []
    used_model = model or tcfg.CHAT_MODEL
    for r in rel:
        m = r["meta"]
        btxt = old_text(m)
        psg = src.passages(f"{m.get('title', '')} {m.get('abstract', '')}", k=3)
        user = (f"=== 新論文 A ===\n標題: {p['title']}\n摘要: {p.get('abstract', '')}\n\n"
                f"A 原文段落(evidence_a 只能從這裡逐字複製):\n" + "\n---\n".join(psg) +
                f"\n\n=== 舊論文 B({m.get('venue', m.get('conf'))})===\n標題: {m.get('title')}\n"
                f"B 原文(evidence_b 只能從這裡逐字複製):\n{btxt[:4000]}")
        try:
            j = _chat_obj_via(api, model, EDGE_SYS, user, max_tokens=1200, chat_fn=chat_fn)
        except (note_progress.NoteCancelled, note_progress.NoteTrackingError):
            raise
        except Exception as e:  # noqa: BLE001
            print(f"  .. edge judge failed vs {r['paper_id']}: {e}")
            continue
        relation = str(j.get("relation", "none"))
        if relation == "none" or relation not in ("builds_on", "contradicts", "complementary",
                                                  "same_problem_diff_method", "applies"):
            edges.append({"target_paper_id": r["paper_id"], "relation": "none", "skip": True,
                          "title": m.get("title")})
            continue
        cmp_ = j.get("comparable") or {}
        conditions = [str(x) for x in (j.get("conditions") or [])][:5]
        if relation == "contradicts" and not all(cmp_.get(k) for k in ("same_problem", "same_metric",
                                                                         "same_conditions")):
            relation = "complementary"   # 表面矛盾:條件不同 → 不算矛盾
            conditions.append("原判 contradicts,但問題/指標/條件不完全可比,降為 complementary")
        ea = str((j.get("evidence_a") or {}).get("text", ""))
        eb = str((j.get("evidence_b") or {}).get("text", ""))
        loc_a = src.locate(ea)
        ok_b = evidence_in(eb, btxt)
        conf = float(j.get("confidence") or 0)
        status = edge_status(relation, conf, cmp_, loc_a is not None, ok_b, cos=r.get("cos"))
        raw_kw = j.get("keywords") if isinstance(j.get("keywords"), list) else []
        edge_keywords = [str(k).strip() for k in raw_kw if str(k).strip()][:6]
        edges.append({
            "_id": f"{p['_id']}|{r['paper_id']}|{FUSION_PROMPT_VERSION}",
            "source_paper_id": p["_id"], "target_paper_id": r["paper_id"], "relation": relation,
            "direction": j.get("direction") or "source_to_target", "confidence": conf,
            "evidence_a": {"text": ea, "verified": loc_a is not None, "page": (loc_a or {}).get("page"),
                           "section": (loc_a or {}).get("section"), "source_hash": src.hash,
                           "source": src.source},
            "evidence_b": {"text": eb, "verified": ok_b, "page": None, "section": "abstract/insight",
                           "source_hash": hashlib.sha1(btxt.encode()).hexdigest()[:16], "source": "papers"},
            "conditions": conditions, "comparable": cmp_, "keywords": edge_keywords,
            "insight": str(j.get("insight") or ""),
            "retrieval": {"cos": r["cos"], "rrf": r["rrf"], "channels": r["channels"]},
            "model_version": used_model, "prompt_version": FUSION_PROMPT_VERSION, "status": status,
            "title": m.get("title"), "venue": m.get("venue") or m.get("conf"), "url": m.get("url"),
            "created_at": store.now()})
    return edges


STRONG_RELATIONS = {"builds_on", "same_problem_diff_method", "contradicts"}
ACCEPT_MIN_CONF = 0.75
COMPLEMENTARY_MIN_CONF = 0.85
COMPLEMENTARY_MIN_COS = 0.80


def edge_status(relation: str, conf: float, comparable: dict, ok_a: bool, ok_b: bool,
                *, cos: float | None = None) -> str:
    """accepted 條件:兩邊 evidence 都逐字可定位 + conf 門檻 +
    (強關係 builds_on / same_problem_diff_method / contradicts,或模型自評「同一問題」)。
    complementary 額外要求 conf ≥ 0.85 且 (cos 未提供或 cos ≥ 0.80)，避免泛泛互補灌水。"""
    if not (ok_a and ok_b) or conf < ACCEPT_MIN_CONF:
        return "candidate"
    if relation == "complementary":
        if conf < COMPLEMENTARY_MIN_CONF:
            return "candidate"
        if cos is not None and cos < COMPLEMENTARY_MIN_COS:
            return "candidate"
    if relation in STRONG_RELATIONS or (comparable or {}).get("same_problem"):
        return "accepted"
    return "candidate"


def fusion_block(p: dict, edges: list[dict],
                 api: str | None = None, model: str | None = None, chat_fn=None) -> str:
    used_api = api or tcfg.CHAT_API
    used_model = model or tcfg.CHAT_MODEL
    _chat = chat_fn or pn.chat
    acc = [e for e in edges if e.get("status") == "accepted"]
    head = (f"{FUSE_S}\n# 附二、跨文獻知識融合(系統生成)\n\n"
            "> [!note] 系統生成,非原論文內容\n"
            "> 以 向量 / BM25 / tag 三路召回舊論文庫,逐篇判定關係;只收錄兩邊證據都能逐字定位的關係"
            f"(prompt {FUSION_PROMPT_VERSION}、model {used_model})。\n")
    if not acc:
        cand = [e for e in edges if e.get("status") == "candidate"]
        body = "\n目前論文庫中沒有通過證據驗證的相關論文。" + (
            f"\n\n待驗證候選 {len(cand)} 篇:" + "、".join(f"{e['title']}({e['relation']})" for e in cand)
            if cand else "")
        return head + body + f"\n{FUSE_E}"
    listing = "\n\n".join(
        f"[{k + 1}] {e['title']}({e['venue']})\n關係: {e['relation']}(conf {e['confidence']:.2f})\n"
        f"條件: {'; '.join(e['conditions']) or '-'}\nA 證據(p.{e['evidence_a']['page']}): {e['evidence_a']['text']}\n"
        f"B 證據: {e['evidence_b']['text']}\n兩篇合看: {e['insight']}" for k, e in enumerate(acc))
    try:
        md = _chat(used_api, used_model, FUSION_SYS,
                   f"新論文: {p['title']}\n\n已驗證的論文關係:\n{listing}", max_tokens=2500)
    except (note_progress.NoteCancelled, note_progress.NoteTrackingError):
        raise
    except Exception as e:  # noqa: BLE001
        md = f"(融合洞見生成失敗:{e})"
    refs = "\n".join(f"- [{k + 1}] {e['title']}({e['venue']}){' — ' + e['url'] if e.get('url') else ''}"
                     for k, e in enumerate(acc))
    return head + "\n" + md.strip() + "\n\n## 參考\n" + refs + f"\n{FUSE_E}"


def fuse_note_for_paper(pid: str, raw_text: str, api: str, model: str,
                        k_final: int = 8, chat_fn=None) -> tuple[str, int, int]:
    """單篇筆記完成後即時執行跨文獻知識融合:召回 → 判定關係 → 寫入 paper_edges → 回傳融合區塊。"""
    p = db.get_db().papers.find_one({"_id": pid}, {"emb": 0})
    if not p:
        return "", 0, 0
    src = SourceText(raw_text)
    corpus = Corpus.get()
    rel = corpus.related(p, [], [], k_final=k_final)
    if not rel:
        return "", 0, 0
    edges = judge_edges(p, src, rel, api=api, model=model, chat_fn=chat_fn)
    real = [e for e in edges if not e.get("skip")]
    for e in real:
        doc_e = {k: v for k, v in e.items() if k not in ("title", "venue", "url")}
        store.db().paper_edges.replace_one({"_id": e["_id"]}, doc_e, upsert=True)
    acc_cnt = sum(1 for e in real if e.get("status") == "accepted")
    block = fusion_block(p, real, api=api, model=model, chat_fn=chat_fn)
    return block, len(real), acc_cnt


# ───────────────────────── frontmatter ─────────────────────────
def obsidian_tag(t: str) -> str:
    """Obsidian tag 不可含空格與多數標點。"""
    return re.sub(r"[^\w一-鿿-]+", "", re.sub(r"[\s_/]+", "-", t.strip())).strip("-")


def set_frontmatter(body: str, tags: list[str], extra: dict) -> str:
    m = re.match(r"---\n(.*?)\n---\n", body, re.S)
    if not m:
        return body
    lines = m.group(1).splitlines()
    out, skip = [], False
    managed = {"tags", *extra}   # 這些欄位整段(含 list 項)重寫,避免重跑時重複
    for ln in lines:
        km = re.match(r"([\w-]+):", ln)
        if km and km.group(1) in managed:
            skip = True
            continue
        if skip and re.match(r"\s+-\s", ln):
            continue
        skip = False
        out.append(ln)
    url_i = next((i for i, ln in enumerate(out) if ln.startswith("url:")), len(out))
    tag_lines = ["tags:"] + [f"  - {obsidian_tag(t)}" for t in tags if obsidian_tag(t)]
    out[url_i:url_i] = tag_lines
    for k, v in extra.items():
        if isinstance(v, list):
            out.append(f"{k}:")
            out += [f"  - {x}" for x in v]
        else:
            out.append(f"{k}: {v}")
    return "---\n" + "\n".join(out) + "\n---\n" + body[m.end():]


def ensure_fig_entries(body: str, figs: list[dict]) -> str:
    """規範:六、必須有每張圖的 ### Figure N 條目;模型漏掉的補上(caption + VLM 摘要)。"""
    if not figs:
        return body
    m6 = re.search(r"^#\s*六、[^\n]*\n", body, re.M)
    if not m6:
        if re.search(r"^#\s*七、", body, re.M):
            body = re.sub(r"(^#\s*七、)", "# 六、關鍵圖表解讀\n\n\\1", body, count=1, flags=re.M)
        else:
            body = body.rstrip() + "\n\n# 六、關鍵圖表解讀\n"
        m6 = re.search(r"^#\s*六、[^\n]*\n", body, re.M)
    end = re.search(r"^#\s*七、", body[m6.end():], re.M)
    sec = body[m6.end(): m6.end() + end.start()] if end else body[m6.end():]
    add = []
    for k, f in enumerate(figs, 1):
        if f"![[{f['fname']}]]" in sec:
            continue
        desc = re.sub(r"^\s*-\s*", "", (f.get("vision") or "").replace("\n", " "))
        add.append(f"### Figure {k}:{(f['caption'] or '圖').split('.')[0][:60]}\n\n![[{f['fname']}]]\n"
                   + (f"*Figure {k}: {f['caption']}*\n" if f["caption"] else "")
                   + (f"\n(系統補:VLM 看圖摘要){desc}\n" if desc else ""))
    if add:
        ins = m6.end() + (end.start() if end else len(sec))
        body = body[:ins].rstrip() + "\n\n" + "\n".join(add) + "\n\n" + body[ins:]
    return body


# ───────────────────────── 規範後處理 ─────────────────────────
ARCH_KW = re.compile(r"overview|framework|pipeline|architecture|illustration of|workflow|overall|our method|"
                     r"construction|系統|架構|流程", re.I)


def source_of(p: dict) -> str:
    """source 一律由 DB 決定(模型會把 arXiv 版當來源):EMNLP 2026 (Industry)。"""
    venue = p.get("venue") or p.get("conf", "")
    t = (p.get("type") or "").strip()
    return f"{venue} ({t.capitalize()})" if t else venue


def postprocess(body: str, p: dict) -> str:
    # 1. 子節一律 `## N.M`(模型常寫成 ### 3.1);六、的 ### Figure N 不受影響
    body = re.sub(r"^#{3,4}\s+(\d+\.\d+)\s*", r"## \1 ", body, flags=re.M)
    # 2. source
    body = re.sub(r'^source:\s*.*$', f'source: "{source_of(p)}"', body, count=1, flags=re.M)
    # 3. 架構圖緊接 2.2 演算法流程之後(規範);2.2 已有圖就不動
    m22 = re.search(r"^## 2\.2[^\n]*\n", body, re.M)
    m23 = re.search(r"^## 2\.3", body, re.M)
    if m22 and m23 and "![[" not in body[m22.end():m23.start()]:
        entries = re.findall(r"### Figure (\d+)[::]([^\n]*)\n+!\[\[([^\]]+)\]\]\n(\*Figure[^\n]*\*)?", body)
        pick = next((e for e in entries if ARCH_KW.search(e[1] + " " + (e[3] or ""))), None)
        if pick:
            seg = body[m22.end():m23.start()]
            fences = [mm.end() for mm in re.finditer(r"^```\s*$", seg, re.M)]
            at = m22.end() + (fences[1] if len(fences) >= 2 else len(seg.rstrip()))
            fig = f"\n\n![[{pick[2]}]]\n" + (pick[3] or f"*Figure {pick[0]}:{pick[1].strip()}*") + "\n"
            body = body[:at].rstrip() + fig + "\n" + body[at:].lstrip("\n")
    return body


FOLDER_SYS = """你是論文歸檔員。依論文「最主要的貢獻」(不是應用場景)選一個資料夾;橫跨多類選最核心的那個。
只輸出 JSON:{"folder": "<資料夾名,照抄>", "reason": "<一句>"}"""


def classify_folder(p: dict, tags: list[str]) -> tuple[str, str]:
    """獨立一次呼叫分類(不再從 9k token 組稿的第一行取 FOLDER,那裡模型注意力不在分類上)。"""
    listing = "\n".join(f"- {f}:{d}" for f, d in FOLDERS)
    try:
        j = chat_obj(FOLDER_SYS, f"資料夾:\n{listing}\n\n標題: {p['title']}\n摘要: {p.get('abstract', '')}\n"
                                 f"概念 tag: {', '.join(tags)}", max_tokens=300)
        f = next((f for f, _ in FOLDERS if f in str(j.get("folder", ""))), None)
        if f:
            return f, str(j.get("reason", ""))
    except (note_progress.NoteCancelled, note_progress.NoteTrackingError):
        raise
    except Exception as e:  # noqa: BLE001
        return "07_模型研究", f"classify failed: {e}"
    return "07_模型研究", "fallback"


# ───────────────────────── 主流程 ─────────────────────────
def make(pid: str, pool: Pool, vlm: tuple[str, str] | None, folder_override: str | None = None,
         compose_model: str | None = None, extract_model: str | None = None) -> Path:
    t0 = time.time()
    p = load_paper(pid)
    import_cache = None
    if p.get("import_source_url") and os.environ.get("TAG_GCC_SOURCE"):
        import_cache = ROOT / "cache" / "deep_note_work" / hashlib.sha256(pid.encode()).hexdigest()[:24]
        os.environ["GCC_NOTE_CACHE_DIR"] = str(import_cache)
    print(f"\n=== {p['title']}\n  [{pid}]")
    note_progress.stage("extract")
    doc = stage_tags(p, pool)
    print(f"  ① abstract → {len(doc['concepts'])} concepts ({sum(c['kept'] for c in doc['concepts'])} kept), "
          f"domains={doc['domains']}")

    src, ax, figs, url = get_fulltext(p)
    print(f"  ③ fulltext {len(src.text)} chars / {len(src.starts)} pages, figs={len(figs)}")
    via_gcc = bool(os.environ.get("TAG_GCC_SOURCE"))
    chunk_size = 12000 if via_gcc else 18000
    text = src.main_text if via_gcc else src.text
    chunks = [text[i:i + chunk_size] for i in range(0, min(len(text), 72000), chunk_size)]

    def extract(index: int, chunk: str) -> str:
        return pn.chat(tcfg.CHAT_API, extract_model or tcfg.CHAT_MODEL, pn.EXTRACT_SYS,
                       f"Paper: {p['title']}\nChunk {index + 1}/{len(chunks)}:\n{chunk}", max_tokens=1800)

    if via_gcc:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=3) as executor:
            facts = list(executor.map(extract, range(len(chunks)), chunks))
    else:
        facts = [extract(i, chunk) for i, chunk in enumerate(chunks)]
    facts_txt = "\n\n---\n\n".join(facts)

    concepts, vlog = validate_tags(doc, facts_txt, src)
    print(f"  ③ tag 全文驗證: " + ", ".join(f"{x.get('name')}:{x.get('action')}" for x in vlog))
    resolved = resolve_concepts(concepts, pool)
    print("  ② resolve: " + "; ".join(f"{r['display']}[{r['action']}/{r['relation']}"
                                      f"{'→' + r['target_name'] if r['target_name'] else ''}]" for r in resolved))
    store.db().tag_candidates.update_one({"_id": doc["_id"]}, {"$set": {
        "validation": vlog, "resolution_dry": resolved, "resolution_pool": getattr(pool, "_label", "db"),
        "resolved_at": store.now()}})

    if figs and vlm:
        note_progress.stage("figures", figure_total=len(figs))
        pn.describe_figures(vlm[0], vlm[1], figs, p["title"], on_figure=note_progress.figure_finished)
    fig_block = ("\n\n=== 可用圖檔(以 ![[檔名]] 嵌入;「圖片內容」是 VLM 實際看圖的摘要) ===\n" + "\n".join(
        f"- {f['fname']}: {f['caption'] or '(no caption)'}" + (f"\n  圖片內容: {f['vision']}" if f.get("vision") else "")
        for f in figs)) if figs else "\n\n=== 可用圖檔 ===\n(無)"
    authors = ax.get("authors") or [a.strip() for a in str(p.get("authors", "")).split(";")]
    tag_names = [r["display"] for r in resolved]
    compose_facts = "\n\n---\n\n".join(fact[:2300] for fact in facts) if via_gcc else facts_txt
    meta = (f"標題: {p['title']}\n會議: {p.get('venue', 'EMNLP 2026')}({p['type']})\n"
            f"作者: {', '.join(authors[:2])}{' et al.' if len(authors) > 2 else ''}\n連結: {url}\n"
            f"日期: {ax.get('date') or ''}\n已確定的概念 tag(frontmatter 用,含定義):\n" +
            "\n".join(f"- {r['display']}({r['english_name']})" for r in resolved) +
            "\n\n=== 抽取素材(依原文順序) ===\n" + compose_facts + fig_block)
    folders = "\n".join(f"- {f}:{d}" for f, d in FOLDERS)
    note_progress.stage("compose")
    note = pn.chat(tcfg.CHAT_API, compose_model or tcfg.CHAT_MODEL,
                   COMPOSE_SYS.format(folders=folders), meta, max_tokens=6200 if via_gcc else 9000,
                   num_ctx=16384 if via_gcc else None)
    m = re.match(r"\s*FOLDER:\s*(.+?)\s*\n", note)
    body = note[m.end():].strip() if m else note
    if folder_override:
        folder = folder_override
    else:
        folder, why = classify_folder(p, tag_names)
        print(f"  ③ folder: {folder}({why})")
    body = pn.strip_phantom_embeds(body, {f["fname"] for f in figs})
    body = ensure_fig_entries(body, figs)
    body = pn.fix_note_format(body)
    body = postprocess(body, p)

    # ④ 知識融合
    note_progress.stage("relate")
    corpus = Corpus.get()
    rel = corpus.related(p, concepts, doc["domains"])
    print(f"  ④ related: " + "; ".join(f"{r['meta']['title'][:40]}({r['cos']},{'+'.join(c.split('#')[0] for c in r['channels'])})"
                                      for r in rel))
    edges = judge_edges(p, src, rel)
    real = [e for e in edges if not e.get("skip")]
    for e in real:
        doc_e = {k: v for k, v in e.items() if k not in ("title", "venue", "url")}
        store.db().paper_edges.replace_one({"_id": e["_id"]}, doc_e, upsert=True)
    print(f"  ④ edges: {len(real)} kept ({sum(e['status'] == 'accepted' for e in real)} accepted), "
          f"{len(edges) - len(real)} none")
    body = body.rstrip() + "\n\n" + fusion_block(p, real) + "\n"

    body = set_frontmatter(body, ordered_tag_names(resolved), frontmatter_extra(p, doc, resolved))
    slug = re.sub(r"[\s_]+", "-", re.sub(r"[^\w\s-]", "", p["title"]))[:80].rstrip("-")
    tm = re.search(r'^title:\s*"(.+)"\s*$', body, re.M)
    fname = re.sub(r'[\\/:*?"<>|]', "", tm.group(1)).strip()[:90] if tm else slug
    imported = bool(p.get("import_source_url"))
    if imported:
        # 匯入論文的標題可能與庫中其他筆記相同。
        suffix = hashlib.sha256(pid.encode()).hexdigest()[:12]
        fname = f"{(fname or 'paper')[:48]}-{suffix}"
    note_progress.stage("save")
    body, figs = pn.official.prepare(body, figs)
    dest = NOTE_ROOT / folder / f"{fname}.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if figs:
        (NOTE_ROOT / folder / "figs").mkdir(exist_ok=True)
        for f in figs:
            (NOTE_ROOT / folder / "figs" / f["fname"]).write_bytes(f["data"])
    temp = dest.with_suffix(".md.tmp")
    try:
        temp.write_text(body, encoding="utf-8")
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
    topic = folder.split("_", 1)[-1] if imported and not p.get("category") else ""
    set_note_path(p["_id"], dest, topic=topic)
    print(f"  -> {dest}  ({time.time() - t0:.0f}s)")
    if import_cache:
        os.environ.pop("GCC_NOTE_CACHE_DIR", None)
    return dest


def set_note_path(pid: str, dest: Path, *, topic: str = "") -> None:
    """以 vault: 前綴記錄筆記相對於 NOTE_ROOT 的路徑。"""
    values = {"note_path": "vault:" + str(dest.relative_to(NOTE_ROOT)), "note_version": "v2"}
    if topic:
        values["topic"] = topic
    db.get_db().papers.update_one({"_id": pid}, {"$set": values})


def repair(path: Path, pid: str) -> Path:
    """已生成的筆記套用新規則(不重寫正文):後處理、重新分類資料夾、
    用 DB 中的 edges 重算 accepted 與 section、重生知識融合區塊。"""
    p = load_paper(pid)
    body = postprocess(path.read_text(), p)
    tags = re.findall(r"^  - (.+)$", re.search(r"^tags:\n((?:  - .*\n)+)", body, re.M).group(1), re.M)
    folder, why = classify_folder(p, tags)
    print(f"  folder: {path.parent.name} → {folder}({why})")
    raw, _ = pn.anthology_pdf_text({"id": p["id"]}) or ("", None)
    src = SourceText(raw) if raw else None
    edges = []
    for e in store.db().paper_edges.find({"source_paper_id": pid}):
        loc = src.locate(e["evidence_a"]["text"]) if src else None
        if loc:
            e["evidence_a"].update(page=loc["page"], section=loc["section"])
        e["status"] = edge_status(e["relation"], e["confidence"], e.get("comparable"),
                                  e["evidence_a"]["verified"], e["evidence_b"]["verified"])
        store.db().paper_edges.update_one({"_id": e["_id"]}, {"$set": {
            "status": e["status"], "evidence_a": e["evidence_a"], "updated_at": store.now()}})
        m = db.get_db().papers.find_one({"_id": e["target_paper_id"]}, {"title": 1, "venue": 1, "url": 1})
        edges.append({**e, "title": m["title"], "venue": m.get("venue"), "url": m.get("url")})
    print(f"  edges: {len(edges)} → {sum(e['status'] == 'accepted' for e in edges)} accepted")
    block = fusion_block(p, edges)
    body = (re.sub(re.escape(FUSE_S) + r".*?" + re.escape(FUSE_E), lambda _: block, body, flags=re.S)
            if FUSE_S in body else body.rstrip() + "\n\n" + block + "\n")
    dest = NOTE_ROOT / folder / path.name
    if dest != path:
        (dest.parent / "figs").mkdir(parents=True, exist_ok=True)
        for f in re.findall(r"!\[\[([^\]]+)\]\]", body):
            old = path.parent / "figs" / f
            if old.exists():
                old.rename(dest.parent / "figs" / f)
        path.unlink()
    dest.write_text(body)
    set_note_path(pid, dest)
    print(f"  -> {dest}")
    return dest


def frontmatter_extra(p: dict, doc: dict, resolved: list[dict]) -> dict:
    dom_ids = {t["canonical_en"]: t["_id"] for t in store.db().tags.find({"type": "domain"})}
    return {"paper_id": p["_id"],
            "domains": [f'"{d}"' for d in doc["domains"]],
            "tag_ids": [dom_ids[d] for d in doc["domains"] if d in dom_ids] +
                       [r["target"] for r in resolved if r["persisted"]],
            "tag_status": "provisional"}


def ordered_tag_names(resolved: list[dict]) -> list[str]:
    """frontmatter tags 順序:task → concept → entity(先看到「在解什麼」)。"""
    rank = lambda r: (0 if r.get("level") == "area" else 1) if r["type"] == "task" else \
        {"concept": 2, "entity": 3}.get(r["type"], 4)  # noqa: E731
    return list(dict.fromkeys(r["display"] for r in sorted(resolved, key=rank)))


def retag(pid: str, pool: Pool) -> None:
    """只重做 tag(① v2 抽取 → 全文驗證 → ② 比對),更新筆記 frontmatter;正文與知識融合不動。"""
    p = load_paper(pid)
    np_ = p.get("note_path") or ""
    if not np_.startswith("vault:"):
        raise SystemExit(f"{pid} 沒有 v2 筆記")
    path = NOTE_ROOT / np_[len("vault:"):]
    print(f"\n=== retag {p['title'][:70]}")
    doc = stage_tags(p, pool)
    print("  ① " + "; ".join(f"{c['type']}:{c['surface_name']}/{c['english_name']}"
                             f"{'' if c['kept'] else '(drop)'}" for c in doc["concepts"]))
    src, _, _, _ = get_fulltext(p)
    chunks = [src.text[i:i + 18000] for i in range(0, min(len(src.text), 72000), 18000)]
    facts = "\n\n---\n\n".join(pn.chat(tcfg.CHAT_API, tcfg.CHAT_MODEL, pn.EXTRACT_SYS,
                                       f"Paper: {p['title']}\nChunk {ci + 1}/{len(chunks)}:\n{ch}",
                                       max_tokens=1800) for ci, ch in enumerate(chunks))
    concepts, vlog = validate_tags(doc, facts, src)
    print("  ③ " + ", ".join(f"{x.get('name')}:{x.get('action')}"
                             f"{'' if x.get('action') != 'add' else ('✓' if x.get('evidence_ok') else '✗')}"
                             for x in vlog))
    resolved = resolve_concepts(concepts, pool)
    print("  ② " + "; ".join(f"{r['type']}:{r['display']}[{r['action']}/{r['relation']}"
                             f"{'→' + r['target_name'] if r['target_name'] else ''}]" for r in resolved))
    store.db().tag_candidates.update_one({"_id": doc["_id"]}, {"$set": {
        "validation": vlog, "resolution_dry": resolved, "resolution_pool": getattr(pool, "_label", "db"),
        "resolved_at": store.now()}})
    names = ordered_tag_names(resolved)
    path.write_text(set_frontmatter(path.read_text(), names, frontmatter_extra(p, doc, resolved)))
    print(f"  tags → {names}\n  -> {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="", help="逗號分隔 paper _id(conf:id)")
    ap.add_argument("--title", action="append", default=[], help="以標題片段找論文(可多次)")
    ap.add_argument("--pool-report", type=Path, help="tagging migrate dry run 報告目錄(提議的 pool)")
    ap.add_argument("--vlm-api", default="http://10.8.22.92:1234/v1")
    ap.add_argument("--vlm-model", default="unsloth/qwen3.5-4b")
    ap.add_argument("--folder")
    ap.add_argument("--compose-model", help="選用獨立的筆記組稿模型")
    ap.add_argument("--extract-model", help="選用獨立的原文擷取模型")
    ap.add_argument("--retag", action="store_true", help="只重做 tag 並更新已生成筆記的 frontmatter")
    ap.add_argument("--repair", type=Path, action="append", default=[],
                    help="修已生成的筆記(與 --ids 一一對應)")
    a = ap.parse_args()
    pn.REASONING_EFFORT = tcfg.REASONING_EFFORT
    if a.extract_model:
        tcfg.CHAT_MODEL = a.extract_model
    ids = [x for x in a.ids.split(",") if x]
    if a.repair:
        for path, pid in zip(a.repair, ids):
            repair(path, pid)
        return
    for t in a.title:
        hit = list(db.get_db().papers.find({"title": {"$regex": re.escape(t), "$options": "i"}}, {"_id": 1}))
        if len(hit) != 1:
            raise SystemExit(f"title '{t}' matched {len(hit)} papers")
        ids.append(hit[0]["_id"])
    if a.pool_report:
        from tagging import dryrun
        pool = dryrun.load_pool(a.pool_report)
        pool._label = str(a.pool_report)
    else:
        pool = Pool.from_db()
        pool._label = "db"
    print(f"pool: {len(pool.tags)} tags ({pool._label})")
    if a.retag:
        for pid in ids:
            retag(pid, pool)
        return
    vlm = (a.vlm_api, a.vlm_model) if a.vlm_model else None
    for pid in ids:
        make(pid, pool, vlm, a.folder, a.compose_model, a.extract_model)


if __name__ == "__main__":
    try:
        main()
    except note_progress.NoteCancelled:
        raise SystemExit(note_progress.CANCEL_EXIT) from None
    except note_progress.NoteTrackingError as exc:
        if not os.environ.get("PAPER_NOTE_CANCEL_FILE"):
            raise SystemExit(str(exc)) from None
        note_progress.emit("tracking_error", message=str(exc))
        raise SystemExit(note_progress.TRACKING_ERROR_EXIT) from None
