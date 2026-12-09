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
  python topic_synthesis.py --conf emnlp2026 [--k 55] [--workers 2] [--limit 3]

已寫入但不是易讀版(style != "read")的主題會被重寫;大主題分組與總覽見 topic_hierarchy.py。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from pymongo import MongoClient
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from tagging.knowledge import escape_table_links, _note_summary, _short  # noqa: E402
from tagging.llm import chat, chat_obj  # noqa: E402

NOTES_DIR = ROOT / "notes"
VAULT_DIR = Path(os.environ.get("PAPER_VAULT_NOTES_DIR",
                                str(Path.home() / "Documents/arthurwang_DB/AI Knowledge/論文筆記")))
TOPIC_ROOT = "00_主題整合"
MIN_SIZE, MAX_SIZE = 6, 45

NAME_SYS = """你是研究主題策展人。給你同一群論文的標題(已用語意相似度分在一起),替這群論文取一個研究主題名。
- 主題名用繁體中文 6–18 字,具體到讀者一看就知道在比較什麼(如「KV Cache 壓縮與淘汰策略」,不要「LLM 效率」)
- why:一句話說明這群論文共同在處理什麼問題
- 若群內明顯混了少數離題論文,依多數論文命名即可
只輸出 JSON:{"name":"...","why":"..."}"""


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
STYLE = "read"  # topics.style;不是這個值的主題(舊版寬表格)會被重寫


def tldr(path: Path) -> str:
    """論文筆記的 TL;DR 區塊(主題頁的「論文筆記」卡片用);沒有就退回開頭摘要。"""
    t = path.read_text()
    m = re.search(r"^## TL;DR[^\n]*\n(.*?)(?=^#{1,2} |\Z)", t, re.S | re.M)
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


def digest(path: Path) -> dict:
    """論文筆記 → 精讀摘要(主題頁「逐篇精讀」用,不呼叫 LLM):
    problem 研究缺口、idea 核心概念(白話/類比)、findings 主要發現(舊直覺→論文發現)、limits 侷限。"""
    t = path.read_text()
    idea = _clean(_sec(t, r"^## 2\.1", r"^## 2\.2|^# 三、"))
    paras = [p for p in idea.split("\n\n") if p.strip() and not p.lstrip().startswith(("|", "```"))]
    idea = ""
    for p in paras:  # 前幾段,約 700 字
        if len(idea) + len(p) > 750 and idea:
            break
        idea += ("\n\n" if idea else "") + p.strip()
    findings = []
    for blk in re.split(r"^## ", _sec(t, r"^# 五、", r"^# 六、"), flags=re.M)[1:]:
        head, _, body = blk.partition("\n")
        body = _clean(body)
        before = re.search(r"\*\*舊直覺\*\*\s*[:：]\s*(.+)", body)
        after = re.search(r"\*\*論文發現\*\*\s*[:：]\s*(.+)", body)
        text = after.group(1) if after else " ".join(_items(body, 2, 300)) or body[:300]
        findings.append({"t": re.sub(r"^\d+(\.\d+)*\s*", "", head.strip()),
                         "before": before.group(1).strip()[:200] if before else "", "after": text.strip()[:420]})
    return {"problem": _items(_sec(t, r"^# 一、", r"^# 二、"), 3, 260), "idea": idea,
            "findings": findings[:4], "limits": _items(_sec(t, r"^# 七、", r"^# 八、"), 3, 220)}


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


def load(db, conf: str) -> dict[str, dict]:
    out = {}
    for p in db.papers.find({"_id": {"$regex": f"^{re.escape(conf)}:"}, "note_path": {"$nin": [None, ""]},
                             "emb": {"$exists": True}}, {"title": 1, "note_path": 1, "emb": 1}):
        path = resolve(p["note_path"])
        if path is None:
            continue
        v = np.frombuffer(bytes(p["emb"]), dtype=np.float32)
        out[p["_id"]] = {"title": p["title"], "path": path, "stem": path.stem,
                         "v": v / max(float(np.linalg.norm(v)), 1e-9)}
    return out


def cluster(N: dict[str, dict], k: int) -> list[list[str]]:
    ids = sorted(N)
    X = np.stack([N[i]["v"] for i in ids])
    lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
    groups = [[ids[j] for j in np.where(lab == c)[0]] for c in range(k)]
    # 過大群細分
    out: list[list[str]] = []
    while groups:
        g = groups.pop()
        if len(g) <= MAX_SIZE:
            out.append(g)
            continue
        sub = KMeans(n_clusters=math.ceil(len(g) / 30), n_init=10, random_state=0).fit_predict(
            np.stack([N[i]["v"] for i in g]))
        groups += [[g[j] for j in np.where(sub == c)[0]] for c in set(sub)]
    # 過小群併入最近的大群
    out.sort(key=len, reverse=True)
    big = [g for g in out if len(g) >= MIN_SIZE]
    cents = [np.mean([N[i]["v"] for i in g], axis=0) for g in big]
    for g in (g for g in out if len(g) < MIN_SIZE):
        for i in g:
            big[int(np.argmax([N[i]["v"] @ c for c in cents]))].append(i)
    return sorted(big, key=len, reverse=True)


def link(n: dict) -> str:
    return f"[[{n['stem']}|{_short(n['title'])}]]"


def plan(db, conf: str, N: dict, k: int, replan: bool, workers: int) -> list[dict]:
    f = ROOT / "cache" / f"topics_{conf}_plan.json"
    if f.exists() and not replan:
        P = json.loads(f.read_text())
        print(f"plan: reuse {f.name} ({len(P)} topics)", flush=True)
        return P
    groups = cluster(N, k)
    print(f"plan: {len(groups)} clusters, sizes {[len(g) for g in groups]}", flush=True)

    def name(g: list[str]) -> dict:
        titles = "\n".join(f"- {N[i]['title']}" for i in g[:50])
        j: dict = {}
        for _ in range(3):
            try:
                j = chat_obj(NAME_SYS, titles, max_tokens=300)
                if j.get("name"):
                    break
            except Exception as e:  # noqa: BLE001
                print(f"  name retry: {str(e)[:80]}", flush=True)
        return {"name": str(j.get("name") or _short(N[g[0]]["title"])).strip(),
                "why": str(j.get("why", "")).strip(), "papers": g}

    with ThreadPoolExecutor(workers) as ex:
        P = list(ex.map(name, groups))
    seen: dict[str, int] = {}
    for t in P:  # 主題名去重(同名加序號)
        base = re.sub(r'[\\/:*?"<>|]', "", t["name"] or "未命名主題")[:40]
        seen[base] = seen.get(base, 0) + 1
        t["name"] = base if seen[base] == 1 else f"{base}({seen[base]})"
    f.parent.mkdir(exist_ok=True)
    f.write_text(json.dumps(P, ensure_ascii=False, indent=1))
    db.topics.delete_many({"scope": conf})
    print("plan: " + "; ".join(f"{t['name']}({len(t['papers'])})" for t in P), flush=True)
    return P


def write_topic(db, conf: str, t: dict, N: dict, edges: list[dict]) -> str:
    ps = [p for p in t["papers"] if p in N]
    pset = set(ps)
    inside = [e for e in edges if e["source_paper_id"] in pset and e["target_paper_id"] in pset]
    md = None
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
    if not md:
        return f"  !! failed {t['name']}"
    md = escape_table_links(re.sub(r"^```(?:markdown)?\s*|\s*```$", "", md))
    md = re.sub(r"^# [^\n]*\n+", "", md)  # 模型偶爾仍輸出一級標題
    md = fix_links(md, [N[p] for p in ps])
    tid = f"topic:{conf}:{t['name']}"
    rel = f"{TOPIC_ROOT}/{conf}/{t['name']}.md"
    now = datetime.now(timezone.utc)
    fm = ("---\n" f'title: "{t["name"]}"\n' "type: topic\n" "generated: true\n" f"scope: {conf}\n"
          f"updated: {now:%Y-%m-%d}\n" "tags:\n  - 主題整合\n" "papers:\n" +
          "".join(f'  - "[[{N[p]["stem"]}]]"\n' for p in ps) + "---\n")
    body = (fm + f"# {t['name']}\n\n> [!note] 系統生成的主題整合筆記\n> {t['why']}\n> "
            f"涵蓋 {len(ps)} 篇,{len(inside)} 條已驗證關係\n\n" + md + "\n")
    out = NOTES_DIR / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(body)
    # update(非 replace):保留 topic_hierarchy.py 寫入的 area 欄位
    db.topics.update_one({"_id": tid}, {"$set": {
        "name": t["name"], "summary": t["why"], "papers": ps, "scope": conf, "note_path": rel, "md": body,
        "style": STYLE, "cards": {p: tldr(N[p]["path"]) for p in ps},
        "digests": {p: digest(N[p]["path"]) for p in ps}, "updated_at": now}}, upsert=True)
    return f"  ok {t['name']} ({len(ps)} papers, {len(inside)} edges)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", default="emnlp2026")
    ap.add_argument("--k", type=int, default=55, help="KMeans 初始群數(過大群會再細分)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="只寫前 N 個主題(試跑)")
    ap.add_argument("--replan", action="store_true")
    a = ap.parse_args()
    db = MongoClient(os.environ.get("PAPER_PIPELINE_MONGO_URI", "mongodb://localhost:27017"))[
        os.environ.get("PAPER_PIPELINE_DB", "paper_pipeline")]
    N = load(db, a.conf)
    print(f"{len(N)} {a.conf} papers with notes", flush=True)
    P = plan(db, a.conf, N, a.k, a.replan, a.workers)
    done = {d["name"] for d in db.topics.find({"scope": a.conf, "style": STYLE}, {"name": 1})}
    todo = [t for t in P if t["name"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(todo)} topics to write ({len(done)} already done)", flush=True)
    edges = list(db.paper_edges.find({"status": "accepted"},
                                     {"source_paper_id": 1, "target_paper_id": 1, "relation": 1, "insight": 1}))
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(write_topic, db, a.conf, t, N, edges) for t in todo]
        for i, f in enumerate(as_completed(futs), 1):
            print(f"{f.result()} | {i}/{len(todo)} ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
