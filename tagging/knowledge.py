"""知識網:讓 v2 筆記之間真正連起來。

python -m tagging.knowledge densify [--k 6] [--workers 4]   補判「筆記 ↔ 筆記」之間尚未判過的關係(LLM)
python -m tagging.knowledge topics  [--workers 3]           依 tag/內容分主題,每主題寫一篇整合筆記(LLM)
python -m tagging.knowledge linkify                          重寫所有 v2 筆記的連結區塊(不呼叫 LLM)
python -m tagging.knowledge all                              以上三步依序

為什麼需要:
- 生成時只對「當下已存在」的論文判關係 → 先生成的筆記看不到後來的筆記(densify 補齊)
- 融合區塊只寫論文名,不是 [[wikilink]] → Obsidian 圖上沒有線(linkify 補上 + 反向連結)
- 洞見只有「單篇 vs 鄰居」→ 缺主題層級的整合(topics)

寫入:
- paper_edges(與生成時同格式、同 accepted 規則)
- topics collection {_id, name, summary, papers[], note_path, md, updated_at}
- vault:論文筆記/00_主題整合/<主題>.md;每篇 v2 筆記末尾的 <!--links:start/end--> 區塊
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipelines.notes import paper_notes_v2 as v2  # noqa: E402
from tagging import config, store  # noqa: E402
from tagging.llm import chat, chat_obj  # noqa: E402
from tagging.terms import TERM_RULE  # noqa: E402  技術術語保留英文,見 tagging/terms.py

VAULT = v2.NOTE_ROOT
TOPIC_DIR = "00_主題整合"
LINK_S, LINK_E = "<!--links:start-->", "<!--links:end-->"
REL_ZH = {"builds_on": "延伸自", "same_problem_diff_method": "同問題不同方法", "contradicts": "結論相左",
          "complementary": "互補", "applies": "應用了"}
REL_ZH_INV = {"builds_on": "被延伸於", "applies": "被應用於"}


# ───────────────────────── 共用 ─────────────────────────
def notes() -> dict[str, dict]:
    """paper_id → {path, stem, title, folder, p}(只取 v2 且檔案存在)。"""
    out = {}
    for p in store.db().papers.find({"note_version": "v2"}, {"emb": 0}):
        rel = str(p.get("note_path", ""))
        if not rel.startswith("vault:"):
            continue
        path = VAULT / rel[len("vault:"):]
        if path.exists():
            out[p["_id"]] = {"path": path, "stem": path.stem, "title": p["title"],
                             "folder": path.parent.name, "p": p}
    return out


def _short(title: str) -> str:
    return re.split(r"[:：]", title)[0].strip()[:60]


def _note_tags(path: Path) -> list[str]:
    m = re.search(r"^tags:\n((?:  - .*\n)+)", path.read_text(), re.M)
    return re.findall(r"^  - (.+)$", m.group(1), re.M) if m else []


def _note_summary(path: Path, n: int = 1600) -> str:
    """TL;DR + 一、的前段(去掉 frontmatter、圖片、系統區塊)。"""
    t = path.read_text()
    t = re.sub(r"^---\n.*?\n---\n", "", t, flags=re.S)
    t = re.sub(r"<!--fusion:start-->.*", "", t, flags=re.S)
    t = re.sub(r"!\[\[[^\]]+\]\]", "", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()[:n]


# ───────────────────────── ① densify ─────────────────────────
def _src_text(p: dict) -> v2.SourceText | None:
    pdf_dir = Path(__file__).resolve().parents[1] / "backend" / "cache" / "pdf"
    fp = pdf_dir / f"{p['id']}.pdf"
    try:
        if fp.exists():
            raw = v2.pn._pdftotext(fp.read_bytes())
        else:
            got = v2.pn.anthology_pdf_text({"id": p["id"]})
            if not got:
                return None
            raw, pdf = got
            pdf_dir.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(pdf)
        return v2.SourceText(raw) if len(raw) > 5000 else None
    except Exception:  # noqa: BLE001
        return None


def densify(k: int = 6, min_cos: float = 0.6, workers: int = 4) -> None:
    N = notes()
    corpus = v2.Corpus.get()
    ids = [pid for pid in N if pid in corpus.ix]
    E = corpus.emb[[corpus.ix[i] for i in ids]]
    S = E @ E.T
    judged = {(e["source_paper_id"], e["target_paper_id"]) for e in store.db().paper_edges.find(
        {}, {"source_paper_id": 1, "target_paper_id": 1})}
    pairs: dict[tuple[str, str], float] = {}
    for a, pa in enumerate(ids):
        for b in np.argsort(-S[a])[1:k + 1]:
            pb = ids[int(b)]
            if S[a, b] < min_cos or (pa, pb) in judged or (pb, pa) in judged:
                continue
            key = tuple(sorted((pa, pb)))
            pairs[key] = max(pairs.get(key, 0), float(S[a, b]))
    print(f"densify: {len(ids)} notes, {len(pairs)} new pairs to judge", flush=True)
    by_src: dict[str, list[tuple[str, float]]] = {}
    for (a, b), c in pairs.items():
        by_src.setdefault(a, []).append((b, c))

    def run(src_id: str) -> tuple[int, int]:
        p = N[src_id]["p"]
        src = _src_text(p)
        if src is None:
            print(f"  skip {src_id}: no fulltext", flush=True)
            return 0, 0
        rel = [{"paper_id": t, "meta": corpus.meta[corpus.ix[t]], "cos": round(c, 4), "rrf": 0.0,
                "channels": ["note-pair"]} for t, c in by_src[src_id]]
        edges = [e for e in v2.judge_edges(p, src, rel) if not e.get("skip")]
        for e in edges:
            store.db().paper_edges.replace_one(
                {"_id": e["_id"]}, {k_: v for k_, v in e.items() if k_ not in ("title", "venue", "url")}, upsert=True)
        acc = sum(e["status"] == "accepted" for e in edges)
        print(f"  {_short(p['title'])}: {len(rel)} pairs → {len(edges)} edges ({acc} accepted)", flush=True)
        return len(edges), acc

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(run, list(by_src)))
    print(f"densify done: {sum(r[0] for r in res)} edges, {sum(r[1] for r in res)} accepted "
          f"({time.time() - t0:.0f}s)", flush=True)


# ───────────────────────── ② topics ─────────────────────────
GROUP_SYS = """你是研究主題策展人。給你一批論文(編號、標題、tag),把它們分成 6–10 個「研究主題」。
規則:
- 每個主題 4–9 篇,是讀者會想放在一起比較的一組論文(同一問題、同一類方法或同一評估議題),不是大而空的領域。
- 每一篇論文都必須放進至少 1 個主題(最多 2 個);所有編號都要出現。
- 主題名稱用繁體中文 6–16 字,具體(如「多代理系統的記憶共享與壓縮」,不要「LLM 研究」)。
只輸出 JSON:{"topics":[{"name":"...","why":"一句話:這組論文共同在處理什麼","papers":[編號,...]}]}"""
GROUP_SYS += TERM_RULE

TOPIC_SYS = """你是資深研究員,為一個研究主題寫「跨論文整合筆記」(繁體中文、Obsidian markdown)。
素材:每篇論文的筆記摘要,以及論文之間已驗證的關係。
輸出以下章節(用 ## 標題),內容要具體(帶方法名、數字、條件),不得編造素材外的事實:
## 一句話
這個主題在解決什麼核心問題、目前走到哪。
## 問題與共同前提
## 方法光譜
一張表 | 論文 | 核心做法 | 關鍵假設 | 代價/限制 |,論文欄用提供的 [[連結]] 原樣。之後 2–4 句說明這些方法沿哪幾個軸線分布。
## 結論的共識與分歧
哪些結論多篇一致;哪些看似矛盾,並說明是因為條件/指標不同還是真的衝突。
## 合看才得到的洞見
3–5 點。每點都要是單看任一篇得不到的結論,句尾標出依據的 [[連結]]。
## 尚未解決的問題
3–5 點,具體到可以當研究題目。
## 建議閱讀順序
依序列出 [[連結]] 並各附一句理由。
提到論文時一律使用提供的 [[連結]] 原樣(含 | 後的顯示名)。不要輸出 frontmatter。"""
TOPIC_SYS += TERM_RULE


def escape_table_links(md: str) -> str:
    """表格行(以 | 開頭)內的 [[a|b]] → [[a\\|b]],否則 Obsidian 會把 | 當欄位分隔。"""
    return "\n".join(re.sub(r"\[\[([^\]|\\]+)\|([^\]]+)\]\]", r"[[\1\\|\2]]", ln) if ln.lstrip().startswith("|") else ln
                     for ln in md.split("\n"))


def _link(n: dict) -> str:
    return f"[[{n['stem']}|{_short(n['title'])}]]"


def topics(workers: int = 3) -> None:
    N = notes()
    ids = sorted(N, key=lambda x: N[x]["folder"])
    lines = [f"{i}. {N[pid]['title']} | tags: {', '.join(_note_tags(N[pid]['path'])[:8])}"
             for i, pid in enumerate(ids)]
    j = chat_obj(GROUP_SYS, "\n".join(lines), max_tokens=3000)
    groups = []
    for t in j.get("topics") or []:
        ps = [ids[int(x)] for x in t.get("papers") or [] if str(x).isdigit() and int(x) < len(ids)]
        if len(ps) >= 3 and t.get("name"):
            groups.append({"name": str(t["name"]).strip(), "why": str(t.get("why", "")), "papers": ps})
    # 補漏:沒被分到的論文 → 依論文 emb 與各主題質心的 cos 指派(≥ 0.6)
    emb = {p["_id"]: np.frombuffer(bytes(p["emb"]), dtype=np.float32) for p in store.db().papers.find(
        {"_id": {"$in": ids}}, {"emb": 1})}
    unit = {k: v / max(np.linalg.norm(v), 1e-9) for k, v in emb.items()}
    placed = {x for g in groups for x in g["papers"]}
    for pid in ids:
        if pid in placed or pid not in unit or not groups:
            continue
        cents = [np.mean([unit[x] for x in g["papers"] if x in unit], axis=0) for g in groups]
        sims = [float(unit[pid] @ (c_ / max(np.linalg.norm(c_), 1e-9))) for c_ in cents]
        b = int(np.argmax(sims))
        if sims[b] >= 0.6:
            groups[b]["papers"].append(pid)
    print(f"  coverage: {len({x for g in groups for x in g['papers']})}/{len(ids)} papers", flush=True)
    print(f"topics: {len(groups)} groups: " + "; ".join(f"{g['name']}({len(g['papers'])})" for g in groups), flush=True)
    (VAULT / TOPIC_DIR).mkdir(exist_ok=True)
    edges = list(store.db().paper_edges.find({"status": "accepted"}))
    col = store.db().topics
    keep_ids = set()

    def write(g: dict) -> None:
        ps = g["papers"]
        inside = [e for e in edges if e["source_paper_id"] in ps and e["target_paper_id"] in ps]
        md = None
        # 依論文數縮放每篇摘要長度(總預算約 14k 字),失敗再砍半重試一次,避免超出 context(HTTP 400)
        for budget in (14000, 7000):
            per = max(300, min(1600, budget // max(len(ps), 1)))
            ins = max(80, min(300, budget // 3 // max(len(inside), 1)))
            mats = "\n\n".join(f"### {_link(N[pid])}\n{_note_summary(N[pid]['path'], per)}" for pid in ps)
            rels = "\n".join(f"- {_link(N[e['source_paper_id']])} —{e['relation']}→ "
                             f"{_link(N[e['target_paper_id']])}:{e.get('insight', '')[:ins]}" for e in inside) or "(無)"
            user = f"主題:{g['name']}\n為何成組:{g['why']}\n\n=== 論文筆記摘要 ===\n{mats}\n\n=== 已驗證關係 ===\n{rels}"
            try:
                md = chat(TOPIC_SYS, user, max_tokens=5000).strip()
                break
            except Exception as e:  # noqa: BLE001
                print(f"  topic retry {g['name']} (budget {budget}): {e}", flush=True)
        if md is None:
            print(f"  topic failed {g['name']}", flush=True)
            return
        md = escape_table_links(re.sub(r"^```(?:markdown)?\s*|\s*```$", "", md))
        fname = re.sub(r'[\\/:*?"<>|]', "", g["name"])[:60]
        tid = "topic:" + fname
        keep_ids.add(tid)
        fm = ("---\n" f'title: "{g["name"]}"\n' "type: topic\n" "generated: true\n"
              f"updated: {time.strftime('%Y-%m-%d')}\n" "tags:\n  - 主題整合\n" "papers:\n" +
              "".join(f'  - "[[{N[p]["stem"]}]]"\n' for p in ps) + "---\n")
        body = (fm + f"# {g['name']}\n\n> [!note] 系統生成的主題整合筆記\n> {g['why']}\n> "
                f"涵蓋 {len(ps)} 篇:" + "、".join(_link(N[p]) for p in ps) + "\n\n" + md + "\n")
        path = VAULT / TOPIC_DIR / f"{fname}.md"
        path.write_text(body)
        col.replace_one({"_id": tid}, {"_id": tid, "name": g["name"], "summary": g["why"], "papers": ps,
                                       "note_path": f"vault:{TOPIC_DIR}/{fname}.md", "md": body,
                                       "updated_at": store.now()}, upsert=True)
        print(f"  topic ok: {g['name']} ({len(ps)} papers, {len(inside)} internal edges)", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(write, groups))
    # 舊主題(這次沒產生的)移除 DB 紀錄與檔案
    # 只清 v2 這條管線自己的主題;topic_synthesis.py 產生的會議主題帶 scope 欄位,不能誤刪
    for old in col.find({"_id": {"$nin": list(keep_ids)}, "scope": {"$exists": False}}):
        f = VAULT / old["note_path"][len("vault:"):]
        if f.exists() and "generated: true" in f.read_text()[:400]:
            f.unlink()
        col.delete_one({"_id": old["_id"]})


# ───────────────────────── ③ linkify ─────────────────────────
def linkify() -> None:
    N = notes()
    by_title = {v2.normalize(n["title"]): pid for pid, n in N.items()}
    edges = list(store.db().paper_edges.find({"status": "accepted"}))
    topic_of: dict[str, list[dict]] = {}
    for t in store.db().topics.find():
        for pid in t["papers"]:
            topic_of.setdefault(pid, []).append(t)
    n_links = 0
    for pid, n in N.items():
        body = n["path"].read_text()
        # 1. 融合區塊的參考清單:有筆記的論文改成 wikilink
        def ref(m: re.Match) -> str:
            tid = by_title.get(v2.normalize(m.group(2)))
            return f"{m.group(1)}[[{N[tid]['stem']}|{m.group(2)}]]{m.group(3)}" if tid and tid != pid else m.group(0)
        body = re.sub(r"^(- \[\d+\] )(?!\[\[)(.+?)(\((?:[A-Z][^()]*\d{4}[^()]*)\).*)$", ref, body, flags=re.M)
        # 2. 連結區塊(每次整段重寫)
        rows = []
        for e in edges:
            if e["source_paper_id"] == pid and e["target_paper_id"] in N:
                other, rel = e["target_paper_id"], REL_ZH.get(e["relation"], e["relation"])
            elif e["target_paper_id"] == pid and e["source_paper_id"] in N:
                other = e["source_paper_id"]
                rel = REL_ZH_INV.get(e["relation"], REL_ZH.get(e["relation"], e["relation"]))
            else:
                continue
            if other == pid:
                continue
            ins = re.sub(r"\s+", " ", str(e.get("insight", ""))).replace("|", "/")
            rows.append((other, rel, ins))
        seen, uniq = set(), []
        for r in rows:
            if r[0] not in seen:
                seen.add(r[0])
                uniq.append(r)
        ext = [e for e in edges if e["source_paper_id"] == pid and e["target_paper_id"] not in N]
        parts = [LINK_S, "# 附三、知識網連結(系統生成)", ""]
        if topic_of.get(pid):
            parts += ["**所屬主題**:" + "、".join(f"[[{t['note_path'].split('/')[-1][:-3]}|{t['name']}]]"
                                                for t in topic_of[pid]), ""]
        if uniq:
            parts += ["## 相關筆記", "", "| 筆記 | 關係 | 兩篇合看 |", "| :--- | :--- | :--- |"]
            parts += ["| " + _link(N[o]).replace("|", "\\|") + f" | {r} | {i} |" for o, r, i in uniq]
            parts.append("")
        else:
            parts += ["目前沒有與其他筆記通過驗證的關係。", ""]
        if ext:
            parts.append(f"另有 {len(ext)} 篇尚無筆記的相關論文,見上方「附二」。")
        parts.append(LINK_E)
        block = "\n".join(parts)
        if LINK_S in body:
            body = re.sub(re.escape(LINK_S) + r".*?" + re.escape(LINK_E), lambda _: block, body, flags=re.S)
        else:
            body = body.rstrip() + "\n\n" + block + "\n"
        n["path"].write_text(body)
        n_links += len(uniq)
    print(f"linkify: {len(N)} notes, {n_links} note-to-note links (directed count)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["densify", "topics", "linkify", "all"])
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    v2.pn.REASONING_EFFORT = config.REASONING_EFFORT
    if a.cmd in ("densify", "all"):
        densify(a.k, workers=a.workers)
    if a.cmd in ("topics", "all"):
        topics(workers=min(a.workers, 3))
    if a.cmd in ("linkify", "all"):
        linkify()


if __name__ == "__main__":
    main()
