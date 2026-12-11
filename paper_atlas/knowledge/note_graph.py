"""論文筆記圖譜化:細粒度概念標籤 + 筆記間連結 + MOC 主題頁(Obsidian graph)。

對 NOTES_ROOT 下所有筆記(排除 _MOC/):
  1. 概念標籤:本地 LLM 讀 title+TL;DR,從全域詞表(_MOC/_tag_registry.json)
     優先重用、必要時新增,給每篇 2-4 個細粒度概念 tag(如 kv-cache壓縮、
     稀疏自編碼器、獎勵模型)→ 寫回 frontmatter tags
  2. 相關論文連結:embedding(nomic)算 cosine,每篇 top-3(≥0.45)寫入
     `## 相關論文` 區段([[wiki 連結]] + 共同概念),Obsidian graph 直接成邊
  3. MOC 主題頁:每個 ≥2 篇的概念 tag 生成 _MOC/MOC-<tag>.md,反向列出成員
     ([[...]]),筆記尾端加「所屬主題」連回 hub → graph 形成星狀簇

冪等:區段用 <!--graph:start/end--> 標記包住,重跑整段替換。

用法:
  python -m paper_atlas.knowledge.note_graph                     # 預設 root=00_頂會自動筆記
  python -m paper_atlas.knowledge.note_graph --root <path> --api http://10.8.22.92:1234/v1
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen

from paper_atlas.paths import CONFERENCE_NOTES as DEFAULT_ROOT

MARK_S, MARK_E = "<!--graph:start-->", "<!--graph:end-->"

TAG_SYS = """你是論文概念標籤器。給論文的標題與 TL;DR,輸出 2-4 個細粒度「概念標籤」。
規則:
- 優先重用「既有詞表」中的標籤(語意相同就用既有的,不要造同義新詞)
- 詞表沒有才新增;標籤是具體技術概念(如 kv-cache壓縮、稀疏自編碼器、測試時擴展、
  獎勵模型、思維鏈、資料合成),不是寬泛領域(如 深度學習、LLM)
- 每個標籤 2-8 字,不含空格(用連字號),中文優先
- 只輸出標籤,一行一個,不要編號不要解釋"""


def post_json(url: str, body: dict, timeout: int = 300) -> dict:
    req = Request(url, data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as r:
        return json.load(r)


def chat(api: str, model: str, system: str, user: str, max_tokens: int = 600) -> str:
    d = post_json(f"{api}/chat/completions", {
        "model": model, "temperature": 0.0, "max_tokens": max_tokens,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}]})
    return (d["choices"][0]["message"]["content"] or "").strip()


def embed(api: str, emb_model: str, texts: list[str]) -> list[list[float]]:
    out = []
    for i in range(0, len(texts), 16):
        d = post_json(f"{api}/embeddings", {"model": emb_model, "input": texts[i:i + 16]})
        out += [e["embedding"] for e in d["data"]]
    return out


def cosine(a: list[float], b: list[float]) -> float:
    num = sum(x * y for x, y in zip(a, b))
    da = sum(x * x for x in a) ** 0.5
    db = sum(x * x for x in b) ** 0.5
    return num / max(da * db, 1e-9)


def parse_note(path: Path) -> dict:
    t = path.read_text()
    fm = re.match(r"---\n(.*?)\n---\n", t, re.S)
    title = path.stem
    tags: list[str] = []
    if fm:
        m = re.search(r'title:\s*"?(.+?)"?\s*$', fm.group(1), re.M)
        if m:
            title = m.group(1)
        in_tags = False
        for ln in fm.group(1).splitlines():
            if re.match(r"tags:\s*$", ln):
                in_tags = True
                continue
            if in_tags:
                im = re.match(r"\s*-\s*(.+)$", ln)
                if im:
                    tags.append(im.group(1).strip())
                else:
                    in_tags = False
    tl = re.search(r"## TL;DR\n(.*?)(?=\n#)", t, re.S)
    return {"path": path, "stem": path.stem, "title": title, "tags": tags,
            "tldr": (tl.group(1).strip() if tl else "")[:1200], "text": t}


def norm_tag(t: str) -> str:
    t = re.sub(r"[\s_/]+", "-", t.strip().strip("-#"))
    return re.sub(r"[^\w一-鿿-]+", "", t)


def set_frontmatter_tags(text: str, tags: list[str]) -> str:
    fm = re.match(r"---\n(.*?)\n---\n", text, re.S)
    if not fm:
        return text
    body = fm.group(1)
    body = re.sub(r"tags:\n(?:\s*-\s*.*\n?)*", "", body)
    body = body.rstrip("\n") + "\ntags:\n" + "".join(f"  - {t}\n" for t in tags)
    return f"---\n{body}---\n" + text[fm.end():]


def replace_graph_section(text: str, section: str) -> str:
    block = f"{MARK_S}\n{section}\n{MARK_E}"
    if MARK_S in text:
        return re.sub(re.escape(MARK_S) + r".*?" + re.escape(MARK_E), block, text, flags=re.S)
    return text.rstrip("\n") + "\n\n" + block + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--api", default="http://10.8.22.92:1234/v1")
    ap.add_argument("--apis", default="http://10.8.22.92:1234/v1,http://10.8.22.76:1234/v1",
                    help="逗號分隔多端點,標籤呼叫輪替分流(注意模型 id 需兩邊都認得)")
    ap.add_argument("--workers", type=int, default=3, help="每端點並行數")
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    ap.add_argument("--embed-model", default="text-embedding-nomic-embed-text-v1.5")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--min-cos", type=float, default=0.45)
    args = ap.parse_args()
    root = Path(args.root)
    moc_dir = root / "_MOC"
    moc_dir.mkdir(exist_ok=True)
    reg_path = moc_dir / "_tag_registry.json"
    registry: list[str] = json.loads(reg_path.read_text()) if reg_path.exists() else []

    notes = [parse_note(p) for p in sorted(root.rglob("*.md"))
             if "_MOC" not in p.parts]
    print(f"{len(notes)} notes")

    # ── 1. 概念標籤(並行:多線程 × 多端點輪替)──
    from concurrent.futures import ThreadPoolExecutor, as_completed
    apis = [a.strip() for a in args.apis.split(",") if a.strip()] or [args.api]

    def resolve_model(api: str, want: str) -> str:
        """各端點 model id 可能不同(openai/gpt-oss-20b vs gpt-oss-20b)→ 查 /models 對尾綴。"""
        try:
            with urlopen(Request(f"{api}/models"), timeout=10) as r:
                ids = [m["id"] for m in json.load(r).get("data", [])]
            tail = want.split("/")[-1]
            return next((i for i in ids if i == want), None) or \
                   next((i for i in ids if i.split("/")[-1] == tail), want)
        except Exception:  # noqa: BLE001
            return want

    model_by_api = {a: resolve_model(a, args.model) for a in apis}
    print("endpoints:", {a: m for a, m in model_by_api.items()})
    todo = []
    for n in notes:
        existing_concepts = [t for t in n["tags"] if t in registry]
        if existing_concepts:
            n["concepts"] = existing_concepts
        else:
            todo.append(n)
    print(f"tagging {len(todo)} notes on {len(apis)} endpoints x {args.workers} workers")
    reg_lock = threading.Lock()

    def tag_one(idx_n):
        idx, n = idx_n
        with reg_lock:
            vocab = "、".join(registry[-80:]) or "(空)"
        api = apis[idx % len(apis)]
        reply = chat(api, model_by_api[api], TAG_SYS,
                     f"既有詞表:{vocab}\n\n標題:{n['title']}\nTL;DR:\n{n['tldr']}")
        concepts = []
        for ln in reply.splitlines():
            t = norm_tag(ln)
            if 2 <= len(t) <= 24 and not t.lower().startswith(("llm", "深度學習")):
                concepts.append(t)
        return n, concepts[:4]

    with ThreadPoolExecutor(max_workers=args.workers * len(apis)) as ex:
        futs = {ex.submit(tag_one, (i, n)): n for i, n in enumerate(todo)}
        done_n = 0
        for fut in as_completed(futs):
            n = futs[fut]
            done_n += 1
            try:
                n2, concepts = fut.result()
                n2["concepts"] = concepts
                with reg_lock:
                    for t in concepts:
                        if t not in registry:
                            registry.append(t)
            except Exception as e:  # noqa: BLE001 — 單篇失敗不拖垮全庫
                print(f"  !! tag fail {n['stem'][:40]}: {str(e)[:80]}")
                n["concepts"] = []
            if done_n % 50 == 0 or done_n == len(todo):
                print(f"  tagged {done_n}/{len(todo)}", flush=True)
    reg_path.write_text(json.dumps(registry, ensure_ascii=False, indent=1))

    # ── 2. 相似度連結 ──
    vecs = embed(args.api, args.embed_model,
                 [f"{n['title']}\n{n['tldr']}" for n in notes])
    for i, n in enumerate(notes):
        sims = sorted(((cosine(vecs[i], vecs[j]), j) for j in range(len(notes)) if j != i),
                      reverse=True)
        n["related"] = [(s, notes[j]) for s, j in sims[: args.topk] if s >= args.min_cos]

    # ── 3. 寫回筆記 + MOC ──
    tag2notes: dict[str, list[dict]] = {}
    for n in notes:
        for t in n["concepts"]:
            tag2notes.setdefault(t, []).append(n)

    for n in notes:
        lines = ["## 相關論文"]
        for s, m in n["related"]:
            shared = set(n["concepts"]) & set(m["concepts"])
            why = f"共同概念:{('、'.join(sorted(shared)))}" if shared else f"語意相近(cos={s:.2f})"
            lines.append(f"- [[{m['stem']}]] — {why}")
        if len(lines) == 1:
            lines.append("- (暫無:相似度低於門檻)")
        hubs = [t for t in n["concepts"] if len(tag2notes.get(t, [])) >= 2]
        lines.append("\n## 所屬主題")
        lines.append(" ".join(f"[[MOC-{t}]]" for t in hubs) or "-")
        text = set_frontmatter_tags(n["text"], list(dict.fromkeys(n["tags"] + n["concepts"])))
        n["path"].write_text(replace_graph_section(text, "\n".join(lines)))

    n_moc = 0
    for t, members in tag2notes.items():
        if len(members) < 2:
            continue
        lines = [f"# MOC-{t}", "", f"概念「{t}」相關論文({len(members)}):", ""]
        for m in sorted(members, key=lambda x: x["stem"]):
            lines.append(f"- [[{m['stem']}]] — {m['title']}")
        (moc_dir / f"MOC-{t}.md").write_text("\n".join(lines) + "\n")
        n_moc += 1
    print(f"graph done: {len(notes)} notes linked, {n_moc} MOC hubs, "
          f"registry={len(registry)} tags")


if __name__ == "__main__":
    main()
