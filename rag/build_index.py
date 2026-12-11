"""RAG 索引:四會論文(title+abstract)→ nomic embedding → MongoDB。

輸出(MongoDB paper_pipeline.papers,見 db.py):
  每篇一 doc:id/conf/type/title/authors/topic/tech_tags/llm_related/連結/abstract/
  note_path + emb(float32 bytes) + seq(行序,taxonomy 索引依賴)

可 resume(依 papers 筆數續算);~24k 篇、batch 32,本機 nomic 約 10-20 分鐘。

用法:
  python build_index.py [--api http://10.8.22.76:1234/v1]
  python build_index.py --tag-only [--tag-batch 20]  # 只跑 LLM 技術標籤,不重建 embedding
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(HERE.parent))

from pipelines.ingest import venue_registry  # noqa: E402
from pipelines.paper_dedupe import dedupe_rows  # noqa: E402
from rag import db  # noqa: E402

CONFS = {
    "icml2026": ("ICML 2026", Path.home() / "Documents/ICML2026/icml2026_papers.csv"),
    "neurips2025": ("NeurIPS 2025", Path.home() / "Documents/NeurIPS2025/neurips2025_papers.csv"),
    "iclr2026": ("ICLR 2026", Path.home() / "Documents/ICLR2026/iclr2026_papers.csv"),
    "cvpr2026": ("CVPR 2026", Path.home() / "Documents/CVPR2026/cvpr2026_papers.csv"),
    "akbc": ("AKBC", Path.home() / "Documents/AKBC/akbc_papers.csv"),
}

# Web 介面新增的會議(venues.json)，依註冊順序附加在內建之後(resume 依賴行序穩定)
venue_registry.merge(CONFS, venue_registry.index_confs())
NOTES_ROOT = HERE.parent / "notes/00_頂會自動筆記"
EMB_MODEL = "text-embedding-nomic-embed-text-v1.5"
CHAT_MODEL = "gpt-oss-20b"

# 預定義技術類別 — LLM 從這個列表中選，確保標籤一致
TECH_CATEGORIES = [
    "RAG",
    "KV Cache",
    "Agent",
    "LoRA / PEFT",
    "MoE",
    "RLHF",
    "DPO / Preference Optimization",
    "Long Context",
    "Speculative Decoding",
    "Quantization",
    "Pruning / Sparsity",
    "Diffusion Model",
    "Flow Matching",
    "SSM / Mamba",
    "In-Context Learning",
    "Chain of Thought",
    "Knowledge Graph",
    "Hallucination",
    "Safety / Red-teaming",
    "Federated Learning",
    "Continual Learning",
    "Test-Time Scaling",
    "Multimodal / VLM",
    "Code Generation",
    "Text Embedding",
    "Reward Model",
    "Benchmark / Evaluation",
    "Data Synthesis",
    "Efficient Inference",
    "3D / NeRF",
    "Agent Memory",
]

# 筆記 frontmatter tag → tech_tag:深度筆記人工/圖譜標的概念,同步進前端可篩選的
# tech_tags(LLM 只從 abstract 標,看不到筆記層的判斷)
NOTE_TAG_MAP = {"memory": "Agent Memory"}
# Agent Memory 依會議拆模態:視覺會議 → (Multimodal),文字會議 → (Text)
MULTIMODAL_CONFS = {"cvpr2026"}


def modality_tag(base: str, conf: str) -> str:
    if base == "Agent Memory":
        mod = "Multimodal" if conf in MULTIMODAL_CONFS else "Text"
        return f"Agent Memory ({mod})"
    return base

# 人工標註(blobs._id="manual_tags"):{tech_tag: ["conf:id", ...]}。給沒有深度
# 筆記的論文用,人工判斷持久化,--sync-note-tags / --tag-only 時合入 tech_tags(冪等)

TAG_SYS = f"""You are a research paper tagger. Given a batch of papers (title + abstract), assign zero or more technical tags to each paper from the fixed list below. Only assign tags that are DIRECTLY relevant to the core contribution of the paper (not just mentioned in passing).

VALID TAGS (use exact strings):
{json.dumps(TECH_CATEGORIES, ensure_ascii=False)}

Output a JSON array with one object per paper, in the same order as input:
[{{"id": <paper_id>, "tags": ["Tag1", "Tag2"]}}, ...]

Rules:
- Only use tags from the VALID TAGS list above
- Assign 0-5 tags per paper; prefer precision over recall
- A paper about RAG that briefly mentions LoRA should NOT get the LoRA tag
- Output raw JSON only, no explanation"""


def embed(api: str, texts: list[str]) -> list[list[float]]:
    req = Request(f"{api}/embeddings",
                  data=json.dumps({"model": EMB_MODEL, "input": texts}).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=300) as r:
        data = json.load(r)["data"]
    by_index = {}
    for item in data:
        index = item.get("index")
        if type(index) is not int or not 0 <= index < len(texts) or index in by_index:
            raise ValueError(f"Invalid or repeated embedding index: {index!r}")
        by_index[index] = item["embedding"]
    if len(by_index) != len(texts):
        raise ValueError(f"Expected {len(texts)} embeddings, received {len(by_index)}")
    return [by_index[index] for index in range(len(texts))]


def chat(api: str, system: str, user: str) -> str:
    body = {"model": CHAT_MODEL, "temperature": 0,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]}
    req = Request(f"{api}/chat/completions",
                  data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as r:
        return json.load(r)["choices"][0]["message"]["content"].strip()


def tag_batch(api: str, papers: list[dict]) -> dict[str, list[str]]:
    """LLM 對一批論文打技術標籤，回傳 {id: [tags]} dict。"""
    items = [{"id": p["id"], "title": p["title"],
              "abstract": (p["abstract"] or "")[:600]} for p in papers]
    prompt = json.dumps(items, ensure_ascii=False)
    for attempt in range(3):
        try:
            raw = chat(api, TAG_SYS, prompt)
            # 容錯：抽 JSON array
            m = re.search(r'\[[\s\S]*\]', raw)
            if not m:
                raise ValueError("no JSON array in response")
            parsed = json.loads(m.group())
            valid = set(TECH_CATEGORIES)
            return {str(item["id"]): [t for t in item.get("tags", []) if t in valid]
                    for item in parsed}
        except Exception as e:  # noqa: BLE001
            if attempt == 2:
                print(f"  tag_batch failed: {e}")
                return {str(p["id"]): [] for p in papers}
            time.sleep(5)
    return {}


def slugify(s: str, maxlen: int = 80) -> str:
    s = re.sub(r"[\s_]+", "-", re.sub(r"[^\w\s-]", "", s)).strip()
    return s[:maxlen].rstrip("-")


def note_index() -> dict[str, str]:
    """筆記檔名 = slugify(title).md → slug → 筆記相對路徑。"""
    out = {}
    if NOTES_ROOT.exists():
        for p in NOTES_ROOT.rglob("*.md"):
            if "_MOC" not in p.parts:
                out[p.stem] = str(p.relative_to(NOTES_ROOT.parent))
    return out


def note_fm_tags(rel_path: str) -> list[str]:
    """讀筆記 frontmatter 的 tags 列表(rel_path 相對於 notes/)。"""
    p = NOTES_ROOT.parent / rel_path
    try:
        head = p.read_text(errors="ignore")[:4000]
    except OSError:
        return []
    m = re.match(r"---\n(.*?)\n---\n", head, re.S)
    if not m:
        return []
    tags, in_tags = [], False
    for ln in m.group(1).splitlines():
        if re.match(r"tags:\s*$", ln):
            in_tags = True
            continue
        if in_tags:
            im = re.match(r"\s*-\s*(.+)$", ln)
            if im:
                tags.append(im.group(1).strip())
            else:
                in_tags = False
    return tags


def merge_note_tags(records: list[dict]) -> list[dict]:
    """把筆記 frontmatter tags(經 NOTE_TAG_MAP 映射)與 manual_tags blob
    的人工標註併入 tech_tags。冪等。回傳有變動的 record。"""
    manual = {tag: set(keys) for tag, keys in
              (db.load_blob("manual_tags") or {}).items()}
    changed = []
    for rec in records:
        mapped = []
        if rec.get("note_path"):
            mapped += [modality_tag(NOTE_TAG_MAP[t], rec["conf"])
                       for t in note_fm_tags(rec["note_path"])
                       if t in NOTE_TAG_MAP]
        key = f"{rec['conf']}:{rec['id']}"
        mapped += [tag for tag, keys in manual.items() if key in keys]
        add = [t for t in mapped if t not in (rec.get("tech_tags") or [])]
        if add:
            rec["tech_tags"] = (rec.get("tech_tags") or []) + add
            changed.append(rec)
    return changed


def load_rows() -> list[dict]:
    """從四個 CSV 組裝所有論文 row（不含 tech_tags）。"""
    notes = note_index()
    rows = []
    for conf, (venue, csvp) in CONFS.items():
        if not csvp.exists():
            continue
        insights: dict[str, dict] = {}
        ip = csvp.parent / "raw/insights.jsonl"
        if ip.exists():
            for line in ip.open():
                try:
                    d = json.loads(line)
                    if d.get("insight"):
                        insights[str(d["id"])] = d
                except json.JSONDecodeError:
                    pass
        conf_rows = []
        for r in csv.DictReader(csvp.open()):
            conf_rows.append({
                "id": str(r["id"]), "conf": conf, "venue": venue,
                "type": r.get("type", ""), "title": r.get("title", ""),
                "authors": (r.get("authors") or "")[:300],
                "topic": (r.get("topic_top") or "") + (
                    "->" + r["topic_sub"] if r.get("topic_sub") else ""),
                "tech_tags": [],
                "llm_related": r.get("llm_related", ""),
                "url": r.get("openreview") or r.get("virtualsite") or "",
                "pdf_url": r.get("pdf_url", ""),
                "abstract": (r.get("abstract") or "")[:2500],
                "note_path": notes.get(slugify(r.get("title", "")), ""),
                **{k: insights.get(str(r["id"]), {}).get(k, "") for k in
                   ("insight", "method", "mechanism", "evidence", "applicable")},
            })
        # 同會議同一篇被列兩次(oral+poster 場次)只收一筆;保留首筆以維持既有行序
        conf_rows, dropped = dedupe_rows(conf_rows)
        if dropped:
            print(f"{conf}: merged {dropped} duplicate listings")
        rows += conf_rows
    return rows


def run_tag_only(api: str, tag_batch_size: int) -> None:
    """讀取 papers,對所有 tech_tags==[] 的論文補跑 LLM 標籤,逐批回寫。"""
    records = db.load_meta()
    if not records:
        print("papers empty, run full build first")
        return
    todo = [r for r in records if not r.get("tech_tags")]
    print(f"{len(todo)}/{len(records)} papers need tagging")
    if not todo:
        print("all done")
        return

    t0 = time.time()
    for i in range(0, len(todo), tag_batch_size):
        batch = todo[i:i + tag_batch_size]
        tag_map = tag_batch(api, batch)
        updates = {}
        for rec in batch:
            tags = tag_map.get(str(rec["id"]))
            if tags:
                rec["tech_tags"] = tags
                updates[db.key_of(rec["conf"], rec["id"])] = {"tech_tags": tags}
        db.update_papers(updates)  # 每批即回寫,天然中繼
        done_n = min(i + tag_batch_size, len(todo))
        rate = done_n / max(time.time() - t0, 1)
        eta = (len(todo) - done_n) / max(rate, 0.01) / 60
        print(f"  tagged {done_n}/{len(todo)} ({rate:.1f}/s, ETA {eta:.0f}m)", flush=True)

    changed = merge_note_tags(records)
    db.update_papers({db.key_of(r["conf"], r["id"]): {"tech_tags": r["tech_tags"]}
                      for r in changed})
    tagged = sum(1 for r in records if r.get("tech_tags"))
    print(f"done: {tagged}/{len(records)} papers have tech_tags")


def run_sync_note_tags() -> None:
    """只同步筆記 frontmatter tags → tech_tags,不動 LLM 標籤與 embedding。"""
    records = db.load_meta()
    if not records:
        print("papers empty, run full build first")
        return
    changed = merge_note_tags(records)
    db.update_papers({db.key_of(r["conf"], r["id"]): {"tech_tags": r["tech_tags"]}
                      for r in changed})
    print(f"synced: {len(changed)} papers updated from note frontmatter tags")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://10.8.22.76:1234/v1")
    ap.add_argument("--batch", type=int, default=32, help="embedding batch size")
    ap.add_argument("--tag-batch", type=int, default=20, help="LLM tagging batch size")
    ap.add_argument("--tag-only", action="store_true",
                    help="只補跑 LLM 技術標籤，不重建 embedding")
    ap.add_argument("--sync-note-tags", action="store_true",
                    help="只同步筆記 frontmatter tags → tech_tags(不用 LLM)")
    args = ap.parse_args()

    if args.sync_note_tags:
        run_sync_note_tags()
        return
    if args.tag_only:
        run_tag_only(args.api, args.tag_batch)
        return

    rows = load_rows()
    print(f"{len(rows)} papers from {len(CONFS)} conferences "
          f"({sum(1 for r in rows if r['note_path'])} with notes)")

    papers = db.get_db().papers
    stored = [d["_id"] for d in papers.find({"conf": {"$ne": "single-paper"}}, {"_id": 1}).sort("seq", 1)]
    done = len(stored)
    last = papers.find_one({}, {"seq": 1, "emb": 1}, sort=[("seq", -1)])
    next_seq = last["seq"] + 1 if last else 0
    if done:
        # resume 依「已入庫筆數」接續，前提是既有論文的行序沒變。
        # 新增會議一律附加在最後；若前面的 CSV 被改動或有重複 id，直接中止以免錯位。
        expect = [db.key_of(r["conf"], r["id"]) for r in rows[:done]]
        if stored != expect:
            i = next((k for k, (a, b) in enumerate(zip(stored, expect)) if a != b),
                     min(len(stored), len(expect)))
            raise SystemExit(
                f"索引行序不一致(第 {i} 筆：庫中 {stored[i] if i < len(stored) else '-'}，"
                f"CSV {expect[i] if i < len(expect) else '-'})。"
                "既有會議的總表被改動或有重複 id，需全量重建索引。")
        dup = len(rows) - len({db.key_of(r['conf'], r['id']) for r in rows})
        if dup:
            raise SystemExit(f"總表中有 {dup} 筆重複的 conf:id，請先去重再建索引。")
        print(f"resume from {done}")

    db.ensure_indexes()
    t0 = time.time()
    total = done
    dim = len(last["emb"]) // 4 if last else None
    for i in range(done, len(rows), args.batch):
        batch = rows[i:i + args.batch]
        texts = [f"{r['title']}\n{r['abstract'] or r['topic']}" for r in batch]
        for attempt in range(3):
            try:
                vecs = db.validate_embeddings(embed(args.api, texts), len(batch), dim)
                break
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    raise
                print(f"  retry embed: {str(e)[:80]}")
                time.sleep(10)
        db.upsert_papers(batch, vecs, start_seq=next_seq)  # 附加在會議與單篇論文之後，保留既有行序
        next_seq += len(batch)
        total, dim = i + len(batch), vecs.shape[1]
        if (i // args.batch) % 20 == 0:
            rate = (total - done) / max(time.time() - t0, 1)
            print(f"  {total}/{len(rows)} ({rate:.0f}/s "
                  f"ETA {(len(rows)-total)/max(rate,.1)/60:.0f}m)", flush=True)
    print(f"index built: {total} x {dim or 0} -> MongoDB {db.DB_NAME}.papers")
    print("next: run with --tag-only to add LLM tech tags")


if __name__ == "__main__":
    main()
