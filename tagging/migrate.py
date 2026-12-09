"""舊 tag 遷移 —— dry run:只產報告,不寫 tags / tag_assignments。

來源:
  notes/00_頂會自動筆記/_MOC/_tag_registry.json(note_graph.py 的 373 個概念 tag)
  各筆記 frontmatter tags(paper_notes.py 生成時寫的,約 5.4k 種寫法)
  —— 經 papers.note_path 對回 paper_id。

流程:
  1. 正規化分組(大小寫 / 連字號 / 簡繁 / 全半形)→ 字面重複直接同組
  2. 範圍:registry ∪ 出現 ≥ min_count 篇的 frontmatter tag;其餘列為 long_tail
     (建議不遷移,改由 abstract 抽取重新產生)
  3. 規則雜訊:會議名、過寬泛詞 → 標記 noise / 對應 domain
  4. LLM 批次補:type / canonical_zh / canonical_en / definition / 是否雜訊(快取,可續跑)
  5. 依頻率由高到低逐一跑 resolver(記憶體 pool,種子 = DB 中的 domain tags)
輸出:tagging/reports/migrate_<ts>/
  mapping.csv          每個舊寫法 → 提議的 tag / relation / confidence / method / needs_review
  proposed_tags.jsonl  提議的新 pool(含成員 paper_id、parents、related)
  forms.jsonl + forms_vec.npy  每個正規化形式的定義與向量(evalset 用)
  summary.md
"""
from __future__ import annotations

import csv
import json
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import config, store
from .llm import chat_json, embed, tag_embed_text
from .resolver import Candidate, Decision, Pool


def Decision_reuse(tid: str) -> Decision:  # noqa: N802
    return Decision("reuse", "alias_exact", tid, "same", 1.0)
from .textnorm import is_acronym, lang_of, normalize

NOTES_ROOT = config.PROJECT / "notes/00_頂會自動筆記"
REGISTRY = NOTES_ROOT / "_MOC/_tag_registry.json"
CACHE = config.HERE / "cache/migrate_enrich.jsonl"

VENUE_RE = re.compile(r"^(cvpr|iccv|eccv|iclr|icml|neurips|nips|emnlp|acl|naacl|aaai|ijcai|kdd|www|sigir)"
                      r"\d{0,4}$")
# 過寬泛:無法區分論文,不進 concept 層(若等於 domain 名,resolver 會直接命中 domain)
GENERIC = {normalize(x) for x in (
    "LLM", "LLMs", "AI", "ML", "NLP", "DeepLearning", "MachineLearning", "NeuralNetwork",
    "Transformer", "Transformers", "大型語言模型", "深度學習", "機器學習", "人工智慧",
    "LargeLanguageModel", "LargeLanguageModels", "LanguageModel", "Benchmark", "Dataset",
    "Survey", "Evaluation", "Efficiency", "Optimization", "Training-Free", "Analysis")}


def _frontmatter_tags(text: str) -> list[str]:
    m = re.match(r"---\n(.*?)\n---\n", text, re.S)
    if not m:
        return []
    t = re.search(r"^tags:\n((?:[ \t]*-[ \t]*.*\n?)*)", m.group(1) + "\n", re.M)
    if not t:
        return []
    # 舊筆記有 `  - -VLM` / `  - --VLM` 這種多餘前導 dash / #
    return [x.strip()[1:].strip().strip("'\"").lstrip("-#").strip()
            for x in t.group(1).splitlines() if x.strip().startswith("-")]


def collect() -> tuple[dict[str, dict], list[str]]:
    """回傳 {normalized: {forms: Counter, papers: set, notes: int, in_registry: bool}}, unlinked_notes"""
    note2paper = {d["note_path"]: d["_id"] for d in store.db().papers.find(
        {"note_path": {"$nin": ["", None]}}, {"note_path": 1})}
    groups: dict[str, dict] = defaultdict(lambda: {"forms": Counter(), "papers": set(),
                                                   "notes": 0, "in_registry": False})
    unlinked = []
    for p in sorted(NOTES_ROOT.rglob("*.md")):
        if "_MOC" in p.parts:
            continue
        rel = str(p.relative_to(NOTES_ROOT.parent))
        pid = note2paper.get(rel)
        if pid is None:
            unlinked.append(rel)
        for tag in dict.fromkeys(_frontmatter_tags(p.read_text(errors="ignore"))):
            k = normalize(tag)
            if not k:
                continue
            g = groups[k]
            g["forms"][tag] += 1
            g["notes"] += 1
            if pid:
                g["papers"].add(pid)
    if REGISTRY.exists():
        for tag in json.loads(REGISTRY.read_text()):
            k = normalize(tag)
            if k:
                groups[k]["in_registry"] = True
                groups[k]["forms"].setdefault(tag, 0)
    return dict(groups), unlinked


ENRICH_SYS = """你是學術概念詞表編輯。對每個舊 tag(來自 AI/ML/NLP 論文筆記),判斷並補完:
- type: concept(技術概念/方法類別/問題)| entity(具名的特定模型、演算法、資料集、指標、系統,如 PPO、MMLU、Llama、CLIP)| noise(會議名、年份、過寬泛到無法區分論文的詞如 LLM/AI/深度學習、格式錯誤)
- canonical_zh: 繁體中文標準名(entity 若無通行中文名可留空字串;縮寫保留原樣如「KV快取壓縮」)
- canonical_en: 英文標準名(完整寫法,如 "Proximal Policy Optimization";縮寫放 abbr)
- abbr: 通行縮寫,沒有則空字串
- definition: 一句繁體中文定義(≤40字),要具體到能和相近概念區分
不確定的冷門縮寫,依常見 ML 用法判斷並在 definition 寫出你的假設。
只輸出 JSON 陣列,順序與輸入一致:
[{"i": <編號>, "type": "...", "canonical_zh": "...", "canonical_en": "...", "abbr": "...", "definition": "..."}]"""


def enrich(forms: list[tuple[str, str]], workers: int = 4, batch: int = 25) -> dict[str, dict]:
    """forms: [(normalized, display)] → {normalized: enrich dict}。快取在 CACHE,可續跑。"""
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict] = {}
    if CACHE.exists():
        for ln in CACHE.open():
            try:
                r = json.loads(ln)
                done[r["normalized"]] = r
            except (json.JSONDecodeError, KeyError):
                pass
    todo = [f for f in forms if f[0] not in done]
    print(f"enrich: {len(todo)} to do ({len(done)} cached)", flush=True)
    chunks = [todo[i:i + batch] for i in range(0, len(todo), batch)]

    def run(chunk):
        user = "\n".join(f"{i}. {disp}" for i, (_, disp) in enumerate(chunk))
        try:
            arr = chat_json(ENRICH_SYS, user, max_tokens=4000)
        except Exception as e:  # noqa: BLE001
            print(f"  enrich batch failed: {e}", flush=True)
            return []
        out = []
        for r in arr if isinstance(arr, list) else []:
            i = r.get("i")
            if isinstance(i, int) and 0 <= i < len(chunk):
                out.append({"normalized": chunk[i][0], "display": chunk[i][1], **{
                    k: str(r.get(k) or "").strip() for k in
                    ("type", "canonical_zh", "canonical_en", "abbr", "definition")}})
        return out

    with CACHE.open("a") as fh, ThreadPoolExecutor(workers) as ex:
        for n, rows in enumerate(ex.map(run, chunks), 1):
            for r in rows:
                done[r["normalized"]] = r
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
            if n % 5 == 0 or n == len(chunks):
                print(f"  enrich {n}/{len(chunks)} batches", flush=True)
    return done


def dry_run(min_count: int = 2, limit: int | None = None, workers: int = 4) -> Path:
    t0 = time.time()
    out = config.HERE / "reports" / time.strftime("migrate_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    groups, unlinked = collect()
    print(f"{len(groups)} normalized forms from notes+registry; {len(unlinked)} notes not linked to papers",
          flush=True)

    rows: list[dict] = []          # mapping.csv
    in_scope: list[str] = []
    for k, g in groups.items():
        disp = g["forms"].most_common(1)[0][0]
        base = {"normalized": k, "display": disp, "variants": "|".join(sorted(g["forms"])),
                "notes": g["notes"], "papers": len(g["papers"]), "in_registry": g["in_registry"]}
        if VENUE_RE.match(k):
            rows.append({**base, "action": "drop", "method": "rule:venue", "needs_review": False})
        elif not g["in_registry"] and g["notes"] < min_count:
            rows.append({**base, "action": "long_tail", "method": f"rule:count<{min_count}",
                         "needs_review": False})
        else:
            in_scope.append(k)
    in_scope.sort(key=lambda k: (-groups[k]["notes"], k))
    if limit:
        for k in in_scope[limit:]:
            g = groups[k]
            rows.append({"normalized": k, "display": g["forms"].most_common(1)[0][0], "action": "skipped",
                         "method": "limit", "notes": g["notes"], "papers": len(g["papers"]),
                         "in_registry": g["in_registry"], "needs_review": False,
                         "variants": "|".join(sorted(g["forms"]))})
        in_scope = in_scope[:limit]
    print(f"in scope: {len(in_scope)}", flush=True)

    info = enrich([(k, groups[k]["forms"].most_common(1)[0][0]) for k in in_scope], workers=workers)

    # 每個形式的向量(name + definition),同時存檔給 evalset
    forms_meta, texts = [], []
    for k in in_scope:
        e = info.get(k, {})
        forms_meta.append({"normalized": k, "display": groups[k]["forms"].most_common(1)[0][0], **e})
        texts.append(tag_embed_text(e.get("canonical_zh", ""), e.get("canonical_en", "") or
                                    groups[k]["forms"].most_common(1)[0][0], e.get("definition", "")))
    vecs = embed(texts) if texts else np.zeros((0, 1), np.float32)
    np.save(out / "forms_vec.npy", vecs)
    with (out / "forms.jsonl").open("w") as fh:
        for m in forms_meta:
            fh.write(json.dumps(m, ensure_ascii=False) + "\n")

    pool = Pool()
    for t in store.live_tags(types=["domain"]):
        v = store.emb_of(t)
        if v is None:
            raise SystemExit("domain tags 缺向量 —— 先跑 `python -m tagging init`")
        pool.add(t, v)
    members: dict[str, set] = defaultdict(set)
    th = config.thresholds()

    for n, (k, m, v) in enumerate(zip(in_scope, forms_meta, vecs), 1):
        g = groups[k]
        base = {"normalized": k, "display": m["display"], "variants": "|".join(sorted(g["forms"])),
                "notes": g["notes"], "papers": len(g["papers"]), "in_registry": g["in_registry"],
                "type": m.get("type", ""), "canonical_zh": m.get("canonical_zh", ""),
                "canonical_en": m.get("canonical_en", ""), "definition": m.get("definition", "")}
        typ = m.get("type") or "concept"
        # 舊寫法本身與縮寫也要能 exact / lexical 命中(display 可能與 canonical 都不同)
        extra_names = [m["display"]] + ([m["abbr"]] if m.get("abbr") else [])
        cand = Candidate(surface_name=m.get("canonical_zh") or m["display"],
                         english_name=m.get("canonical_en") or (m["display"] if lang_of(m["display"]) == "en" else ""),
                         type=typ if typ in ("concept", "entity") else "concept",
                         definition=m.get("definition", ""), vec=v, aliases=extra_names)
        if typ == "noise" or k in GENERIC:
            # 寬泛詞不進 concept 層;能對應 domain 就掛 domain(RL → RLHF? 交給 LLM 判),否則丟棄
            # 先看是否字面命中 pool 中唯一的既有 tag(RL → 強化學習),再嘗試對應 domain
            hit = {tid for nm in cand.names for tid in pool.alias_ix.get(normalize(nm), ())}
            try:
                d = (Decision_reuse(next(iter(hit))) if len(hit) == 1 else None) or pool.map_to_domain(cand)
            except Exception as e:  # noqa: BLE001 — 單筆失敗不中斷整批
                print(f"  .. domain map failed {m['display']}: {e}", flush=True)
                d = None
            if d:
                members[d.target] |= g["papers"]
                rows.append({**base, "action": "reuse", "target": d.target, "target_name": _name(pool, d.target),
                             "relation": d.relation, "confidence": round(d.confidence, 3), "method": d.method,
                             "needs_review": d.method != "alias_exact:domain", "reason": d.reason})
            else:
                rows.append({**base, "action": "drop", "method": "noise:llm" if typ == "noise" else "rule:generic",
                             "needs_review": g["notes"] >= 5})
            _progress(n, len(in_scope), t0)
            continue
        typ = cand.type
        try:
            d = pool.resolve(cand, th)
        except Exception as e:  # noqa: BLE001 — 單筆失敗 → 進 review,不中斷整批
            d = Decision("review", "resolve_error", reason=str(e)[:200])
        if d.action == "reuse":
            members[d.target] |= g["papers"]
            for nm in extra_names + cand.names:   # 記憶體 pool 加 alias,讓後續變體能 exact 命中
                if normalize(nm) not in {a["normalized"] for a in pool.tags[pool.by_id[d.target]]["aliases"]}:
                    pool.add_alias(d.target, store.alias(nm, "migration"))
        elif d.action == "new":
            tag = store.new_tag(canonical_zh=m.get("canonical_zh", ""), canonical_en=m.get("canonical_en", ""),
                                definition=m.get("definition", ""), type_=typ, status="candidate",
                                created_by="migration-dryrun",
                                aliases=[store.alias(x, "migration") for x in extra_names if x],
                                parents=d.parents)
            tag["related"] = d.related
            pool.add(tag, v)
            members[tag["_id"]] |= g["papers"]
            d.target = d.target if d.relation != "new" else None
            rows.append({**base, "action": "new", "new_tag": tag["_id"], "target": d.target or "",
                         "target_name": _name(pool, d.target) if d.target else "", "relation": d.relation,
                         "confidence": round(d.confidence, 3), "method": d.method,
                         "parents": "|".join(_name(pool, p) for p in d.parents),
                         "needs_review": d.relation == "broader" or is_acronym(m["display"]),
                         "reason": d.reason, "shortlist": json.dumps(d.shortlist[:3], ensure_ascii=False)})
            _progress(n, len(in_scope), t0)
            continue
        rows.append({**base, "action": d.action, "target": d.target or "",
                     "target_name": _name(pool, d.target) if d.target else "", "relation": d.relation,
                     "confidence": round(d.confidence, 3), "method": d.method,
                     "needs_review": d.action == "review" or d.propose_alias, "reason": d.reason,
                     "shortlist": json.dumps(d.shortlist[:3], ensure_ascii=False)})
        _progress(n, len(in_scope), t0)

    _write(out, rows, pool, members, groups, unlinked, min_count, time.time() - t0)
    return out


def _name(pool: Pool, tid: str | None) -> str:
    if not tid or tid not in pool.by_id:
        return ""
    t = pool.tags[pool.by_id[tid]]
    return " / ".join(x for x in (t.get("canonical_zh"), t.get("canonical_en")) if x)


def _progress(n: int, total: int, t0: float) -> None:
    if n % 50 == 0 or n == total:
        rate = n / max(time.time() - t0, 1)
        print(f"  resolve {n}/{total} ({rate:.1f}/s, ETA {(total - n) / max(rate, .01) / 60:.0f}m)", flush=True)


def _write(out: Path, rows, pool: Pool, members, groups, unlinked, min_count, secs) -> None:
    cols = ["normalized", "display", "variants", "notes", "papers", "in_registry", "action", "type",
            "canonical_zh", "canonical_en", "definition", "new_tag", "target", "target_name", "relation",
            "confidence", "method", "parents", "needs_review", "reason", "shortlist"]
    rows.sort(key=lambda r: (-int(r.get("notes") or 0), r["normalized"]))
    with (out / "mapping.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with (out / "proposed_tags.jsonl").open("w") as fh:
        for t in pool.tags:
            r = {k: v for k, v in t.items() if k not in ("embedding",)}
            r["member_papers"] = sorted(members.get(t["_id"], ()))
            r["created_at"] = r["updated_at"] = str(t.get("created_at"))
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    (out / "unlinked_notes.txt").write_text("\n".join(unlinked))

    act = Counter(r["action"] for r in rows)
    meth = Counter(r["method"] for r in rows if r["action"] in ("reuse", "new", "review"))
    rel = Counter(r.get("relation") for r in rows if r["action"] == "new")
    exact_dup = [(k, g) for k, g in groups.items() if len(g["forms"]) > 1]
    merged = [r for r in rows if r["action"] == "reuse" and r["method"] != "alias_exact:domain"]
    new_tags = [t for t in pool.tags if t["type"] != "domain"]
    reviews = [r for r in rows if r.get("needs_review") in (True, "True")]
    lines = [
        f"# 舊 tag 遷移 dry run({time.strftime('%Y-%m-%d %H:%M')})", "",
        f"- 正規化後形式:{len(groups)}(筆記 frontmatter + `_tag_registry.json`)",
        f"- 字面重複組(正規化後多種寫法):{len(exact_dup)}",
        f"- 未對回 paper 的筆記:{len(unlinked)}(見 unlinked_notes.txt)",
        f"- 範圍門檻:registry 全收 + frontmatter 出現 ≥ {min_count} 篇",
        f"- 模型:chat={config.CHAT_MODEL} / emb={config.EMB_MODEL};門檻已校準={config.thresholds()['calibrated']}",
        f"- 耗時:{secs / 60:.1f} 分", "",
        "## 處置分佈", "", "| action | 數量 |", "|---|---|",
        *[f"| {a} | {n} |" for a, n in act.most_common()], "",
        "## 決策方法(reuse/new/review)", "", "| method | 數量 |", "|---|---|",
        *[f"| {a} | {n} |" for a, n in meth.most_common()], "",
        "## 新 tag 與既有 tag 的關係", "", "| relation | 數量 |", "|---|---|",
        *[f"| {a} | {n} |" for a, n in rel.most_common()], "",
        f"## 提議的 pool:{len(new_tags)} 個新 tag(+ {len(pool.tags) - len(new_tags)} domain)", "",
        f"- concept {sum(t['type'] == 'concept' for t in new_tags)} / entity {sum(t['type'] == 'entity' for t in new_tags)}",
        f"- 有 parent(DAG):{sum(bool(t['parents']) for t in new_tags)}",
        f"- 需人工 review:{len(reviews)} 列", "",
        "## 字面重複範例(前 20)", "",
        *[f"- `{' / '.join(sorted(g['forms']))}`" for k, g in sorted(
            exact_dup, key=lambda x: -x[1]['notes'])[:20]], "",
        "## 語意合併範例(LLM 判 same,前 30)", "",
        *[f"- `{r['display']}` → **{r['target_name']}**(conf {r['confidence']},{r['method']})"
          for r in merged[:30]], "",
        "## 待 review 範例(前 30)", "",
        *[f"- `{r['display']}`:{r['action']}/{r.get('relation', '')} → {r.get('target_name', '')}"
          f"({r['method']}){' — ' + r['reason'] if r.get('reason') else ''}" for r in reviews[:30]],
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"\nreport -> {out}")
