"""詳細版筆記的補丁:模型只寫「補什麼、改什麼」,組合與排版全由程式做。

和 full_notes 的差別:full_notes 逐段抽重點、逐節撰寫,一篇要數十次呼叫;這裡固定 3 次(查錯、補充、複審),
表格由程式直接從論文搬,不經過模型。補丁記的是原文那一行的文字而不是行號,原筆記之後小改也套得上。

用法:
  python3 -m pipelines.notes.patch_notes make  iclr2026:10011810 [...]              # 產生補丁並套用(每篇 3 次呼叫)
  python3 -m pipelines.notes.patch_notes make  iclr2026:10011810 --no-model         # 只補表格與參考資料(不用模型)
  python3 -m pipelines.notes.patch_notes apply iclr2026:10011810 [...] | --all      # 只重新套用(不用模型,改版型後用這個)
補丁:cache/full_notes/patches/<conf>_<id>.json;輸出:frontend/src/fullNotes/<conf>_<id>.md。不會改動原筆記。
"""
from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from hashlib import sha256
from pathlib import Path

from pipelines.notes import full_notes as fn
from pipelines.notes import paper_source as ps

PATCHES = fn.CACHE / "patches"
MAX_TABLES = 6

ADD_SYS = f"""你是筆記編輯。原始筆記的標題、順序、文字都不動，你只決定「在哪一行後面補什麼」，讓讀者不看論文也不會漏掉重點。
只輸出 JSON：
{{"caveat": {{"text": "一到兩句", "q": "論文原句"}} 或 null,
 "add": [{{"after": 行號, "text": "- **小標**：說明", "q": "論文原句"}}],
 "new": [{{"title": "標題", "table": "Table 4" 或 null, "read": "一句話讀表" 或 null, "old": "舊直覺", "found": "論文發現", "so": "結論", "limit": "解讀時要注意" 或 null, "q": "論文原句"}}],
 "tables": {{"Table 3": "繁中標題"}}}}
- caveat：讀者看到「最亮眼的結果」時最該知道的條件。先找本文方法輸給別人的地方，再找評測不公平、指標的侷限、適用範圍。
- add：最多 14 條，每條一到兩句，放在最相關的那一行後面。優先補：指標怎麼算、評測條件、訓練設定、本文方法輸的地方、消融、作者承認的限制。原筆記已寫的不要重複。
- new：原筆記完全沒談的實驗發現，最多 2 節；和既有小節講同一件事的改用 add。標題像結論，但只講測到的事，不用「證明」「全面」。
- limit 只能改寫論文真的有寫的反例或限制，沒有就填 null。
- tables：替清單中的每張表取繁中標題。
- q：從論文逐字複製的連續英文原句或表格的一整列，10 到 45 個字。每一條都要有。
{fn.STYLE}"""

REVIEW_SYS = """你是嚴格的事實查核員。下面是準備套用到筆記的修改，逐項對照論文摘錄判斷。
只輸出 JSON 物件，每一項都要有：{"P1": "ok", "P2": "哪裡不符（一句話）", …}
- 更正（改前／改後）：改前真的和論文不符、改後「整行」都正確，才是 ok。特別檢查同一行其他數字是否仍屬於同一個指標與條件。
- 補充：數字或對象配錯、誰贏誰輸寫反、把相關說成因果、論文沒說的原因或保證、範圍誇大、標題說得比內容更滿，都不是 ok。
- 說論文「只測了」「沒有驗證」某件事，摘錄沒有明講就不是 ok。
- 換句話說、合理的白話解釋、「舊直覺」、比喻，都算 ok。"""

HEAD = {"method": "方法", "methods": "方法", "model": "模型", "dataset": "資料集", "datasets": "資料集", "value": "數值", "parameter": "參數",
        "hyperparameter": "超參數", "hyperparameters": "超參數", "description": "說明", "metric": "指標", "average": "平均", "avg": "平均", "task": "任務", "setting": "設定"}


GREEK = {"lambda": "λ", "alpha": "α", "beta": "β", "pi": "π", "tau": "τ", "theta": "θ", "gamma": "γ", "epsilon": "ε", "sigma": "σ"}


# ---------- 表格(不用模型) ----------

def pick_tables(sections: dict[str, str], src: ps.Source) -> list[dict]:
    """挑原筆記還沒寫到六成數字的數據表,放到數字最相近的小節;超參數與資料集統計放 2.3。"""
    if src.layout_tables:  # PDF 只有排版文字,欄位無法由程式可靠切開
        return []
    told = ps.numbers("\n".join(sections.values()))
    body = "\n".join(s.text for s in src.sections if not s.appendix)
    found = []
    for t in src.tables.values():
        rows = [r for r in t.md.split("\n") if r.strip()][2:]
        nums = ps.numbers("\n".join(rows))
        cells = [c for r in rows for c in r.strip("|").split("|")[1:] if c.strip()]
        numeric = sum(bool(re.search(r"\d", c)) and len(c) < 40 for c in cells) / max(1, len(cells))
        setup = bool(re.search(r"hyper-?parameter|statistic|configuration|training (?:setup|details)", t.caption, re.I))
        if not t.id.startswith("Table") or not 2 <= len(rows) <= 32 or len(nums) < 4 or numeric < (0.3 if setup else 0.5) or len(nums & told) / len(nums) >= 0.6:
            continue
        home = "2.3" if setup and "2.3" in sections else max(
            (k for k in sections if k == "三" or k.startswith("3.")), key=lambda k: len(nums & ps.numbers(sections[k])), default="三")
        if home.startswith("3.") and len(nums & ps.numbers(sections[home])) < 2:
            home = "三"
        found.append((not re.search(re.escape(t.id) + r"(?!\d)", body), t.id, home))
    order = list(src.tables)
    found.sort(key=lambda x: (x[0], order.index(x[1])))
    return [{"op": "table", "table": i, "section": home, "md": plain(src.tables[i].md),
             "title": heading(src.tables[i].caption)} for _, i, home in found[:MAX_TABLES] if home in sections]


def heading(caption: str) -> str:
    """圖說第一句當展開區塊的標題;<summary> 裡不會渲染公式,所以拿掉 LaTeX 記號與引用編號。"""
    first = re.split(r"(?<=[A-Za-z0-9)$])(?<!vs)(?<!e\.g)[.:] (?=[A-Z])", re.sub(r"\s*\[\d+(?:, ?\d+)*\]", "", caption.strip()))[0].rstrip(".")
    first = re.sub(r"\$([^$]*)\$", lambda m: re.sub(r"\\([a-z]+)", lambda g: GREEK.get(g[1], g[1]), m[1]).replace("{", "").replace("}", "").strip(), first)
    first = re.sub(r"\( +", "(", first)
    return first if len(first) <= 90 else first[:90].rsplit(" ", 1)[0] + "…"


def usable(md: str) -> bool:
    """有些論文把圖和表排在一起,解析後整張表會擠進一兩格;這種不能照搬。"""
    rows = md.split("\n")
    return len(rows) >= 4 and all(len(c) < 300 for r in rows for c in r.split("|"))


def plain(md: str) -> str:
    """原表照搬,只換常見欄名並整理記號;數字不經過模型,所以不會錯。"""
    head, *rest = md.split("\n")
    head = re.sub(r"[^|]+", lambda m: f" {HEAD.get(m[0].strip().lower(), m[0].strip())} " if m[0].strip() else m[0], head)
    rest = [re.sub(r"^\| ([^|*]+) \|((?: *\|)+)$", r"| **\1** |\2", r) for r in rest]  # 分組列用粗體
    text = re.sub(r"\s*±\s*", " ± ", "\n".join([head, *rest])).replace(r"$\uparrow$", "↑").replace(r"$\downarrow$", "↓")
    return re.sub(r"\( ?\$ ?\\uparrow ?\$ ?\)", "(↑)", re.sub(r"\( ?\$ ?\\downarrow ?\$ ?\)", "(↓)", text)).replace("$\\checkmark$", "✓")


# ---------- 補丁(3 次呼叫) ----------

def _json(system: str, user: str, kind: type, max_tokens: int, think: int):
    """LaTeX 的 \\theta、\\frac 若直接當 JSON 解析會變成跳脫字元 → 沒跳脫的補一個反斜線;已經寫對的 \\\\、\\" 與換行不動。"""
    escape = lambda m: m[0] if m[1] in '"\\/' or m[0] == "\\n" and not re.match(r"[a-z]", m.string[m.end():m.end() + 1]) else "\\" + m[0]
    for extra in ("", "\n\n上次輸出不是合法 JSON。只輸出 JSON。"):
        out = fn.ask(system, user + extra, max_tokens, think)
        try:
            got = fn.llm.parse_json(re.sub(r"\\(.)", escape, out))
        except ValueError:
            continue
        if isinstance(got, kind):
            return got
    return kind()


def propose(title: str, sections: dict[str, str], src: ps.Source, tables: list[dict]) -> tuple[list[dict], list[dict]]:
    """→ (通過程式檢查與複審的補丁, 沒採用的)。"""
    lines = [(k, ln) for k, t in sections.items() for ln in t.split("\n")]
    known, full = ps.numbers(src.text()) | ps.numbers("\n".join(sections.values())), ps.norm(src.text())
    listing = "\n".join(f"{i}\t{ln}" for i, (_, ln) in enumerate(lines, 1) if ln.strip())
    paper = f"論文:{title}\n\n<論文全文>\n{fn.main_text(src)}\n</論文全文>"
    extra = fn.mentions(src, [ln for _, ln in lines], 9000, appendix_only=True)
    paper += f"\n\n<附錄摘錄>\n{extra}\n</附錄摘錄>" if extra else ""
    want = "\n".join(f"{t['table']}: {src.tables[t['table']].caption[:200]}" for t in tables) or "無"
    limits = "\n\n".join(f"§{s.num} {s.title}\n{s.text[:3000]}" for s in src.sections if s.appendix and re.search(r"limit|setup|detail|metric|evaluation", s.title, re.I))[:12_000]

    with ThreadPoolExecutor(2) as pool:
        fixes = pool.submit(_json, fn.CHECK_SYS, f"{paper}\n\n<筆記>\n{listing}\n</筆記>", list, 3500, 0)
        more = pool.submit(_json, ADD_SYS, f"{paper}\n\n<附錄章節>\n{limits or '無'}\n</附錄章節>\n\n<筆記>\n{listing}\n</筆記>\n\n<要取標題的表>\n{want}\n</要取標題的表>", dict, 6000, 0)
        fixes, more = fixes.result(), more.result()

    ops, dropped = [], []

    def keep(op: dict, text: str, q, extra_ok: set[str] = frozenset()) -> None:
        q = fn.quoted(str(q or ""), full)
        odd = {n for n in ps.numbers(text) - known - extra_ok if len(n) > 1}
        why = ("論文原句對不上" if not q else f"論文沒有這些數字:{', '.join(sorted(odd))}" if odd else "抄到格式說明" if fn.ECHO.search(text) else "")
        (dropped.append({**op, "rejected": why}) if why else ops.append({**op, "q": q}))

    at = lambda x: next((int(x) - 1 for _ in [0] if str(x).isdigit() and 0 < int(x) <= len(lines)), None)
    merged: dict[int, dict] = {}
    for f in (f for f in fixes if isinstance(f, dict)):
        i, old, new = at(f.get("line")), str(f.get("old") or ""), str(f.get("new") or "")
        if i is None or not old.strip() or old == new or re.search(r"(沒有錯|無誤|正確)[。.]?\s*$", str(f.get("why") or "")):  # 自己查完說沒錯的
            continue
        now = merged.get(i, {"op": "fix", "section": lines[i][0], "line": lines[i][1], "to": lines[i][1], "why": "", "q": ""})
        if now["to"].count(old) != 1:
            dropped.append({**f, "rejected": "對不到原文"})
            continue
        merged[i] = {**now, "to": fn.spaced(now["line"], now["to"].replace(old, new, 1)), "why": f"{now['why']}{f.get('why', '')} ", "q": now["q"] or str(f.get("q", ""))}
    for op in merged.values():
        keep(op, op["to"], op["q"], fn.sums(op["q"]))
    originals = [ln for _, ln in lines if len(ln) > 12]
    for a in (a for a in more.get("add") or [] if isinstance(a, dict)):
        i, text = at(a.get("after")), " ".join(str(a.get("text") or "").split())
        if i is not None and lines[i][0] == "30":  # 「30 秒看懂」只加「但要注意」,其他補充改放「三」的開頭段落
            i = max((j for j, (k, ln) in enumerate(lines) if k == "三" and ln.strip()), default=None)
        if i is None or not text:
            continue
        while i and not lines[i][1].strip() and lines[i - 1][0] == lines[i][0]:  # 空白行每節都有好幾個,改接在前一行內容後面
            i -= 1
        if not lines[i][1].strip():
            continue
        text = text if re.match(r"[-*>] ", text) else f"- {text}"
        if any(SequenceMatcher(None, text, ln).ratio() > 0.8 for ln in originals):
            dropped.append({**a, "rejected": "原筆記已有"})
            continue
        keep({"op": "add", "section": lines[i][0], "after": lines[i][1], "text": text}, text, a.get("q"))
    if isinstance(c := more.get("caveat"), dict) and c.get("text"):
        keep({"op": "caveat", "text": " ".join(str(c["text"]).split())}, str(c["text"]), c.get("q"))
    for n in (more.get("new") or [])[:2]:
        if isinstance(n, dict) and n.get("title") and n.get("found"):
            nums = {x for x in ps.numbers(str(n["found"])) if len(x) > 1}
            twin = next((k for k in sections if k.startswith("3.") and nums and len(nums & ps.numbers(sections[k])) / len(nums) >= 0.7), "")
            if twin:
                dropped.append({**n, "rejected": f"{twin} 已經寫過同一件事"})
                continue
            op = {"op": "section", "parent": "三", "title": re.sub(r"^[\d.]+\s*", "", str(n["title"])), "table": n.get("table") if n.get("table") in src.tables and not src.layout_tables and usable(src.tables[n["table"]].md) else None,
                  **{k: " ".join(str(n[k]).split()) for k in ("read", "old", "found", "so", "limit") if n.get(k)}}
            if op["table"]:
                op["md"] = plain(src.tables[op["table"]].md)
            keep(op, " ".join(str(op.get(k, "")) for k in ("title", "read", "found", "so", "limit")), n.get("q"))
    for t in tables:
        t["title"] = str((more.get("tables") or {}).get(t["table"]) or t["title"])

    if ops:  # 第三次呼叫:所有修改一起複審,沒過的直接丟掉,不再重寫
        shown = [(f"改前:{o['line']}\n改後:{o['to']}" if o["op"] == "fix" else "補充:" + (o.get("text") or " ".join(f"{o.get(k, '')}" for k in ("title", "read", "old", "found", "so", "limit")))) for o in ops]
        facts = [fn.Fact(f"P{i}", "", s, o["q"], 2, "", False) for i, (o, s) in enumerate(zip(ops, shown), 1)]
        proof = "\n".join(dict.fromkeys([*(fn.snippet(src, o["q"], 400)[:2500] for o in ops), fn.mentions(src, shown, 9000)]))[:40_000]
        said = _json(REVIEW_SYS, f"論文:{title}\n\n<論文摘錄>\n{proof}\n</論文摘錄>\n\n<修改>\n" + "\n\n".join(f"[{f.id}] {f.p}" for f in facts) + "\n</修改>", dict, 2500, 6000)
        verdict = [str(said.get(f.id, "沒有複審結果")).strip() for f in facts]
        dropped += [{**o, "rejected": v} for o, v in zip(ops, verdict) if v.lower() != "ok"]
        ops = [o for o, v in zip(ops, verdict) if v.lower() == "ok"]
    used = {o.get("table") for o in ops}
    return [*ops, *(t for t in tables if t["table"] not in used)], dropped


# ---------- 套用(不用模型) ----------

def arrows(md: str) -> str:
    return re.sub(r"\( +(?=[↑↓])", "(", md)


def details(op: dict) -> str:
    name = fn.wide(op.get("title") or "論文原表")
    return f"<details>\n<summary>{name}（表 {op['table'].split()[-1]}）</summary>\n\n{arrows(op['md'])}\n\n</details>"


def section_text(op: dict) -> str:
    rows = [f"- **{label}**：{op[k]}" for k, label in (("old", "舊直覺"), ("found", "論文發現"), ("so", "結論"), ("limit", "解讀時要注意")) if op.get(k)]
    return "\n\n".join(filter(None, [arrows(op.get("md") or ""), fn.money(fn.wide(f"> **一句話讀表**：{op['read']}")) if op.get("md") and op.get("read") else "", fn.money(fn.wide("\n".join(rows)))]))


def apply(note: str, patch: dict) -> tuple[str, list[str]]:
    """原筆記 + 補丁 → 詳細版;原文那一行已經變了的補丁跳過並回報。"""
    front, sections, fusion = fn.split_note(note)
    skipped, fixes, inserts, new = [], [], {}, {}
    ops = patch["ops"]
    for op in (o for o in ops if o["op"] == "add"):
        rows = sections.get(op["section"], "").split("\n")
        if op["after"] in rows:
            inserts.setdefault(op["section"], {}).setdefault(rows.index(op["after"]) + 1, []).append(op["text"])
        else:
            skipped.append(f"找不到插入位置:{op['after'][:40]}")
    for op in (o for o in ops if o["op"] == "caveat"):
        rows = sections.get("30", "").split("\n")
        last = max((i for i, ln in enumerate(rows, 1) if re.match(r"[-*] ", ln)), default=0)
        if last:
            colon = (re.match(r"[-*] \*\*[^*]+\*\*([:：] ?)", rows[last - 1]) or [None, "："])[1]
            inserts.setdefault("30", {}).setdefault(last, []).append(f"- **但要注意**：{op['text']}")
    for k, where in inserts.items():
        sections[k] = fn.insert(sections[k].split("\n"), where)
    if "30" in inserts:  # 沿用這篇原本的冒號寫法
        sections["30"] = sections["30"].replace("- **但要注意**：", f"- **但要注意**{colon}", 1)
    for op in (o for o in ops if o["op"] == "fix"):
        rows = sections.get(op["section"], "").split("\n")
        if op["line"] in rows:
            rows[rows.index(op["line"])] = op["to"]
            sections[op["section"]] = "\n".join(rows)
            fixes.append({"before": op["line"]})
        else:
            skipped.append(f"找不到要更正的行:{op['line'][:40]}")
    for op in ops:
        if op["op"] == "table" and op["section"] in sections:
            sections[op["section"]] += "\n\n" + details(op)
        elif op["op"] == "section":
            new.setdefault(op["parent"], []).append((fn.wide(op["title"]), section_text(op)))
    result = fn.assemble(front, sections, new, fusion, fn.references(front, patch["label"]))
    return result, skipped + fn.check(note, result, fixes)


# ---------- 指令 ----------

def paths(pid: str, out: Path) -> tuple[Path, Path]:
    name = pid.replace(":", "_", 1)
    return PATCHES / f"{name}.json", out / f"{name}.md"


def original(pid: str) -> tuple[dict, str]:
    from rag import db

    paper = db.get_db().papers.find_one({"_id": pid})
    if not paper:
        raise RuntimeError("論文庫沒有這篇")
    return paper, (fn.ROOT / "notes" / paper["note_path"]).read_text(encoding="utf-8")


def write(pid: str, note: str, patch: dict, out: Path, force: bool) -> str:
    """已經存在、而且不是由補丁產生的詳細版(例如人工改過的)不覆蓋。"""
    file, target = paths(pid, out)
    digest = lambda s: sha256(s.encode()).hexdigest()
    if target.is_file() and not force and digest(target.read_text(encoding="utf-8")) != patch.get("written"):
        return "已有詳細版且不是這份補丁產生的,沒有覆蓋(要覆蓋請加 --force)"
    text, problems = apply(note, patch)
    out.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    patch["written"] = digest(text)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(patch, ensure_ascii=False, indent=1), encoding="utf-8")
    kinds = {name: sum(o["op"] == k for o in patch["ops"]) for k, name in (("fix", "更正"), ("add", "補充"), ("caveat", "但要注意"), ("section", "新小節"), ("table", "表格"))}
    return f"{len(note)} → {len(text)} 字;" + "、".join(f"{k} {v}" for k, v in kinds.items() if v) + f";檢查:{problems or '通過'}"


def make(pid: str, model: bool) -> tuple[str, dict]:
    paper, note = original(pid)
    src, label = fn.load_source(paper, note)
    _, sections, _ = fn.split_note(note)
    tables = pick_tables(sections, src)
    ops, dropped = propose(paper["title"], sections, src, tables) if model else (tables, [])
    old = paths(pid, fn.OUT)[0]
    written = json.loads(old.read_text(encoding="utf-8")).get("written") if old.is_file() else None
    return note, {"id": pid, "label": label, "ops": ops, "dropped": dropped, "written": written}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["make", "apply"])
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--all", action="store_true", help="apply:所有已有補丁的論文")
    ap.add_argument("--no-model", action="store_true", help="make:只補表格與參考資料")
    ap.add_argument("--out", type=Path, default=fn.OUT)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    ids = [json.loads(f.read_text(encoding="utf-8"))["id"] for f in sorted(PATCHES.glob("*.json"))] if a.all and a.cmd == "apply" else a.ids

    def one(pid: str) -> None:
        try:
            if a.cmd == "make":
                note, patch = make(pid, not a.no_model)
            else:
                note, patch = original(pid)[1], json.loads(paths(pid, a.out)[0].read_text(encoding="utf-8"))
            print(f"[{pid}] {write(pid, note, patch, a.out, a.force)}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[{pid}] 失敗:{type(e).__name__} {str(e)[:200]}", flush=True)

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(one, ids))


if __name__ == "__main__":
    main()
