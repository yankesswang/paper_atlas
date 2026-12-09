"""補 v1 筆記「六、關鍵圖表解讀」缺的圖表解釋(只動六、,正文不改)。

找出筆記中「嵌了圖但後面沒有解讀」的圖:
  - 在六、裡的光禿圖 → 換成 `### Figure N:標題` + 圖 + caption + 解讀
  - 在正文裡的光禿圖 → 六、補一條 `### Figure N:標題(圖見 X 節)` + 解讀(不重複嵌圖)
六、若有 `Fig N → X` 這種索引行(v1 模型常寫錯),有補條目時一併刪除。
解讀由多模態 LLM 看圖 + 筆記上下文生成;原檔先備份到 notes/.fig_fix_backup/<時間>/。

用法:
  python3 archive/maintenance/fix_fig_explanations.py --dry-run              # 只列出會改哪些
  python3 archive/maintenance/fix_fig_explanations.py --file <note.md>        # 單篇
  python3 archive/maintenance/fix_fig_explanations.py --limit 20 --workers 2  # 批次
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parents[2]
NOTES = HERE / "notes"
BACKUP = NOTES / ".fig_fix_backup" / datetime.now().strftime("%Y%m%d-%H%M%S")
MIMES = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
         "gif": "image/gif", "webp": "image/webp"}

EMBED = re.compile(r"^\s*!\[\[([^\]|]+?\.(?:png|jpe?g|gif|webp))(?:\|[^\]]*)?\]\]\s*$", re.I)
H6 = re.compile(r"^#+\s*六、[^\n]*\n", re.M)
H7 = re.compile(r"^#+\s*(七、|附)", re.M)
INDEX_LINE = re.compile(r"^\s*Fig(?:ure)?\.?\s*\d+\s*→.*$", re.M | re.I)

SYS = """你是 Arthur 的論文筆記助手,替論文筆記的「關鍵圖表解讀」寫單張圖的解讀(繁體中文、台灣用語)。
你會看到圖片本身、原始英文 caption(可能沒有)、以及這篇論文筆記的內容摘錄。
輸出格式固定兩部分,不要其他前言:
第一行:`標題:<8–20 字的中文圖表標題>`
空一行後:一段 3–5 句的白話解讀,依序說清楚:這張圖在比較/呈現什麼 → 最重要的關鍵數字 → 讀者該帶走的 takeaway(與論文主張的關係)。
規則:數字只能來自圖上清楚可讀的內容或筆記摘錄,看不清楚就不寫數字,嚴禁編造;
若圖片只是片段/裝飾/無法判讀,第一行寫 `標題:無法判讀`,解讀寫一句說明即可。不要用 markdown 標題或條列。"""


def section_name(text: str, pos: int) -> str:
    """pos 之前最近的 ## N.M 或 # X、標題 → '2.1' / '四、'。"""
    best = ""
    for m in re.finditer(r"^(#+)\s*(\d+\.\d+|[一二三四五六七八九十]+、)", text[:pos], re.M):
        best = m.group(2)
    return best.rstrip("、") + (" 節" if "." in best else "、") if best else "正文"


def scan(text: str) -> tuple[re.Match | None, list[dict]]:
    """回傳 (六、標題 match, 未解讀的圖)。"""
    m6 = H6.search(text)
    s6 = m6.end() if m6 else len(text)
    m7 = H7.search(text, s6)
    e6 = m7.start() if (m6 and m7) else len(text)
    m7c = re.search(r"^#+\s*七、", text, re.M)
    lines = text.splitlines(keepends=True)
    offs, o = [], 0
    for ln in lines:
        offs.append(o)
        o += len(ln)
    out = []
    for i, ln in enumerate(lines):
        mm = EMBED.match(ln)
        if not mm:
            continue
        j, caption, cap_idx = i + 1, "", None
        while j < len(lines) and not lines[j].strip():
            j += 1
        if j < len(lines) and re.match(r"^\s*\*[^*].*\*\s*$", lines[j]):  # *Figure N: caption*
            caption = lines[j].strip().strip("*").strip()
            cap_idx = j
            j += 1
            while j < len(lines) and not lines[j].strip():
                j += 1
        nxt = lines[j].strip() if j < len(lines) else ""
        explained = bool(nxt) and not (nxt.startswith("#") or EMBED.match(nxt) or INDEX_LINE.match(nxt)
                                       or nxt.startswith("---") or nxt.startswith("<!--")) \
            and len(re.sub(r"[\s*>\-]", "", nxt)) >= 20
        if explained:
            continue
        fm = re.search(r"_fig(\d+)\.", mm.group(1))
        # 六、裡的光禿圖,或被 v1 兜底丟到 七、之後的孤兒圖 → 都搬進六、
        orphan = bool(m7c) and offs[i] >= m7c.start()
        out.append({"fname": mm.group(1), "caption": caption, "line": i, "cap_line": cap_idx,
                    "in6": (bool(m6) and s6 <= offs[i] < e6) or orphan,
                    "num": int(fm.group(1)) if fm else 0, "where": section_name(text, offs[i])})
    # 同一張圖嵌多次:只要有一處有解讀就不算缺
    seen_ok = {mm.group(1) for mm in re.finditer(EMBED.pattern, text, re.M | re.I)} - {f["fname"] for f in out}
    # 六、已有 `### Figure N:...(圖見 X)` 條目的正文圖 → 已補過,不算缺
    sec6 = text[s6:e6] if m6 else ""
    done_n = {int(n) for n in re.findall(r"^###\s*Figure\s*(\d+)\s*[:：][^\n]*圖見", sec6, re.M)}
    return m6, [f for f in out if f["fname"] not in seen_ok
                and not (not f["in6"] and f["num"] in done_n)]


def context(text: str, limit: int = 6000) -> str:
    body = re.sub(r"^---\n.*?\n---\n", "", text, count=1, flags=re.S)
    body = re.sub(r"!\[\[[^\]]+\]\]", "", body)
    return body[:limit]


def ask(api: str, model: str, title: str, ctx: str, f: dict, img: bytes) -> tuple[str, str]:
    mime = MIMES.get(f["fname"].rsplit(".", 1)[-1].lower(), "image/png")
    user = [{"type": "text", "text": f"論文:{title}\n原始 caption:{f['caption'] or '(無)'}\n\n筆記摘錄:\n{ctx}"},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(img).decode()}"}}]
    body = json.dumps({"model": model, "messages": [{"role": "system", "content": SYS},
                                                    {"role": "user", "content": user}],
                       "temperature": 0.0, "max_tokens": 900, "reasoning_effort": "none"}).encode()
    for attempt in range(4):
        try:
            req = Request(f"{api}/chat/completions", data=body, headers={"Content-Type": "application/json"})
            with urlopen(req, timeout=600) as r:
                out = (json.load(r)["choices"][0]["message"].get("content") or "").strip()
            break
        except HTTPError as e:
            if attempt == 3:
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:200]!r}") from None
            time.sleep(20 * (attempt + 1))
    out = re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()
    m = re.match(r"\s*\**標題\**\s*[:：]\s*(.+?)\s*\n+(.*)", out, re.S)
    if not m:
        raise RuntimeError(f"bad format: {out[:80]!r}")
    return m.group(1).strip().strip("*"), re.sub(r"\s*\n\s*", "", m.group(2).strip())


def fix_note(path: Path, api: str, model: str, dry: bool) -> str:
    text = path.read_text()
    m6, todo = scan(text)
    if not todo:
        return "skip"
    if dry:
        return f"{len(todo)} figs: " + ", ".join(f"{f['fname'].rsplit('_', 1)[-1]}@{'六' if f['in6'] else f['where']}"
                                                 for f in todo)
    title = (re.search(r'^title:\s*"?(.+?)"?\s*$', text, re.M) or [None, path.stem])[1]
    ctx = context(text)
    entries = []
    for f in sorted(todo, key=lambda x: (x["num"], x["line"])):
        img_p = path.parent / "figs" / f["fname"]
        if not img_p.exists():
            img_p = next(NOTES.rglob(f"figs/{f['fname']}"), None)
        if img_p is None or img_p.stat().st_size > 6_000_000:
            continue
        t, expl = ask(api, model, title, ctx, f, img_p.read_bytes())
        if t == "無法判讀":
            continue
        n = f["num"] or len(entries) + 1
        cap = f"*{f['caption']}*\n" if f["caption"] else ""
        if f["in6"]:
            entries.append((f, f"### Figure {n}:{t}\n\n![[{f['fname']}]]\n{cap}\n{expl}\n"))
        else:
            entries.append((f, f"### Figure {n}:{t}(圖見 {f['where']})\n\n{expl}\n"))
    if not entries:
        return "no usable figs"
    # 刪掉六、裡被換掉的光禿圖(與其 caption 行)
    lines = text.splitlines(keepends=True)
    drop = set()
    for f, _ in entries:
        if f["in6"]:
            drop.add(f["line"])
            if f["cap_line"] is not None:
                drop.add(f["cap_line"])
    text = "".join(ln for i, ln in enumerate(lines) if i not in drop)
    m6 = H6.search(text)
    if not m6:
        m7 = re.search(r"^#+\s*七、", text, re.M)
        ins = m7.start() if m7 else len(text)
        text = text[:ins].rstrip() + "\n\n# 六、關鍵圖表解讀\n\n" + text[ins:].lstrip()
        m6 = H6.search(text)
    m7 = H7.search(text, m6.end())
    e6 = m7.start() if m7 else len(text)
    sec = INDEX_LINE.sub("", text[m6.end():e6]).strip()
    sec = re.sub(r"\n{3,}", "\n\n", sec)
    new = "\n".join(e for _, e in entries)
    sec = (sec + "\n\n" + new) if sec else new
    text = text[:m6.end()] + "\n" + sec.strip() + "\n\n" + text[e6:]
    dest = BACKUP / path.relative_to(NOTES)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dest)
    path.write_text(text)
    return f"fixed {len(entries)}/{len(todo)}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://10.8.22.63:1234/v1")
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--file", type=Path, action="append", default=[])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    files = [p.resolve() for p in a.file] or sorted(p for p in NOTES.rglob("*.md")
                             if ".fig_fix_backup" not in p.parts and "00_主題整合" not in p.parts)
    if not a.file:
        files = [p for p in files if scan(p.read_text(errors="ignore"))[1]]
    if a.limit:
        files = files[: a.limit]
    print(f"{len(files)} notes to process" + (" (dry run)" if a.dry_run else f", backup → {BACKUP}"))
    done = 0
    with ThreadPoolExecutor(max_workers=1 if a.dry_run else a.workers) as ex:
        futs = {ex.submit(fix_note, p, a.api, a.model, a.dry_run): p for p in files}
        for fu in as_completed(futs):
            done += 1
            p = futs[fu]
            try:
                r = fu.result()
            except Exception as e:  # noqa: BLE001
                r = f"ERROR {str(e)[:120]}"
            print(f"[{done}/{len(files)}] {r} | {p.relative_to(NOTES)}", flush=True)


if __name__ == "__main__":
    main()
