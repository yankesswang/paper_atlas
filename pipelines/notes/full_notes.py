"""完整版筆記:以原始版(30 秒看懂格式)為底,把論文漏掉的重點補進原位置。

原則
- 原文只會被「插入」與「附原句的更正」,標題與順序由程式保證不變。
- 每個知識點都要附論文原句,由程式核對;原句對不上就丟掉。
- 表格由程式從論文搬進來,模型只能挑選與翻譯文字欄位,數字逐列核對。
- 新增內容再由模型對照證據查一次,修不好的就刪除。

用法:python3 -m pipelines.notes.full_notes iclr2026:10011541 [...] [--out 目錄]
輸出:frontend/src/fullNotes/<conf>_<id>.md;過程紀錄在 cache/full_notes/<conf>_<id>.json。不會改動原筆記。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from hashlib import sha256
from pathlib import Path

from pipelines.notes import paper_source as ps
from tagging import llm

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "frontend/src/fullNotes"
CACHE = ROOT / "cache/full_notes"
SLOTS = threading.Semaphore(int(os.environ.get("FULL_NOTES_SLOTS", "6")))  # 同時送出的模型工作數
CHUNK = 9000
APPENDIX_LIMIT = 90_000        # 附錄過長時(多半是輸出範例)只讀前面這些字
SECTION_LIMIT = 9000

STYLE = """寫作規則：
- 台灣繁體中文；技術名詞、模型、資料集、指標保留英文。第一次出現的縮寫用括號簡短說明。
- 說人話：短句，一句講一件事，先講結論再講數字。不要翻譯腔，不要「值得注意的是」「綜上所述」「顯著」「賦能」這類空話。
- 數字照抄證據，不要自己計算差距、倍數或平均。比較時要寫清楚：誰、在什麼資料、用什麼指標、跟誰比。
- 只能寫證據裡有的事。證據沒說原因，就不要解釋原因。
- 說「贏」或「領先」時，要跟同一張表裡最強的對手比；本文方法輸給誰也要寫出來，不可只挑輸給它的那個。
- 原筆記已經講過的不要重複。
- 不提「證據」「素材」「F12」「知識點」這類流程用語，也不要用 emoji。"""

FACT_SYS = """你是論文精讀助理。讀這段論文，列出想完整理解這篇論文必須知道的重點。
只輸出 JSON 陣列，每項：
{"k": 類別, "p": 一句台灣繁體中文重點, "q": 能證明這一點的論文原句, "w": 重要性}
- k 只能是：定義、方法、設定、資料、結果、消融、反例、限制、成本、案例。
- p：具體，寫出對象、條件、數字；技術名詞保留英文；數字照原文，不要自己計算。
- q：從這段文字「逐字複製」的連續英文原句或表格的一整列，10 到 45 個字，不可改寫、不可省略中間。
- w：3 = 少了它就會誤解這篇論文；2 = 重要；1 = 細節。
- 一定要列：本文方法輸給別人的結果、最強的比較對象、指標怎麼算、評測條件是否公平、作者承認的限制、與直覺相反的發現。
- 不要列：相關工作的一般介紹、致謝、排版說明、範例輸出的內容。
- 最多 12 項；沒有重點就輸出 []。"""

CHECK_SYS = """你是嚴格的事實查核員。對照論文全文，找出筆記中「寫錯」的地方。
只輸出 JSON 陣列，每項：
{"line": 行號, "old": 該行中需要更正的最短連續文字(逐字複製), "new": 更正後的文字, "why": 錯在哪裡(一句話), "q": 論文中能證明的原句或表格整列(逐字複製英文)}
要抓的錯誤：
- 數字錯、數字配錯對象、指標名稱或條件配錯（例如把 F1@5s 寫成 F1@2s）。
- 比較對象寫錯、誰贏誰輸寫反、漏掉更強的對手導致結論不成立（例如寫「最好」但其實不是）。
- 方法或圖的解釋和論文相反。
- 把論文沒做的比較、沒量的東西寫成實驗結論。
不要抓：文字風格、比喻、翻譯選擇、四捨五入、只是寫得簡略但沒錯的內容、作者對未來的推測。
附錄只附了一部分：筆記提到的訓練細節、硬體、參數如果在這裡找不到，不要報，除非和論文矛盾。
old 與 new 要能直接替換後句子通順；new 只改錯的部分，保持原本語氣與格式。
沒有錯誤就輸出 []。寧可少報，不要把正確的內容改掉。"""

CONFIRM_SYS = """你是查核複審。有人想更正筆記中的一行，請對照論文摘錄判斷。
只輸出 JSON：
{"original_wrong": true/false, "fixed_ok": true/false, "better": "整行的正確版本" 或 null, "why": "一句話"}
- original_wrong：原本那行真的和論文不符才是 true。只是寫得簡略、用了比喻或換句話說都是 false。
- fixed_ok：改完後「整行」都要正確才是 true。特別檢查同一行其他數字是否仍屬於同一個指標、同一個條件；例如只改了一個數字，其他數字卻是另一個指標的值，就是 false。
- better：原本有錯、但改完後仍不正確時，給出整行的正確版本（保留原本的 Markdown 格式與寫法，只改錯的地方，數字只能用摘錄裡有的）；其他情況填 null。
- 摘錄沒提到的部分不等於寫錯：照原樣保留，不可刪除，也不要因此判 fixed_ok 為 false。"""

PLACE_SYS = """你是筆記編輯。原始筆記的標題與順序固定不變，你要替清單中的每一個重點決定去處。
只輸出 JSON 物件，每個重點都要有：{"F1": "去處", "F2": "去處", …}
去處只能是下列其中一個：
- "已有"：原筆記已經寫到同一件事，而且數字與條件都沒少。
- 段落代號（例如 "2.2"、"3.1"、"四"）：補充或限定那一段已經在談的內容。
- "新二"：原筆記完全沒談的方法、資料或評測設計。
- "新三"：原筆記完全沒談的實驗發現、消融或反例。
- "略"：瑣碎、和理解這篇論文無關，或和清單中另一個重點重複。
判斷原則：
- 本文方法輸給別人、更強的比較對象、評測條件不公平、結論只在某條件成立：一定要放進相關段落或「新三」，不可略過。
- 作者承認的限制、使用前提放「四」。
- 指標怎麼算、訓練設定、超參數放「2.3」。資料與流程細節放「2.2」。
- 不確定原筆記有沒有寫到時，再讀一次原筆記，不要隨便填「已有」。"""

GROUP_SYS = """你是筆記編輯，要替原始筆記加上幾個新小節，並挑選值得收錄的完整表格。
只輸出 JSON：
{"caveat": [編號], "new": [{"parent": "二"、"三" 或既有小節代號, "title": "標題", "facts": [編號], "table": "Table 3" 或 null, "figure": "Figure 2" 或 null}],
 "tables": [{"section": "段落代號", "table": "Table 5", "title": "繁中標題"}]}
- caveat：從所有重點中選 1 到 2 個最影響「最亮眼的結果」該怎麼解讀的，依這個順序找，前面有就不要選後面的：
  (1) 本文方法在某個資料集、指標或評審上輸給別人；(2) 評測條件不公平或對手較弱；(3) 指標本身的侷限；(4) 適用範圍。沒有就給空陣列。
- new：把標為「新二」「新三」的重點按主題分組，每組 2 到 7 個。二最多 1 節，三最多 3 節，選最重要的主題。
  三的標題要像結論，例如「把規則寫進 prompt，大模型就能追上」，但只講測到的事，不用「證明」「全面」「徹底」；二的標題要像主題，例如「資料怎麼蒐集與標註」。
  如果這組重點和某個既有小節（例如 3.1）講的是同一件事，parent 就填那個代號，程式會補進那一節，不會另開新節。
  table 填最能支持這一節的那張表；figure 只有在圖說足以說明重點時才填。
- tables：收進展開區塊、供查閱的完整數據，最多 6 張。section 用原筆記的段落代號。原筆記的表格已經完整涵蓋的、已放進 new 的不要選。
  清單會標出原筆記已寫到該表多少數字；低於 60% 的實驗結果與消融表，原則上都要收（放在最相關的 3.x 或「三」）。資料集統計、訓練超參數表放「2.3」。"""

ADD_SYS = f"""你是筆記編輯，要把新重點補進既有段落。原文一個字都不能動，你只輸出「要插入的內容」。
輸出格式（可多個）:
<<<AFTER 行號 | F3,F7>>>
要插入在該行之後的 Markdown
<<<END>>>
- F 編號是這段內容用到的知識點。
- 每個插入 1 到 3 句。放在最相關的那一行後面，並沿用那一帶的格式：在條列後面就寫成同樣層級的條列（`- **小標**：說明`），在步驟下面就寫成縮排三格的段落，在 `> [!warning]` 區塊裡就用 `> - **小標**：說明`。
- 三、3.x 這種實驗小節，若有會影響結論的條件，在「- **結論**」那一行後面加一條 `- **解讀時要注意**：…`，最多一條。
- 比較多的細節（參數、設定、定義清單）改放進展開區塊：
<details>
<summary>標題（附錄 X）</summary>

內容

</details>
  每個段落最多一個展開區塊。
- 公式獨立成行，前後空行，用 $$ 包住；解釋另起一段。
- 不要替既有表格加列或改表格；表格由程式另外處理。
- 沒有真的值得補的，就輸出 NONE。
{STYLE}"""

_NEW = """你是筆記編輯，要替論文筆記寫一個新的小節。只輸出小節內容的 Markdown，不要標題。
{shape}
如果使用者訊息附了表格，程式會把表格放在小節最前面，你的第一行要寫「> **一句話讀表**：」加上一句話，說出這張表最重要的結果。
如果附了圖片，在需要的位置單獨寫一行 {{{{FIGURE}}}}，下一行用「- **怎麼看這張圖**：」開頭說明，只能根據圖說與證據描述，不要猜圖中顏色或形狀。
標題說的每一件事，內文都要交代。
"""
NEW_SYS = {
    "二": _NEW.format(shape="""這是「怎麼做到的」底下的方法小節：先用一兩句說明要解決什麼問題，再用條列（`- **小標**：說明`）或步驟說明做法。
不要寫「舊直覺」「論文發現」「結論」。""") + STYLE,
    "三": _NEW.format(shape="""這是「實驗證明了什麼」底下的小節，依序寫這幾條，每一條都用真正的內容：
- `- **舊直覺**：` 一句話，一般人原本會怎麼想。
- `- **論文發現**：` 一到三句，實際結果與關鍵數字。
- `- **結論**：` 一到兩句，讀者該怎麼看或怎麼用這個發現；不能只說效果好。
- `- **結論**：` 之後不要再加其他條列，除非訊息最後有另外交代。""") + STYLE,
}
ECHO = re.compile(r"一般人(?:原本)?會怎麼想|[（(]一[句到]|一到[兩三]句|實際結果[與，]|讀者該怎麼看或|證據沒|說出這張表最重要")  # 模型把範本當內容抄出來

JUDGE_SYS = """你是嚴格的事實查核員。逐句對照論文摘錄，檢查這段筆記。
只輸出 JSON:{"problems": [{"text": "有問題的原句（逐字複製）", "why": "哪裡不符"}]}
算問題：數字或對象配錯、誰贏誰輸寫反、把相關說成因果、論文沒說的原因或保證、範圍誇大、把某個條件下的結果說成普遍成立；
標題說得比內文的證據更滿；「只測了」「沒有驗證」「未涵蓋」這類說法，摘錄沒有明講就算問題（摘錄不是全文，沒看到不等於沒做）。
不算問題：換句話說、合理的白話解釋、「舊直覺」那一句、比喻。
都沒問題就輸出 {"problems": []}。"""

FIX_SYS = f"""你是筆記編輯。這段筆記有幾處和論文不符，請修正後輸出「完整的同一段內容」，格式與其他句子保持不變。
修不了的句子就刪掉。只輸出修正後的 Markdown，不要說明。
{STYLE}"""

LEAD_SYS = f"""用一到兩句話告訴讀者這張表在比什麼、最該看哪裡。只輸出句子。
{STYLE}"""

TABLE_SYS = """把表格整理成 Markdown 表格。只輸出表格。
- 列數、列的順序、每一格的數字完全照原表，不可省略、不可四捨五入。
- 只翻譯一般說明文字（例如 Method→方法、Value→數值、Description→說明）。模型、資料集、任務、指標、方法、實驗設定的名稱一律保留英文（例如 Object Search、Trajectory acc.、Exocentric View、Zero-shot），拿不準就保留英文。
- 分組標題列放在第一格並用粗體，其他格留空。
- 去掉引用編號（例如 [29]）與箭頭等多餘的 LaTeX 記號。"""


@dataclass
class Fact:
    id: str
    k: str
    p: str
    q: str
    w: int
    sec: str
    appendix: bool


# ---------- 模型呼叫 ----------

def ask(system: str, user: str, max_tokens: int = 3000, think: int = 0) -> str:
    """結果依內容快取;重跑同一篇時只補還沒完成的步驟。

    think 是另外給推理用的 token 數。think=0 時先替模型填好空的推理區塊:目前的推論端不理會 reasoning_effort=none,
    不這樣做,推理會把 max_tokens 用完而回傳空字串。查錯與規劃才開推理。"""
    key = sha256(f"{llm.config.CHAT_MODEL}\0{system}\0{user}\0{max_tokens}\0{True if think == 9000 else think or False}".encode()).hexdigest()
    hit = CACHE / "calls" / f"{key}.txt"
    if hit.is_file():
        return hit.read_text(encoding="utf-8")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if not think:
        messages.append({"role": "assistant", "content": "<think>\n\n</think>\n\n"})
    body = {"model": llm.config.CHAT_MODEL, "temperature": 0.0, "max_tokens": max_tokens + think, "messages": messages,
            **({} if think else {"reasoning_effort": "none"})}
    token = os.environ.get("TAG_CHAT_API_TOKEN", "")
    out = ""
    for attempt in range(3):  # GCC 偶爾回報逾時或「狀態不明」,重送即可
        try:
            with SLOTS:
                if os.environ.get("TAG_GCC_SOURCE"):
                    out = llm.gcc_chat(llm.config.CHAT_API, body, token)
                else:
                    out = llm._post(f"{llm.config.CHAT_API}/chat/completions", body, token=token)["choices"][0]["message"].get("content") or ""
            break
        except Exception:
            if think:
                break  # 推理逾時 → 走下面的不推理版本
            if attempt == 2:
                raise
            time.sleep(5)
    out = re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()
    if not out:
        if think:  # 推理太長沒有答案 → 改用不推理的版本
            return ask(system, user, max_tokens)
        raise RuntimeError("模型回傳空內容")
    hit.parent.mkdir(parents=True, exist_ok=True)
    hit.write_text(out, encoding="utf-8")
    return out


def ask_json(system: str, user: str, kind: type, max_tokens: int = 3000, think: int = 0):
    """要求 JSON;LaTeX 反斜線常讓 JSON 失效,先補跳脫再重試一次。"""
    for extra in ("", "\n\n上次輸出不是合法 JSON。只輸出 JSON,字串裡的反斜線要寫成 \\\\。"):
        out = ask(system, user + extra, max_tokens, think)
        for text in (out, re.sub(r'\\(?!["\\/])', r"\\\\", out)):
            try:
                j = llm.parse_json(text)
            except ValueError:
                continue
            if kind is dict and isinstance(j, list):
                j = next((x for x in j if isinstance(x, dict)), {})
            if kind is list and isinstance(j, dict):
                j = next((v for v in j.values() if isinstance(v, list)), [j])
            if isinstance(j, kind):
                return j
    return kind()


# ---------- 原始筆記 ----------

SECTION = re.compile(r"^(?=#{1,2} (?:[一二三四五六七八九十]+、|\d))", re.M)
KEY = re.compile(r"#{1,2} ([一二三四五六七八九十]+|[\d.]+)")


def split_note(note: str) -> tuple[str, dict[str, str], str]:
    """→ (前言含 frontmatter, {段落代號: 內容}, 融合段落)。關聯圖與系統標記不帶進完整版。"""
    note = re.split(r"<!--graph:start-->|<!-- official-figures -->", note)[0]
    note, _, fusion = note.partition("<!--fusion:start-->")
    fusion = fusion.partition("<!--fusion:end-->")[0].strip()
    parts = SECTION.split(re.sub(r"<!--.*?-->", "", note).rstrip() + "\n")
    return parts[0], {KEY.match(p).group(1): p.strip("\n") for p in parts[1:]}, fusion


def numbered(text: str, start: int = 1) -> str:
    return "\n".join(f"{i}\t{ln}" for i, ln in enumerate(text.split("\n"), start) if ln.strip())


# ---------- 步驟 1:抽重點 ----------

def chunks(src: ps.Source) -> list[tuple[str, bool, str]]:
    """相鄰章節合併成約 CHUNK 字的段落;表格跟著提到它的章節走,沒人提到的另外成段。"""
    out: list[tuple[str, bool, str]] = []
    placed: set[str] = set()
    budget = APPENDIX_LIMIT
    names, buf, flag = [], "", False

    def flush() -> None:
        nonlocal names, buf
        if buf.strip():
            out.append(("、".join(n for n in names if n), flag, buf.strip()))
        names, buf = [], ""

    for s in src.sections:
        text = s.text[:SECTION_LIMIT]
        if s.appendix:
            text = text[:max(0, budget)]
            budget -= len(text)
            if not text:
                continue
        for t in src.tables.values():
            if t.id not in placed and re.search(re.escape(t.id) + r"(?!\d)", s.text):
                placed.add(t.id)
                text += f"\n\n{t.id}: {t.caption}\n{t.md[:5000]}"
        if s.appendix != flag or len(buf) + len(text) > CHUNK:
            flush()
            flag = s.appendix
        names.append(s.num)
        for i in range(0, len(text), CHUNK + 1500):
            if i:
                flush()
                names.append(s.num)
            buf += f"\n\n## {s.num} {s.title}\n{text[i:i + CHUNK + 1500]}"
    flush()
    rest = [f"{t.id}: {t.caption}\n{t.md[:5000]}" for t in src.tables.values() if t.id not in placed]
    if rest:
        out.append(("表格", True, "\n\n".join(rest)[:CHUNK * 2]))
    return out


def extract(title: str, src: ps.Source, pool: ThreadPoolExecutor) -> tuple[list[Fact], int]:
    full = ps.norm(src.text())
    parts = chunks(src)
    raw = pool.map(lambda c: ask_json(FACT_SYS, f"論文:{title}\n\n{c[2]}", list, 4000), parts)
    facts, dropped = [], 0
    for (sec, app, _), items in zip(parts, raw):
        for it in items:
            if not isinstance(it, dict) or not it.get("p"):
                continue
            q = ps.norm(str(it.get("q", "")))
            if len(q) < 12 or q not in full or ps.numbers(str(it["p"])) - ps.numbers(src.text()):
                dropped += 1
                continue
            w = it.get("w")
            facts.append(Fact(f"F{len(facts) + 1}", str(it.get("k", "")), str(it["p"]), str(it["q"]),
                              w if w in (1, 2, 3) else 2, sec, app))
    return facts, dropped


def evidence(facts: list[Fact], src: ps.Source, around: int = 260) -> str:
    """重點 + 原句前後文,讓寫作與查核都看得到條件。"""
    out = []
    pool = [(s.num or s.title, s.text) for s in src.sections]
    for f in facts:
        ctx = f.q
        for _, text in pool:
            at = text.find(f.q[:60])
            if at >= 0:
                ctx = text[max(0, at - around): at + len(f.q) + around]
                break
        out.append(f"[{f.id}] {f.p}\n  原文(§{f.sec}):{ctx}")
    return "\n".join(out)


# ---------- 步驟 2:更正原筆記 ----------

def main_text(src: ps.Source, limit: int = 60_000) -> str:
    body = "\n\n".join(f"## {s.num} {s.title}\n{s.text}" for s in src.sections if not s.appendix)
    used = [t for t in src.tables.values() if re.search(re.escape(t.id) + r"(?!\d)", body)]
    figs = "\n".join(f"{f.id}: {f.caption}" for f in src.figures.values() if re.search(re.escape(f.id) + r"(?!\d)", body))
    return (body[:limit] + "\n\n" + "\n\n".join(f"{t.id}: {t.caption}\n{t.md[:4000]}" for t in used)[:24_000] + "\n\n" + figs[:6000])


def mentions(src: ps.Source, rows: list[str], limit: int = 9000, appendix_only: bool = False) -> str:
    """論文裡提到這些數字的句子與表格列;少了這些,模型會把「摘錄剛好沒附」誤判成沒根據。"""
    wanted = {n for ln in rows for n in ps.numbers(ln) if len(n) > 1}
    body = "\n".join(s.text for s in src.sections if not s.appendix)
    found: list[tuple[int, str]] = []
    for s in src.sections:
        if s.appendix or not appendix_only:
            found += [(len(wanted & ps.numbers(x)), f"§{s.num} {x}") for x in re.split(r"(?<=[.;])\s+(?=[A-Z•$])|\n", s.text)
                      if 20 < len(x) < 700 and wanted & ps.numbers(x)]
    for tab in src.tables.values():
        if appendix_only and re.search(re.escape(tab.id) + r"(?!\d)", body):
            continue
        head, *rest = tab.md.split("\n")
        hits = [r for r in rest[1:] if wanted & ps.numbers(r)]
        if hits:  # 小表整張附上,才看得到最強的對手
            shown = rest[1:] if len(rest) <= 16 else hits[:12]
            found.append((len(wanted & ps.numbers("\n".join(hits))) + 1, "\n".join([f"{tab.id}: {tab.caption[:300]}", head, *shown])))
    return "\n".join(x for _, x in sorted(found, key=lambda f: -f[0])[:60])[:limit]


def quoted(quote: str, full: str) -> str:
    """引句在論文裡的部分(引表格時常把表頭與資料列分開抄,逐行比對);對不到就是空字串。"""
    parts = [quote, *sorted(quote.split("\n"), key=lambda x: (-len(ps.numbers(x)), -len(x)))]
    return next((x for x in parts if len(ps.norm(x)) >= 12 and ps.norm(x) in full), "")


def snippet(src: ps.Source, quote: str, around: int = 900) -> str:
    q = ps.norm(quote)
    for t in src.tables.values():
        if q in ps.norm(f"{t.caption}\n{t.md}"):
            return f"{t.id}: {t.caption}\n{t.md[:5000]}"
    for s in src.sections:
        if q in ps.norm(s.text):
            at = max(0, s.text.find(quote[:40]))
            return f"§{s.num} {s.title}\n" + s.text[max(0, at - around): at + len(quote) + around]
    return quote


def sums(row: str) -> set[str]:
    """表格列中連續幾格相加的結果(筆記常把子項加總,例如四種任務的成功次數)。"""
    cells = [int(x) for x in re.findall(r"(?<![\d.])\d+(?![\d.])", row)]
    return {str(sum(cells[i:j])) for i in range(len(cells)) for j in range(i + 2, len(cells) + 1)}


def spaced(before: str, after: str) -> str:
    """更正時插進的英文與中文之間補空格(原本那行有這個習慣才補)。"""
    if not re.search(r"[一-鿿] [A-Za-z0-9]", before):
        return after
    gap = lambda m: m[0] if m[0] in before else f"{m[0][0]} {m[0][1]}"
    return re.sub(r"[一-鿿](?=[A-Za-z])[A-Za-z]|[A-Za-z][一-鿿]", gap, after)


def correct(title: str, sections: dict[str, str], src: ps.Source, pool: ThreadPoolExecutor) -> tuple[dict[str, str], list[dict], list[dict]]:
    """找出原筆記寫錯的地方;原句、數字、複審都通過才套用。"""
    lines = [(k, ln) for k, t in sections.items() for ln in t.split("\n")]
    known, text, full = ps.numbers(src.text()), main_text(src), ps.norm(src.text())
    half = next((i for i, (k, _) in enumerate(lines) if k == "三"), len(lines))
    context = f"論文:{title}\n\n<論文全文>\n{text}\n</論文全文>"

    def check(span: tuple[int, int]) -> list[dict]:
        rows = [(i, ln) for i, (_, ln) in enumerate(lines[span[0]:span[1]], span[0] + 1) if ln.strip()]
        odd = sorted({n for _, ln in rows for n in ps.numbers(ln) - known if len(n) > 1})
        hint = f"\n\n以下數字在論文中找不到,請優先查:{', '.join(odd)}" if odd else ""
        extra = mentions(src, [ln for _, ln in rows], appendix_only=True)
        extra = f"\n\n<附錄摘錄>\n{extra}\n</附錄摘錄>" if extra else ""
        return ask_json(CHECK_SYS, f"{context}{extra}\n\n<筆記>\n" + "\n".join(f"{i}\t{ln}" for i, ln in rows) + f"\n</筆記>{hint}", list, 3000, 9000)

    done, rejected = [], []
    by_line: dict[int, list[dict]] = {}
    for it in (it for part in pool.map(check, [(0, half), (half, len(lines))]) for it in part if isinstance(it, dict)):
        try:
            i, old, new, q = int(it["line"]) - 1, str(it["old"]), str(it["new"]), str(it.get("q", ""))
        except (KeyError, TypeError, ValueError):
            rejected.append({**it, "rejected": "格式不完整"})
            continue
        if old == new:
            continue
        bad = ("對不到原文" if not 0 <= i < len(lines) or not old.strip() or lines[i][1].count(old) != 1
               else "論文原句對不上" if not quoted(q, full)
               else "更正後的數字論文沒有" if ps.numbers(new) - known - ps.numbers(old) - sums(q) else "")
        if bad:
            rejected.append({**it, "rejected": bad})
        else:
            by_line.setdefault(i, []).append({**it, "old": old, "new": new, "q": quoted(q, full)})

    def confirm(job: tuple[int, list[dict]]) -> tuple[int, list[dict], str, str]:
        """同一行的更正一起套用,再檢查整行;→ (行, 更正, 改後整行, 不採用的理由)。"""
        i, edits = job
        before = after = lines[i][1]
        for e in edits:
            after = after.replace(e["old"], e["new"], 1)
        after = spaced(before, after)
        proof = "\n\n".join(dict.fromkeys([*(snippet(src, e["q"]) for e in edits), mentions(src, [before, after], 5000)]))
        absent = sorted({w for e in edits for w in re.findall(r"[A-Za-z][\w.-]{4,}", e["old"]) if ps.norm(w) not in full})
        fact = f"\n程式已搜尋論文全文(含附錄),找不到這些名稱,代表原文是杜撰的:{', '.join(absent)}" if absent else ""
        v = ask_json(CONFIRM_SYS, f"論文:{title}\n\n論文摘錄:\n{proof}\n\n原本這行:{before}\n改完這行:{after}\n"
                                  f"理由:{';'.join(str(e.get('why')) for e in edits)}{fact}", dict, 900, 4000)
        if v.get("original_wrong") is not True:
            return i, edits, after, f"複審認為原文沒錯:{v.get('why')}"
        if v.get("fixed_ok") is True:
            return i, edits, after, ""
        better = str(v.get("better") or "").strip("\n")
        alike = SequenceMatcher(None, before, better).ratio()
        lost = (ps.numbers(before) & known) - ps.numbers(better) - {n for e in edits for n in ps.numbers(e["old"])}
        if better and alike > 0.55 and not lost and not ps.numbers(better) - known - ps.numbers(before) and before[:3] == better[:3]:
            return i, edits, better, ""
        return i, edits, after, f"改完仍不正確:{v.get('why')}"

    for i, edits, after, bad in pool.map(confirm, by_line.items()):
        if bad:
            rejected += [{**e, "rejected": bad} for e in edits]
            continue
        done.append({"section": lines[i][0], "before": lines[i][1], "after": after, "why": "；".join(str(e.get("why")) for e in edits),
                     "q": " / ".join(e["q"] for e in edits)})
        lines[i] = (lines[i][0], after)
    out: dict[str, list[str]] = {}
    for k, ln in lines:
        out.setdefault(k, []).append(ln)
    return {k: "\n".join(v) for k, v in out.items()}, done, rejected


# ---------- 步驟 3:規劃 ----------

def distinct(facts: list[Fact]) -> list[Fact]:
    """同一件事常在摘要、內文、結論各出現一次 → 只留最重要、最長的那一個。"""
    keep: list[Fact] = []
    for f in sorted(facts, key=lambda f: (-f.w, -len(f.p))):
        if not any(ps.norm(f.q) in ps.norm(g.q) or (ps.numbers(f.p) <= ps.numbers(g.p) and SequenceMatcher(None, f.p, g.p).ratio() > 0.72) for g in keep):
            keep.append(f)
    return sorted(keep, key=lambda f: int(f.id[1:]))


def plan(title: str, sections: dict[str, str], facts: list[Fact], src: ps.Source, pool: ThreadPoolExecutor) -> dict:
    """先逐點決定去處(每個重點都要交代),再把需要新小節的分組、挑表格。"""
    facts = distinct(facts)
    line = lambda f: f"[{f.id}] ({f.k},w={f.w},§{f.sec}) {f.p}"
    note = "\n\n".join(f"<段落 代號=\"{k}\">\n{t}\n</段落>" for k, t in sections.items())
    batches = [facts[i:i + 25] for i in range(0, len(facts), 25)]
    where: dict[str, str] = {}
    for got in pool.map(lambda b: ask_json(PLACE_SYS, f"論文:{title}\n\n<原始筆記>\n{note}\n</原始筆記>\n\n<重點清單>\n"
                                           + "\n".join(map(line, b)) + "\n</重點清單>", dict, 1200), batches):
        where.update({str(k): str(v).strip() for k, v in got.items()})
    by = {f.id: f for f in facts}
    fresh = [f for f in facts if where.get(f.id, "").startswith("新")]
    told = ps.numbers(note)
    share = lambda t: round(100 * len(ps.numbers(t.md) & told) / max(1, len(ps.numbers(t.md))))
    tabs = "\n".join(f"{t.id}(§{t.section},{t.md.count(chr(10)) - 1} 列,原筆記已寫 {share(t)}%):{t.caption[:160]}" for t in src.tables.values())
    figs = "\n".join(f"{f.id}:{f.caption[:200]}" for f in src.figures.values() if f.src and f.src not in note)
    others = [f for f in facts if f.w == 3 and f not in fresh and where.get(f.id) != "略"]
    g = ask_json(GROUP_SYS, f"論文:{title}\n\n<原始筆記>\n{note}\n</原始筆記>\n\n<需要新小節的重點>\n"
                 + "\n".join(f"({where[f.id]}) {line(f)}" for f in fresh) + "\n</需要新小節的重點>\n\n<其他核心重點>\n" + "\n".join(map(line, others))
                 + f"\n</其他核心重點>\n\n<論文表格>\n{tabs}\n</論文表格>\n\n<還沒用到的圖>\n{figs or '無'}\n</還沒用到的圖>", dict, 2500)

    used: set[str] = set()
    fid = lambda i: str(i) if str(i).startswith("F") else f"F{i}"

    def take(ids, limit: int) -> list[Fact]:
        out = []
        for i in ids if isinstance(ids, list) else []:
            i = fid(i)
            if i in by and i not in used and len(out) < limit:
                used.add(i)
                out.append(by[i])
        return out

    clean: dict = {"caveat": [by[i] for i in map(fid, g.get("caveat") or []) if i in by][:2], "new": [], "add": {}, "tables": []}
    seen: set[str] = set()
    extra: list[dict] = []
    count = {"二": 0, "三": 0}
    for n in g.get("new") or []:
        if isinstance(n, dict) and "." in str(n.get("parent")) and n["parent"] in sections:  # 和既有小節同一件事 → 補進去
            for f in take(n.get("facts"), 4):
                clean["add"].setdefault(n["parent"], []).append(f)
            if n.get("table") in src.tables and n["table"] not in seen:
                extra.append({"section": n["parent"], "table": n["table"], "title": n.get("title")})
            continue
        if not isinstance(n, dict) or n.get("parent") not in count or count[n["parent"]] >= {"二": 1, "三": 3}[n["parent"]] or not n.get("title"):
            continue
        got = take(n.get("facts"), 8)
        if len(got) < 2:
            used -= {f.id for f in got}
            continue
        count[n["parent"]] += 1
        tab = n.get("table") if n.get("table") in src.tables and n.get("table") not in seen else None
        seen.add(tab or "")
        clean["new"].append({"parent": n["parent"], "title": re.sub(r"^[\d.]+\s*", "", str(n["title"])).strip(), "facts": got, "table": tab,
                             "figure": n.get("figure") if (f := src.figures.get(n.get("figure") or "")) and f.src else None})
    # 既有段落:依重要性取前 8 個;沒分進新小節的「新二/新三」退回最相關的 2.2 與 三
    default = {"新二": "2.2", "新三": "三"}
    for f in sorted(facts, key=lambda f: -f.w):
        key = default.get(where.get(f.id, ""), where.get(f.id, ""))
        if f.id not in used and key in sections and len(clean["add"].get(key, [])) < (2 if key in ("30", "一", "五") else 8):
            clean["add"].setdefault(key, []).append(f)
            used.add(f.id)
    clean["add"].pop("30", None)  # 30 秒看懂只加「但要注意」
    for t in [*extra, *(g.get("tables") or [])][:6]:
        if isinstance(t, dict) and t.get("table") in src.tables and t["table"] not in seen and str(t.get("section")) in sections:
            seen.add(t["table"])
            near = [f for f in facts if ps.norm(f.q) in ps.norm(src.tables[t["table"]].md)][:4]
            clean["tables"].append({"section": str(t["section"]), "table": t["table"], "title": str(t.get("title") or ""), "facts": near})
    clean["unused"] = [f for f in facts if f.id not in used and f not in clean["caveat"] and f.w == 3 and where.get(f.id) != "已有"]
    clean["where"] = where
    return clean


# ---------- 步驟 4、5:撰寫與查核 ----------

def unknown_numbers(text: str, src: ps.Source, extra: str = "") -> set[str]:
    return {n for n in ps.numbers(text) - ps.numbers(src.text()) - ps.numbers(extra) if len(n) > 1}


def verify(drafts: list[tuple[str, list[Fact], str]], src: ps.Source) -> tuple[list[str], list[dict]]:
    """一次查核多段草稿(內容, 重點, 額外證據);有問題的段落重寫後再查一次,仍不對的句子刪掉。"""
    texts, log = [d[0] for d in drafts], []
    pending = [i for i, x in enumerate(texts) if x.strip()]
    for last in (False, True):
        if not pending:
            break
        facts = list({f.id: f for i in pending for f in drafts[i][1]}.values())
        extra = "\n\n".join(dict.fromkeys(drafts[i][2] for i in pending if drafts[i][2]))
        near = mentions(src, [texts[i] for i in pending] + [f.p for f in facts], 7000)
        proof = "\n\n".join(filter(None, [evidence(facts, src), extra, near]))
        body = "\n\n".join(texts[i] for i in pending)
        said = [p for p in ask_json(JUDGE_SYS, f"<論文摘錄>\n{proof}\n</論文摘錄>\n\n<筆記>\n{body}\n</筆記>", dict, 1500, 4000).get("problems") or []
                if isinstance(p, dict) and len(str(p.get("text", "")).strip()) > 3]
        again = []
        for i in pending:
            found = [p for p in said if str(p["text"]).strip() in texts[i]]
            odd = unknown_numbers(texts[i], src, drafts[i][2])
            found += [{"text": ln.strip(), "why": f"論文中沒有這些數字:{', '.join(sorted(odd & ps.numbers(ln)))}"}
                      for ln in texts[i].split("\n") if odd & ps.numbers(ln)]
            if not found:
                continue
            log += [{**p, "action": "刪除" if last else "重寫"} for p in found]
            if last:
                bad = [str(p["text"]).strip() for p in found]
                texts[i] = "\n".join(ln for ln in texts[i].split("\n")
                                     if not any(x in ln or (len(ln.strip()) > 8 and ln.strip() in x) for x in bad)).strip("\n")
                continue
            own = evidence(drafts[i][1], src) + (f"\n\n{drafts[i][2]}" if drafts[i][2] else "")
            issues = "\n".join(f"- 「{p['text']}」:{p['why']}" for p in found)
            texts[i] = strip_fence(ask(FIX_SYS, f"<論文摘錄>\n{own}\n</論文摘錄>\n\n<筆記>\n{texts[i]}\n</筆記>\n\n<問題>\n{issues}\n</問題>", 2500))
            again.append(i)
        pending = again
    return texts, log


def strip_fence(text: str) -> str:
    text = re.sub(r"^```(?:markdown|md)?\s*\n|\n```\s*$", "", text.strip())
    return re.sub(r"\s*[\((]F\d+(?:[,、,\s]*F\d+)*[\))]", "", text)


_WIDE = {",": "，", ":": "：", ";": "；", "(": "（", ")": "）", "?": "？", "!": "！"}
_CJK = "一-鿿「」『』（）。、"
_TERMS = [("視頻", "影片"), ("信息", "資訊"), ("噪聲", "雜訊"), ("噪音", "雜訊"), ("數據集", "資料集"), ("數據", "資料"), ("質量", "品質"), ("默認", "預設"),
          ("緩存", "快取"), ("內存", "記憶體"), ("概率", "機率"), ("魯棒性", "穩健性"), ("魯棒", "穩健"), ("滑動窗口", "滑動視窗")]
_KEEP = re.compile(r"(\$\$.*?\$\$|\$[^$\n]+\$|`[^`\n]+`|https?://\S+|!\[.*?\]\(.*?\)|</?\w+>)", re.S)


def wide(text: str) -> str:
    """統一台灣用語與全形標點;公式、程式碼、網址不動。"""
    def fix(s: str) -> str:
        for old, new in _TERMS:
            s = s.replace(old, new)
        s = re.sub(rf"(?<=[{_CJK}])[,:;()?!]|[,:;(](?=[{_CJK}])|(?<=\*\*):", lambda m: _WIDE[m.group()], s)
        s = re.sub(r"(（[^（）()\n]*)\)", r"\1）", s)
        s = re.sub(r"(?:(?<=[一-鿿]) ?|(?<![A-Za-z]))Table (?=[A-Z]?\d)", "表 ", re.sub(r" +(?=[（），。：；])", "", s))
        return re.sub(r"(?<=[一-鿿])(?=[A-Za-z0-9])|(?<=[A-Za-z0-9%])(?=[一-鿿])", " ", s)
    return "".join(p if i % 2 else fix(p) for i, p in enumerate(_KEEP.split(text)))


def money(text: str) -> str:
    """「$0.22」這種金額改成 \\$,免得和後面的 $ 配成公式。"""
    out = []
    for ln in text.split("\n"):
        pos, buf = 0, ""
        for m in re.finditer(r"(?<!\\)\$", ln):
            if m.start() < pos:
                continue
            buf += ln[pos:m.start()]
            math = re.match(r"\$\$|\$[^$|\n]*?[^\s$\\|]\$(?!\d)", ln[m.start():])
            cash = re.match(r"\$\d[\d.,]*(?![\d.,]*\$)(?=[\s/|)）,，。、–-]|[一-鿿]|$)", ln[m.start():])
            if cash and not (math and re.search(r"[\\<>=^_]", math.group())):  # $0 < r \\leq 1$ 是公式
                buf, pos = buf + "\\$", m.start() + 1
            elif math:
                buf, pos = buf + math.group(), m.start() + math.end()
            else:
                buf, pos = buf + "$", m.start() + 1
        out.append(buf + ln[pos:])
    return "\n".join(out)


def polish(text: str) -> str:
    """統一標點與 details 前後空行(Markdown 放在 HTML 裡需要空行才會渲染)。"""
    text = money(wide(text))
    text = re.sub(r"\s*(</?details>)\s*", r"\n\n\1\n\n", text)
    text = re.sub(r"<details>\s*<summary>", "<details>\n<summary>", text)
    text = re.sub(r"</summary>\s*", "</summary>\n\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip("\n")


BLOCK = re.compile(r"<<<AFTER\s+(\d+)\s*\|?\s*([^>]*)>>>\s*\n(.*?)\n?<<<END>>>", re.S)


def write_additions(title: str, key: str, text: str, facts: list[Fact], src: ps.Source, log: list) -> str:
    lines = text.split("\n")
    out = ask(ADD_SYS, f"論文:{title}\n\n<段落>\n{numbered(text)}\n</段落>\n\n<要補的重點>\n{evidence(facts, src)}\n</要補的重點>", 2500)
    by = {f.id: f for f in facts}
    blocks = [(min(max(int(m.group(1)), 1), len(lines)), re.match(r" *", m.group(3)).group(), strip_fence(m.group(3)),
               [by[i] for i in re.findall(r"F\d+", m.group(2)) if i in by] or facts) for m in BLOCK.finditer(out)]
    texts, issues = verify([(body, used, "") for _, _, body, used in blocks], src)
    log += [{"section": key, **i} for i in issues]
    inserts: dict[int, list[str]] = {}
    for (at, indent, _, _), body in zip(blocks, texts):
        if not body.strip() or body.lstrip().startswith("#"):
            continue
        if indent:  # 步驟底下的段落要保留縮排
            body = "\n".join(indent + ln if j == 0 or (ln.strip() and not ln.startswith(" ")) else ln for j, ln in enumerate(body.split("\n")))
        inserts.setdefault(at, []).append(body)
    return insert(lines, inserts)


def settle(lines: list[str], at: int, body: str) -> int:
    """插入點往下移到那一組內容的結尾:公式與「白話說就是」、表格與「一句話讀表」、圖與圖說不能被拆開。"""
    row = lambda s: s.lstrip().startswith("|")
    depth = lambda s: len(s) - len(s.lstrip(" "))
    while at < len(lines):
        here = lines[at - 1]
        k = next((j for j in range(at, len(lines)) if lines[j].strip()), None)
        if k is None:
            break
        nxt = lines[k]
        joined = (depth(nxt) > depth(body) and not here.startswith((">", "#"))  # 下一行是這一條的子項或延續段落
                  or k == at and not here.startswith("#") and not re.match(r"\s*([-*+>#|<] ?|\d+\. |!\[)", nxt)  # 同一段的下一行
                  or re.match(r"(> )?(\*\*)?(白話說就是|其中)", nxt)
                  or row(here) and (row(nxt) or "一句話讀表" in nxt)
                  or here.startswith("![") and re.match(r"\*[^*]", nxt)
                  or re.match(r"\*圖", here) and "怎麼看這張圖" in nxt)
        if not joined:
            break
        at = k + 1
    return at


def in_step(lines: list[str], at: int) -> bool:
    """這一行是不是在編號步驟裡(步驟本身,或它底下縮排的說明)。"""
    while at > 1 and (not lines[at - 1].strip() or lines[at - 1].startswith("  ")):
        at -= 1
    return bool(re.match(r"\d+\. ", lines[at - 1]))


def insert(lines: list[str], inserts: dict[int, list[str]]) -> str:
    """把內容插到指定行所屬的那一組之後;同類條列直接接上,其他情況前後空一行。不會改動原本任何一行。"""
    kind = lambda s: "quote" if s.startswith(">") else "item" if re.match(r"\s*([-*]|\d+\.) ", s) else ""
    moved: dict[int, list[str]] = {}
    for at in sorted(inserts):
        for body in inserts[at]:
            if in_step(lines, at) and re.match(r"[-*] ", body):  # 步驟底下的補充縮排,不打斷編號
                body = "\n".join("   " + ln if ln.strip() else ln for ln in body.split("\n"))
            moved.setdefault(settle(lines, at, body), []).append(body)
    out: list[str] = []
    for i, ln in enumerate(lines, 1):
        out.append(ln)
        for body in moved.get(i, []):
            body = polish(body) if "<details>" in body else money(wide(body)).strip("\n")
            tight = kind(out[-1]) and kind(out[-1]) == kind(body)
            out += ([] if tight else [""]) + body.split("\n") + ([] if tight else [""])
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip("\n")


def render_table(tab: ps.Table, layout: bool) -> str:
    """翻譯描述文字並核對數字;核對不過就用原表(PDF 排版表沒有原表可用,放棄)。"""
    rows = [r for r in tab.md.split("\n") if r.strip()]
    if layout or (len(rows) <= 40 and len(tab.md) < 6000):
        for extra in ("", "\n\n上次有數字遺漏或改動,請逐列照抄。"):
            out = strip_fence(ask(TABLE_SYS, f"{tab.id}: {tab.caption}\n\n{tab.md}{extra}", 5000))
            got = [r for r in out.split("\n") if r.startswith("|")]
            if len(got) < 3 or len({r.replace("\\|", "").count("|") for r in got}) != 1:
                continue
            digits = lambda r: re.findall(r"\d+(?:\.\d+)?", re.sub(r"\[\d+\]", "", ps.unicodedata.normalize("NFKC", r)).replace(",", ""))
            if layout:  # 每一列的數字要依序出現在原排版的同一行(或上下相鄰行)
                raw = [digits(" ".join(rows[i:i + 2])) for i in range(len(rows))]
                ok = all(any(_subsequence(digits(r), x) for x in raw) for r in got[2:])
                ok = ok and sum(len(digits(r)) >= 2 for r in got[2:]) >= 1
            else:
                ok = len(got) == len(rows) and all(digits(a) == digits(b) for a, b in zip(got[2:], rows[2:]))
            if ok:
                table = re.sub(r"\s*±\s*", " ± ", "\n".join(got))
                return re.sub(r"(?<=[(（]) (?=\$)|(?<=\w\$) (?=-\w)", "", table)
    return "" if layout or len(rows) > 45 else tab.md


def _subsequence(small: list[str], big: list[str]) -> bool:
    it = iter(big)
    return all(x in it for x in small)


def write_new(title: str, item: dict, src: ps.Source, log: list) -> tuple[str, str]:
    """→ (標題, 內容);標題和內容一起查核,說得太滿會被改寫。"""
    extra, table = "", ""
    if item["table"]:
        tab = src.tables[item["table"]]
        table = render_table(tab, src.layout_tables)
        extra = f"{tab.id}: {tab.caption}\n{tab.md[:5000]}" if table else ""
    fig = src.figures.get(item["figure"] or "")
    user = (f"論文:{title}\n小節標題:{item['title']}(屬於「{item['parent']}」)\n\n<證據>\n{evidence(item['facts'], src)}\n</證據>"
            + (f"\n\n<表格>\n{extra}\n</表格>" if extra else "") + (f"\n\n<圖片>\n{fig.id}: {fig.caption}\n</圖片>" if fig else ""))
    near = mentions(src, [f.p for f in item["facts"]], 6000)
    user += f"\n\n<論文中的相關數據>\n{near}\n</論文中的相關數據>" if near else ""
    limits = [f for f in item["facts"] if f.k in ("反例", "限制", "成本")] if item["parent"] == "三" else []
    if limits:  # 這一條最容易瞎編,只准改寫論文真的有寫的反例與限制
        user += "\n\n最後再加一條「- **解讀時要注意**：」，只能改寫下面這幾點，不可另外推測：\n" + "\n".join(f"- {f.p}" for f in limits)
    for again in ("", "\n\n上次把格式說明當成內容抄了出來。請寫出真正的內容。"):
        draft = re.sub(r"^#+ .*\n+", "", strip_fence(ask(NEW_SYS[item["parent"]], user + again, 2000)))
        if not limits:
            draft = "\n".join(ln for ln in draft.split("\n") if "解讀時要注意" not in ln)
        if not ECHO.search(draft):
            break
    else:
        return item["title"], ""
    (body,), issues = verify([(f"標題：{item['title']}\n\n{draft}", item["facts"], "\n\n".join(filter(None, [extra, f"{fig.id}: {fig.caption}" if fig else ""])))], src)
    log += [{"section": item["title"], **i} for i in issues]
    said = [x for ln in body.split("\n") if "解讀時要注意" not in ln for x in re.split(r"(?<=[。；])|：", ln) if len(x) > 8]
    body = "\n".join(ln for ln in body.split("\n") if "解讀時要注意" not in ln
                     or not any(SequenceMatcher(None, ln.split("：", 1)[-1], x).ratio() > 0.8 for x in said))
    head, _, rest = body.partition("\n")
    name, body = (head[3:].strip(" *"), rest.strip()) if head.startswith("標題：") else (item["title"], body)
    if not body:
        return name, ""
    if fig:
        body = body.replace("{{FIGURE}}", f"![原論文圖 {fig.id.split()[-1]}]({fig.src})\n", 1)
    body = body.replace("{{FIGURE}}", "")
    return wide(name), polish((table + "\n\n" if table else "") + body)


def write_tables(title: str, items: list[dict], src: ps.Source, pool: ThreadPoolExecutor, log: list) -> dict[str, list[str]]:
    """展開區塊裡的完整表格;導讀一起查核。→ {段落代號: [區塊]}"""
    done = [(it, table) for it, table in zip(items, pool.map(lambda it: render_table(src.tables[it["table"]], src.layout_tables), items)) if table]
    raw = lambda it: f"{it['table']}: {src.tables[it['table']].caption}\n{src.tables[it['table']].md[:5000]}"
    leads = list(pool.map(lambda d: strip_fence(ask(LEAD_SYS, f"論文:{title}\n\n{raw(d[0])}\n\n{evidence(d[0]['facts'], src)}", 400)), done))
    leads, issues = verify([(lead, it["facts"], raw(it)) for lead, (it, _) in zip(leads, done)], src)
    log += [{"section": "表格導讀", **i} for i in issues]
    out: dict[str, list[str]] = {}
    for lead, (it, table) in zip(leads, done):
        name = re.sub(r"\s*[\(（].*?[\)）]\s*$", "", it["title"]) or it["table"]
        out.setdefault(it["section"], []).append(
            f"<details>\n<summary>{name}（表 {it['table'].split()[-1]}）</summary>\n\n{money(wide(' '.join(lead.split(chr(10)))))}\n\n{table}\n\n</details>")
    return out


def write_caveat(title: str, text: str, facts: list[Fact], src: ps.Source, log: list) -> str:
    """30 秒看懂:在最後一條後面加「但要注意」。"""
    near = mentions(src, [f.p for f in facts], 5000)
    out = strip_fence(ask(f"筆記開頭的「30 秒看懂」已經寫了最亮眼的結果。請用一到兩句話寫出讀者看到那個結果時該知道的條件或反例。"
                          f"只輸出句子,不要加標題或項目符號。\n{STYLE}", f"論文:{title}\n\n{text}\n\n<證據>\n{evidence(facts, src)}\n\n{near}\n</證據>", 400))
    (out,), issues = verify([(out, facts, "")], src)
    log += [{"section": "30", **i} for i in issues]
    if not out.strip():
        return text
    lines = text.split("\n")
    last = max((i for i, ln in enumerate(lines, 1) if re.match(r"[-*] ", ln)), default=len(lines))
    colon = (re.match(r"[-*] \*\*[^*]+\*\*([:：] ?)", lines[last - 1]) or [None, "："])[1]  # 沿用這篇原本的冒號寫法
    done = insert(lines, {last: ["- **但要注意**：" + wide(" ".join(out.split()))]})
    return done.replace("- **但要注意**：", f"- **但要注意**{colon}", 1)


# ---------- 步驟 6:組合 ----------

def references(front: str, src_label: str) -> str:
    get = lambda k: (re.search(rf"^{k}:\s*\"?(.*?)\"?\s*$", front, re.M) or [None, ""])[1]
    rows = [f"- 論文：{get('authors')}，[{get('title')}]({get('url')})，{get('source')}"]
    rows += [f"- {name}：[{re.sub(r'^https?://', '', get(k)).rstrip('/')}]({get(k)})"
             for k, name in (("code_url", "程式碼"), ("dataset_url", "資料集")) if get(k)]
    return f"# 參考資料\n\n{src_label}\n\n" + "\n".join(rows)


def assemble(front: str, sections: dict[str, str], new: dict[str, list[tuple[str, str]]], fusion: str, refs: str) -> str:
    """新小節接在「二」「三」最後一個既有小節之後,編號延續。"""
    out, keys = [front.rstrip()], list(sections)
    family = lambda k: {"2.": "二", "3.": "三"}.get(k[:2], k)
    for i, k in enumerate(keys):
        out.append(sections[k])
        parent = family(k)
        nxt = keys[i + 1] if i + 1 < len(keys) else ""
        if parent in new and family(nxt) != parent:
            digit = {"二": 2, "三": 3}[parent]
            start = max([int(x.split(".")[1]) for x in keys if x.startswith(f"{digit}.")], default=0)
            out += [f"## {digit}.{start + j} {title}\n\n{body}" for j, (title, body) in enumerate(new[parent], 1)]
    return "\n\n".join(filter(None, [*out, fusion, refs])).rstrip() + "\n"


def check(original: str, result: str, corrections: list[dict]) -> list[str]:
    """原文每一行(除了已更正的)都還在、標題順序不變、展開區塊成對。"""
    _, sections, _ = split_note(original)
    src_lines = [ln for t in sections.values() for ln in t.split("\n") if ln.strip()]
    changed = {c["before"] for c in corrections}
    at, problems, lines = 0, [], result.split("\n")
    for ln in src_lines:
        if ln in changed:
            continue
        try:
            at = lines.index(ln, at) + 1
        except ValueError:
            problems.append(f"原文遺失:{ln[:60]}")
    if result.count("<details>") != result.count("</details>"):
        problems.append("展開區塊沒有成對")
    added = [ln for ln in lines if ln not in set(src_lines)]
    if re.search(r"<<<|\{\{FIGURE|\[F\d+\]|```markdown", result) or any(ECHO.search(ln) for ln in added):
        problems.append("殘留流程標記")
    return problems


def make(pid: str, note: str, title: str, src: ps.Source, label: str) -> tuple[str, dict]:
    t0 = time.time()
    front, sections, fusion = split_note(note)
    say = lambda s: print(f"[{pid}] {time.time() - t0:5.0f}s {s}", flush=True)
    log: list[dict] = []
    with ThreadPoolExecutor(6) as pool:
        fixing = pool.submit(correct, title, sections, src, ThreadPoolExecutor(3))
        facts, dropped = extract(title, src, pool)
        say(f"重點 {len(facts)}(原句對不上而捨棄 {dropped})")
        sections, fixed, rejected = fixing.result()
        say(f"更正 {len(fixed)},未採用 {len(rejected)}")
        todo = plan(title, sections, facts, src, pool)
        say(f"規劃:補 {sum(map(len, todo['add'].values()))} 點、新小節 {len(todo['new'])}、表格 {len(todo['tables'])}")
        adds = {k: pool.submit(write_additions, title, k, sections[k], v, src, log) for k, v in todo["add"].items()}
        news = [(n, pool.submit(write_new, title, n, src, log)) for n in todo["new"]]
        tabs = ThreadPoolExecutor(1).submit(write_tables, title, todo["tables"], src, ThreadPoolExecutor(3), log)
        for k, job in adds.items():
            sections[k] = job.result()
        if todo["caveat"] and "30" in sections:
            sections["30"] = write_caveat(title, sections["30"], todo["caveat"], src, log)
        for k, blocks in tabs.result().items():
            sections[k] = "\n\n".join([sections[k], *blocks])
        new: dict[str, list[tuple[str, str]]] = {}
        for n, job in news:
            name, body = job.result()
            if body:
                new.setdefault(n["parent"], []).append((name, body))
    result = assemble(front, sections, new, fusion, references(front, label))
    problems = check(note, result, fixed)
    say(f"完成 {len(note)} → {len(result)} 字;檢查:{problems or '通過'}")
    return result, {"id": pid, "seconds": round(time.time() - t0), "corrections": fixed, "rejected": rejected, "verify": log, "problems": problems,
                    "facts": [asdict(f) for f in facts], "where": todo["where"], "unused_core": [asdict(f) for f in todo["unused"]]}


# ---------- 取得論文與輸出 ----------

def load_source(paper: dict, note: str) -> tuple[ps.Source, str]:
    from pipelines.notes import paper_notes as pn

    m = re.search(r"arxiv\.org/(?:abs|pdf|html)/([\d.]+(?:v\d+)?)", f"{(re.search(r'^url:.*$', note, re.M) or [''])[0]} {paper.get('pdf_url')}")
    if m:
        try:
            base = f"https://arxiv.org/html/{m.group(1)}"
            src = ps.parse_html(pn.get(base, timeout=60).decode("utf-8", "replace"), base)
            if len(src.text()) > 8000:
                return src, f"本篇依據 arXiv {m.group(1)} 的正文與附錄整理。"
        except Exception as e:  # noqa: BLE001
            print(f"[{paper['_id']}] HTML 不可用,改用 PDF:{str(e)[:80]}", flush=True)
    got = pn.anthology_pdf_text(paper) or pn.openreview_pdf_text(paper)
    if got:
        return ps.parse_pdf(got[1]), "本篇依據會議官方 PDF 的正文與附錄整理。"
    if m:
        return ps.parse_pdf(pn.get(f"https://arxiv.org/pdf/{m.group(1)}", timeout=120)), f"本篇依據 arXiv {m.group(1)} PDF 的正文與附錄整理。"
    raise RuntimeError("找不到論文全文")


def run(pid: str, out: Path) -> dict:
    from rag import db

    paper = db.get_db().papers.find_one({"_id": pid})
    note = (ROOT / "notes" / paper["note_path"]).read_text(encoding="utf-8")
    src, label = load_source(paper, note)
    result, report = make(pid, note, paper["title"], src, label)
    name = pid.replace(":", "_")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.md").write_text(result, encoding="utf-8")
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / f"{name}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    def one(pid: str) -> None:
        try:
            run(pid, args.out)
        except Exception as e:  # noqa: BLE001
            print(f"[{pid}] 失敗:{type(e).__name__} {str(e)[:200]}", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, args.ids))


if __name__ == "__main__":
    main()
