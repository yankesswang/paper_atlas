"""把論文全文(含附錄)轉成帶章節、表格、圖說的結構,供完整版筆記引用與核對。

arXiv HTML(LaTeXML)可保留表格列欄;沒有 HTML 的論文退回 PDF 文字,表格只剩排版文字。
"""
from __future__ import annotations

import re
import subprocess
import tempfile
import unicodedata
from dataclasses import dataclass, field

from bs4 import BeautifulSoup, NavigableString, Tag


@dataclass
class Table:
    id: str            # 論文中的編號,例如 "Table 3"
    caption: str
    md: str
    section: str


@dataclass
class Figure:
    id: str            # 例如 "Figure 2"
    caption: str
    src: str           # 完整網址;沒有圖檔時為空字串
    section: str


@dataclass
class Section:
    num: str           # "3.2"、"A.1";摘要為 "abstract"
    title: str
    text: str
    appendix: bool = False


@dataclass
class Source:
    sections: list[Section] = field(default_factory=list)
    tables: dict[str, Table] = field(default_factory=dict)
    figures: dict[str, Figure] = field(default_factory=dict)
    layout_tables: bool = False  # True:表格是 PDF 排版文字,還不是 Markdown

    def text(self) -> str:
        """核對用的全文:章節文字 + 表格 + 圖說。"""
        return "\n\n".join([f"{s.num} {s.title}\n{s.text}" for s in self.sections]
                           + [f"{t.id}: {t.caption}\n{t.md}" for t in self.tables.values()]
                           + [f"{f.id}: {f.caption}" for f in self.figures.values()])


_SPACE = re.compile(r"\s+")
_SKIP = {"ltx_bibliography", "ltx_authors", "ltx_page_footer", "ltx_TOC", "ltx_page_header", "ltx_role_footnotemark"}


def _tex(node: Tag) -> str:
    tex = _SPACE.sub(" ", node.get("alttext") or node.get_text(" ")).strip()
    tex = re.sub(r"\\(?:displaystyle|textstyle|bm|boldsymbol)(?![A-Za-z])\s*", "", tex)
    plain = re.sub(r"\\(?:mathbf|text|textbf|mathrm|underline)\{([^{}]*)\}", r"\1", tex)
    plain = re.sub(r"\{([\d.,]+)\}", r"\1", plain).replace(r"\%", "%").replace(r"\pm", "±").replace(r"\times", "×")
    if re.fullmatch(r"[\d\s.,%±×+\-–()/=<>~KMB]+", plain):  # 只是數字就不用公式排版
        return plain.strip()
    return f"${tex}$"


def _inline(node, stop=()) -> str:
    """節點 → 文字;公式保留 LaTeX,略過 stop 指定的子節點。"""
    if isinstance(node, NavigableString):
        return str(node).replace("$", "\\$")  # 金額符號不能和公式的 $ 混在一起
    if not isinstance(node, Tag) or node in stop:
        return ""
    cls = set(node.get("class") or [])
    if node.name in ("script", "style", "nav", "annotation", "button") or cls & _SKIP:
        return ""
    if node.name == "math":
        return f" {_tex(node)} "
    if node.name == "br":
        return " "
    if node.name == "span" and "ltx_tr" in cls and node.find_previous_sibling(class_="ltx_tr"):  # 儲存格裡疊了兩行
        return " / " + "".join(_inline(c, stop) for c in node.children).strip()
    return "".join(_inline(c, stop) for c in node.children)


def _clean(text: str) -> str:
    text = _SPACE.sub(" ", text.replace("\xa0", " ").replace("​", "")).strip()
    return re.sub(r" ([,.;:)\]])", r"\1", text)


def table_md(tab: Tag) -> str:
    """HTML 表格 → Markdown;合併儲存格展開、多列表頭合併成一列。"""
    rows: list[list[str]] = []    # 合併儲存格只在第一格顯示
    filled: list[list[str]] = []  # 合併儲存格每格都填,供表頭使用
    pending: dict[int, tuple[int, str]] = {}
    heads, ruled, tall = 0, 0, 1
    for tr in tab.find_all("tr"):
        if tr.find_parent("table") is not tab and tr.find_parent(class_="ltx_tabular") is not tab:
            continue
        cells = tr.find_all(["td", "th"], recursive=False)
        row: list[str] = []
        fill: list[str] = []

        def carry() -> None:
            while len(row) in pending:
                left, text = pending.pop(len(row))
                if left > 1:
                    pending[len(row)] = (left - 1, text)
                row.append("")
                fill.append(text)

        for c in cells:
            carry()
            text = _clean(_inline(c)).replace("|", "\\|")
            span, down = int(c.get("colspan") or 1), int(c.get("rowspan") or 1)
            if not rows:
                tall = max(tall, down)
            for k in range(span):
                if down > 1:
                    pending[len(row)] = (down - 1, text)
                row.append(text if k == 0 else "")
                fill.append(text)
        carry()
        if not any(fill):
            continue
        if heads == len(rows) and cells and (tr.find_parent("thead") is not None or all(
                "ltx_th_column" in (c.get("class") or []) or not _clean(_inline(c)) for c in cells)):
            heads += 1
        # 表頭沒用 <th> 時改看橫線:第二條完整的上框線以前都是表頭
        if rows and not ruled and all({"ltx_border_t", "ltx_border_tt"} & set(c.get("class") or []) for c in cells):
            ruled = len(rows)
        rows.append(row)
        filled.append(fill)
    if not rows:
        return ""
    width = max(map(len, rows))
    pad = lambda r: r + [""] * (width - len(r))
    n = min(len(rows), max(heads or (ruled if ruled <= 3 else 1) or 1, tall if tall <= 3 else 1))
    head = []
    for k in range(width):
        parts: list[str] = []
        for r in map(pad, filled[:n]):
            if r[k] and r[k] not in parts:
                parts.append(r[k])
        head.append(" / ".join(parts))
    body = [pad(r) for r in rows[n:]]
    keep = [k for k in range(width) if head[k] or any(r[k] for r in body)]  # 拿掉只用來留白的欄
    line = lambda r: "| " + " | ".join(r[k] for k in keep) + " |"
    return "\n".join([line(head), "| " + " | ".join([":---"] * len(keep)) + " |"] + [line(r) for r in body])


def _number(title: str) -> tuple[str, str]:
    m = re.match(r"(?:Appendix\s+)?([A-Z]|\d+)((?:\.\d+)*)\.?\s+(.*)", title)
    return (m.group(1) + m.group(2), m.group(3)) if m else ("", title)


def parse_html(html: str, base_url: str) -> Source:
    soup = BeautifulSoup(html, "lxml")
    out = Source()
    root = soup.find("article") or soup

    def section_of(node) -> str:
        sec = node.find_parent("section")
        while sec is not None:
            h = sec.find(re.compile(r"h[1-6]"), recursive=False)
            if h:
                return _clean(_inline(h))
            sec = sec.find_parent("section")
        return ""

    floats = [f for f in root.find_all(["figure", "div"], class_=re.compile(r"ltx_(figure|table|float)\b"))]
    for fig in floats:
        cap = fig.find("figcaption", recursive=False)
        if cap is None and fig.find(["figure", "div"], class_=re.compile(r"ltx_(figure|table|float)\b")):
            continue  # 並排圖表的外框,由內層各自處理
        cap = cap or fig.find("figcaption")
        caption = _clean(_inline(cap)) if cap else ""
        m = re.match(r"(Table|Figure|Algorithm|Listing)\s+([A-Z]?\.?\d+(?:\.\d+)?)\s*[:.]?\s*(.*)", caption)
        tabs = [t for t in fig.find_all(class_="ltx_tabular") if t.find_parent(class_="ltx_tabular") is None]
        if not m:
            continue
        fid = f"{m.group(1)} {m.group(2)}"
        if tabs and fid not in out.tables:
            md = "\n\n".join(filter(None, map(table_md, tabs)))
            if md:
                out.tables[fid] = Table(fid, m.group(3), md, section_of(fig))
        elif m.group(1) == "Figure" and fid not in out.figures:
            img = [i for i in fig.find_all("img") if i.get("src") and not i["src"].startswith("data:")]
            src = img[0]["src"] if len(img) == 1 else ""
            if src and not src.startswith("http"):
                src = f"{base_url.rstrip('/')}/{src.split('/', 1)[1] if re.match(r'[0-9]{4}[.][0-9]+', src) else src}"
            out.figures[fid] = Figure(fid, m.group(3), src, section_of(fig))

    abstract = root.find(class_="ltx_abstract")
    if abstract:
        out.sections.append(Section("abstract", "Abstract", _clean(_inline(abstract))))

    def walk(sec: Tag, appendix: bool) -> None:
        h = sec.find(re.compile(r"h[1-6]"), recursive=False)
        kids = sec.find_all("section", recursive=False)
        num, title = _number(_clean(_inline(h)) if h else "")
        skip = kids + floats + ([h] if h else [])
        text = "\n".join(filter(None, (_clean(_inline(c, skip)) for c in sec.children if c not in skip)))
        if text:
            out.sections.append(Section(num, title, text, appendix))
        for k in kids:
            walk(k, appendix or "ltx_appendix" in (k.get("class") or []))

    tops = [s for s in root.find_all("section") if s.find_parent("section") is None]
    for s in tops:
        if "ltx_bibliography" not in (s.get("class") or []):
            walk(s, "ltx_appendix" in (s.get("class") or []))
    return out


def pdf_pages(pdf: bytes, layout: bool = False) -> list[str]:
    with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
        tmp.write(pdf)
        tmp.flush()
        cmd = ["pdftotext", "-q", *(["-layout"] if layout else []), tmp.name, "-"]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout.split("\f")


_HEAD = re.compile(r"^((?:\d{1,2}|[A-Z])(?:\.[1-9]\d?){0,2})\.?\s+([A-Z][^\n]{2,90})$", re.M)


def _pdf_sections(text: str) -> list[Section]:
    """PDF 文字 → 章節;編號必須遞增才算標題,避免把表格列或條列當成標題。"""
    text = re.sub(r"-\n(?=[a-z])", "", text)
    intro = re.search(r"^1\.?\s+Introduction\s*$", text, re.M)
    start = intro.start() if intro else 0
    ref = re.search(r"^References\s*$", text, re.M)
    marks, last = [], (0, 0, 0)
    for m in _HEAD.finditer(text, start):
        parts = m.group(1).split(".")
        top = int(parts[0]) if parts[0].isdigit() else 100 + ord(parts[0])
        key = (top, *(int(x) for x in parts[1:]), 0, 0)[:3]
        if top >= 100 and not (ref and m.start() > ref.start()):
            continue
        if top < 100 and ref and m.start() > ref.start():
            continue
        if "@" in m.group(2) or m.group(2).endswith((",", ";")):
            continue
        if last[0] < 100 <= top and top != 165:  # 附錄必須從 A 開始
            continue
        jump = key[0] - last[0] if last[0] and (last[0] < 100) == (top < 100) else 1
        if key > last and jump <= 1:
            marks.append((m.start(), m.end(), m.group(1), m.group(2).strip()))
            last = key
    out = []
    first = marks[0][0] if marks else len(text)
    out.append(Section("abstract", "Abstract", _clean(text[:first])))
    for i, (_, end, num, title) in enumerate(marks):
        stop = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        body = text[end:stop]
        if ref and end < ref.start() < stop:
            body = text[end:ref.start()]
        if body.strip():
            out.append(Section(num, title, _clean(body), not num[0].isdigit()))
    return out


def _pdf_floats(pdf: bytes, out: Source) -> None:
    """依圖說位置裁出表格區塊;保留排版後的文字(空白對齊),之後再轉成 Markdown 表格。"""
    import fitz

    doc = fitz.open(stream=pdf, filetype="pdf")
    with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
        tmp.write(pdf)
        tmp.flush()
        for page in doc:
            width, mid = page.rect.width, page.rect.width / 2
            blocks = [b for b in page.get_text("blocks") if b[6] == 0]
            caps = [(b, m) for b in blocks if (m := re.match(r"\s*(Table|Figure)\s+(\d+)\s*[:.]\s*(.*)", b[4], re.S))]
            for b, m in caps:
                fid, caption = f"{m.group(1)} {m.group(2)}", _clean(m.group(3))
                if m.group(1) == "Figure":
                    out.figures.setdefault(fid, Figure(fid, caption, "", ""))
                    continue
                wide = b[0] < mid - 20 and b[2] > mid + 20
                x0, x1 = (0, width) if wide else ((0, mid) if b[0] < mid - 20 else (mid, width))
                above = [c[0][3] for c in caps if c[0] is not b and c[0][3] < b[1] and c[0][0] < x1 and c[0][2] > x0]
                top = max(above, default=0)
                box = ["-x", str(int(x0)), "-y", str(int(top)), "-W", str(int(x1 - x0)), "-H", str(int(b[1] - top) or 1)]
                lay = subprocess.run(["pdftotext", "-q", "-layout", "-r", "72", "-f", str(page.number + 1), "-l",
                                      str(page.number + 1), *box, tmp.name, "-"], capture_output=True, text=True).stdout
                lines = [ln.rstrip() for ln in lay.replace("\f", "").splitlines() if ln.strip()]
                out.tables.setdefault(fid, Table(fid, caption, "\n".join(lines[-45:]), ""))


def parse_pdf(pdf: bytes) -> Source:
    out = Source(sections=_pdf_sections("\n".join(pdf_pages(pdf))), layout_tables=True)
    _pdf_floats(pdf, out)
    return out


def norm(text: str) -> str:
    """比對原句用:忽略大小寫、空白、標點與公式符號差異。"""
    text = unicodedata.normalize("NFKC", text).lower().replace("-\n", "")
    return re.sub(r"[^0-9a-z.%]+", "", re.sub(r"\\[a-z]+", "", text)).replace("..", ".")


def numbers(text: str) -> set[str]:
    """文字中的數字(去掉千分位;網址不算)。"""
    text = re.sub(r"https?://\S+|!\[.*?\]\(.*?\)|!\[\[.*?\]\]", " ", unicodedata.normalize("NFKC", text))
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    return {n.rstrip(".") for n in re.findall(r"\d+(?:\.\d+)?", text)}
