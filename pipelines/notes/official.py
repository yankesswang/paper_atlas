"""論文圖一律用連結,不把圖檔存進筆記資料夾。

新筆記:prepare() 把模型寫的 ![[檔名]] 換成 arXiv 圖片連結(多面板每一格都放);沒有圖檔可連的放文字連結。
舊筆記:numbered() / apply_urls() 給遷移腳本用,只換能唯一對到的圖。"""
from __future__ import annotations

import re
from urllib.parse import quote, urljoin, urlsplit

MARKER = "<!-- official-figures -->"
PAPER = re.compile(r"""^url:[ \t]*["']?https://arxiv\.org/(?:abs|html|pdf)/(\d{4}\.\d{4,5}v\d+)\b""", re.M)
EMBED = re.compile(r"(?<!\\)!\[\[(?:figs/)?(arxiv_\d{4}_\d{4,5}_fig(\d+)\.(?:png|jpe?g|gif|webp|svg))(?:\|[^\]\n]*)?\]\]", re.I)
REMOTE = re.compile(r"!\[原論文圖(?: ([\w.-]+))?\]\((https://arxiv\.org/html/\d{4}\.\d{4,5}(?:v\d+)?/[^\s()]+)\)")
TEXT_LINK = re.compile(r"(?<!!)\[看原論文 Figure [\w.-]+\]\((https?://[^\s()]+)\)")
LABEL = re.compile(r"Fig(?:ure|\.)?\s*((?:[A-Z]{1,2}[.-]?)?\d+(?:[.-]\d+)?)", re.I)  # Figure 3、Figure S1、Figure A.1
MAX_PANELS = 12


def asset_url(paper, src):
    versioned = re.match(r"(\d{4}\.\d{4,5})v\d+(?=/)", src)
    if versioned and versioned[1] == paper:  # 沒指定版本時,arXiv 的圖檔路徑仍帶實際版本
        paper = versioned[0]
    if not re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", paper):
        return None
    root = f"https://arxiv.org/html/{paper}/"
    if src.startswith(paper + "/"):
        src = src[len(paper) + 1:]
    url = urljoin(root, src)
    parsed = urlsplit(url)
    if (url.startswith(root) and not parsed.query and not parsed.fragment
            and parsed.path.lower().endswith((".png", ".jpg", ".jpeg", ".svg", ".webp", ".gif"))):
        return quote(url, safe=":/%_-~.")
    return None


def numbered(figures, paper):
    urls = {}
    for figure in figures:
        m = re.match(r"Fig(?:ure|\.)?\s*(\d+)\b", figure["caption"], re.I)
        if not m:
            continue
        n = int(m[1])
        if n in urls or figure["nested"] or figure.get("drawn") or len(figure["images"]) != 1:
            urls[n] = None
        else:
            urls[n] = asset_url(paper, figure["images"][0])
    return {k: v for k, v in urls.items() if v}


def _lines(md):
    """逐行回傳 (內容, 是否在程式碼區塊外)。"""
    fence = None
    for line in md.splitlines(keepends=True):
        if fence:
            if re.fullmatch(fence + r"\s*", line.strip()):
                fence = None
            yield line, False
        elif start := re.match(r"^ {0,3}(`{3,}|~{3,})", line):
            fence = start[1][0] + "{%d,}" % len(start[1])
            yield line, False
        else:
            yield line, True


def apply_urls(md, by_name):
    """Keep unresolved embeds, code examples and unrelated notes intact."""
    if not by_name:
        return md
    changed = set()
    def replace(match):
        name = match[1]
        if not by_name.get(name):
            return match[0]
        changed.add(name.rsplit("_fig", 1)[0])
        return f"![原論文圖 {int(match[2])}]({by_name[name]})"

    lines = [EMBED.sub(replace, line) if prose and "`" not in line else line for line, prose in _lines(md)]
    if not changed:
        return md
    result = "".join(lines)
    for prefix in changed:
        result = re.sub(r"^!\[\[(?:figs/)?" + prefix + r"_overview\.png\]\][ \t]*(?:\r?\n\*一圖看懂[^\r\n]*\*)?\r?\n",
                        "", result, flags=re.M)
    if MARKER in md:  # 已轉換過的筆記再補換殘留的本地圖,標記不重複加
        return result
    newline = "\r\n" if "\r\n" in md else "\n"
    return result + newline + MARKER + newline


def label(caption):
    m = LABEL.match(caption or "")
    return m[1] if m else ""


def panels(paper, figure):
    """這張圖在 arXiv HTML 的全部圖檔。缺了任何一塊(TikZ 畫的、某一格沒有圖檔)就回空的,不拿局部當整張。"""
    images = figure["images"]
    if figure.get("drawn") or figure.get("blank") or len(images) > MAX_PANELS or (len(images) > 1 and not label(figure["caption"])):
        return []
    urls = [asset_url(paper, src) for src in images]
    return urls if all(urls) else []


def link(figure):
    name = label(figure.get("caption"))
    if figure.get("links"):
        return " ".join(f"![{f'原論文圖 {name}'.strip()}]({url})" for url in figure["links"])
    return f"[看原論文 Figure {name}]({figure['page']})" if name and figure.get("page") else ""


def prepare(md, figures):
    """新筆記存檔前呼叫:論文圖全部換成連結。回傳 (筆記, 仍要存檔的圖);後者只會是自己生成的總覽圖卡。"""
    text = {f["fname"]: link(f) for f in figures if not f.get("card")}
    embed = re.compile(r"(?<!\\)!\[\[(?:figs/)?([^\]|\n]+?)(?:\|[^\]\n]*)?\]\]")
    lines = []
    orphan = False  # 上一行是沒有網址可放的圖,已拿掉 → 緊接的圖說一起拿掉
    for line, prose in _lines(md):
        if orphan and re.fullmatch(r"\s*\*[^*].*\*\s*", line):
            orphan = False
            continue
        whole = embed.fullmatch(line.strip()) if prose else None
        orphan = bool(whole) and text.get(whole[1]) == ""
        if orphan:
            continue
        if prose:  # 行內程式碼保留原樣
            line = "".join(part if part.startswith("`") else embed.sub(lambda m: text.get(m[1], m[0]), part)
                           for part in re.split(r"(`[^`]*`)", line))
        lines.append(line)
    body = "".join(lines)
    if body != md and REMOTE.search(body) and MARKER not in body:
        body += f"\n{MARKER}\n"
    return body, [f for f in figures if f.get("card")]
