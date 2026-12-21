"""Map only unambiguous numbered figures to the matching arXiv HTML asset."""
from __future__ import annotations

import re
from urllib.parse import quote, urljoin, urlsplit

MARKER = "<!-- official-figures -->"
PAPER = re.compile(r"""^url:[ \t]*["']?https://arxiv\.org/(?:abs|html|pdf)/(\d{4}\.\d{4,5}v\d+)\b""", re.M)
EMBED = re.compile(r"(?<!\\)!\[\[(?:figs/)?(arxiv_\d{4}_\d{4,5}_fig(\d+)\.(?:png|jpe?g|gif|webp|svg))(?:\|[^\]\n]*)?\]\]", re.I)
REMOTE = re.compile(r"!\[原論文圖 (\d+)\]\((https://arxiv\.org/html/\d{4}\.\d{4,5}(?:v\d+)?/[^\s()]+)\)")


def asset_url(paper, src):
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
        if n in urls or figure["nested"] or len(figure["images"]) != 1:
            urls[n] = None
        else:
            urls[n] = asset_url(paper, figure["images"][0])
    return {k: v for k, v in urls.items() if v}


def apply_urls(md, by_name):
    """Keep unresolved embeds, code examples and unrelated notes intact."""
    if not by_name or MARKER in md:
        return md
    changed = set()
    def replace(match):
        name = match[1]
        if not by_name.get(name):
            return match[0]
        changed.add(name.rsplit("_fig", 1)[0])
        return f"![原論文圖 {int(match[2])}]({by_name[name]})"

    lines = []
    fence = None
    for line in md.splitlines(keepends=True):
        if fence:
            if re.fullmatch(fence + r"\s*", line.strip()):
                fence = None
        elif start := re.match(r"^ {0,3}(`{3,}|~{3,})", line):
            fence = start[1][0] + "{%d,}" % len(start[1])
        elif "`" not in line:
            line = EMBED.sub(replace, line)
        lines.append(line)
    if not changed:
        return md
    result = "".join(lines)
    for prefix in changed:
        result = re.sub(r"^!\[\[(?:figs/)?" + prefix + r"_overview\.png\]\][ \t]*(?:\r?\n\*一圖看懂[^\r\n]*\*)?\r?\n",
                        "", result, flags=re.M)
    newline = "\r\n" if "\r\n" in md else "\n"
    return result + newline + MARKER + newline


def prepare(md, figures):
    """Called after vision analysis and composition, before saving note assets."""
    by_name = {f["fname"]: f["source_url"] for f in figures if f.get("source_url")}
    body = apply_urls(md, by_name)
    if body == md:
        return md, figures
    remaining = {m[1] for m in EMBED.finditer(body)}
    return body, [f for f in figures if not f.get("source_url") or f["fname"] in remaining]
