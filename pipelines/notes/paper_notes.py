"""全規格論文筆記管線(本地 20B,note-paper.md 格式)。

流程(每篇):
  1. arXiv API 以標題找論文(取 id/日期/作者)
  2. 全文:arxiv.org/html/<id> 剝標籤;失敗退 pdf + pdftotext
  3. 抽取 pass:全文分塊(≤4×18k chars)→ 20B 抽事實(gap/方法/數字/發現/圖表)
  4. 組稿 pass:20B 按 note-paper.md 規範寫 8 章中文筆記(圖片以文字描述代替)
  5. 存 notes/00_頂會自動筆記/<模型選的子資料夾>/

用法:
  python -m pipelines.notes.paper_notes --picks picks.csv   # 欄位: conf,id (讀各會 CSV 取 meta)
  python -m pipelines.notes.paper_notes --limit 2           # 只跑前 N 篇(調試)
"""
from __future__ import annotations

import argparse
import csv
import html as H
import json
import os
import re
import subprocess
import threading
import time
import urllib.parse
from html.parser import HTMLParser
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

from pipelines import cloud_llm
from pipelines.notes import note_progress, official
from pipelines.paths import CONFERENCE_NOTES as NOTES_ROOT
from pipelines.paths import ROOT
from tagging.terms import TERM_RULE  # noqa: E402  技術術語保留英文,見 tagging/terms.py

FOLDERS = [
    "01_Long-Horizon Agent 與自主研究", "02_Multi-Agent 系統與評估",
    "03_Agent Memory 與 Skill Learning", "04_Context 壓縮與推理效率",
    "05_Agent 系統架構與工程實踐", "06_理論與基礎", "07_模型研究",
    "08_金融與量化 AI",
]
CONF_META = {
    "icml2026": ("ICML 2026", Path.home() / "Documents/ICML2026/icml2026_papers.csv"),
    "neurips2025": ("NeurIPS 2025", Path.home() / "Documents/NeurIPS2025/neurips2025_papers.csv"),
    "neurips2026": ("NeurIPS 2026", Path.home() / "Documents/NeurIPS2026/neurips2026_papers.csv"),
    "iclr2026": ("ICLR 2026", Path.home() / "Documents/ICLR2026/iclr2026_papers.csv"),
    "cvpr2026": ("CVPR 2026", Path.home() / "Documents/CVPR2026/cvpr2026_papers.csv"),
    "aaai2026": ("AAAI 2026", Path.home() / "Documents/AAAI2026/aaai2026_papers.csv"),
    "emnlp2025": ("EMNLP 2025", Path.home() / "Documents/EMNLP2025/emnlp2025_papers.csv"),
    "emnlp2026": ("EMNLP 2026", Path.home() / "Documents/EMNLP2026/emnlp2026_papers.csv"),
}
# 推理模型(qwen3.x 等)的 reasoning token 也算在 max_tokens 內 → 每次呼叫額外加這麼多
REASON_PAD = 0
REASONING_EFFORT = ""  # 非空時送 reasoning_effort(如 none 關閉推理)
WITH_CARD = False  # 總覽圖卡是自己生成的圖檔,筆記預設只放連結
WITH_FUSION = True
FUSION_K = 8
GCC_URL = "http://127.0.0.1:8088"
UA = "Mozilla/5.0 (X11; Linux x86_64) Chrome/126.0 Safari/537.36"

EXTRACT_SYS = """You are a meticulous research assistant. From the paper text chunk, extract FACTS as terse bullet points under these headings (skip a heading if nothing in this chunk):
GAPS: research gaps / motivation
CORE_IDEA: the one key insight, and why it differs from prior work
PIPELINE: end-to-end method steps (with the why of each step)
DETAILS: hyperparameters, formulas (plain text), variants
COMPUTE: model parameter count, GPU hardware, training/inference time or cost
NUMBERS: benchmark results with EXACT dataset name, EXACT metric name, exact numbers, baselines, deltas (never omit the metric/dataset name)
FINDINGS: surprising / important conclusions about THIS paper's own method (with supporting numbers)
FIGURES: for each important main-body figure/table mentioned: Fig/Table N — what it shows, axes, key numbers
LIMITS: assumptions, failure modes, costs
Keep every exact number you see. Be terse. English is fine."""

COMPOSE_SYS = """你是 Arthur 的論文筆記助手。你的最高原則是「好閱讀、好吸收、由淺入深」，讓非該領域專家也能在 2 分鐘內抓住重點、專家也能查到關鍵細節。全面使用台灣繁體中文（如：影片、資訊、資料集、雜訊、解析度、視窗、潛在變數），嚴禁簡體字。

第一行輸出:FOLDER: <從下列選一個資料夾名,依論文最核心貢獻>
{folders}
然後空一行,輸出完整筆記,結構嚴格如下:
1. YAML frontmatter:title(論文英文原標題，嚴禁翻譯成中文)/date/source/authors(含機構)/sector/tags/url
2. `## 30 秒看懂這篇論文`:先用 3 個極簡列點讓外行秒懂（禁止未解釋的英文縮寫）:
   - **在做什麼**:一句大白話講清楚「輸入什麼 → 輸出什麼」
   - **核心突破**:用一句生活比喻講清跟過去做法的最大差別
   - **最亮眼的結果**:挑 1–2 個最有感的具體數字
3. `# 一、這篇想解決什麼痛點？`:先用 1 小段（2–3 句）自然好讀的情境開場，說明為什麼現有做法卡關；緊接一張「**舊做法 vs 本論文**」精簡對比表（≤5 列，一眼看懂差異）。不要寫制式 `Gap 1/2/3/4` 清單。
4. `# 二、怎麼做到的？（先看直覺，再看細節）`:
   - `## 2.1 生活比喻秒懂核心思路`:1–2 句白話直覺 + 生活類比；若有可用圖檔，嵌入最能代表整體概念的主圖（優先正文 `Figure 1`），格式：`![[檔名]]` 換行 `*圖 N：精簡中文圖說*` 換行 `> **怎麼看這張圖**：...`
   - `## 2.2 運作流程`:用 3–4 個編號步驟（**粗體步驟名**＋一句說明＋括號註明「為什麼這樣設計」），讓人不用看懂程式也能秒懂流程；若演算法確實複雜再附 ≤12 行極簡虛擬碼。
   - `## 2.3 關鍵技術與算力成本`:只保留真正影響成敗的核心設計或公式（每個公式後面必接一句「**白話說就是**：...」）；最後必加一條「**模型規模與算力成本**」（有寫就列參數量/GPU/訓練時間，沒寫就註明「論文未公開」）。
5. `# 三、實驗證明了什麼？（主要發現與圖表解讀）`:將實驗結果與主要發現合併，避免重複貼相同數字：
   - 先放一張**核心成績總表**（≤6 列，只放最關鍵的資料集與對比基線），表下接一行 `> **一句話讀表**：...`；若有主結果圖一併嵌入。
   - 接著寫 **3–4 個最有價值的發現**（子節標題直接寫結論，如 `## 3.1 結構必須在生成時持續約束，事後拼接沒用`），只寫**本論文方法本身**的發現（不拿基線附錄圖充數）。每個發現配「舊直覺 vs 論文發現」對比，並直接嵌入支撐該發現的論文原圖（優先正文 `Figure 1–N`，正文圖不夠才補附錄 `Figure S*`），圖下固定格式：
     `![[檔名]]`
     `*圖 N：精簡中文圖說*`
     `- **怎麼看這張圖**：...`
     `- **關鍵數字**：...（必附資料集與指標名稱，嚴禁出現「第一個指標 / 某指標」等模糊字眼）`
     `- **結論**：...`
6. `# 四、限制、風險與使用前要注意的事`:用 `> [!warning]` callout 寫 2–3 點真正實務上會踩的坑。
7. `# 五、對研究與工程的啟發`:2–3 點具體可借鑑的想法（這招可以怎麼用在其他任務或系統）。

可讀性硬規則:
- **第一次出現任何領域縮寫**（如 sMRI、fMRI、GQA、KV-cache、ROI 等），必須在括號內附白話解釋，例如 `sMRI（大腦 3D 結構照）`。
- 全篇**不重複貼同一組數字 3 次以上**；**嚴禁另開獨立的「關鍵圖表解讀」或「附錄速查表」**。
- 圖片規則：「可用圖檔」清單優先挑正文主圖（非 `Figure S*`），至少嵌入 3–4 張（不足則全嵌），每張圖全篇只嵌一次。
- 不得編造抽取素材中沒有的數字。
格式硬規則(Obsidian):frontmatter 只用一對 --- 包住(嚴禁 ```yaml 代碼圍欄、嚴禁漏掉結尾 ---);title/source/authors/sector 值一律用雙引號包住;tags 必寫、用多行 dash list、每個 tag 不含空格(用連字號);數學式用 $...$ 不用 \\(...\\);不要在行尾留兩個空格。"""
COMPOSE_SYS += TERM_RULE


VISION_SYS = """You are a research-paper figure analyst. Look at the figure image and output 2-4 terse bullet lines in English:
- WHAT: what the figure shows (axes, panels, compared methods)
- NUMBERS: exact key numbers readable from the figure (best/worst values, deltas); write 'none visible' if none
- TAKEAWAY: the single main conclusion a reader should draw
Use the caption for context if given. No preamble, bullets only."""


def describe_figures(api: str, model: str, figs: list[dict], title: str, *, on_figure=None) -> None:
    """VLM 逐張真的看圖,把視覺摘要寫進 f['vision'](組稿時作為解讀依據)。
    單張失敗不中斷(vision 留空,退回只用 caption)。"""
    import base64

    from pipelines.notes.note_progress import NoteCancelled, NoteTrackingError
    headers = {
        "Content-Type": "application/json",
        "X-GCC-Source": "paper-atlas-notes",
        "X-GCC-Priority": os.environ.get("GCC_PRIORITY", "10"),
    }
    if token := os.environ.get("NOTE_VLM_API_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    mimes = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
             "gif": "image/gif", "webp": "image/webp"}
    def describe(i: int, f: dict) -> None:
        f["vision"] = ""
        if not f["data"] or len(f["data"]) > 4_000_000:  # 沒有整張圖可看,或過大的圖,直接略過
            return
        mime = mimes.get(f["fname"].rsplit(".", 1)[-1].lower(), "image/png")
        b64 = base64.b64encode(f["data"]).decode()
        body = json.dumps({"model": model, "messages": [
            {"role": "system", "content": VISION_SYS},
            {"role": "user", "content": [
                {"type": "text",
                 "text": f"Paper: {title}\nFigure {i+1}. Caption: {f['caption'] or '(none)'}"},
                {"type": "image_url",
                 "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ]}], "temperature": 0.0, "max_tokens": 400 + REASON_PAD,
            **({"reasoning_effort": REASONING_EFFORT} if REASONING_EFFORT else {})}).encode()
        req = Request(f"{api}/chat/completions", data=body, headers=headers)
        try:
            if os.environ.get("TAG_GCC_SOURCE"):
                from tagging.llm import gcc_chat
                f["vision"] = gcc_chat(api, json.loads(body), os.environ.get("NOTE_VLM_API_TOKEN", ""))
                return
            if cloud_llm.split(model):
                f["vision"] = cloud_llm.text(json.loads(body), timeout=300)
                return
            with urlopen(req, timeout=300) as r:
                f["vision"] = (json.load(r)["choices"][0]["message"]["content"] or "").strip()
        except (NoteCancelled, NoteTrackingError):
            raise
        except Exception as e:  # noqa: BLE001
            print(f"  .. vision fail {f['fname']}: {str(e)[:60]}")

    def run(i: int, f: dict) -> None:
        describe(i, f)
        if on_figure is not None:
            on_figure()

    if os.environ.get("TAG_GCC_SOURCE"):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(run, range(len(figs)), figs))
    else:
        for i, f in enumerate(figs):
            run(i, f)


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def get(url: str, timeout: int = 60) -> bytes:
    req = Request(url, headers={"User-Agent": UA})
    with urlopen(req, timeout=timeout) as r:
        return r.read()


def _transient(e: Exception) -> bool:
    """429 / 5xx / 連線逾時 / 斷線才值得重試;404 等永久錯誤直接放棄。"""
    from urllib.error import HTTPError, URLError
    if isinstance(e, HTTPError):
        return e.code == 429 or e.code >= 500
    return isinstance(e, (URLError, TimeoutError, ConnectionError, OSError))


def get_retry(url: str, timeout: int = 60, *, fetch=None, tries: int = 4,
              backoff: float = 3.0) -> bytes:
    """抓圖專用:暫時性錯誤(arXiv 限流、CDN 5xx、逾時)退避重試,避免一次失敗就整篇沒圖。"""
    fetch = fetch or get
    for i in range(tries):
        try:
            return fetch(url, timeout=timeout)
        except Exception as e:  # noqa: BLE001
            if i == tries - 1 or not _transient(e):
                raise
            wait = backoff * (2 ** i)
            ra = getattr(e, "headers", None) and e.headers.get("Retry-After")
            if ra and str(ra).isdigit():
                wait = min(60.0, max(wait, float(ra)))
            time.sleep(wait)
    raise RuntimeError("unreachable")


def chat(api: str, model: str, system: str, user: str, max_tokens: int = 4000, *,
         num_ctx: int | None = None) -> str:
    body = json.dumps({"model": model, "messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ], "temperature": 0.0, "max_tokens": max_tokens + REASON_PAD,
        **({"reasoning_effort": REASONING_EFFORT} if REASONING_EFFORT and ":18089" not in api else {}),
        **({"chat_template_kwargs": {"enable_thinking": False}} if REASONING_EFFORT in ("off", "none") else {})}).encode()
    headers = {
        "Content-Type": "application/json",
        "X-GCC-Source": "paper-atlas-notes",
        "X-GCC-Priority": os.environ.get("GCC_PRIORITY", "10"),
    }
    if token := os.environ.get("TAG_CHAT_API_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    if os.environ.get("TAG_GCC_SOURCE"):
        from tagging.llm import gcc_chat
        payload = json.loads(body)
        if num_ctx:
            payload["num_ctx"] = num_ctx
        out = gcc_chat(api, payload, os.environ.get("TAG_CHAT_API_TOKEN", ""))
        if not out:
            raise RuntimeError("模型未輸出筆記正文。")
        return out
    if cloud_llm.split(model):
        return cloud_llm.text(json.loads(body), timeout=1200)
    req = Request(f"{api}/chat/completions", data=body, headers=headers)
    from urllib.error import HTTPError
    for attempt in range(4):  # 共用伺服器 context 被其他請求佔滿時回 400 → 退避重試
        try:
            with urlopen(req, timeout=1200) as r:
                ch = json.load(r)["choices"][0]
            break
        except HTTPError as e:
            msg = e.read().decode("utf-8", "replace")[:200]
            retryable = (e.code == 400 and "Context size" in msg) or e.code in (500, 502, 503, 504)
            if not retryable or attempt == 3:
                raise RuntimeError(f"HTTP {e.code}: {msg}") from None
            time.sleep(15 * (attempt + 1))
    out = (ch["message"].get("content") or "").strip()
    if not out:  # 推理把 token 用光、正文為空 → 視為失敗,不要寫出空筆記
        raise RuntimeError(f"empty content (finish={ch.get('finish_reason')})")
    return out


def _title_sim(a: str, b: str) -> float:
    wa = set(re.findall(r"[a-z0-9]+", a.lower()))
    wb = set(re.findall(r"[a-z0-9]+", b.lower()))
    return len(wa & wb) / max(len(wa | wb), 1)


_ARXIV_LOCK = threading.Lock()


def arxiv_lookup(title: str) -> dict | None:
    """會議標題與 arXiv 版常有出入 → 多種查詢 + 模糊匹配(Jaccard≥0.55)。"""
    queries = [f'ti:"{title}"']
    parts = [p.strip() for p in title.split(":") if len(p.strip()) > 8]
    if len(parts) >= 2:
        queries.append(" AND ".join(f'ti:"{p}"' for p in parts[:2]))
    words = sorted(re.findall(r"[A-Za-z][\w-]{4,}", title), key=len, reverse=True)[:5]
    if words:
        queries.append(" AND ".join(f'ti:"{w}"' for w in words))
    best = None
    for q in queries:
        url = ("http://export.arxiv.org/api/query?search_query="
               + urllib.parse.quote(q) + "&max_results=8")
        try:
            with _ARXIV_LOCK:
                xml = get(url).decode("utf-8", "replace")
                time.sleep(0.5)  # 避免多執行緒併發觸發 arXiv API 限流
        except Exception:  # noqa: BLE001
            continue
        for e in re.findall(r"<entry>(.*?)</entry>", xml, re.S):
            t = re.search(r"<title>(.*?)</title>", e, re.S)
            if not t:
                continue
            cand_title = H.unescape(re.sub(r"\s+", " ", t.group(1))).strip()
            sim = _title_sim(cand_title, title)
            if sim < 0.55:
                continue
            aid = re.search(r"<id>http://arxiv.org/abs/([^<]+)</id>", e)
            pub = re.search(r"<published>(\d{4}-\d{2}-\d{2})", e)
            authors = re.findall(r"<name>([^<]+)</name>", e)
            rec = {"arxiv_id": aid.group(1) if aid else "",
                   "date": pub.group(1) if pub else "",
                   "authors": authors, "sim": sim,
                   "arxiv_title": cand_title}
            if best is None or sim > best["sim"]:
                best = rec
        if best and best["sim"] > 0.9:
            break
        time.sleep(1)  # arXiv API 禮貌間隔
    return best


def html_figures(html: str) -> list[dict]:
    """Keep nested subfigures inside their numbered parent figure.

    外層 <figure> 只是排版用的外框(圖說沒有圖號)、內層各自帶 "Figure N" 圖說時,
    內層才是真正的圖 → 拆開成獨立項目。"""
    numbered = re.compile(r"Fig(?:ure|\.)?\s*\d+\b", re.I)

    class Figures(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.depth = 0
            self.caption = None  # 目前正在收集圖說的 dict(外層或內層)
            self.current = None
            self.sub = None      # 目前所在的第二層 figure
            self.items = []

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if tag == "svg" and self.depth:  # TikZ 等直接畫在網頁裡的圖,沒有對應的圖檔
                self.current["drawn"] = True
                if self.sub is not None:
                    self.sub["drawn"] = True
            if tag == "figure":
                new = {"images": [], "caption": "", "nested": False, "drawn": False, "blank": False, "id": attrs.get("id") or ""}
                if not self.depth:
                    self.current = {**new, "subs": []}
                else:
                    self.current["nested"] = True
                    if self.depth == 1:
                        self.sub = new
                        self.current["subs"].append(self.sub)
                    elif self.sub is not None:
                        self.sub["nested"] = True
                self.depth += 1
            elif self.depth:
                src = None
                if tag == "img" and attrs.get("src"):
                    src = attrs["src"]
                elif tag == "object" and re.search(r"\.svg(?:\?|$)", attrs.get("data", ""), re.I):
                    src = attrs["data"]
                if src:
                    self.current["images"].append(src)
                    if self.sub is not None:
                        self.sub["images"].append(src)
                elif tag == "figcaption" and self.depth == 1:
                    self.caption = self.current
                elif tag == "figcaption" and self.depth == 2 and self.sub is not None:
                    self.caption = self.sub

        def handle_endtag(self, tag):
            if tag == "figcaption" and self.depth in (1, 2):
                self.caption = None
            elif tag == "figure" and self.depth:
                self.depth -= 1
                if self.depth == 1:
                    self.sub = None
                if not self.depth:
                    cur = self.current
                    subs = cur.pop("subs")
                    cur["blank"] = any(not f["images"] for f in subs)  # 有一格沒有圖檔
                    for f in [cur, *subs]:
                        f["caption"] = re.sub(r"\s+", " ", f["caption"]).strip()[:400]
                    if not numbered.match(cur["caption"]) and any(numbered.match(f["caption"]) for f in subs):
                        self.items.extend(subs)
                    else:
                        self.items.append(cur)
                    self.current = None
                    self.caption = None

        def handle_data(self, data):
            if self.caption is not None:
                self.caption["caption"] += data

    parser = Figures()
    parser.feed(html)
    return parser.items


def fetch_figures(arxiv_id: str, max_figs: int = 8, *, fetch=None,
                  pdf_fallback: bool = True) -> list[dict]:
    """從 arXiv HTML 版抓 figure 圖檔 + caption(無多模態也能嵌圖:
    圖用檔案、caption 用文字給模型)。回傳 [{fname, caption, data, links, page}]:
    data 只給 VLM 看圖,不存檔;筆記放 links(arXiv 圖檔網址),沒有就放 page(原文中那張圖的位置)。"""
    base_id = arxiv_id.split("v")[0]
    raw_fetch = fetch or get

    def fetch(url, timeout=60):
        return get_retry(url, timeout=timeout, fetch=raw_fetch)

    h = None
    for cand in dict.fromkeys((arxiv_id, base_id, f"{base_id}v1", f"{base_id}v2", f"{base_id}v3")):
        try:
            h = fetch(f"https://arxiv.org/html/{cand}").decode("utf-8", "replace")
            arxiv_id = cand
            break
        except Exception:  # noqa: BLE001
            continue
    if h is None:
        print(f"  .. figs {base_id}: no arXiv HTML, "
              + ("falling back to PDF" if pdf_fallback else "skipped"), flush=True)
        return _figures_from_pdf(base_id, max_figs) if pdf_fallback else []
    base = f"https://arxiv.org/html/{arxiv_id}/"
    figs = []
    failed = 0
    composite: list[dict] = []  # HTML 沒有整張圖檔的圖 → 看圖改用 PDF 截圖
    parsed = html_figures(h)
    names = set()
    for index, figure in enumerate(parsed[: max_figs * 3], 1):
        if not figure["images"]:
            continue
        caption = figure["caption"]
        number = official.label(caption)
        stem = f"arxiv_{base_id.replace('.', '_')}_fig" + (number.zfill(2) if number else f"x{index:02d}").replace(".", "-")
        if stem in names:  # 附錄重新編號時,以先出現的正文圖為準
            continue
        source = {"links": official.panels(arxiv_id, figure), "page": base.rstrip("/") + (f"#{figure['id']}" if figure["id"] else "")}
        # TikZ / 多面板圖在 HTML 版會拆成好幾張 <img>;只取第一張會把「圖中的例圖」
        # (例:架構圖裡的一張車子照片)誤當成整張圖 → 標記起來,看圖改用 PDF 依圖說截的整張
        if len(figure["images"]) > 1 or figure["drawn"]:
            if not number:
                continue
            names.add(stem)
            entry = {"fname": f"{stem}.png", "caption": caption, "data": b"", **source}
            figs.append(entry)
            composite.append(entry)
            if len(figs) >= max_figs:
                break
            continue
        src = figure["images"][0]
        if src.startswith("data:"):
            continue
        src = src.lstrip("/")
        if src.startswith("http"):
            url = src
        elif src.startswith((arxiv_id, base_id)):
            # 新版 arXiv HTML 的 src 已含 "<id>/" 前綴(相對 /html/),
            # 再接 base 會讓 id 重複兩次 → 404
            url = "https://arxiv.org/html/" + src
        else:
            url = base + src
        is_svg = bool(re.search(r"\.svg(?:\?|$)", url, re.I))
        ext = "png" if is_svg else (re.search(r"\.(png|jpe?g|gif|webp)(?:\?|$)", url, re.I) or [None, "png"])[1].lower()
        try:
            data = fetch(url, timeout=60)
            if is_svg:
                import fitz
                doc = fitz.open(stream=data, filetype="svg")
                page = doc[0]
                scale = min(2.0, 1600.0 / max(page.rect.width, 1.0))
                data = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False).tobytes("png")
        except Exception:  # noqa: BLE001
            failed += 1
            continue
        if len(data) < 3000:  # 裝飾性小圖略過
            continue
        names.add(stem)
        figs.append({"fname": f"{stem}.{ext}", "caption": caption, "data": data, **source})
        if len(figs) >= max_figs:
            break
        time.sleep(0.3)
    if composite:
        # 依「Figure N」對回 PDF 截圖給 VLM 看;對不到就只靠圖說,筆記照樣放連結
        pdf_figs = _figures_from_pdf(base_id, 30) if pdf_fallback else []
        by_num = {official.label(f["caption"]): f["data"] for f in pdf_figs if official.label(f["caption"])}
        for entry in composite:
            entry["data"] = by_num.get(official.label(entry["caption"]), b"")
    if failed:
        print(f"  .. figs {base_id}: {failed} image download(s) failed", flush=True)
    if not figs:  # HTML 有但圖全下載失敗(格式再變、CDN 擋)→ 退 PDF 抽圖
        return _figures_from_pdf(base_id, max_figs) if pdf_fallback else []
    return figs


def _figures_from_pdf(base_id: str, max_figs: int) -> list[dict]:
    """HTML 版不存在時的兜底:下載 arXiv PDF,依圖說截出圖區(見 _figs_from_pdf_bytes)。"""
    try:
        pdf = get_retry(f"https://arxiv.org/pdf/{base_id}", timeout=120)
    except Exception as e:  # noqa: BLE001
        print(f"  .. figs {base_id}: PDF download failed: {str(e)[:80]}", flush=True)
        return []
    return _figs_from_pdf_bytes(pdf, f"arxiv_{base_id.replace('.', '_')}", max_figs, url=f"https://arxiv.org/pdf/{base_id}")


def strip_phantom_embeds(body: str, valid: set[str]) -> str:
    """刪掉指向不存在圖檔的 ![[...]](模型幻覺的檔名):整行嵌入連同緊鄰
    caption 斜體行一起刪;行內嵌入原地移除。"""
    out = []
    skip_caption = False
    for ln in body.splitlines():
        m = re.match(r"\s*!\[\[([^\]]+)\]\]\s*$", ln)
        if m and m.group(1) not in valid:
            skip_caption = True
            continue
        if skip_caption and re.match(r"\s*\*.*\*\s*$", ln):
            skip_caption = False
            continue
        skip_caption = False
        ln = re.sub(r"!\[\[([^\]]+)\]\]",
                    lambda mm: mm.group(0) if mm.group(1) in valid else "", ln)
        out.append(ln)
    return "\n".join(out)


def fulltext(arxiv_id: str) -> str:
    base = arxiv_id.split("v")[0]
    try:
        h = get(f"https://arxiv.org/html/{arxiv_id}").decode("utf-8", "replace")
        h = re.sub(r"(?is)<(script|style|nav|header|footer)[^>]*>.*?</\1>", " ", h)
        txt = H.unescape(re.sub(r"<[^>]+>", " ", h))
        txt = re.sub(r"[ \t]+", " ", txt)
        if len(txt) > 8000:
            return txt
    except Exception:  # noqa: BLE001
        pass
    return _pdftotext(get(f"https://arxiv.org/pdf/{base}", timeout=120))


def _pdftotext(pdf: bytes) -> str:
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
        tmp.write(pdf)
        tmp.flush()
        out = subprocess.run(["pdftotext", "-q", tmp.name, "-"],
                             capture_output=True, text=True, timeout=120)
    return out.stdout


ANTHOLOGY_ID = re.compile(r"^\d{4}\.[\w-]+\.\d+$")  # 2026.emnlp-main.1


def anthology_pdf_text(row: dict) -> tuple[str, bytes] | None:
    """ACL Anthology 論文(ACL/EMNLP/NAACL…)直接抓官方 PDF。"""
    if not ANTHOLOGY_ID.match(str(row.get("id", ""))):
        return None
    try:
        pdf = get(f"https://aclanthology.org/{row['id']}.pdf", timeout=120)
    except Exception:  # noqa: BLE001
        return None
    if not pdf.startswith(b"%PDF"):
        return None
    return _pdftotext(pdf), pdf


def pdf_link(row: dict) -> str:
    """論文公開 PDF 的網址;查不到回空字串。"""
    if ANTHOLOGY_ID.match(str(row.get("id", ""))):
        return f"https://aclanthology.org/{row['id']}.pdf"
    url = (row.get("pdf_url") or "").strip()
    forum = (row.get("openreview") or "").strip()
    if not url and "/forum?" in forum:
        url = forum.replace("/forum?", "/pdf?", 1)
    return url if url.startswith("http") else ""


def openreview_pdf_text(row: dict) -> tuple[str, bytes] | None:
    """NeurIPS/ICLR 等 OpenReview 論文直接抓官方 PDF。"""
    url = pdf_link(row)
    if not url:
        return None
    try:
        pdf = get(url, timeout=120)
    except Exception:  # noqa: BLE001
        return None
    if not pdf.startswith(b"%PDF"):
        return None
    return _pdftotext(pdf), pdf


def fix_note_format(body: str, orig_title: str = "") -> str:
    """確定性修復 20B 輸出的常見格式問題(Obsidian 相容):
    1. frontmatter:title/source/authors/sector 一律加引號(值含冒號會壞 YAML);
       tags 正規化為 dash list、空格轉連字號(Obsidian 標籤不能含空格)
    2. 內文:\\(...\\) → $...$、\\[...\\] → $$...$$;去行尾空白"""
    # 前導區 = 檔頭到第一個 markdown 標題(## TL;DR / # 一、)之間;
    # 模型可能用 ---、```yaml、``` 任意包裹,或漏掉關閉符 → 全部剝掉重建。
    lines = body.splitlines()
    head_end = next((i for i, ln in enumerate(lines)
                     if re.match(r"\s*#{1,2}\s", ln)), 0)
    if head_end:
        keys: dict[str, str] = {}
        tags: list[str] = []
        authors: list[str] = []
        mode = None
        for ln in lines[:head_end]:
            ln = ln.rstrip()
            if re.match(r"\s*(---+|```.*)\s*$", ln) or not ln.strip():
                continue
            tm = re.match(r"tags:\s*\[(.*)\]\s*$", ln)
            if tm:
                tags += [t.strip().strip("'\"") for t in tm.group(1).split(",") if t.strip()]
                mode = None
                continue
            if re.match(r"tags:\s*$", ln):
                mode = "tags"
                continue
            if re.match(r"authors:\s*$", ln):
                mode = "authors"
                continue
            im = re.match(r"\s*-\s*(.+)$", ln)
            if im and mode:
                (tags if mode == "tags" else authors).append(im.group(1).strip().strip("'\""))
                continue
            mode = None
            kv = re.match(r"(title|date|source|authors|sector|url|url_zh)\s*:\s*(.+)$", ln)
            if kv:
                val = kv.group(2).strip().strip('"')
                # authors 常被寫成行內清單 ["A", "B"](或已被包成 "["A", "B"]")→ 攤平
                if kv.group(1) == "authors" and re.fullmatch(r"\[.*\]", val):
                    val = ", ".join(a.strip().strip("'\"") for a in val[1:-1].split(",")
                                    if a.strip().strip("'\""))
                keys[kv.group(1)] = val
        if authors and "authors" not in keys:
            keys["authors"] = ", ".join(authors)
        if orig_title:
            keys["title"] = orig_title
        fm = ["---"]
        for k in ("title", "date", "source", "authors", "sector"):
            if keys.get(k):
                # json.dumps = 合法的 YAML 雙引號字串(值內的 " \ 會被正確跳脫)
                fm.append(f"{k}: {json.dumps(keys[k], ensure_ascii=False)}")
        if tags:
            fm.append("tags:")
            for t in tags:
                t = re.sub(r"[\s_/]+", "-", t.strip())
                t = re.sub(r"[^\w一-鿿-]+", "", t)
                if t:
                    fm.append(f"  - {t}")
        for k in ("url", "url_zh"):
            if keys.get(k):
                fm.append(f"{k}: {keys[k]}")
        fm.append("---")
        body = "\n".join(fm) + "\n\n" + "\n".join(lines[head_end:])
    body = re.sub(r"\\\((.+?)\\\)", r"$\1$", body)
    body = re.sub(r"\\\[(.+?)\\\]", r"$$\1$$", body, flags=re.S)
    # 台灣繁體用語與偶發簡體字清理
    for old, new in (
        ("視頻", "影片"), ("信息", "資訊"), ("拟合", "擬合"), ("队列", "佇列"),
        ("噪聲", "雜訊"), ("分辨率", "解析度"), ("數據集", "資料集"), ("數據", "資料"),
        ("窗口", "視窗"), ("潛變量", "潛在變數"), ("腦機接口", "腦機介面"),
        ("特征", "特徵"), ("質量", "品質"), ("带寬", "頻寬"), ("帶寬", "頻寬"),
        ("概率", "機率"), ("默認", "預設"), ("實時", "即時"), ("軟件", "軟體"),
        ("硬件", "硬體"), ("代碼", "程式碼"), ("緩存", "快取"), ("內存", "記憶體"),
    ):
        body = body.replace(old, new)
    body = "\n".join(ln.rstrip() for ln in body.splitlines()) + "\n"
    return body


NAS = "Arthur@10.8.22.42"
NAS_PDF_DIRS = {
    "cvpr2026": "/volume1/public/ailab_intern/PaperLibrary/CVPR2026/pdfs",
    "icml2026": "/volume1/public/ailab_intern/PaperLibrary/ICML2026/pdfs",
    "neurips2025": "/volume1/public/ailab_intern/PaperLibrary/NeurIPS2025/pdfs",
    "iclr2026": "/volume1/public/ailab_intern/PaperLibrary/ICLR2026/pdfs",
}
PW = str(Path.home() / ".nas_pw")


def nas_pdf_text(conf: str, row: dict) -> tuple[str, bytes] | None:
    """從 NAS 取我們自己爬的 PDF → (全文, pdf bytes)。找不到回 None。"""
    d = NAS_PDF_DIRS.get(conf)
    if not d:
        return None
    slug = re.sub(r"[\s_]+", "-", re.sub(r"[^\w\s-]", "", row["title"]))[:80].rstrip("-")
    fname = f"{slug}-{row['id']}.pdf"
    tmp = Path(f"/tmp/_nas_{row['id']}.pdf")
    # -O 必要:Synology 無 sftp-server,新版 scp 預設 SFTP 會靜默產生空檔
    r = subprocess.run(["sshpass", "-f", PW, "scp", "-O", "-P", "22",
                        f"{NAS}:{d}/{fname}", str(tmp)],
                       capture_output=True, timeout=120)
    if r.returncode != 0 or not tmp.exists() or tmp.stat().st_size < 10000:
        tmp.unlink(missing_ok=True)
        return None
    pdf = tmp.read_bytes()
    out = subprocess.run(["pdftotext", "-q", str(tmp), "-"],
                         capture_output=True, text=True, timeout=120)
    tmp.unlink(missing_ok=True)
    return out.stdout, pdf


_FIG_CAP = re.compile(r"^\s*(?:Figure|Fig\.)\s*(\d+)\s*[:.|]", re.I)


def _crop_figures_by_caption(pdf: bytes, base: str, max_figs: int) -> list[dict]:
    """依「Figure N:」圖說定位,把圖說正上方的繪圖區(向量圖 + 點陣圖)截成 PNG。
    ACL / OpenReview 論文的圖多半是向量圖,pdfimages 抽不到,所以改用截圖。"""
    import fitz
    try:
        doc = fitz.open(stream=pdf, filetype="pdf")
    except Exception:  # noqa: BLE001
        return []
    figs: list[dict] = []
    seen: set[str] = set()
    for page in doc:
        pw, ph = page.rect.width, page.rect.height
        blocks = [b for b in page.get_text("blocks") if b[6] == 0]
        caps = []
        for b in blocks:
            m = _FIG_CAP.match(b[4])
            if m and m.group(1) not in seen:
                caps.append((fitz.Rect(b[:4]), m.group(1), re.sub(r"\s+", " ", b[4]).strip()))
        if not caps:
            continue
        try:
            shapes = [d["rect"] for d in page.get_drawings()]
        except Exception:  # noqa: BLE001
            shapes = []
        shapes += [fitz.Rect(i["bbox"]) for i in page.get_image_info()]
        # 排除整頁背景框;零高/零寬的線段(座標軸、格線)要保留
        # 線段外擴 0.5pt:PyMuPDF 視零面積矩形為空,做聯集時會被忽略
        shapes = [fitz.Rect(r.x0 - 0.5, r.y0 - 0.5, r.x1 + 0.5, r.y1 + 0.5) for r in shapes
                  if r.get_area() < 0.9 * pw * ph and (r.width > 0 or r.height > 0)]
        prev_caps = sorted(c[0].y1 for c in caps)
        # 版面判斷:長段落的中位寬度 < 半頁 → 雙欄(ACL/CVPR);否則單欄(NeurIPS/arXiv)
        widths = sorted(b[2] - b[0] for b in blocks if len(b[4]) > 200)
        two_col = bool(widths) and widths[len(widths) // 2] < 0.55 * pw
        for crect, num, ctext in caps:
            full = not two_col or crect.width > 0.55 * pw
            x0, x1 = (0, pw) if full else ((0, pw / 2 + 5) if crect.x1 < pw / 2 + 20 else (pw / 2 - 5, pw))
            ceiling = max([y for y in prev_caps if y < crect.y0 - 1] + [0])
            labels = [fitz.Rect(b[:4]) for b in blocks
                      if re.match(r"^\s*\([a-z]\)", b[4])
                      and 0 <= crect.y0 - b[3] <= 24 and b[3] - b[1] < 36]
            cand = sorted((r for r in [*shapes, *labels] if r.x0 >= x0 - 2 and r.x1 <= x1 + 2
                           and r.y1 <= crect.y0 + 2 and r.y0 >= ceiling),
                          key=lambda r: -r.y1)
            region = None
            top = crect.y0
            for r in cand:
                if top - r.y1 > 18:  # 與目前圖區之間空白太大 → 已經離開這張圖
                    break
                region = fitz.Rect(r) if region is None else region | r
                top = min(top, r.y0)
            if region is None or region.height < 40 or region.width < 60:
                continue
            # 把大半落在圖區內的文字(軸標籤、節點文字)併進來,避免標籤被切掉
            for b in blocks:
                br = fitz.Rect(b[:4])
                if br == crect or br.y1 > crect.y0 + 1 or br.x0 < x0 - 2 or br.x1 > x1 + 2:
                    continue
                inter = fitz.Rect(br) & region
                if not inter.is_empty and inter.get_area() > 0.3 * max(br.get_area(), 1.0):
                    region |= br
            region = fitz.Rect(max(x0, region.x0 - 4), max(0, region.y0 - 4),
                               min(x1, region.x1 + 4), min(crect.y0 - 1, region.y1 + 2))
            scale = min(3.0, 1600.0 / max(region.width, 1.0))
            data = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=region,
                                   alpha=False).tobytes("png")
            if len(data) < 2000:  # 幾乎空白的截圖
                continue
            seen.add(num)
            figs.append({"fname": f"{base}_fig{len(figs)+1:02d}.png",
                         "caption": ctext[:400], "data": data, "_num": int(num), "page_no": page.number + 1})
            if len(figs) >= max_figs:
                break
        if len(figs) >= max_figs:
            break
    figs.sort(key=lambda f: f["_num"])
    for f in figs:  # 保留原圖號,不能因跳過某張圖就把 Figure 4 重新命名成 Figure 1
        num = f.pop("_num")
        f["fname"] = f"{base}_fig{num:02d}.png"
    return figs


def _figs_by_pdfimages(pdf: bytes, base: str, max_figs: int) -> list[dict]:
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "p.pdf").write_bytes(pdf)
        subprocess.run(["pdfimages", "-png", "-f", "1", "-l", "12",
                        str(Path(td) / "p.pdf"), str(Path(td) / "img")],
                       capture_output=True, timeout=120)
        figs = []
        for p in sorted(Path(td).glob("img-*.png")):
            data = p.read_bytes()
            if len(data) < 20000:
                continue
            figs.append({"fname": f"{base}_fig{len(figs)+1:02d}.png",
                         "caption": "", "data": data})
            if len(figs) >= max_figs:
                break
    return figs


def _figs_from_pdf_bytes(pdf: bytes, base: str, max_figs: int = 6, *, url: str = "") -> list[dict]:
    """PDF 抽圖:先依圖說截圖(含向量圖、附圖說),截不到才退回 pdfimages 抽點陣圖。
    圖只給 VLM 看;筆記放的是 url 加頁碼的連結。"""
    try:
        figs = _crop_figures_by_caption(pdf, base, max_figs)
    except Exception as e:  # noqa: BLE001
        print(f"  .. figs {base}: caption crop failed: {str(e)[:80]}", flush=True)
        figs = []
    for f in figs:
        f["page"] = f"{url}#page={f.pop('page_no')}" if url else ""
    if not figs:
        figs = _figs_by_pdfimages(pdf, base, max_figs)
    if not figs:
        print(f"  .. figs {base}: no figures found in PDF", flush=True)
    return figs


def main_figs_first(figs: list[dict]) -> list[dict]:
    """正文圖優先,附錄 Figure S* 排後面(穩定排序,保留原順序)。"""
    return sorted(figs, key=lambda f: 1 if re.search(r"Figure\s+S\d", f.get("caption", ""), re.I) else 0)


def insert_figs(body: str, figs: list[dict]) -> str:
    """把圖(含英文圖說)嵌到最合適的章節標題下:舊模板「關鍵圖表解讀」→ 含「實驗」的章節
    (新模板「三、實驗證明了什麼」)→ 任何「三、」;都沒有就附在文末。"""
    if not figs:
        return body
    block = "\n\n".join(
        f"![[{f['fname']}]]" + (f"\n*{f['caption']}*" if f.get("caption") else "")
        for f in figs)
    for pat in (r"^#+\s*[一二三四五六七八九十]+、[^\n]*圖表[^\n]*\n",
                r"^#+\s*[一二三四五六七八九十]+、[^\n]*實驗[^\n]*\n",
                r"^#+\s*三、[^\n]*\n"):
        m = re.search(pat, body, re.M)
        if m:
            return body[: m.end()] + "\n" + block + "\n" + body[m.end():]
    return body.rstrip() + "\n\n# 三、實驗證明了什麼？\n\n" + block + "\n"


def make_note(row: dict, venue: str, api: str, model: str,
              conf: str = "", vlm: tuple[str, str] | None = None) -> tuple[str, str] | None:
    title = row["title"]
    ax = arxiv_lookup(title)
    text = ""
    pdf_bytes = None
    if ax:
        text = fulltext(ax["arxiv_id"])
    if len(text) < 8000:
        got = nas_pdf_text(conf, row) or anthology_pdf_text(row) or openreview_pdf_text(row)  # arXiv 缺席/太短 → NAS / Anthology / OpenReview PDF
        if got:
            text, pdf_bytes = got
            if ax is None:
                ax = {"arxiv_id": "", "date": "",
                      "authors": [a.strip() for a in str(row.get("authors", "")).split(";")[:3]]}
    if len(text) < 8000:
        print(f"  !! no usable fulltext: {title[:60]}")
        return None
    chunks = [text[i:i + 18000] for i in range(0, min(len(text), 72000), 18000)]
    facts = []
    for ci, ch in enumerate(chunks):
        facts.append(chat(api, model, EXTRACT_SYS,
                          f"Paper: {title}\nChunk {ci+1}/{len(chunks)}:\n{ch}",
                          max_tokens=1800))
    if ax["arxiv_id"]:
        figs = fetch_figures(ax["arxiv_id"])
        url = f"https://arxiv.org/abs/{ax['arxiv_id']}"
    else:
        base = f"{conf}_{row['id']}"
        figs = _figs_from_pdf_bytes(pdf_bytes, base, url=pdf_link(row)) if pdf_bytes else []
        url = row.get("openreview") or (f"https://aclanthology.org/{row['id']}"
               if ANTHOLOGY_ID.match(str(row["id"])) else row.get("virtualsite") or "")
    fig_block = ""
    if figs:
        if vlm:
            describe_figures(vlm[0], vlm[1], figs, title)
        fig_block = ("\n\n=== 可用圖檔(以 ![[檔名]] 嵌入;「圖片內容」是 VLM 實際"
                     "看圖的摘要,解讀關鍵數字時以此為準) ===\n") + "\n".join(
            f"- {f['fname']}: {f['caption'] or '(no caption)'}"
            + (f"\n  圖片內容: {f['vision']}" if f.get("vision") else "")
            for f in figs)
    authors = ", ".join(ax["authors"][:2]) + (" et al." if len(ax["authors"]) > 2 else "")
    meta = (f"標題: {title}\n會議: {venue}({row['type']})\n作者: {authors}\n"
            f"連結: {url}\n日期: {ax['date'] or '2026'}\n"
            f"官方主題: {row.get('topic_top','')}->{row.get('topic_sub','')}\n\n"
            "=== 抽取素材(依原文順序) ===\n" + "\n\n---\n\n".join(facts) + fig_block)
    note = chat(api, model, COMPOSE_SYS.format(folders="\n".join(f"- {f}" for f in FOLDERS)),
                meta, max_tokens=7000)
    m = re.match(r"\s*FOLDER:\s*(.+?)\s*\n", note)
    folder = next((f for f in FOLDERS if m and f in m.group(1)), "07_模型研究")
    body = note[m.end():].strip() if m else note
    # 只保留真的被引用的圖檔;body 裡指向不存在檔案的引用一律刪除(防幻覺)
    used = [f for f in figs if f["fname"] in body]
    body = strip_phantom_embeds(body, {f["fname"] for f in used})
    # 兜底:模型嵌圖少於 min(3, 可用數) 時,優先挑正文主圖補進「三、實驗證明了什麼」
    want = min(len(figs), 3)
    if len(used) < want:
        seen = {u["fname"] for u in used}
        cands = [f for f in figs if f["fname"] not in seen and official.link(f)]
        extra = main_figs_first(cands)[: want - len(used)]
        body = insert_figs(body, extra)
        used += extra
    body = fix_note_format(body, orig_title=title)
    # 自動產出「一圖看懂」科普總覽圖卡並嵌在最上方標題區下
    if WITH_CARD:
        try:
            from pipelines.notes import paper_card
            base_id = (f"arxiv_{ax['arxiv_id'].split('v')[0].replace('.', '_')}"
                       if ax["arxiv_id"] else f"{conf}_{row['id']}")
            card_png = paper_card.generate_overview_card(
                body, title=title, venue=f"{venue} · {row['type']}",
                chat_api=api, chat_model=model, gcc_url=GCC_URL,
                reasoning_effort=REASONING_EFFORT or "off",
            )
            if card_png:
                card_fname = f"{base_id}_overview.png"
                used.insert(0, {"fname": card_fname, "caption": "一圖看懂本篇論文", "data": card_png, "card": True})
                embed = f"\n\n![[{card_fname}]]\n*一圖看懂 {title.split(':')[0]}（科普總覽圖卡）*\n"
                mh = re.search(r"^##\s+[^\n]+\n", body, re.M)
                if mh:
                    body = body[: mh.end()] + embed + body[mh.end():]
                else:
                    body = embed.lstrip() + "\n" + body
        except Exception as e:  # noqa: BLE001
            print(f"  .. card embed skip: {str(e)[:80]}")
    # 單篇筆記完成後即時執行跨文獻知識融合（寫入 MongoDB paper_edges 並附加融合區塊）
    if WITH_FUSION and conf:
        try:
            from pipelines.notes import paper_notes_v2 as _v2
            f_md, n_kept, n_acc = _v2.fuse_note_for_paper(
                f"{conf}:{row['id']}", text, api=api, model=model, k_final=FUSION_K, chat_fn=chat)
            if f_md:
                body = body.rstrip() + "\n\n" + f_md + "\n"
            print(f"  .. fusion {conf}:{row['id']}: {n_kept} kept ({n_acc} accepted)", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"  .. fusion skip {conf}:{row['id']}: {str(e)[:120]}", flush=True)
    try:
        from scripts.backfill_code_urls import extract_github_url, inject_frontmatter_code_url
        code_url = extract_github_url(row.get("code_url") or row.get("abstract")) or extract_github_url(text[:12000])
        if code_url:
            updated_body = inject_frontmatter_code_url(body, code_url)
            if updated_body is not None:
                body = updated_body
    except Exception:  # noqa: BLE001
        pass
    return folder, body, used


def _resolve_model(api: str, want: str) -> str:
    """各端點 model id 可能不同(openai/gpt-oss-20b vs gpt-oss-20b)→ 查 /models 對尾綴。"""
    if cloud_llm.split(want):
        return want
    try:
        with urlopen(Request(f"{api}/models"), timeout=10) as r:
            ids = [m["id"] for m in json.load(r).get("data", [])]
        if ":" not in want and any(i.split(":", 1)[0] in ("lmstudio", "llamacpp", "ollama", "vllm")
                                   and i.split(":", 1)[1] == want for i in ids):
            return want  # GCC 接受只給模型名稱,由它決定主機/runtime/GPU;不要自己補 runtime 前綴
        tail = want.split("/")[-1].split(":")[-1]
        return next((i for i in ids if i == want), None) or \
               next((i for i in ids if i.split("/")[-1].split(":")[-1] == tail), want)
    except Exception:  # noqa: BLE001
        return want


def note_slug(title: str) -> str:
    return re.sub(r"[\s_]+", "-", re.sub(r"[^\w\s-]", "", title))[:80].rstrip("-")


def _write_note(row: dict, res, conf: str = "") -> str:
    folder, body, figs = res
    n_figs = len(figs)
    body, figs = official.prepare(body, figs)
    slug = note_slug(row["title"]) or "paper"
    dest = NOTES_ROOT / folder / f"{slug}.md"
    paper = f"{conf}:{row['id']}"
    digest = sha256(paper.encode()).hexdigest()
    marker = f"<!-- paper-atlas-id: {digest} -->"
    # Preserve existing notes when a different paper has the same title.
    if dest.exists() and marker not in dest.read_text(encoding="utf-8"):
        dest = dest.with_name(f"{slug}-{digest[:12]}.md")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if figs:
        figdir = dest.parent / "figs"
        figdir.mkdir(exist_ok=True)
        for fig in figs:
            (figdir / fig["fname"]).write_bytes(fig["data"])
    pending = dest.with_suffix(".tmp")
    pending.write_text(f"{body.rstrip()}\n\n{marker}\n", encoding="utf-8")
    pending.replace(dest)
    if conf:
        from rag import db
        from scripts.backfill_code_urls import extract_github_url

        rel = str(dest.relative_to(NOTES_ROOT.parent))
        upd = {"note_path": rel}
        code_url = extract_github_url(row.get("code_url") or row.get("abstract")) or extract_github_url(body[:4000])
        if code_url:
            upd["code_url"] = code_url
        result = db.get_db().papers.update_one({"_id": paper}, {"$set": upd})
        if not result.matched_count:
            raise note_progress.NoteTrackingError(f"找不到 {paper}，無法登記筆記 {rel}。")
    return f"{folder}/{dest.name} (figs={n_figs})"


def _is_new_format_note(note_path: str) -> bool:
    p = (NOTES_ROOT.parent / note_path) if not note_path.startswith("vault:") else None
    if p is None or not p.exists():
        return False
    try:
        return "## 30 秒看懂這篇論文" in p.read_text(encoding="utf-8", errors="ignore")[:2500]
    except OSError:
        return False


def registered_note_ids(keys: set[str], *, require_new_format: bool = False) -> set[str]:
    from backend.app.store import note_exists
    from rag import db

    if not keys:
        return set()
    return {
        record["_id"]
        for record in db.get_db().papers.find(
            {"_id": {"$in": list(keys)}, "note_path": {"$exists": True, "$nin": [None, ""]}},
            {"note_path": 1},
        )
        if note_exists(record["note_path"])
        and (not require_new_format or _is_new_format_note(record["note_path"]))
    }


def pending_note_jobs(jobs, *, require_new_format: bool = False):
    indexed_jobs = {}
    for conf, venue, row in jobs:
        indexed_jobs.setdefault(f"{conf}:{row['id']}", (conf, venue, row))
    linked = registered_note_ids(set(indexed_jobs), require_new_format=require_new_format)
    return [job for key, job in indexed_jobs.items() if key not in linked]


def library_note_jobs(records: list[dict]) -> list[tuple[str, str, dict]]:
    jobs = []
    for record in records:
        conf = record["conf"]
        url = record.get("url") or ""
        topic_top, _, topic_sub = (record.get("topic") or "").partition("->")
        row = {
            "id": str(record["id"]), "title": record["title"],
            "type": record.get("type") or "", "authors": record.get("authors") or "",
            "pdf_url": record.get("pdf_url") or "",
            "openreview": url if "/forum?" in url else "",
            "virtualsite": url, "topic_top": topic_top, "topic_sub": topic_sub,
        }
        jobs.append((conf, record.get("venue") or conf, row))
    return jobs


def csv_note_jobs(picks_file: Path, limit: int) -> list[tuple[str, str, dict]]:
    with picks_file.open(encoding="utf-8-sig", newline="") as file:
        picks = list(csv.DictReader(file))
    if limit:
        picks = picks[:limit]
    meta_cache: dict[str, dict[str, dict]] = {}
    jobs = []
    for pick in picks:
        conf, pid = pick["conf"], str(pick["id"])
        venue, csv_path = CONF_META[conf]
        if conf not in meta_cache:
            with csv_path.open(encoding="utf-8-sig", newline="") as file:
                meta_cache[conf] = {str(row["id"]): row for row in csv.DictReader(file)}
        row = meta_cache[conf].get(pid)
        if row:
            jobs.append((conf, venue, row))
        else:
            print(f"  !! id {pid} not in {conf} csv")
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser()
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--picks", type=Path, default=ROOT / "note_picks.csv")
    source.add_argument("--batch-papers", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--api", default="http://10.8.22.92:1234/v1")
    ap.add_argument("--apis", default="",
                    help="逗號分隔多端點並行(如 .92,.76 兩台);空=單端點 --api")
    ap.add_argument("--workers", type=int, default=2, help="每端點並行數")
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    ap.add_argument("--vlm-api", default="http://10.8.22.76:1234/v1",
                    help="VLM 看圖端點;--vlm-model 留空則停用看圖")
    ap.add_argument("--vlm-model", default="qwen3.5-4b")
    ap.add_argument("--reason-pad", type=int, default=0,
                    help="推理模型每次呼叫額外的 max_tokens(qwen3.x 建議 4000)")
    ap.add_argument("--reasoning-effort", default="",
                    help="off/none/low/... ;qwen3.x 關閉推理")
    ap.add_argument("--card", action=argparse.BooleanOptionalAction, default=False,
                    help="另外生成「一圖看懂」科普總覽圖卡(會在筆記資料夾存一張圖檔)")
    ap.add_argument("--no-fusion", action="store_true",
                    help="停用單篇筆記完成後的即時跨文獻知識融合")
    ap.add_argument("--fusion-k", type=int, default=8,
                    help="知識融合每篇召回並判定的相關論文上限（預設 8）")
    ap.add_argument("--batch-size", type=int, default=0,
                    help="每波批次大小與總並行數（>0 時覆蓋預設 workers*apis 與 wave）")
    ap.add_argument("--rewrite-old-format", action="store_true",
                    help="重寫尚未採用新版「## 30 秒看懂這篇論文」格式的既有筆記（可中斷續跑）")
    ap.add_argument("--batch-control", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--gcc-url", default="http://127.0.0.1:8088",
                    help="GCC 服務位址（用於 ComfyUI 生成總覽插圖）")
    args = ap.parse_args()
    global REASON_PAD, REASONING_EFFORT, WITH_CARD, WITH_FUSION, FUSION_K, GCC_URL
    REASON_PAD = args.reason_pad
    REASONING_EFFORT = args.reasoning_effort
    WITH_CARD = args.card
    WITH_FUSION = not args.no_fusion
    FUSION_K = args.fusion_k
    GCC_URL = args.gcc_url
    vlm = (args.vlm_api, args.vlm_model) if args.vlm_model else None
    apis = [a.strip() for a in args.apis.split(",") if a.strip()] or [args.api]
    model_by_api = {a: _resolve_model(a, args.model) for a in apis}
    print("endpoints:", model_by_api, flush=True)
    if WITH_FUSION:
        try:
            from pipelines.notes import paper_notes_v2 as _v2
            _v2.Corpus.get()
        except Exception as e:  # noqa: BLE001
            print(f"  !! fusion corpus init failed ({e}); disabling fusion", flush=True)
            WITH_FUSION = False

    if args.batch_papers:
        jobs = library_note_jobs(json.loads(args.batch_papers.read_text(encoding="utf-8")))
    else:
        jobs = csv_note_jobs(args.picks, args.limit)

    jobs = pending_note_jobs(jobs, require_new_format=args.rewrite_old_format)

    if args.batch_size > 0:
        max_workers = args.batch_size
        wave = args.batch_size
    else:
        max_workers = args.workers * len(apis)
        wave = max_workers * 4  # 分波提交:整波全滅→熔斷探測,不燒名單
    print(f"{len(jobs)} papers, {len(apis)} endpoints, max_workers={max_workers}, "
          f"batch/wave={wave}, fusion={'ON' if WITH_FUSION else 'OFF'}", flush=True)
    return run_batch(jobs, apis, model_by_api, vlm, max_workers, wave, args.batch_control)


def run_batch(jobs, apis, model_by_api, vlm, max_workers, wave, control_file=None) -> int:
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    from pipelines.notes.note_progress import BATCH_PROGRESS_PREFIX, MAX_BATCH_SIZE

    done = failed = next_index = fail_streak = 0
    t0 = time.time()
    pending = {}
    last_progress = None
    stopped = False
    # Managed batches resize the number of submitted papers, including when a
    # smaller limit leaves more papers in flight than the new target.
    with ThreadPoolExecutor(max_workers=MAX_BATCH_SIZE if control_file else max_workers) as ex:
        retry_at = None
        while pending or next_index < len(jobs):
            control = json.loads(control_file.read_text()) if control_file else {}
            size = control.get("size", max_workers)
            paused = control.get("paused", False)
            stopped = control.get("stopped", False)
            if stopped and not pending:
                break

            if retry_at is not None and time.monotonic() >= retry_at and not (paused or stopped):
                try:
                    get("https://arxiv.org/", timeout=15)
                except Exception:  # noqa: BLE001
                    print("  仍不通...", flush=True)
                    retry_at = time.monotonic() + 120
                else:
                    print("  網路恢復,續跑", flush=True)
                    retry_at = None
                    fail_streak = 0

            if not (paused or stopped) and retry_at is None:
                while len(pending) < size and next_index < len(jobs):
                    conf, venue, row = jobs[next_index]
                    api = apis[next_index % len(apis)]
                    next_index += 1
                    pending[ex.submit(make_note, row, venue, api, model_by_api[api],
                                      conf=conf, vlm=vlm)] = (conf, row)

            if control_file:
                progress = {
                    "total": len(jobs), "completed": done, "failed": failed, "running": len(pending),
                    "waiting_for_network": retry_at is not None,
                }
                if progress != last_progress:
                    print(BATCH_PROGRESS_PREFIX + json.dumps(progress), flush=True)
                    last_progress = progress
            if not pending:
                time.sleep(1 if control_file else max(0, retry_at - time.monotonic()))
                continue

            finished, _ = wait(pending, timeout=1 if control_file else None, return_when=FIRST_COMPLETED)
            for fut in finished:
                conf, row = pending.pop(fut)
                generated = False
                try:
                    res = fut.result()
                    if res is None:
                        failed += 1
                        fail_streak += 1
                        continue
                    generated = True
                    msg = _write_note(row, res, conf=conf)
                except Exception as e:  # noqa: BLE001
                    import traceback
                    tb = traceback.extract_tb(e.__traceback__)
                    where = " < ".join(f"{f.name}:{f.lineno}" for f in tb[-3:][::-1])
                    print(f"  !! ERROR {row['title'][:40]}: {str(e)[:120]} @ {where}"
                          + (f" url={e.url}" if hasattr(e, "url") else ""), flush=True)
                    failed += 1
                    fail_streak = 0 if generated else fail_streak + 1
                    continue
                fail_streak = 0
                done += 1
                rate = done / max(time.time() - t0, 1) * 60
                print(f"  -> {msg} | {done}/{len(jobs)} ({rate:.0f}/min)", flush=True)
            if fail_streak >= (size if control_file else wave) and retry_at is None and next_index < len(jobs):
                print("  !! 連續整批全滅,疑似斷網 → 每 120s 探測直到恢復", flush=True)
                retry_at = time.monotonic() + 120

    if control_file:
        final_progress = {"total": len(jobs), "completed": done, "failed": failed,
                          "running": 0, "waiting_for_network": False}
        print(BATCH_PROGRESS_PREFIX + json.dumps(final_progress), flush=True)
    print(f"done: {done}/{len(jobs)} notes")
    if stopped:
        return note_progress.CANCEL_EXIT
    if failed:
        return note_progress.BATCH_PARTIAL_EXIT if done else note_progress.BATCH_FAILED_EXIT
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
