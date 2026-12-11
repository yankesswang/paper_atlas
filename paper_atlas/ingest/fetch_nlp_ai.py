"""AAAI / ACL / EMNLP fetcher — 產出與 venue_pipeline 相容的 raw/orals-posters.json。

這三會的來源格式與 icml.cc virtual site 完全不同:
  - ACL / EMNLP : ACL Anthology 的 per-collection XML(GitHub raw),
                  一檔含所有 volume,附完整 abstract 與 PDF url。
  - AAAI        : ojs.aaai.org(OJS),archive → issue → article 三層爬,
                  逐篇抓 citation_* meta 與 HTML abstract(threaded + resume)。

輸出:每會寫 <root>/raw/orals-posters.json,record 形狀對齊 venue_pipeline
      的 load_main / step_build 需求(id / name / authors / abstract / topic /
      event_type / eventmedia)。之後直接:
        python -m paper_atlas.ingest.venue_pipeline --conf <name> --step build
      (可選 --step classify 用本地 LLM 補 topic)

用法:
  python -m paper_atlas.ingest.fetch_nlp_ai --conf acl2025
  python -m paper_atlas.ingest.fetch_nlp_ai --conf emnlp2025 --workers 8
  python -m paper_atlas.ingest.fetch_nlp_ai --conf aaai2025 --workers 8      # OJS 較慢,建議 8
"""
from __future__ import annotations

import argparse
import gzip
import html as htmllib
import json
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")

# ACL Anthology collection XML(GitHub raw,master 分支永遠是最新 ingest)
ANTH_XML = ("https://raw.githubusercontent.com/acl-org/acl-anthology/"
            "master/data/xml/{year}.{venue}.xml")

CONFS = {
    "acl2025":   {"kind": "anthology", "venue": "acl",   "year": 2025,
                  "root": Path.home() / "Documents/ACL2025"},
    "acl2026":   {"kind": "anthology", "venue": "acl",   "year": 2026,
                  "root": Path.home() / "Documents/ACL2026"},
    "emnlp2025": {"kind": "anthology", "venue": "emnlp", "year": 2025,
                  "root": Path.home() / "Documents/EMNLP2025"},
    "emnlp2026": {"kind": "anthology", "venue": "emnlp", "year": 2026,
                  "root": Path.home() / "Documents/EMNLP2026"},
    # AAAI vol 39 = 2025,vol 40 = 2026(OJS 主刊,不含 workshop)
    "aaai2025":  {"kind": "aaai", "volume": 39, "year": 2025,
                  "root": Path.home() / "Documents/AAAI2025"},
    "aaai2026":  {"kind": "aaai", "volume": 40, "year": 2026,
                  "root": Path.home() / "Documents/AAAI2026"},
}

# Web 介面新增的會議(venues.json)
from paper_atlas.ingest import venue_registry  # noqa: E402
venue_registry.merge(CONFS, venue_registry.fetch_confs())

_TAG_RE = re.compile(r"<[^>]+>")


def get(url: str, timeout: int = 40, retries: int = 3, binary: bool = False):
    last = None
    for i in range(retries):
        try:
            req = Request(url, headers={"User-Agent": UA,
                                        "Accept-Encoding": "gzip"})
            with urlopen(req, timeout=timeout) as r:
                raw = r.read()
                if r.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                return raw if binary else raw.decode("utf-8", "replace")
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"{url}: {last}")


def clean(fragment: str) -> str:
    return htmllib.unescape(_TAG_RE.sub(" ", fragment)).strip()


def write_main(cfg, records: list[dict]) -> None:
    out = cfg["root"] / "raw/orals-posters.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"results": records}, ensure_ascii=False, indent=1))
    print(f"wrote {len(records)} records -> {out}")


# ---------------------------------------------------------------- ACL Anthology
def _node_text(el: ET.Element) -> str:
    """<title>/<abstract> 含 <fixed-case> 等 inline tag,取全部 text。"""
    return clean("".join(el.itertext()))


def fetch_anthology(cfg) -> list[dict]:
    url = ANTH_XML.format(year=cfg["year"], venue=cfg["venue"])
    print(f"fetching {url}")
    try:
        xml = get(url, timeout=60)
    except RuntimeError as e:
        print(f"  !! {e}\n  該屆可能尚未 ingest,跳過。")
        return []
    root = ET.fromstring(xml)
    coll_id = root.get("id", f"{cfg['year']}.{cfg['venue']}")
    records: list[dict] = []
    for vol in root.findall("volume"):
        vid = vol.get("id", "")                       # long / short / findings / demo ...
        vtype = vol.get("type", "")                   # proceedings / workshop
        for p in vol.findall("paper"):
            pid = p.get("id", "")
            title_el = p.find("title")
            title = _node_text(title_el) if title_el is not None else ""
            if not title:
                continue
            abstract_el = p.find("abstract")
            abstract = _node_text(abstract_el) if abstract_el is not None else ""
            authors = []
            for a in p.findall("author"):
                first = a.findtext("first") or ""
                last = a.findtext("last") or ""
                full = (first + " " + last).strip()
                if full:
                    authors.append({"fullname": full})
            anth_id = f"{coll_id}-{vid}.{pid}"        # e.g. 2025.acl-long.1
            url_el = p.find("url")
            anth_url = (f"https://aclanthology.org/{clean(''.join(url_el.itertext()))}"
                        if url_el is not None else f"https://aclanthology.org/{anth_id}")
            pdf = anth_url.rstrip("/") + ".pdf"
            records.append({
                "id": anth_id,
                "name": title,
                "authors": authors,
                "abstract": abstract,
                "topic": "",                          # Anthology 無 topic → 留給 classify
                "event_type": vid,                    # 用 track 當「形式」欄
                "session": vtype,
                "eventmedia": [{"uri": anth_url}],
                "pdf_url": pdf,
            })
    print(f"  {coll_id}: {len(records)} papers, "
          f"{sum(1 for r in records if r['abstract'])} with abstract")
    return records


# ------------------------------------------------------------------------ AAAI
_AAAI_BASE = "https://ojs.aaai.org/index.php/AAAI"


def _aaai_issue_ids(volume: int) -> list[str]:
    """掃 archive 分頁,回傳指定 volume 的 issue id(依 No. 排序)。"""
    ids: dict[str, int] = {}
    page = 1
    while page <= 12:
        url = f"{_AAAI_BASE}/issue/archive" + (f"/{page}" if page > 1 else "")
        h = get(url)
        blocks = re.split(r"(?=issue/view/\d+)", h)
        hit_any = False
        for b in blocks:
            m = re.match(r"issue/view/(\d+)", b)
            if not m:
                continue
            t = re.search(rf"Vol\.\s*{volume}\s*No\.\s*(\d+)", b)
            if t:
                ids[m.group(1)] = int(t.group(1))
                hit_any = True
        # 已經翻過該 volume(頁面出現更舊 volume)就停
        if ids and not hit_any:
            break
        if "issue/archive" not in h or f"/archive/{page + 1}" not in h and page > 1 and not hit_any:
            pass
        page += 1
        if not re.search(r"issue/view/\d+", h):
            break
    return [i for i, _ in sorted(ids.items(), key=lambda kv: kv[1])]


def _aaai_article_links(issue_id: str) -> list[str]:
    h = get(f"{_AAAI_BASE}/issue/view/{issue_id}")
    links = re.findall(r'href="(https://ojs\.aaai\.org/index\.php/AAAI/article/view/\d+)"', h)
    return sorted(set(links), key=lambda u: int(u.rsplit("/", 1)[-1]))


def _meta_all(page: str, tag: str) -> list[str]:
    return [htmllib.unescape(m) for m in
            re.findall(rf'name="{tag}"\s+content="([^"]*)"', page)]


def _aaai_parse_article(url: str) -> dict:
    h = get(url)
    aid = url.rsplit("/", 1)[-1]
    title = (_meta_all(h, "citation_title") or [""])[0]
    authors = [{"fullname": a} for a in _meta_all(h, "citation_author")]
    pdf = (_meta_all(h, "citation_pdf_url") or [""])[0]
    # abstract 在頁面 body(citation_abstract meta 常為空)
    m = re.search(r'class="item abstract">(.*?)</section>', h, re.S) \
        or re.search(r'<meta name="DC\.Description" content="([^"]*)"', h)
    abstract = ""
    if m:
        frag = m.group(1)
        frag = re.sub(r"<h2[^>]*>.*?</h2>", "", frag, flags=re.S)  # 去掉 "Abstract" 標題
        abstract = clean(frag)
    return {
        "id": f"aaai-{aid}",
        "name": title,
        "authors": authors,
        "abstract": abstract,
        "topic": "",
        "event_type": "poster",
        "session": "",
        "eventmedia": [{"uri": url}],
        "pdf_url": pdf,
    }


def fetch_aaai(cfg, workers: int) -> list[dict]:
    cache = cfg["root"] / "raw/aaai_articles.jsonl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if cache.exists():
        for line in cache.open():
            try:
                r = json.loads(line)
                if r.get("name"):
                    done[r["id"]] = r
            except json.JSONDecodeError:
                pass
    print(f"AAAI vol {cfg['volume']}: {len(done)} cached")

    issues = _aaai_issue_ids(cfg["volume"])
    print(f"  {len(issues)} issues: {issues[:5]}{'...' if len(issues) > 5 else ''}")
    art_urls: list[str] = []
    for iid in issues:
        try:
            art_urls += _aaai_article_links(iid)
        except Exception as e:  # noqa: BLE001
            print(f"  issue {iid} failed: {e}")
    art_urls = sorted(set(art_urls), key=lambda u: int(u.rsplit("/", 1)[-1]))
    todo = [u for u in art_urls if f"aaai-{u.rsplit('/', 1)[-1]}" not in done]
    print(f"  {len(art_urls)} articles total, {len(todo)} to fetch")

    t0 = time.time()
    with cache.open("a") as fh, ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_aaai_parse_article, u): u for u in todo}
        n = 0
        for fut in as_completed(futs):
            n += 1
            try:
                rec = fut.result()
            except Exception as e:  # noqa: BLE001
                rec = {"id": f"aaai-{futs[fut].rsplit('/', 1)[-1]}",
                       "name": "", "error": str(e)[:150]}
            if rec.get("name"):
                done[rec["id"]] = rec
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if n % 100 == 0 or n == len(todo):
                rate = n / max(time.time() - t0, 1)
                eta = (len(todo) - n) / max(rate, 0.01) / 60
                print(f"  {n}/{len(todo)} ({rate:.1f}/s ETA {eta:.0f}m)", flush=True)
    return list(done.values())


# ------------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", required=True, choices=sorted(CONFS))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cfg = CONFS[args.conf]
    if cfg["kind"] == "anthology":
        recs = fetch_anthology(cfg)
    else:
        recs = fetch_aaai(cfg, args.workers)
    if recs:
        write_main(cfg, recs)
        print("\n下一步:")
        print(f"  python -m paper_atlas.ingest.venue_pipeline --conf {args.conf} --step build")
        print(f"  (可選) python -m paper_atlas.ingest.venue_pipeline --conf {args.conf} --step classify")
    else:
        print("no records — 未輸出。")
