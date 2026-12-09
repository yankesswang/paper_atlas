"""會議管理：列出 / 預覽來源 / 新增並匯入 / 續跑 / 取消。"""
from __future__ import annotations

import json
import re
from collections import Counter
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from fastapi import APIRouter, Depends, HTTPException, Request as FRequest
from pydantic import BaseModel, Field

from ..config import settings
from ..deps import get_store, library_owner
from ..jobs import UA, JobRunner, public, venue_registry
from ..paper_import import CONF as PAPER_IMPORT_CONF
from ..store import Store

router = APIRouter(prefix="/api", tags=["venues"])

Kind = Literal["virtual", "anthology", "aaai"]


def runner(request: FRequest) -> JobRunner:
    return request.app.state.jobs


def _pipeline_modules():
    # 延遲載入：這兩個是 repo 根目錄的管線腳本(jobs.py 已把 repo 加進 sys.path)
    import fetch_nlp_ai
    import venue_pipeline
    return venue_pipeline, fetch_nlp_ai


def _label_of(key: str) -> str:
    m = re.match(r"^([a-z]+)(\d{4})$", key)
    if not m:
        return key.upper()
    name = "NeurIPS" if m[1] == "neurips" else m[1].upper()
    return f"{name} {m[2]}"


# ── 列表 ──
@router.get("/venues")
def list_venues(store: Store = Depends(get_store), jobs: JobRunner = Depends(runner)) -> dict:
    reg = venue_registry.load()
    latest = jobs.latest_by_venue()
    agg: dict[str, dict] = {}
    for m in store.meta:
        if m["conf"] == PAPER_IMPORT_CONF:
            continue
        a = agg.setdefault(m["conf"], {"label": m["venue"], "papers": 0, "llm": 0, "noted": 0})
        a["papers"] += 1
        a["llm"] += m.get("llm_related") == "yes"
        a["noted"] += bool(m.get("note_path"))

    def row(key: str, entry: dict | None, a: dict | None) -> dict:
        job = latest.get(key)
        if job and job["status"] in ("queued", "running"):
            status = "importing"
        elif a:
            status = "ready"
        elif job:
            status = job["status"]  # failed / cancelled / done(尚未上線，少見）
        else:
            status = "pending"
        return {
            "key": key, "label": (entry or {}).get("label") or (a or {}).get("label") or _label_of(key),
            "managed": entry is not None, "status": status,
            "kind": (entry or {}).get("kind"), "year": (entry or {}).get("year"),
            "source": _source_text(entry) if entry else "",
            "root": (entry or {}).get("root", ""),
            "papers": (a or {}).get("papers", 0), "llm": (a or {}).get("llm", 0),
            "noted": (a or {}).get("noted", 0),
            "job": public(job),
        }

    venues = [row(k, reg.get(k), a) for k, a in agg.items()]
    venues += [row(k, e, None) for k, e in reg.items() if k not in agg]

    vp, fn = _pipeline_modules()
    presets = []
    for k, cfg in fn.CONFS.items():
        if k in agg or k in reg:
            continue
        presets.append({"key": k, "label": _label_of(k), "kind": cfg["kind"], "year": cfg["year"],
                        "venue": cfg.get("venue", ""), "volume": cfg.get("volume"),
                        "taxonomy": "aaai" if cfg["kind"] == "aaai" else "nlp"})
    taxonomies = {
        "cv": vp.CONFS["cvpr2026"].get("taxonomy", []),
        "nlp": list(vp._NLP_TAX),
        "aaai": list(vp._AAAI_TAX),
    }
    active = jobs.active()
    return {"venues": venues, "presets": presets, "taxonomies": taxonomies,
            "active": public(active) if active and not active.get("paper") and active.get("kind") != "paper_import" else None,
            "data_dir": settings.PIPELINE_DATA_DIR}


def _source_text(e: dict) -> str:
    if e["kind"] == "virtual":
        return venue_registry.virtual_json_url(e)
    if e["kind"] == "anthology":
        return f"ACL Anthology {e['year']}.{e['venue']}"
    return f"AAAI OJS 第 {e['volume']} 卷"


# ── 來源預覽 ──
class ProbeIn(BaseModel):
    kind: Kind
    year: int = Field(ge=1990, le=2100)
    site: str = ""
    slug: str = ""
    venue: str = ""
    volume: int | None = None


def _get(url: str, timeout: int = 60) -> bytes:
    with urlopen(Request(url, headers={"User-Agent": UA}), timeout=timeout) as r:
        return r.read()


@router.post("/venues/probe")
def probe(body: ProbeIn) -> dict:
    """在匯入前確認來源存在，回傳篇數與樣本，讓使用者知道會匯入什麼。"""
    try:
        if body.kind == "virtual":
            if not body.site or not body.slug:
                raise HTTPException(422, "請填寫網站與代號")
            url = venue_registry.virtual_json_url(body.model_dump())
            items = json.loads(_get(url)).get("results", [])
            if not items:
                return {"ok": False, "url": url, "error": "來源存在，但論文清單是空的。"}
            vp, _ = _pipeline_modules()
            types = Counter(vp.label_of(x) for x in items)
            return {
                "ok": True, "url": url, "count": len(items),
                "with_topic": sum(1 for x in items if (x.get("topic") or "").strip()),
                "with_abstract": sum(1 for x in items if (x.get("abstract") or "").strip()),
                "types": dict(types.most_common(6)),
                "samples": [str(x.get("name") or "") for x in items[:3]],
            }
        if body.kind == "anthology":
            if not body.venue:
                raise HTTPException(422, "請填寫 Anthology 代號")
            _, fn = _pipeline_modules()
            url = fn.ANTH_XML.format(year=body.year, venue=body.venue.lower())
            xml = _get(url).decode("utf-8", "replace")
            titles = [re.sub(r"<[^>]+>", "", t).strip()
                      for t in re.findall(r"<title>(.*?)</title>", xml, re.S)]
            n = len(re.findall(r"<paper\b", xml))
            if not n:
                return {"ok": False, "url": url, "error": "找到 XML，但沒有論文。"}
            return {"ok": True, "url": url, "count": n, "with_topic": 0, "with_abstract": None,
                    "types": {}, "volumes": len(re.findall(r"<volume\b", xml)),
                    "samples": [t for t in titles if t][1:4]}
        # aaai
        if not body.volume:
            raise HTTPException(422, "請填寫卷號")
        _, fn = _pipeline_modules()
        page = _get(f"{fn._AAAI_BASE}/issue/archive").decode("utf-8", "replace")
        if "not a bot" in page.lower() or "within.website" in page:
            return {"ok": False, "url": fn._AAAI_BASE,
                    "error": "AAAI 網站目前啟用反爬蟲驗證，現有抓取器無法存取，暫時無法匯入。"}
        issues = fn._aaai_issue_ids(int(body.volume))
        if not issues:
            return {"ok": False, "url": fn._AAAI_BASE, "error": f"OJS 找不到第 {body.volume} 卷。"}
        return {"ok": True, "url": f"{fn._AAAI_BASE}/issue/view/{issues[0]}", "count": None,
                "issues": len(issues), "with_topic": 0, "with_abstract": None, "types": {},
                "samples": []}
    except HTTPError as e:
        return {"ok": False, "error": f"找不到這個來源(HTTP {e.code})。請確認網站、代號與年份。"}
    except (URLError, TimeoutError) as e:
        return {"ok": False, "error": f"連線失敗：{getattr(e, 'reason', e)}"}
    except json.JSONDecodeError:
        return {"ok": False, "error": "來源回應不是 JSON，這個網站可能不是 icml.cc 系虛擬會議站。"}


# ── 新增 / 匯入 ──
class VenueIn(BaseModel):
    key: str = Field(pattern=r"^[a-z][a-z0-9_]{1,31}$")
    label: str = Field(min_length=1, max_length=40)
    kind: Kind
    year: int = Field(ge=1990, le=2100)
    site: str = ""
    slug: str = ""
    venue: str = ""
    volume: int | None = None
    root: str = ""
    taxonomy: list[str] = []
    start: bool = True


def _start(jobs: JobRunner, key: str, entry: dict, resume: bool = True) -> dict:
    try:
        return public(jobs.start(key, entry, resume=resume))
    except RuntimeError as e:
        raise HTTPException(409, str(e)) from None


@router.post("/venues")
def create_venue(body: VenueIn, store: Store = Depends(get_store),
                 jobs: JobRunner = Depends(runner)) -> dict:
    if body.start and jobs.active():
        raise HTTPException(409, "已有背景工作正在執行，請等它完成後再匯入。")
    reg = venue_registry.load()
    if body.key in reg or any(m["conf"] == body.key for m in store.meta):
        raise HTTPException(409, f"代號「{body.key}」已經存在，請換一個。")
    if body.kind == "virtual" and not (body.site and body.slug):
        raise HTTPException(422, "虛擬會議網站需要網站與代號")
    if body.kind == "anthology" and not body.venue:
        raise HTTPException(422, "ACL Anthology 需要 venue 代號")
    if body.kind == "aaai" and not body.volume:
        raise HTTPException(422, "AAAI 需要卷號")
    data_dir = settings.PIPELINE_DATA_DIR.rstrip("/")
    entry = {
        "label": body.label.strip(), "kind": body.kind, "year": body.year,
        "site": body.site.strip().rstrip("/"), "slug": body.slug.strip().lower(),
        "venue": body.venue.strip().lower(), "volume": body.volume,
        "root": body.root.strip() or f"{data_dir}/{re.sub(r'[^A-Za-z0-9]', '', body.label)}",
        "taxonomy": [t.strip() for t in body.taxonomy if t.strip()],
    }
    reg[body.key] = entry
    venue_registry.save(reg)
    job = _start(jobs, body.key, entry, resume=False) if body.start else None
    return {"key": body.key, "entry": entry, "job": job}


@router.post("/venues/{key}/import")
def resume_import(key: str, jobs: JobRunner = Depends(runner)) -> dict:
    entry = venue_registry.load().get(key)
    if not entry:
        raise HTTPException(404, "這個會議不是從介面新增的，請用命令列重跑管線。")
    return {"job": _start(jobs, key, entry, resume=True)}


@router.delete("/venues/{key}")
def delete_venue(key: str, store: Store = Depends(get_store),
                 jobs: JobRunner = Depends(runner)) -> dict:
    reg = venue_registry.load()
    if key not in reg:
        raise HTTPException(404, "只能移除從介面新增的會議")
    if any(m["conf"] == key for m in store.meta):
        raise HTTPException(409, "這個會議已經建入索引，移除需要全量重建索引，請用命令列處理。")
    act = jobs.active()
    if act and not act.get("paper") and act["venue"] == key:
        raise HTTPException(409, "匯入進行中，請先取消")
    entry = reg.pop(key)
    venue_registry.save(reg)
    return {"removed": key, "root": entry["root"]}


# ── 工作 ──
@router.get("/jobs")
def list_jobs(jobs: JobRunner = Depends(runner), user: str = Depends(library_owner)) -> dict:
    return {"jobs": jobs.recent_jobs(user)}


@router.get("/jobs/{job_id}")
def job_detail(job_id: str, jobs: JobRunner = Depends(runner), user: str = Depends(library_owner)) -> dict:
    d = jobs.get(job_id)
    if not d or (d.get("kind") == "paper_import" and d.get("import_user") != user):
        raise HTTPException(404, "找不到這個工作")
    return public(d, with_log=True)


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str, jobs: JobRunner = Depends(runner), user: str = Depends(library_owner)) -> dict:
    d = jobs.get(job_id)
    if d and d.get("kind") == "paper_import" and d.get("import_user") != user:
        raise HTTPException(404, "找不到這個工作")
    if not jobs.cancel(job_id):
        raise HTTPException(409, "這個工作沒有在執行")
    return {"ok": True}
