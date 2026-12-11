"""收錄單篇公開論文，並將筆記依主題歸檔。"""
from __future__ import annotations

import logging
import re
import subprocess
from dataclasses import dataclass
from hashlib import sha256
from html.parser import HTMLParser
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import numpy as np

from . import db
from paper_atlas.paper_dedupe import authors_overlap, norm_title, title_key
from .store import resolve_note

CONF = "single-paper"
NOTE_FOLDER = "01_單篇收錄"
HOSTS = {"arxiv.org", "export.arxiv.org", "aclanthology.org", "openaccess.thecvf.com", "openreview.net"}
MAX_PDF = 35 * 1024 * 1024
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Source:
    venue: str
    page: str
    pdf: str

    @property
    def arxiv_id(self) -> str:
        return urlsplit(self.page).path.removeprefix("/abs/") if self.venue == "arXiv" else ""

    @property
    def id(self) -> str:
        return sha256(self.page.encode()).hexdigest()[:24]


def _https_parts(url: str):
    parts = urlsplit(url)
    if (parts.scheme != "https" or parts.hostname not in HOSTS or parts.username is not None
            or parts.port not in (None, 443)):
        raise ValueError("請輸入支援來源的 HTTPS 論文網址。")
    return parts


def parse_source(url: str) -> Source:
    try:
        parts = _https_parts(url.strip())
    except ValueError as exc:
        raise ValueError("請輸入 arXiv、ACL Anthology、CVF Open Access 或 OpenReview 的 HTTPS 論文網址。") from exc
    path = parts.path.rstrip("/")
    if parts.hostname in ("arxiv.org", "export.arxiv.org"):
        match = re.fullmatch(r"/(?:abs|pdf|html)/((?:\d{4}\.\d{4,5}|[a-z.-]+/\d{7}))(?:v\d+)?(?:\.pdf)?", path)
        if match:
            pid = match[1]
            return Source("arXiv", f"https://arxiv.org/abs/{pid}", f"https://arxiv.org/pdf/{pid}")
    if parts.hostname == "aclanthology.org":
        match = re.fullmatch(r"/(\d{4}\.[a-z0-9-]+\.\d+|[A-Z]\d{2}-\d{4})(?:\.pdf)?", path)
        if match:
            base = f"https://aclanthology.org/{match[1]}"
            return Source("ACL Anthology", f"{base}/", f"{base}.pdf")
    if parts.hostname == "openaccess.thecvf.com":
        match = re.fullmatch(r"/(content(?:_[a-z0-9]+|/[a-z0-9]+))/(html|papers)/([\w.-]+)\.(html|pdf)", path, re.ASCII | re.I)
        if match:
            base = f"https://openaccess.thecvf.com/{match[1]}"
            return Source("CVF Open Access", f"{base}/html/{match[3]}.html", f"{base}/papers/{match[3]}.pdf")
    if parts.hostname == "openreview.net" and path in ("/forum", "/pdf"):
        ids = parse_qs(parts.query).get("id", [])
        if len(ids) == 1 and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", ids[0]):
            return Source("OpenReview", f"https://openreview.net/forum?id={ids[0]}",
                          f"https://openreview.net/pdf?id={ids[0]}")
    raise ValueError("請貼上單篇論文的頁面或 PDF 網址。")


class _PaperRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        try:
            _https_parts(newurl)
        except ValueError as exc:
            raise URLError("unsupported redirect") from exc
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(url: str, limit: int) -> bytes:
    _https_parts(url)
    req = Request(url, headers={"User-Agent": "PaperAtlas/2.0"})
    with build_opener(_PaperRedirect()).open(req, timeout=45) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("來源檔案超過收錄大小上限（PDF 35 MB）。")
    return data


class _CitationMeta(HTMLParser):
    def __init__(self):
        super().__init__()
        self.values: dict[str, list[str]] = {}

    def handle_starttag(self, tag, attrs):
        if tag != "meta":
            return
        attr = dict(attrs)
        name = (attr.get("name") or attr.get("property") or "").lower()
        content = " ".join((attr.get("content") or "").split())
        if name and content:
            self.values.setdefault(name, []).append(content)

    def first(self, *keys: str) -> str:
        return next((self.values[key][0] for key in keys if key in self.values), "")


def read_metadata(source: Source) -> dict:
    meta = _CitationMeta()
    try:
        meta.feed(download(source.page, 2 * 1024 * 1024).decode("utf-8", errors="replace"))
    except (OSError, ValueError):
        pass  # 頁面受限時仍可嘗試公開 PDF
    return {
        "title": meta.first("citation_title", "dc.title")[:500],
        "abstract": meta.first("citation_abstract", "dc.description", "og:description")[:5000],
        "authors": "; ".join(meta.values.get("citation_author", []))[:1500],
        "date": meta.first("citation_publication_date", "citation_date", "dc.date")[:30],
    }


def read_pdf(source: Source) -> tuple[str, bytes]:
    from paper_atlas.notes.paper_notes import _pdftotext

    try:
        pdf = download(source.pdf, MAX_PDF)
    except OSError as exc:
        raise ValueError("無法下載論文 PDF。請確認網址正確且原文可公開存取。") from exc
    if not pdf.startswith(b"%PDF-"):
        raise ValueError("此網址沒有提供可讀取的公開 PDF。")
    try:
        raw = _pdftotext(pdf).strip()
    except FileNotFoundError as exc:
        raise ValueError("伺服器需要安裝 Poppler 的 pdftotext 才能讀取 PDF。") from exc
    except (subprocess.TimeoutExpired, UnicodeError) as exc:
        raise ValueError("無法從 PDF 擷取全文。") from exc
    if len(raw) < 500:
        raise ValueError("PDF 中可擷取的文字不足，請使用含文字層的版本。")
    return raw, pdf


def has_deep_note(record: dict) -> bool:
    relative = record.get("note_path") or ""
    if not relative or relative.startswith(f"{NOTE_FOLDER}/"):
        return False
    path = resolve_note(relative)
    return path is not None and path.is_file()


def register_paper(source: Source, store, emit, checkpoint) -> dict:
    """先以唯一論文識別碼建索引，再由共用的 v2 流程生成筆記。"""
    papers = db.get_db().papers
    key = db.key_of(CONF, source.id)
    existing = papers.find_one({"_id": key}, {"emb": 0})
    if existing is None:
        matches = [{"url": source.page}, {"pdf_url": source.pdf}]
        if source.venue == "ACL Anthology":
            matches.append({"id": urlsplit(source.page).path.strip("/")})
        existing = papers.find_one({"$or": matches}, {"emb": 0})
    if existing:
        if not has_deep_note(existing):
            papers.update_one({"_id": existing["_id"]}, {"$set": {"import_source_url": source.page}})
            existing["import_source_url"] = source.page
        return existing

    emit("讀取論文書目資料…")
    metadata = read_metadata(source)
    raw = ""
    if not metadata["title"] or not metadata["abstract"]:
        raw, _ = read_pdf(source)
    if not metadata["title"]:
        metadata["title"] = next((line.strip()[:500] for line in raw.splitlines()
                                  if len(line.strip()) >= 12), "")
    if not metadata["title"]:
        raise ValueError("無法辨識論文標題。")
    # 跨來源用標題找候選，再比對作者。多筆符合時保留各自的來源識別。
    norm = norm_title(metadata["title"])
    if norm and metadata["authors"]:
        matches = papers.find({"title_key": {"$regex": rf"\|{re.escape(norm)}$"}}, {"emb": 0})
        same = None
        for candidate in matches:
            if authors_overlap(metadata["authors"], candidate.get("authors") or ""):
                if same is not None:
                    same = None
                    break
                same = candidate
        if same is not None:
            if not has_deep_note(same):
                papers.update_one({"_id": same["_id"]}, {"$set": {"import_source_url": source.page}})
                same["import_source_url"] = source.page
            emit(f"庫中已有同名且作者相符的論文（{same['_id']}），沿用既有記錄")
            return same
    checkpoint()
    emit("建立論文搜尋向量…")
    try:
        embed_text = metadata["abstract"] or " ".join(raw.split())[:2500]
        vector = store.llm.embed(f"{metadata['title']}\n{embed_text}")
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        logger.exception("Paper import: embedding request failed")
        raise ValueError("搜尋索引的向量模型暫時無法使用，請稍後重試。") from exc
    if (vector.ndim != 1 or vector.size < 2 or not np.isfinite(vector).all()
            or (store.meta and vector.size != store.emb.shape[1])):
        raise ValueError("論文向量格式與目前索引不符，請確認使用同一個 embedding 模型。")
    checkpoint()
    last = papers.find_one({}, {"seq": 1}, sort=[("seq", -1)])
    record = {
        "_id": key, "conf": CONF, "id": source.id, "venue": source.venue, "type": "", "topic": "",
        "title": metadata["title"], "authors": metadata["authors"], "abstract": metadata["abstract"],
        "date": metadata["date"], "url": source.page, "pdf_url": source.pdf, "import_source_url": source.page,
        "note_path": "", "tech_tags": [], "llm_related": "",
        "title_key": title_key(CONF, metadata["title"]),
        "seq": last["seq"] + 1 if last else 0,
    }
    papers.update_one({"_id": key}, {"$setOnInsert": {**record, "emb": db.emb_to_bin(vector)}}, upsert=True)
    return record
