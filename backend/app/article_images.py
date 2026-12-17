"""Select one source image for a draft, falling back to the local GCC scheduler."""
from __future__ import annotations

import io
import json
import logging
import re
import subprocess
import time
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

import yaml
from PIL import Image, ImageOps

from .config import settings

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
LEGACY = ROOT.parent / "paper_atlas_1"
MAX_BYTES = 32 * 1024 * 1024
PDF_HOSTS = {"arxiv.org", "www.arxiv.org", "aclanthology.org", "openreview.net",
             "openaccess.thecvf.com", "proceedings.mlr.press", "papers.nips.cc",
             "proceedings.neurips.cc", "neurips.cc", "icml.cc", "iclr.cc"}


def _pdf_allowed(url: str) -> bool:
    parsed = urlsplit(url)
    return parsed.scheme == "https" and parsed.netloc in PDF_HOSTS


class _PaperRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _pdf_allowed(newurl):
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _read(stream) -> bytes:
    data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("image source too large")
    return data


def _first_page(data: bytes) -> bytes:
    if not data.startswith(b"%PDF"):
        raise ValueError("invalid PDF")
    result = subprocess.run(
        ["/usr/bin/pdftoppm" if Path("/usr/bin/pdftoppm").exists() else "pdftoppm", "-f", "1", "-l", "1", "-singlefile", "-scale-to", "2000", "-png", "-"],
        input=data, capture_output=True, check=True, timeout=18,
    )
    return _image(result.stdout)


def _image(data: bytes) -> bytes:
    with Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as src:
        w, h = src.size
        if min(w, h) < 240 or max(w, h) > 4 * min(w, h) or w * h > 24000000:
            raise ValueError("unsuitable image dimensions")
        img = ImageOps.exif_transpose(src).convert("RGBA")
        img.thumbnail((2400, 2400))
        if all(a == b for a, b in img.getextrema()[:3]) or not img.getbbox():
            raise ValueError("blank image")
        out = io.BytesIO()
        img.save(out, format="PNG")
        return out.getvalue()


def _frontmatter(text: str) -> dict:
    parts = re.split(r"^---[ \t]*$", text, maxsplit=2, flags=re.M)
    if len(parts) == 3 and not parts[0].strip():
        try:
            data = yaml.safe_load(parts[1])
            if isinstance(data, dict):
                return data
        except yaml.YAMLError:
            pass
    return {}


def paper_pdfs(detail: dict, conf: str, pid: str):
    if not re.fullmatch(r"[\w.-]+", pid):
        return None
    paths = [root / "backend/cache/pdf" / f"{pid}.pdf" for root in (ROOT, LEGACY)]
    if re.fullmatch(r"\d{4}\.[a-z0-9-]+\.\d+|[A-Z]\d{2}-\d{4}", pid):
        paths.append(ROOT / "cache" / "pdf" / f"{pid}.pdf")
    if conf.lower() == "akbc":
        paths.extend((LEGACY / "pdf").glob(f"*/{pid}.pdf"))
    for path in paths:
        if path.is_file() and path.stat().st_size <= MAX_BYTES:
            try:
                yield path.read_bytes()
            except (ValueError, OSError, subprocess.SubprocessError):
                log.warning("Unreadable cached PDF for %s", pid)

    fm = _frontmatter(detail.get("note_md") or detail.get("note") or "")
    urls = [detail.get("pdf_url"), fm.get("url"), detail.get("url")]
    if re.fullmatch(r"\d{4}\.[a-z0-9-]+\.\d+|[A-Z]\d{2}-\d{4}", pid):
        urls.insert(0, f"https://aclanthology.org/{pid}.pdf")
    opener = build_opener(_PaperRedirect())
    attempted = set()
    for value in urls:
        url = str(value or "").strip().replace("http://arxiv.org/", "https://arxiv.org/").replace("arxiv.org/abs/", "arxiv.org/pdf/").replace(
            "openreview.net/forum?", "openreview.net/pdf?")
        if not _pdf_allowed(url) or url in attempted or not re.search(r"/pdf[/?]|\.pdf(?:$|\?)", url):
            continue
        attempted.add(url)
        try:
            with opener.open(Request(url, headers={"User-Agent": "PaperAtlas/1.0"}), timeout=12) as response:
                yield _read(response)
        except (ValueError, OSError, subprocess.SubprocessError):
            log.info("PDF unavailable for %s at %s", pid, urlsplit(url).netloc)


def paper_page(detail: dict, conf: str, pid: str) -> bytes | None:
    for data in paper_pdfs(detail, conf, pid):
        try:
            return _first_page(data)
        except (ValueError, OSError, subprocess.SubprocessError):
            log.warning("Cannot render PDF for %s", pid)
    return None


def note_image(note: Path, vault: Path) -> bytes | None:
    roots = (vault.resolve(), (ROOT / "notes").resolve(), (LEGACY / "notes").resolve())
    root = next((p for p in roots if note.resolve().is_relative_to(p)), None)
    if root is None or note.suffix.lower() != ".md":
        return None
    text = note.read_text(encoding="utf-8", errors="ignore")
    fm = _frontmatter(text)
    refs = [str(fm.get("cover") or fm.get("image") or "")]
    refs += [wiki or md for wiki, md in re.findall(r"!\[\[([^\]]+)\]\]|!\[[^\]]*\]\(([^)]+)\)", text)]
    model = str(fm.get("model_id") or "").split("/")[-1].lower()
    assets = note.parent / "assets"
    dirs = [note.parent, note.parent / "images", assets, root]
    if model and re.fullmatch(r"[\w-]+", model):
        folder = assets / model
        dirs.insert(1, folder)
        refs[1:1] = [str(p.name) for p in sorted(folder.glob("cover*"))]
    for ref in refs[:30]:
        name = unquote(ref.strip("![]<> ").split("|")[0])
        if Path(name).suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            continue
        if "://" in name or Path(name).is_absolute() or re.search(r"\b(logo|icon|avatar)\b", name, re.I):
            continue
        for folder in dirs:
            path = (folder / name).resolve()
            if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size > MAX_BYTES:
                continue
            try:
                return _image(path.read_bytes())
            except (ValueError, OSError, Image.DecompressionBombError):
                continue
    return None


def gcc_image(prompt: str) -> bytes:
    base = settings.GCC_URL.rstrip("/")
    headers = {"Content-Type": "application/json", "X-GCC-Source": "paper-atlas"}
    if settings.GCC_API_TOKEN:
        headers["Authorization"] = f"Bearer {settings.GCC_API_TOKEN}"
    payload = {
        "name": "Paper Atlas article illustration", "source": "paper-atlas",
        "task_type": "image_generate", "model": settings.ARTICLE_IMAGE_MODEL,
        "prompt": prompt[:3000], "negative_prompt": "watermark, logo, signature, illegible text",
        "width": 1024, "height": 576, "steps": 20, "cfg": 7.0, "batch_size": 1,
    }
    request = Request(base + "/api/jobs", data=json.dumps(payload).encode(), headers=headers)
    with urlopen(request, timeout=20) as response:
        job_id = quote(str(json.load(response)["id"]), safe="")
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        with urlopen(Request(f"{base}/api/v1/jobs/{job_id}", headers=headers), timeout=15) as response:
            job = json.load(response)
        if job["status"] == "completed":
            artifact = quote(job["result"]["images"][0]["artifact_id"], safe="")
            with urlopen(Request(f"{base}/api/v1/artifacts/{artifact}", headers=headers), timeout=30) as response:
                return _image(_read(response))
        if job["status"] in {"failed", "cancelled", "canceled"}:
            raise RuntimeError(f"GCC image job {job_id} {job['status']}")
        time.sleep(2)
    raise TimeoutError(f"GCC image job {job_id} still pending")
