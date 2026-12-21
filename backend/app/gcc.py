"""GCC 的筆記模型目錄與推論狀態。"""
from __future__ import annotations

import json
import re
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from pipelines import cloud_llm

from .config import settings

_TEXT_RUNTIMES = {"lmstudio", "ollama", "vllm", "llamacpp"}
_VISION_TYPES = {"vlm", "vision", "multimodal", "image-text-to-text"}
_CHAT_TYPES = {"llm", "chat", "text-generation", "text-generate"} | _VISION_TYPES
_NON_NOTE_MODEL = re.compile(
    r"(?:^|[\s./:_-])(?:bge|e5|embed(?:dings?)?|rerank(?:er|ing)?|tts|stt|asr|tokenizer|"
    r"whisper|translategemma|deepseek[-_]ocr)(?:$|[\s./:_-])",
    re.I,
)
_VISION_FAMILY = re.compile(
    r"(?:^|[/_-])(?:qwen3\.[58](?=$|[-_:])|qwen(?:2(?:\.5)?|3)[-_.]?vl|"
    r"gemma[-_]?3[-_:](?:4|12|27)b|llama[-_.]?4|llava|pixtral|internvl|moondream|"
    r"minicpm[-_]?v|smolvlm|molmo|lfm2[-_]?vl|glm[-_]?4v|"
    r"phi[-_.]?(?:3[-_]?vision|4[-_]?multimodal))|"
    r"(?:^|[-_.])(?:vision|multimodal)(?:$|[-_:])",
    re.I,
)
_TEXT_ONLY = re.compile(r"(?:^|[-_:])text[-_]only(?:$|[-_:])", re.I)


def _get(path: str):
    url = settings.GCC_URL.rstrip("/") + path
    headers = {"Authorization": f"Bearer {settings.GCC_API_TOKEN}"} if settings.GCC_API_TOKEN else {}
    with urlopen(Request(url, headers=headers), timeout=8) as response:
        return json.load(response)


def _model_type(model: dict) -> str:
    return str(model.get("model_type") or "llm").lower().replace("_", "-")


def is_chat_model(model: dict) -> bool:
    hints = " ".join(str(model.get(k) or "") for k in ("id", "runtime_model", "display_name"))
    return _model_type(model) in _CHAT_TYPES and not _NON_NOTE_MODEL.search(hints)


def _supports_vision(model: dict) -> bool:
    if isinstance(model.get("supports_vision"), bool):
        return model["supports_vision"]
    modalities = model.get("input_modalities")
    if isinstance(modalities, (list, tuple)) and modalities:
        return bool({"image", "vision"} & {str(value).lower() for value in modalities})
    return bool(model.get("mmproj_size_bytes") or _model_type(model) in _VISION_TYPES)


def _vision_on_online_nodes() -> set[tuple[str, str]]:
    # GCC's cluster catalog takes the first spec for each model ID, which can
    # omit a projector declared on another online host.
    try:
        nodes = _get("/api/v1/nodes")
    except (OSError, ValueError):
        return set()
    if not isinstance(nodes, list):
        return set()
    return {
        (model["id"], node["id"])
        for node in nodes if node.get("status") == "online"
        for model in node.get("model_catalog") or [] if _supports_vision(model)
    }


def _gcc_note_models() -> dict:
    catalog = _get("/api/v1/models?only_available=true")
    if not isinstance(catalog, list):
        raise ValueError("GCC model catalog must be a list")
    node_vision = _vision_on_online_nodes()

    chat: dict[str, dict] = {}
    vision: dict[str, dict] = {}
    for model in catalog:
        runtime = model["runtime"]
        if (runtime not in _TEXT_RUNTIMES or not model["available"] or model.get("hidden")
                or not is_chat_model(model)):
            continue
        model_id = model["id"]
        name = model_id.removeprefix(f"{runtime}:")
        label = model.get("display_name") or name
        group = chat.setdefault(name, {"id": name, "label": label, "runtime": "gcc", "runtimes": []})
        if runtime not in group["runtimes"]:
            group["runtimes"].append(runtime)

        explicit = _supports_vision(model) or any((model_id, node) in node_vision for node in model.get("nodes") or [])
        has_metadata = isinstance(model.get("supports_vision"), bool) or bool(model.get("input_modalities"))
        if explicit or (not has_metadata and not _TEXT_ONLY.search(name) and _VISION_FAMILY.search(name)):
            group = vision.setdefault(name, {"id": name, "label": label, "runtime": "gcc", "runtimes": []})
            if runtime not in group["runtimes"]:
                group["runtimes"].append(runtime)

    return {"chat": list(chat.values()), "vision": list(vision.values()),
            "defaults": {"chat": settings.NOTE_CHAT_MODEL, "vision": settings.NOTE_VISION_MODEL}}


def note_models() -> dict:
    """GCC 本機模型加上雲端模型；GCC 未連線但有雲端金鑰時仍可生成筆記。"""
    cloud = [{"id": m["id"], "label": m["label"], "runtime": m["provider"], "runtimes": [m["provider"]]}
             for m in cloud_llm.catalog()]
    try:
        local = _gcc_note_models()
    except (OSError, ValueError, KeyError, TypeError):
        if not cloud:
            raise
        local = {"chat": [], "vision": [],
                 "defaults": {"chat": cloud[0]["id"], "vision": cloud[0]["id"]}}
    return {**local, "chat": local["chat"] + cloud, "vision": local["vision"] + cloud}


_TITLE_LINE = re.compile(r"^(?:Paper|Title|標題|新論文)[：:]\s*(.+)$", re.I)
_CHUNK = re.compile(r"^Chunk (\d+)/(\d+)\b", re.I)
_FIGURE = re.compile(r"^Figure (\d+)\b", re.I)
_LEGACY_MARKER = re.compile(
    r"\s+(?=Chunk \d+/|Figure \d+[.:]|(?:Abstract|Venue|摘要|會議|作者)[：:]|已驗證的論文關係)",
    re.I,
)


def _job_display(job: dict) -> tuple[str, str]:
    """Read the title and stage from the bounded GCC summary."""
    name = job["name"]
    prompt = (job.get("parameters") or {}).get("prompt")
    lines = [line.strip() for line in prompt.splitlines() if line.strip()] if isinstance(prompt, str) else []
    for index, line in enumerate(lines):
        match = _TITLE_LINE.match(line)
        if not match:
            continue
        title = match.group(1)
        context = lines[index + 1] if index + 1 < len(lines) else ""
        if chunk := _CHUNK.match(context):
            return title, f"擷取全文重點 · 第 {chunk[1]}/{chunk[2]} 段"
        if figure := _FIGURE.match(context):
            return title, f"解讀圖表 · 圖 {figure[1]}"
        if "=== 新論文 A ===" in lines[:index]:
            return title, "比對相關論文"
        if line.startswith(("新論文:", "新論文：")):
            return title, "整理論文關聯"
        if context.startswith(("會議:", "會議：")):
            return title, "撰寫論文筆記"
        if context.startswith("Venue:"):
            return title, "規劃論文圖卡"
        if lines[0].startswith(("DOMAINS:", "資料夾:")):
            return title, "判定論文主題"
        if context.startswith(("Abstract:", "摘要:", "摘要：")):
            return title, "分析論文摘要"
        return title, "處理論文內容"

    # Older GCC instances may only return a flattened, 72-character preview.
    flat = re.sub(r"^(?:Chat|Text|Messages)[：:]\s*", "", name).strip()
    comparison = flat.startswith("=== 新論文 A ===")
    flat = flat.removeprefix("=== 新論文 A ===").lstrip()
    if heading := _TITLE_LINE.match(flat):
        parts = _LEGACY_MARKER.split(heading[1], maxsplit=1)
        title = parts[0].rstrip()
        if len(parts) == 1 and len(name) == len("Chat: ") + 72:
            title += "…"
        operation = "比對相關論文" if comparison else "處理論文內容"
        if flat.startswith(("新論文:", "新論文：")):
            operation = "整理論文關聯"
        if len(parts) == 2:
            if figure := _FIGURE.match(parts[1]):
                operation = f"解讀圖表 · 圖 {figure[1]}"
            elif chunk := _CHUNK.match(parts[1]):
                operation = f"擷取全文重點 · 第 {chunk[1]}/{chunk[2]} 段"
        return title, operation
    return flat or "論文推論", "處理論文內容"


def active_paper_jobs() -> list[dict]:
    jobs = {}
    for status in ("running", "queued"):
        query = urlencode({"limit": 500, "view": "summary", "status": status})
        rows = _get(f"/api/jobs?{query}")
        if not isinstance(rows, list):
            raise ValueError("GCC jobs payload must be a list")
        for job in rows:
            if job.get("source") not in ("paper-atlas-notes", "paper-atlas") or job["id"] in jobs:
                continue
            state = job.get("runtime_state") or {}
            title, operation = _job_display(job)
            jobs[job["id"]] = {
                "id": job["id"], "name": job["name"], "title": title,
                "operation": operation, "model": job["model"],
                "source": job["source"], "status": status, "node": job.get("node_id"),
                "phase": state.get("phase"), "chunks": state.get("chunks_received"),
                "progress": job.get("progress"), "created": job["created_at"],
            }
    return list(jobs.values())
