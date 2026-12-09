"""GCC 傳給論文頁的可用筆記模型目錄。"""
from __future__ import annotations

import json
import re
from urllib.request import Request, urlopen

from .config import settings

_TEXT_RUNTIMES = {"lmstudio", "ollama", "vllm", "llamacpp"}
_EMBEDDING = re.compile(r"(?:^|[/:_-])(?:bge|embeddings?|embed|e5)(?:$|[/:_-])", re.I)
_VISION = re.compile(r"qwen3\.[58]|qwen.*[-_]vl|gemma[-_ ]?3|llava|pixtral|internvl|moondream|minicpm[-_]v", re.I)


def note_models() -> dict:
    url = f"{settings.GCC_URL.rstrip('/')}/api/v1/models?only_available=true&model_type=llm"
    headers = {"Authorization": f"Bearer {settings.GCC_API_TOKEN}"} if settings.GCC_API_TOKEN else {}
    with urlopen(Request(url, headers=headers), timeout=8) as response:
        catalog = json.load(response)
    if not isinstance(catalog, list):
        raise ValueError("GCC model catalog must be a list")

    # 只給模型名稱(不帶 lmstudio:/llamacpp: 前綴),由 GCC 決定在哪台主機、哪個 runtime、哪張卡推論。
    # 同一個模型在多個 runtime 上的項目合併成一個選項。
    chat, vision, seen = [], [], {}
    for model in catalog:
        if (model["runtime"] not in _TEXT_RUNTIMES or not model["available"]
                or model.get("hidden") or _EMBEDDING.search(model["id"])):
            continue
        name = model["id"].split(":", 1)[1] if ":" in model["id"] else model["id"]
        is_vision = bool(model.get("mmproj_size_bytes") or _VISION.search(model["id"]))
        if name in seen:
            option = seen[name]
            if model["runtime"] not in option["runtimes"]:
                option["runtimes"].append(model["runtime"])
            if is_vision and option not in vision:
                vision.append(option)
            continue
        option = {"id": name, "label": model.get("display_name") or name,
                  "runtime": "gcc", "runtimes": [model["runtime"]]}
        seen[name] = option
        chat.append(option)
        if is_vision:
            vision.append(option)

    return {"chat": chat, "vision": vision,
            "defaults": {"chat": settings.NOTE_CHAT_MODEL, "vision": settings.NOTE_VISION_MODEL}}
