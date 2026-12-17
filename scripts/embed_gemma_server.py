"""Lightweight OpenAI-compatible embedding server for google/embeddinggemma-2.

Reuses ``dkol.multimodal_embed.embed_texts`` (bfloat16, audio encoder disabled,
~850 MB VRAM, automatic 120s idle unload, auto-selects GPU with most free VRAM).
Run with ``/home/trx50/Project/digital_KOL/.venv/bin/python`` and
``PYTHONPATH=/home/trx50/Project/digital_KOL``.
"""
from __future__ import annotations

import os
import sys
from typing import Literal

DKOL_ROOT = os.environ.get("DKOL_ROOT", "/home/trx50/Project/digital_KOL")
if DKOL_ROOT not in sys.path:
    sys.path.insert(0, DKOL_ROOT)

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from dkol import multimodal_embed as mme

MODEL_ID = os.environ.get("EMBED_MODEL_ID", "google/embeddinggemma-2")
BATCH_SIZE = int(os.environ.get("EMBED_BATCH_SIZE", "32"))

app = FastAPI(title="Paper Atlas EmbeddingGemma Server", version="1.0.0")


class EmbeddingRequest(BaseModel):
    model: str = MODEL_ID
    input: str | list[str]
    task: Literal["query", "document", "clustering", "similarity"] = "query"
    titles: list[str | None] | None = None
    dimensions: int | None = Field(default=None)


@app.get("/health")
def health() -> dict:
    return {"ok": True, "runtime": mme.runtime_info()}


@app.get("/v1/models")
def list_models() -> dict:
    return {
        "object": "list",
        "data": [{"id": MODEL_ID, "object": "model", "owned_by": "google"}],
    }


@app.post("/v1/embeddings")
def create_embeddings(req: EmbeddingRequest) -> dict:
    texts = [req.input] if isinstance(req.input, str) else list(req.input)
    if not texts:
        return {"object": "list", "model": MODEL_ID, "data": []}
    if req.titles is not None and len(req.titles) != len(texts):
        raise HTTPException(400, "titles length must match input length")
    try:
        vecs = mme.embed_texts(
            texts,
            task=req.task,
            titles=req.titles,
            truncate_dim=req.dimensions,
            batch_size=BATCH_SIZE,
            model_id=MODEL_ID,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"embedding failed: {exc}") from exc
    return {
        "object": "list",
        "model": MODEL_ID,
        "data": [
            {"object": "embedding", "index": i, "embedding": vecs[i].tolist()}
            for i in range(len(texts))
        ],
    }
