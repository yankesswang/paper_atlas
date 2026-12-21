from backend.app import gcc


def test_note_catalog_filters_special_purpose_models_and_merges_vision_capabilities(monkeypatch):
    def model(name, runtime="lmstudio", **fields):
        return {
            "id": f"{runtime}:{name}", "runtime": runtime, "available": True, "nodes": ["host"],
            "model_type": "llm", **fields,
        }

    catalog = [
        model("qwen3-tts-0.6b"), model("qwen.qwen3-reranker-4b"), model("bge-m3:latest", "ollama"),
        model("text-embedding-qwen3"), model("translategemma-4b-it"), model("qwen-image", "comfyui"),
        model("text-chat"), model("vision-without-name", input_modalities=["text", "image"]),
        model("other-model", model_type="vlm"), model("qwen3-vl:8b-instruct", "ollama"),
        model("opaque", "llamacpp"), model("opaque"),
        model("gemma-3-1b"), model("gemma-3-12b"), model("qwen3.5-4b-text-only"),
        model("qwen3.5-2b", supports_vision=False), model("hidden-vlm", hidden=True, model_type="vlm"),
    ]
    nodes = [{
        "id": "host", "status": "online",
        "model_catalog": [model("opaque", "llamacpp", mmproj_size_bytes=100)],
    }]
    responses = {"/api/v1/models?only_available=true": catalog, "/api/v1/nodes": nodes}
    monkeypatch.setattr(gcc, "_get", responses.__getitem__)
    monkeypatch.setattr(gcc.cloud_llm, "catalog", lambda: [])

    entries = gcc.note_models()
    chat = {model["id"]: model for model in entries["chat"]}
    vision = {model["id"]: model for model in entries["vision"]}

    assert set(vision) == {
        "vision-without-name", "other-model", "qwen3-vl:8b-instruct", "opaque", "gemma-3-12b",
    }
    assert set(chat) == set(vision) | {"text-chat", "gemma-3-1b", "qwen3.5-4b-text-only", "qwen3.5-2b"}
    assert chat["opaque"]["runtimes"] == ["llamacpp", "lmstudio"]
    assert vision["opaque"]["runtimes"] == ["llamacpp"]
