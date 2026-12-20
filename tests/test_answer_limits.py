import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app import llm

PREP = dict(system="引用原文", model="local", messages=[dict(role="user", content="問題及原文")])


def response(text, reason="stop", stream=True):
    choice = {"finish_reason": reason, "delta" if stream else "message": {"content": text}}
    data = json.dumps({"choices": [choice]}).encode()
    if stream:
        data = b"data: " + data + b"\n\n" + (b"data: [DONE]\n" if reason else b"")
    body = io.BytesIO(data)
    body.headers = {"Content-Type": "text/event-stream" if stream else "application/json"}
    return body


def run(monkeypatch, replies, calls):
    def open_request(req, **kwargs):
        calls.append(json.loads(req.data))
        return replies.pop(0)
    monkeypatch.setattr(llm, "urlopen", open_request)
    provider = llm.LMStudioProvider("http://example.invalid", "local", "embed")
    return "".join(llm.stream_answer(provider, PREP))


@pytest.mark.parametrize("stream", [True, False])
def test_continues_without_replaying_overlap(monkeypatch, stream):
    calls = []
    text = "前文" * 1500 + "以下為第一項實驗結果"
    replies = [response(text, "length", stream), response("以下為第一項實驗結果，正確率提高。", stream=stream)]
    assert run(monkeypatch, replies, calls) == text + "，正確率提高。"
    assert len(calls) == 2
    assert calls[0]["max_tokens"] == 8192
    assert calls[1]["messages"][:-2] == calls[0]["messages"]
    assert calls[1]["messages"][-2]["content"] == text


def test_no_retry_on_broken_stream(monkeypatch):
    calls = []
    with pytest.raises(RuntimeError, match="中斷"):
        run(monkeypatch, [response("部分回答", None)], calls)
    assert len(calls) == 1


def test_repeated_length_is_not_a_success(monkeypatch):
    calls = []
    with pytest.raises(llm.OutputLimit):
        run(monkeypatch, [response(str(i), "length") for i in range(4)], calls)
    assert len(calls) == 4


@pytest.mark.parametrize("effort", [None, "off"])
def test_ask_reasoning_override(monkeypatch, effort):
    calls = []
    def send(req, **kwargs):
        calls.append(json.loads(req.data))
        return response("ok")
    monkeypatch.setattr(llm, "urlopen", send)
    provider = llm.LMStudioProvider("http://example.invalid", "local", "embed", reasoning_effort="low")
    assert "".join(llm.stream_answer(provider, {**PREP, "reasoning_effort": effort})) == "ok"
    assert calls[0]["reasoning_effort"] == (effort or "low")
