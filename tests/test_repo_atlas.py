"""Repo 解析（DeepWiki MCP）的解析邏輯與 router 測試；外部服務全部 mock。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import repo_atlas as ra
from app.routers import repos


@pytest.mark.parametrize("raw,want", [
    ("deepseek-ai/deepseek-harness", "deepseek-ai/deepseek-harness"),
    ("https://github.com/deepseek-ai/deepseek-harness", "deepseek-ai/deepseek-harness"),
    ("https://github.com/deepseek-ai/deepseek-harness/tree/main/packages", "deepseek-ai/deepseek-harness"),
    ("github.com/foo/bar.git", "foo/bar"),
    ("git@github.com:foo/bar.git", "foo/bar"),
    ("https://deepwiki.com/foo/bar", "foo/bar"),
    (" foo/bar.js/ ", "foo/bar.js"),
])
def test_parse_repo(raw, want):
    assert ra.parse_repo(raw) == want


@pytest.mark.parametrize("raw", ["", "foo", "a/b/c d", "https://gitlab.com/x", "foo/..", "-x/y"])
def test_parse_repo_rejects(raw):
    with pytest.raises(ValueError):
        ra.parse_repo(raw)


SSE = (
    ': ping\n\n'
    'event: message\n'
    'data: {"jsonrpc":"2.0","method":"notifications/message","params":{"data":{"msg":"14s"}}}\n\n'
    'event: message\n'
    'data: {"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"## 答案\\n內容\\n\\n'
    'View this search on DeepWiki: https://deepwiki.com/search/abc"}],"isError":false}}\n\n'
)


def test_parse_mcp_result_skips_notifications_and_splits_link():
    md, link = ra.split_answer(ra._parse_mcp_result(SSE))
    assert md == "## 答案\n內容"
    assert link == "https://deepwiki.com/search/abc"


def test_parse_mcp_result_error():
    raw = 'data: {"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"Repository not found."}],"isError":true}}'
    with pytest.raises(ra.RepoAtlasError, match="Repository not found"):
        ra._parse_mcp_result(raw)
    with pytest.raises(ra.RepoAtlasError):
        ra._parse_mcp_result("event: message\n\n")


def _fake_deepwiki(monkeypatch, fail_keys=()):
    def fake_call(tool, args, timeout=0):
        if tool == "read_wiki_structure":
            return "Available pages for x/y:\n\n- 1 Overview"
        for key, _, q, _ in ra.QUESTIONS:
            if args["question"].startswith(q):
                if key in fail_keys:
                    raise ra.RepoAtlasError(f"{key} timeout")
                return f"{key} 的答案\n\nView this search on DeepWiki: https://deepwiki.com/search/{key}"
        raise AssertionError("unexpected question")

    monkeypatch.setattr(ra, "_mcp_call", fake_call)
    monkeypatch.setattr(ra, "github_meta", lambda repo, token="": {"full_name": "X/Y", "stars": 5})


def test_analyze_partial_failure_keeps_order(monkeypatch):
    _fake_deepwiki(monkeypatch, fail_keys=("files",))
    state: dict = {}
    ra.analyze("x/y", state.update)
    assert state["repo"] == "X/Y"
    assert state["toc"] == "- 1 Overview"
    assert [s["key"] for s in state["sections"]] == [k for k, *_ in ra.QUESTIONS]
    files = next(s for s in state["sections"] if s["key"] == "files")
    assert files["error"] == "files timeout" and files["md"] == ""
    flow = next(s for s in state["sections"] if s["key"] == "flow")
    assert flow["md"] == "flow 的答案" and flow["source_url"].endswith("/flow")


def test_analyze_all_fail(monkeypatch):
    _fake_deepwiki(monkeypatch, fail_keys=tuple(k for k, *_ in ra.QUESTIONS))
    with pytest.raises(ra.RepoAtlasError, match="所有問題都失敗"):
        ra.analyze("x/y", lambda u: None)


def test_note_candidates(tmp_path):
    d = tmp_path / "AI 應用產品"
    d.mkdir()
    (d / "a.md").write_text(
        "---\ntitle: foo/bar：好用的工具\ndate: 2026-12-10\nrepo: foo/bar\ncategory: AI 應用產品\n---\n正文",
        encoding="utf-8")
    (d / "b.md").write_text("---\ntitle: 沒有 repo\n---\n", encoding="utf-8")
    items = ra.note_candidates(tmp_path)
    assert items == [{"repo": "foo/bar", "summary": "好用的工具", "category": "AI 應用產品",
                      "date": "2026-12-10", "note_path": str(d / "a.md")}]


class _FakeCol:
    def __init__(self):
        self.docs: dict[str, dict] = {}

    def create_index(self, *a, **k):
        pass

    def find_one(self, q, proj=None):
        d = self.docs.get(q["_id"])
        return dict(d) if d else None

    def update_one(self, q, update, upsert=False):
        d = self.docs.get(q["_id"])
        if d is None:
            if not upsert:
                return
            d = self.docs[q["_id"]] = {"_id": q["_id"], **update.get("$setOnInsert", {})}
        d.update(update["$set"])

    def delete_one(self, q):
        class R:
            deleted_count = int(self.docs.pop(q["_id"], None) is not None)
        return R()

    def find(self, q=None, proj=None):
        docs = [dict(d) for d in self.docs.values()]

        class Cur(list):
            def sort(self, *a):
                return self

            def limit(self, n):
                return self
        return Cur(docs)


@pytest.fixture
def client(monkeypatch, tmp_path):
    col = _FakeCol()
    monkeypatch.setattr(repos, "_col", lambda: col)
    monkeypatch.setattr(repos.settings, "REPO_NOTES_DIR", str(tmp_path))
    repos._inflight.clear()
    app = FastAPI()
    app.include_router(repos.router)
    return TestClient(app), col


def _wait_done(c, path):
    for _ in range(100):
        d = c.get(path).json()
        if d["status"] not in repos.ACTIVE:
            return d
        time.sleep(0.02)
    raise AssertionError("analysis did not finish")


def test_router_flow(client, monkeypatch):
    c, col = client
    _fake_deepwiki(monkeypatch)
    r = c.post("/api/repos", json={"repo": "https://github.com/x/y"})
    assert r.status_code == 200
    d = _wait_done(c, "/api/repos/x/y")
    assert d["status"] == "done" and d["repo"] == "X/Y"
    assert len(d["sections"]) == len(ra.QUESTIONS)
    assert c.get("/api/repos").json()["items"][0]["sections"] == len(ra.QUESTIONS)
    # 已完成且未要求 refresh → 直接回傳，不重跑
    assert c.post("/api/repos", json={"repo": "x/y"}).json()["status"] == "done"
    assert c.delete("/api/repos/X/Y").json() == {"deleted": 1}
    assert c.get("/api/repos/x/y").status_code == 404


def test_router_error_and_stale(client, monkeypatch):
    c, col = client

    def boom(repo, token=""):
        raise ra.RepoAtlasError("GitHub 找不到 x/y")

    monkeypatch.setattr(ra, "github_meta", boom)
    c.post("/api/repos", json={"repo": "x/y"})
    d = _wait_done(c, "/api/repos/x/y")
    assert d["status"] == "error" and "找不到" in d["error"]
    # 資料庫殘留 running 但沒有執行緒 → 視為中斷
    col.docs["a/b"] = {"_id": "a/b", "repo": "a/b", "status": "running"}
    assert c.get("/api/repos/a/b").json()["status"] == "error"
    assert c.post("/api/repos", json={"repo": "not a repo"}).status_code == 400


def test_split_answer_strips_tail_junk():
    assert ra.split_answer("內容。</final") == ("內容。", "")
    assert ra.split_answer("內容\n</answer>\n\nView this search on DeepWiki: https://d/s/1") == ("內容", "https://d/s/1")


class _Resp:
    def __init__(self, body: bytes):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self.body


def test_mcp_call_retries_transient_errors(monkeypatch):
    import http.client
    import urllib.error
    ok = b'data: {"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"ok"}]}}\n'
    calls = []

    def fake_urlopen(req, timeout=0):
        calls.append(1)
        if len(calls) == 1:
            raise http.client.IncompleteRead(b"")
        if len(calls) == 2:
            raise urllib.error.HTTPError(ra.DEEPWIKI_MCP, 502, "bad gateway", {}, None)
        return _Resp(ok)

    monkeypatch.setattr(ra.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(ra, "RETRY_BACKOFF", 0)
    assert ra._mcp_call("t", {}) == "ok" and len(calls) == 3


def test_mcp_call_does_not_retry_tool_errors(monkeypatch):
    err = b'data: {"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"Repository not found."}],"isError":true}}\n'
    calls = []

    def fake_urlopen(req, timeout=0):
        calls.append(1)
        return _Resp(err)

    monkeypatch.setattr(ra.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(ra.RepoAtlasError, match="not found"):
        ra._mcp_call("t", {})
    assert len(calls) == 1


def test_analyze_unexpected_section_error_is_isolated(monkeypatch):
    _fake_deepwiki(monkeypatch)
    real = ra.ask

    def flaky(repo, q, style=""):
        if q.startswith(ra.QUESTIONS[1][2]):
            raise ValueError("boom")
        return real(repo, q, style)

    monkeypatch.setattr(ra, "ask", flaky)
    state: dict = {}
    ra.analyze("x/y", state.update)
    bad = state["sections"][1]
    assert bad["key"] == ra.QUESTIONS[1][0] and "boom" in bad["error"]
    assert all(s["md"] for i, s in enumerate(state["sections"]) if i != 1)


# ── DeepWiki 沒索引時的本地備案 ──

def test_analyze_falls_back_to_local(monkeypatch):
    from app import repo_source

    def no_index(tool, args, timeout=0):
        raise ra.RepoAtlasError("Repository not found. Visit https://deepwiki.com/x/y to index it.")

    monkeypatch.setattr(ra, "_mcp_call", no_index)
    monkeypatch.setattr(ra, "github_meta", lambda repo, token="": {})
    monkeypatch.setattr(repo_source, "snapshot",
                        lambda repo, budgets: [("## 檔案：README.md\n內容", ["README.md"])] * len(budgets))
    seen = []

    def chat(system, user):
        seen.append(user)
        assert "原始碼摘錄" in user and "README.md" in user
        return "<think>想一下</think>**答案**\n</final"

    state: dict = {}
    ra.analyze("x/y", state.update, local_chat=chat, local_model="qwen")
    assert state["engine"]["kind"] == "local" and state["engine"]["files"] == ["README.md"]
    assert "DeepWiki 無法使用" in state["engine"]["note"]
    assert len(seen) == len(ra.QUESTIONS)
    assert all(s["md"] == "**答案**" and s["source_url"] == "" for s in state["sections"])


def test_analyze_without_local_raises_with_hint(monkeypatch):
    monkeypatch.setattr(ra, "_mcp_call", lambda *a, **k: (_ for _ in ()).throw(ra.RepoAtlasError("not found")))
    monkeypatch.setattr(ra, "github_meta", lambda repo, token="": {})
    with pytest.raises(ra.RepoAtlasError, match="deepwiki.com/x/y"):
        ra.analyze("x/y", lambda u: None)


def test_local_clone_failure_is_reported(monkeypatch):
    from app import repo_source
    monkeypatch.setattr(ra, "_mcp_call", lambda *a, **k: (_ for _ in ()).throw(ra.RepoAtlasError("not found")))
    monkeypatch.setattr(ra, "github_meta", lambda repo, token="": {})

    def boom(repo, budgets):
        raise repo_source.RepoSourceError("git clone 失敗")

    monkeypatch.setattr(repo_source, "snapshot", boom)
    with pytest.raises(ra.RepoAtlasError, match="本地備案也失敗"):
        ra.analyze("x/y", lambda u: None, local_chat=lambda s, u: "x")


def test_build_context_priorities_and_budget(tmp_path):
    from app import repo_source
    (tmp_path / "README.md").write_text("# 專案說明", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('entry')", encoding="utf-8")
    (tmp_path / "src" / "zz_misc.py").write_text("x = 1\n" * 50, encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "dep.js").write_text("skip me", encoding="utf-8")
    (tmp_path / "logo.png").write_bytes(b"\x89PNG\0\0binary")
    (tmp_path / "package-lock.json").write_text("{}", encoding="utf-8")

    ctx, files = repo_source.build_context(tmp_path, budget_chars=100_000)
    assert files[:3] == ["README.md", "pyproject.toml", "src/main.py"]
    assert "node_modules" not in ctx and "package-lock" not in ctx and "logo.png" not in files
    assert "logo.png" in ctx  # 檔案樹仍列出，只是內容不放

    small, files2 = repo_source.build_context(tmp_path, budget_chars=len(ctx) - 200)
    assert len(small) <= len(ctx) - 200 and "README.md" in files2


def test_build_context_truncates_long_file(tmp_path):
    from app import repo_source
    (tmp_path / "big.py").write_text("\n".join(f"line{i}" for i in range(1000)), encoding="utf-8")
    ctx, _ = repo_source.build_context(tmp_path, budget_chars=100_000)
    assert "line119" in ctx and "line120" not in ctx and "以下截斷" in ctx


def test_local_context_too_long_falls_back_to_shorter_excerpt(monkeypatch):
    import urllib.error
    from app import repo_source
    monkeypatch.setattr(ra, "_mcp_call", lambda *a, **k: (_ for _ in ()).throw(ra.RepoAtlasError("not found")))
    monkeypatch.setattr(ra, "github_meta", lambda repo, token="": {})
    monkeypatch.setattr(repo_source, "snapshot", lambda repo, budgets: [
        ("LONG" * 100, ["a.py", "b.py"]), ("MID", ["a.py"]), ("SHORT", ["a.py"])])

    def chat(system, user):
        if "LONG" in user:
            raise urllib.error.HTTPError("u", 400, "Bad Request", {}, None)  # 本文由下方 read 補上
        return "ok"

    real_ask_local = ra.ask_local

    def ask_local(chat_fn, repo, context, q, style):
        if "LONG" in context:
            raise ra.ContextTooLong("模型 context 不足：request exceeds the available context size")
        return real_ask_local(chat_fn, repo, context, q, style)

    monkeypatch.setattr(ra, "ask_local", ask_local)
    state: dict = {}
    ra.analyze("x/y", state.update, local_chat=chat)
    assert all(s["md"] == "ok" for s in state["sections"])
    assert sorted(state["engine"]["reduced"]) == sorted(k for k, *_ in ra.QUESTIONS)
    assert state["engine"]["files"] == ["a.py", "b.py"]


def test_ask_local_detects_context_error_in_http_body():
    import io
    import urllib.error
    body = b'{"error":{"message":"request (18523 tokens) exceeds the available context size (16384 tokens)"}}'

    def chat(system, user):
        raise urllib.error.HTTPError("u", 400, "Bad Request", {}, io.BytesIO(body))

    with pytest.raises(ra.ContextTooLong):
        ra.ask_local(chat, "x/y", "ctx", "q", "s")

    def other(system, user):
        raise urllib.error.HTTPError("u", 500, "boom", {}, io.BytesIO(b"server down"))

    with pytest.raises(ra.RepoAtlasError) as ei:
        ra.ask_local(other, "x/y", "ctx", "q", "s")
    assert not isinstance(ei.value, ra.ContextTooLong) and "server down" in str(ei.value)


# ── 點檔名看原始碼 ──

from app import repo_files as rf  # noqa: E402

TREE = ["README.md", "desk/pkg/brain.py", "desk/pkg/judge.py", "code/brain.py", "packages/core/tools/src/pipeline.ts",
        "packages/llm/src/index.ts", "packages/core/src/index.ts"]
DIRS = ["desk", "desk/pkg", "code", "packages", "packages/core", "packages/core/tools", "packages/core/tools/src",
        "packages/llm", "packages/llm/src", "packages/core/src"]


@pytest.mark.parametrize("text,want", [
    ("a/b.py:12", ("a/b.py", 12, None)),
    ("a/b.py:12-20", ("a/b.py", 12, 20)),
    ("a/b.py#L5-L9", ("a/b.py", 5, 9)),
    ("`./a/b.py`", ("a/b.py", None, None)),
])
def test_split_ref(text, want):
    assert rf.split_ref(text) == want


def test_tree_resolve():
    idx = rf.TreeIndex(TREE, DIRS)
    assert idx.resolve("desk/pkg/judge.py")["matches"] == ["desk/pkg/judge.py"]
    assert idx.resolve("pkg/judge.py:40")["matches"] == ["desk/pkg/judge.py"]
    assert idx.resolve("pkg/judge.py:40")["line"] == 40
    assert idx.resolve("judge.py")["matches"] == ["desk/pkg/judge.py"]
    assert idx.resolve("brain.py")["matches"] == ["code/brain.py", "desk/pkg/brain.py"]  # 多個：短路徑在前
    assert idx.resolve("index.ts")["kind"] == "file" and len(idx.resolve("index.ts")["matches"]) == 2
    assert idx.resolve("packages/core/")["kind"] == "dir"
    assert idx.resolve("core/tools")["matches"] == ["packages/core/tools"]
    for miss in ("missing.py", "session", "not a path", "ctx.tools", "pkg/none.py"):
        assert idx.resolve(miss) is None, miss


def test_fetch_file_binary_and_truncation(monkeypatch):
    rf._cache = rf._LRU()
    monkeypatch.setattr(rf, "_get", lambda url, **k: b"\x89PNG\0\0")
    with pytest.raises(rf.RepoFileError) as ei:
        rf.fetch_file("x/y", "main", "logo.png")
    assert ei.value.status == 415
    monkeypatch.setattr(rf, "_get", lambda url, **k: b"a\n" * (rf.MAX_FILE_BYTES // 2 + 10))
    out = rf.fetch_file("x/y", "main", "big.py")
    assert out["truncated"] and out["language"] == "python" and len(out["content"]) == rf.MAX_FILE_BYTES
    assert out["html_url"] == "https://github.com/x/y/blob/main/big.py"


def test_router_resolve_and_file(client, monkeypatch):
    c, col = client
    trees = _FakeCol()
    monkeypatch.setattr(repos, "_tree_col", lambda: trees)
    repos._trees.clear()
    col.docs["x/y"] = {"_id": "x/y", "repo": "X/Y", "status": "done", "meta": {"default_branch": "main"}}
    calls = []

    def fake_tree(repo, ref, token=""):
        calls.append((repo, ref))
        return {"ref": ref, "paths": TREE, "dirs": DIRS, "truncated": False}

    monkeypatch.setattr(rf, "fetch_tree", fake_tree)
    monkeypatch.setattr(rf, "fetch_file", lambda repo, ref, path: {"path": path, "ref": ref, "content": "print(1)"})
    r = c.post("/api/repos/x/y/resolve", json={"texts": ["judge.py", "brain.py:3", "ctx.tools", "judge.py"]}).json()
    assert r["ref"] == "main" and set(r["items"]) == {"judge.py", "brain.py:3"}
    assert r["items"]["brain.py:3"]["line"] == 3
    assert c.get("/api/repos/x/y/file", params={"path": "desk/pkg/judge.py"}).json()["content"] == "print(1)"
    # 清單外的路徑一律拒絕
    assert c.get("/api/repos/x/y/file", params={"path": "../../etc/passwd"}).status_code == 404
    assert c.get("/api/repos/x/y/file", params={"path": "https://evil/x"}).status_code == 404
    assert calls == [("X/Y", "main")]  # 檔案清單只抓一次
    assert c.post("/api/repos/a/b/resolve", json={"texts": []}).status_code == 404
    c.delete("/api/repos/x/y")
    assert "x/y" not in trees.docs and "x/y" not in repos._trees


def _example_lesson():
    return {
        "title": "倉庫出貨", "intro": "追蹤庫存變化", "exercise": "修改 stock 再試一次",
        "initial": {"stock": 10, "amount": 4},
        "modules": [
            {"name": "Inventory", "role": "扣庫存", "detail": "扣除需求。", "path": "store.py",
             "key": "left", "expr": "data['stock'] - data['amount']"},
            {"name": "Check", "role": "檢查", "detail": "不能超賣。", "path": "absent.py",
             "key": "ready", "expr": "data['left'] >= 0"},
            {"name": "Report", "role": "出貨", "detail": "顯示結果。",
             "key": "status", "expr": "'ship' if data['ready'] else 'wait'"},
        ]}


def test_lesson_trace_matches_preview_and_tracks_edits():
    import runpy
    from app import repo_lesson
    lesson = repo_lesson.build(_example_lesson(), "src/store.py")
    assert lesson["modules"][1]["path"] == ""
    replay = runpy.run_path(str(BACKEND_DIR.parent / "frontend/src/components/harness_runner.py"))["replay"]
    result = replay(lesson["source"], True)
    for step, module in zip(result["steps"], lesson["modules"], strict=True):
        assert step["line"] == module["line"]
        assert step["inputs"] == module["inputs"]
        assert step["delta"] == {module["key"]: module["value"]}
    edited = replay(lesson["source"].replace("'stock': 10", "'stock': 2"), True)
    assert edited["steps"][-1]["delta"]["status"] == "wait"


@pytest.mark.parametrize("expr", ["data['stock'] + open('file')", "data['stock'].__class__",
                                  "data['stock'] + data['future']", "data['stock'] * 'abc'",
                                  "data['stock'] if True else __import__('os')"])
def test_lesson_invalid_expressions(expr):
    from app import repo_lesson
    spec = _example_lesson()
    spec["modules"][0]["expr"] = expr
    with pytest.raises(ValueError):
        repo_lesson.build(spec, "")


def test_lesson_runs_after_analysis_and_separate_retry(client, monkeypatch):
    import json
    c, col = client
    _fake_deepwiki(monkeypatch)
    outputs = iter(["not JSON", json.dumps(_example_lesson())])
    monkeypatch.setattr(repos, "_local_chat", lambda llm: lambda system, user: next(outputs))
    c.post("/api/repos", json={"repo": "x/y"})
    doc = _wait_done(c, "/api/repos/x/y")
    assert doc["lesson_status"] == "done"
    assert doc["lesson"]["modules"][-1]["value"] == "ship"
    del col.docs["x/y"]["lesson"]
    monkeypatch.setattr(repos, "_local_chat", lambda llm: lambda system, user: "bad")
    c.post("/api/repos/x/y/lesson")
    failed = _wait_done(c, "/api/repos/x/y")
    assert failed["lesson_status"] == "error" and failed["status"] == "done"
    monkeypatch.setattr(repos, "_local_chat", lambda llm: lambda system, user: json.dumps(_example_lesson()))
    c.post("/api/repos/x/y/lesson")
    updated = _wait_done(c, "/api/repos/x/y")
    assert updated["lesson_status"] == "done"
    assert updated["sections"] == doc["sections"]
    assert c.post("/api/repos/x/missing/lesson").status_code == 404
