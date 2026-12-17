"""Repo 解析頁的「點檔名看原始碼」：取得 repo 檔案清單、把文中的路徑片段對應到實際檔案、抓檔案內容。

- 檔案清單：GitHub git/trees API（recursive），存在 MongoDB repo_trees，一天內重用。
- 路徑對應：完整路徑 → 結尾相符的部分路徑 → 只有檔名時比對 basename（多個符合時全部回傳讓使用者選）。
- 檔案內容：raw.githubusercontent.com；只允許清單內的檔案、限制大小、拒絕二進位。
"""
from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from typing import Any

GITHUB_API = "https://api.github.com/repos/"
RAW = "https://raw.githubusercontent.com/"
UA = "paper-atlas-repo-atlas"
MAX_FILE_BYTES = 1_000_000
MAX_TREE_BYTES = 60_000_000  # git/trees 遞迴清單（大型 monorepo 可達數 MB）
MAX_MATCHES = 12

_LINE_SUFFIX = re.compile(r"(?::(\d+)(?:[-–](\d+))?|#L(\d+)(?:-L?(\d+))?)$")


class RepoFileError(RuntimeError):
    def __init__(self, msg: str, status: int = 502):
        super().__init__(msg)
        self.status = status


def _get(url: str, token: str = "", accept: str = "application/vnd.github+json", timeout: int = 30,
         limit: int = MAX_FILE_BYTES + 1) -> bytes:
    headers = {"Accept": accept, "User-Agent": UA}
    if token and url.startswith("https://api.github.com/"):
        headers["Authorization"] = f"Bearer {token}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as r:
            return r.read(limit)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise RepoFileError("GitHub 找不到這個檔案或分支", 404) from e
        if e.code in (403, 429):
            raise RepoFileError("GitHub API 額度用完，請稍後再試或在 .env 設定 GITHUB_TOKEN", 429) from e
        raise RepoFileError(f"GitHub 回應 HTTP {e.code}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise RepoFileError(f"無法連線 GitHub：{e}") from e


def fetch_tree(repo: str, ref: str, token: str = "") -> dict[str, Any]:
    """回傳 {ref, paths(檔案), dirs, truncated}。ref 空白時用 HEAD。"""
    ref = ref or "HEAD"
    url = f"{GITHUB_API}{repo}/git/trees/{urllib.parse.quote(ref, safe='')}?recursive=1"
    raw = _get(url, token, timeout=60, limit=MAX_TREE_BYTES + 1)
    if len(raw) > MAX_TREE_BYTES:
        raise RepoFileError("repo 檔案清單過大，無法建立檔名對應", 413)
    d = json.loads(raw)
    paths = [t["path"] for t in d.get("tree", []) if t.get("type") == "blob"]
    dirs = [t["path"] for t in d.get("tree", []) if t.get("type") == "tree"]
    return {"ref": ref, "paths": paths, "dirs": dirs, "truncated": bool(d.get("truncated"))}


def split_ref(text: str) -> tuple[str, int | None, int | None]:
    """`a/b.py:12-20`、`a/b.py#L12` → (路徑, 起始行, 結束行)。"""
    s = text.strip().strip("`'\"").strip()
    s = re.sub(r"^\./", "", s)
    m = _LINE_SUFFIX.search(s)
    if not m:
        return s, None, None
    start = m.group(1) or m.group(3)
    end = m.group(2) or m.group(4)
    return s[: m.start()], int(start), int(end) if end else None


class TreeIndex:
    def __init__(self, paths: list[str], dirs: list[str] | None = None):
        self.paths = paths
        self.set = set(paths)
        self.dirs = set(dirs or [])
        self.by_name: dict[str, list[str]] = {}
        for p in paths:
            self.by_name.setdefault(p.rsplit("/", 1)[-1].lower(), []).append(p)

    def resolve(self, text: str) -> dict[str, Any] | None:
        """把文中的路徑片段對應到檔案；對不到回傳 None。"""
        raw, start, end = split_ref(text)
        if not raw or len(raw) > 300 or " " in raw:
            return None
        base = {"text": text, "line": start, "line_end": end}
        clean = raw.rstrip("/")
        if raw.endswith("/") or clean in self.dirs:
            if clean in self.dirs:
                return {**base, "kind": "dir", "matches": [clean]}
            hits = sorted(d for d in self.dirs if d.endswith("/" + clean))
            return {**base, "kind": "dir", "matches": hits[:MAX_MATCHES]} if hits else None
        if clean in self.set:
            return {**base, "kind": "file", "matches": [clean]}
        if "/" in clean:
            hits = sorted((p for p in self.paths if p.endswith("/" + clean)), key=len)
            if hits:
                return {**base, "kind": "file", "matches": hits[:MAX_MATCHES]}
            dirs = sorted((d for d in self.dirs if d.endswith("/" + clean)), key=len)
            return {**base, "kind": "dir", "matches": dirs[:MAX_MATCHES]} if dirs else None
        hits = sorted(self.by_name.get(clean.lower(), []), key=len)
        if hits and "." in clean:  # 只有檔名時至少要有副檔名，避免把一般單字當成檔案
            return {**base, "kind": "file", "matches": hits[:MAX_MATCHES]}
        return None


_LANG = {
    "py": "python", "ts": "typescript", "tsx": "typescript", "js": "javascript", "jsx": "javascript",
    "mjs": "javascript", "cjs": "javascript", "json": "json", "md": "markdown", "mdx": "markdown",
    "yml": "yaml", "yaml": "yaml", "toml": "ini", "ini": "ini", "cfg": "ini", "sh": "bash", "bash": "bash",
    "go": "go", "rs": "rust", "java": "java", "kt": "kotlin", "rb": "ruby", "php": "php", "cs": "csharp",
    "c": "c", "h": "c", "cc": "cpp", "cpp": "cpp", "hpp": "cpp", "swift": "swift", "sql": "sql",
    "css": "css", "scss": "scss", "html": "xml", "xml": "xml", "vue": "xml", "svelte": "xml",
    "dockerfile": "dockerfile", "makefile": "makefile", "ps1": "powershell", "lua": "lua", "r": "r",
}


def language_of(path: str) -> str:
    name = path.rsplit("/", 1)[-1].lower()
    if name in ("dockerfile", "makefile"):
        return _LANG[name]
    return _LANG.get(name.rsplit(".", 1)[-1], "") if "." in name else ""


class _LRU:
    def __init__(self, size: int = 64):
        self.size = size
        self.data: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key: str) -> dict[str, Any] | None:
        with self.lock:
            v = self.data.get(key)
            if v is not None:
                self.data.move_to_end(key)
            return v

    def put(self, key: str, value: dict[str, Any]) -> None:
        with self.lock:
            self.data[key] = value
            self.data.move_to_end(key)
            while len(self.data) > self.size:
                self.data.popitem(last=False)


_cache = _LRU()


def fetch_file(repo: str, ref: str, path: str) -> dict[str, Any]:
    key = f"{repo}@{ref}:{path}"
    hit = _cache.get(key)
    if hit:
        return hit
    url = f"{RAW}{repo}/{urllib.parse.quote(ref or 'HEAD', safe='')}/{urllib.parse.quote(path)}"
    data = _get(url, accept="*/*")
    too_big = len(data) > MAX_FILE_BYTES
    if b"\0" in data[:4096]:
        raise RepoFileError("這是二進位檔，無法以文字顯示", 415)
    text = data[:MAX_FILE_BYTES].decode("utf-8", "replace")
    out = {
        "path": path, "ref": ref, "content": text, "truncated": too_big,
        "lines": text.count("\n") + (0 if text.endswith("\n") else 1),
        "language": language_of(path),
        "html_url": f"https://github.com/{repo}/blob/{ref or 'HEAD'}/{urllib.parse.quote(path)}",
    }
    _cache.put(key, out)
    return out
