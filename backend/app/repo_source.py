"""DeepWiki 沒有索引時的本地備案：淺 clone repo，挑出最能說明專案的檔案，組成給 LLM 讀的原始碼摘錄。

挑檔順序（在字元預算內依序放入）：
  1. 檔案樹（排除建置產物、相依套件與二進位檔）
  2. README、AGENTS.md / CLAUDE.md、架構文件
  3. 套件與部署設定（pyproject、package.json、Dockerfile…）
  4. 進入點（main.py、app.py、cli、src/index.*…）
  5. 其餘原始碼：淺層、檔名常見核心字眼者優先
每個檔案截斷到上限行數，避免單一大檔吃光預算。
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

CLONE_TIMEOUT = 180
DOC_MAX_CHARS = 9000      # README / AGENTS.md 等說明文件
FILE_MAX_CHARS = 3500     # 其餘檔案：截短一點，讓更多模組放得進來
FILE_MAX_LINES = 120
TREE_MAX_ENTRIES = 260
FULL_SHARE = 0.7          # 預算的 70% 放完整內容，其餘放未收錄程式檔的函式/類別大綱
OUTLINE_MAX_LINES = 25

SKIP_DIRS = {
    ".git", "node_modules", "vendor", "dist", "build", "out", "target", ".next", ".nuxt", "coverage",
    "__pycache__", ".venv", "venv", "env", ".tox", ".mypy_cache", ".pytest_cache", ".idea", ".vscode",
    "site-packages", "bower_components", ".gradle", "Pods", "DerivedData", ".cache", "snapshots",
}
TEXT_EXT = {
    ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".go", ".rs", ".java", ".kt", ".swift", ".rb",
    ".php", ".cs", ".c", ".h", ".cc", ".cpp", ".hpp", ".scala", ".lua", ".sh", ".ps1", ".sql", ".r",
    ".jl", ".dart", ".ex", ".exs", ".vue", ".svelte", ".md", ".mdx", ".rst", ".txt", ".toml", ".yaml",
    ".yml", ".json", ".ini", ".cfg", ".proto", ".graphql", ".ipynb",
}
LOCK_FILES = {"package-lock.json", "pnpm-lock.yaml", "yarn.lock", "poetry.lock", "uv.lock", "Cargo.lock",
              "go.sum", "composer.lock", "Gemfile.lock", "bun.lockb"}

DOC_PATTERNS = [
    r"^readme(\.[a-z-]+)?\.(md|mdx|rst|txt)$", r"^agents\.md$", r"^claude\.md$",
    r"^docs?/(index|readme|architecture|overview|design|getting[-_]started)[^/]*\.(md|mdx|rst)$",
    r"^architecture\.md$", r"^design\.md$",
]
MANIFEST_NAMES = {
    "pyproject.toml", "setup.py", "setup.cfg", "requirements.txt", "package.json", "cargo.toml", "go.mod",
    "dockerfile", "docker-compose.yml", "docker-compose.yaml", "compose.yaml", "makefile", ".env.example",
    "environment.yml", "mcp.json", "smithery.yaml", "plugin.json", "manifest.json",
}
ENTRY_PATTERNS = [
    r"(^|/)(main|app|cli|server|__main__|run|bot|agent|index)\.(py|ts|tsx|js|mjs|go|rs)$",
    r"(^|/)src/(main|lib|index)\.(py|ts|js|rs|go)$", r"(^|/)cmd/[^/]+/main\.go$",
]
LOW_DIRS = re.compile(r"(^|/)(tools?|scripts?|examples?|samples?|tests?|benchmarks?|bench|fixtures|e2e|docs?|"
                      r"assets|static|public|migrations|i18n|locales?)/", re.I)
SCRIPT_EXT = {".sh", ".ps1", ".bat", ".cmd"}
CODE_EXT = {".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".go", ".rs", ".java", ".kt", ".rb", ".php", ".cs",
            ".swift", ".scala", ".dart", ".ex", ".vue", ".svelte"}
OUTLINE_RE = re.compile(
    r"^\s*(?:(?:async\s+)?def\s+\w+|class\s+\w+|(?:export\s+)?(?:default\s+)?(?:async\s+)?function\*?\s+\w+|"
    r"export\s+(?:default\s+)?(?:abstract\s+)?(?:class|interface|type|const|enum)\s+\w+|"
    r"func\s+(?:\([^)]*\)\s*)?\w+|(?:pub\s+)?(?:async\s+)?fn\s+\w+|(?:pub\s+)?(?:struct|trait|impl|enum)\s+\w+|"
    r"@(?:app|router)\.(?:get|post|put|delete|route)\b)"
)
CORE_HINT = re.compile(r"(core|engine|agent|pipeline|runner|loop|graph|workflow|model|service|api|router|handler|"
                       r"strategy|backtest|trade|tool|plugin|config|client|session)", re.I)


class RepoSourceError(RuntimeError):
    pass


def clone(repo: str, dest: Path, timeout: int = CLONE_TIMEOUT) -> Path:
    """淺 clone；大型 blob 不下載（--filter），避免吃掉磁碟與時間。"""
    target = dest / repo.replace("/", "__")
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"}
    cmd = ["git", "clone", "--depth", "1", "--single-branch", "--no-tags", "--filter=blob:limit=512k",
           f"https://github.com/{repo}.git", str(target)]
    try:
        done = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise RepoSourceError(f"git clone 超過 {timeout} 秒") from e
    if done.returncode != 0:
        raise RepoSourceError(f"git clone 失敗：{(done.stderr or done.stdout).strip()[-300:]}")
    return target


def _walk(root: Path) -> list[Path]:
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for f in sorted(filenames):
            p = Path(dirpath) / f
            if p.is_symlink() or f in LOCK_FILES:
                continue
            out.append(p)
    return out


def _is_text(p: Path) -> bool:
    name = p.name.lower()
    if p.suffix.lower() not in TEXT_EXT and name not in MANIFEST_NAMES:
        return False
    try:
        size = p.stat().st_size
        if size == 0 or size > 2_000_000:
            return False
        with p.open("rb") as fh:
            return b"\0" not in fh.read(2048)
    except OSError:
        return False


def _tree(files: list[Path], root: Path) -> str:
    rels = [str(p.relative_to(root)) for p in files]
    if len(rels) <= TREE_MAX_ENTRIES:
        return "\n".join(rels)
    # 檔案太多：前兩層目錄只列檔案數
    counts: dict[str, int] = {}
    shallow: list[str] = []
    for r in rels:
        parts = r.split("/")
        if len(parts) <= 2:
            shallow.append(r)
        else:
            key = "/".join(parts[:2]) + "/"
            counts[key] = counts.get(key, 0) + 1
    lines = shallow[:TREE_MAX_ENTRIES] + [f"{d}  （{n} 個檔案）" for d, n in sorted(counts.items())]
    return "\n".join(lines[: TREE_MAX_ENTRIES * 2])


def _read(p: Path, max_chars: int = FILE_MAX_CHARS, max_lines: int = FILE_MAX_LINES) -> str:
    text = p.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    cut = len(lines) > max_lines or len(text) > max_chars
    text = "\n".join(lines[:max_lines])[:max_chars]
    return text + ("\n…（以下截斷）" if cut else "")


def _rank(rel: str) -> tuple[int, int, int]:
    low = rel.lower()
    name = low.rsplit("/", 1)[-1]
    ext = "." + name.rsplit(".", 1)[-1] if "." in name else ""
    depth = low.count("/")
    if any(re.search(pat, low) for pat in DOC_PATTERNS):
        tier = 0
    elif name in MANIFEST_NAMES and depth <= 1:
        tier = 1
    elif any(re.search(pat, low) for pat in ENTRY_PATTERNS) and depth <= 3 and not LOW_DIRS.search(low):
        tier = 2
    elif ext in CODE_EXT and not LOW_DIRS.search(low) and "test" not in name:
        tier = 3
    else:  # 文件、腳本、工具/範例/測試目錄、設定檔
        tier = 4 if ext not in SCRIPT_EXT else 5
    return tier, 0 if CORE_HINT.search(name) else 1, depth


def _outline(p: Path) -> list[str]:
    try:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    out = [ln.rstrip()[:140] for ln in lines if OUTLINE_RE.match(ln)]
    return out[:OUTLINE_MAX_LINES] + (["…"] if len(out) > OUTLINE_MAX_LINES else [])


def _boost_mentioned(candidates: list[Path], root: Path) -> list[Path]:
    """被說明文件或進入點提到（import、檔名、模組名）的程式檔排在同層其他檔案之前。"""
    head = [p for p in candidates if _rank(str(p.relative_to(root)))[0] <= 2]
    blob = ""
    for p in head[:20]:
        try:
            blob += p.read_text(encoding="utf-8", errors="replace")[:20000].lower() + "\n"
        except OSError:
            continue

    def mentioned(p: Path) -> bool:
        stem = p.stem.lower()
        return len(stem) >= 3 and stem not in ("__init__", "index", "utils", "util") and \
            re.search(rf"(?<![\w-]){re.escape(stem)}(?![\w-])", blob) is not None

    def key(p: Path) -> tuple:
        tier, hint, depth = _rank(str(p.relative_to(root)))
        return (tier, 0 if tier == 3 and mentioned(p) else 1, hint, depth)
    return sorted(candidates, key=key)


def build_context(root: Path, budget_chars: int) -> tuple[str, list[str]]:
    """回傳（給 LLM 的摘錄文字, 收錄的檔案清單；只列大綱的檔案以「（大綱）」標註）。"""
    files = _walk(root)
    tree = _tree(files, root)
    parts = [f"## 檔案樹（共 {len(files)} 個檔案）\n```\n{tree}\n```"]
    used = len(parts[0])
    included: list[str] = []
    candidates = sorted((p for p in files if _is_text(p)), key=lambda p: _rank(str(p.relative_to(root))))
    candidates = _boost_mentioned(candidates, root)

    # 第一輪：完整內容（截斷），用到預算的 FULL_SHARE
    full_budget = int(budget_chars * FULL_SHARE)
    for p in candidates:
        rel = str(p.relative_to(root))
        is_doc = _rank(rel)[0] == 0
        try:
            body = _read(p, DOC_MAX_CHARS if is_doc else FILE_MAX_CHARS, 400 if is_doc else FILE_MAX_LINES)
        except OSError:
            continue
        block = f"## 檔案：{rel}\n```\n{body}\n```"
        if used + len(block) > full_budget:
            if full_budget - used < 1200:
                break
            continue  # 放不下的大檔跳過，繼續塞小檔
        parts.append(block)
        used += len(block)
        included.append(rel)

    # 第二輪：其餘程式檔只放函式/類別大綱，讓模型知道還有哪些模組與職責
    taken = set(included)
    outline_parts: list[str] = []
    for p in candidates:
        rel = str(p.relative_to(root))
        if rel in taken or p.suffix.lower() not in CODE_EXT:
            continue
        lines = _outline(p)
        if not lines:
            continue
        block = f"### {rel}\n" + "\n".join(lines)
        if used + len(block) + 40 > budget_chars:
            continue
        outline_parts.append(block)
        used += len(block) + 1
        included.append(f"{rel}（大綱）")
    if outline_parts:
        parts.append("## 其他程式檔的函式／類別大綱\n```\n" + "\n\n".join(outline_parts) + "\n```")
    return "\n\n".join(parts), included


def snapshot(repo: str, budgets: list[int]) -> list[tuple[str, list[str]]]:
    """clone 一次，依每個字元預算各組一份摘錄（由大到小），然後刪除暫存目錄。"""
    tmp = Path(tempfile.mkdtemp(prefix="repo-atlas-"))
    try:
        root = clone(repo, tmp)
        return [build_context(root, b) for b in sorted(set(budgets), reverse=True)]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
