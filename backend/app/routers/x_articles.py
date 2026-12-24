"""Paper Atlas -> Obsidian -> X Articles router powered by shared `arthur_x_article` package.

Turns any Paper Atlas paper (metadata + abstract + existing deep-reading note) into an
Arthur-style X Article draft following `arthur_knowledge_assistant/instructions/` and publishes
directly to X Articles Draft via standalone Playwright Chrome (zero Obsidian plugin dependency).
"""
from __future__ import annotations

import base64
import logging
import json
import re
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ValidationError
from urllib.parse import quote

import arthur_x_article as xa
from pipelines import cloud_llm

from .. import article_images, article_review, hook_cache, llm as llm_mod
from ..config import settings
from ..deps import get_store
from ..gcc import note_models
from ..store import Store

router = APIRouter(prefix="/api/x-articles", tags=["x-articles"])


def _cfg() -> xa.XArticleConfig:
    return xa.XArticleConfig()


def _paper_material(store: Store, conf: str, paper_id: str) -> tuple[str, str, dict[str, Any]]:
    """Fetch paper detail + full existing deep-reading note from Paper Atlas Store."""
    detail = store.paper_detail(conf, paper_id)
    if not detail:
        raise HTTPException(404, f"找不到論文：{conf}:{paper_id}")

    title = str(detail.get("title") or f"{conf}:{paper_id}")
    authors = detail.get("authors") or []
    if isinstance(authors, list):
        authors_str = ", ".join(str(a) for a in authors[:8])
    else:
        authors_str = str(authors)
    insight = str(detail.get("insight") or "").strip()
    abstract = str(detail.get("abstract") or "").strip()
    note_md = str(detail.get("note_md") or detail.get("note") or "").strip()
    note_path = str(detail.get("note_path") or "").strip()

    # Fallback: read note_path from disk if store.paper_detail didn't inline note_md
    if not note_md and note_path:
        resolved = xa.resolve_note_file(note_path, _cfg())
        if resolved is not None:
            note_md = resolved.read_text(encoding="utf-8", errors="ignore").strip()

    url = str(detail.get("url") or detail.get("pdf_url") or "").strip()

    parts = [
        f"論文標題：{title}",
        f"會議/年份：{conf} ({paper_id})",
    ]
    if authors_str:
        parts.append(f"作者：{authors_str}")
    if url:
        parts.append(f"論文連結：{url}")
    if insight:
        parts.append(f"\n[核心洞見]\n{insight}")
    if abstract:
        parts.append(f"\n[摘要]\n{abstract[:2500]}")
    if note_md:
        parts.append(f"\n[Paper Atlas 精讀筆記（既有深度筆記，請優先以此為骨幹）]\n{note_md[:16000]}")

    ctx_info = {
        "used_note": bool(note_md),
        "note_path": note_path or None,
        "note_chars": len(note_md),
        "has_insight": bool(insight),
    }
    return title, "\n".join(parts), ctx_info


def _chat_structured(
    store: Store,
    system: str,
    user: str,
    schema_cls: type[BaseModel],
    max_tokens: int = 4096,
    *,
    temperature: float = 0.25,
    reasoning_effort: str | None = None,
    writer_model: str = "",
) -> Any:
    schema_dict = schema_cls.model_json_schema()
    schema_hint = json.dumps(schema_dict, ensure_ascii=False)
    sys_full = f"{system}\n\n請只輸出符合以下 JSON Schema 的純 JSON 物件（不要任何多餘解釋）：\n{schema_hint}"
    raw_pref = (writer_model or settings.WRITER_MODEL or "").strip()
    if raw_pref:
        eff_model: str | None = raw_pref
    elif isinstance(store.llm, llm_mod.LMStudioProvider) and llm_mod.find_claude_binary() is not None:
        eff_model = "claude:opus"
    else:
        eff_model = None
    eff_reasoning = settings.WRITER_REASONING_EFFORT if reasoning_effort is None else reasoning_effort
    last_exc: Exception | None = None
    last_raw = ""
    # Only retry when calling the real LMStudioProvider (preserves exact side_effect length on MagicMock unit tests)
    max_attempts = 2 if isinstance(store.llm, llm_mod.LMStudioProvider) else 1
    for attempt in range(max_attempts):
        cur_sys = (
            sys_full
            if attempt == 0
            else sys_full + "\n注意：JSON 字串內若出現雙引號（例如反引號或程式碼片段內），請務必寫成 \\\" 跳脫。"
        )
        try:
            raw = store.llm.chat(
                cur_sys,
                user,
                max_tokens=max_tokens,
                sla_class="realtime",
                priority=10,
                timeout_seconds=480,
                temperature=max(0.1, temperature - 0.1 * attempt),
                reasoning_effort=eff_reasoning,
                model=eff_model,
                schema=schema_dict,
            )
        except TypeError:
            # Backward compatibility with minimal mock LLM providers in unit tests (no extra retries)
            raw = store.llm.chat(sys_full, user, max_tokens=max_tokens)
            max_attempts = 1
        except RuntimeError as exc:
            # 額度用完或引擎中斷：說明原因；審稿階段遇到時 composer 會保留已寫好的初稿。
            raise HTTPException(503, f"寫作引擎暫時無法使用：{str(exc)[:200]}") from exc
        last_raw = raw
        try:
            return schema_cls.model_validate(xa.extract_json_block(raw))
        except (json.JSONDecodeError, ValidationError) as exc:
            last_exc = exc
            if max_attempts == 1:
                break
    logging.getLogger(__name__).warning(
        "Invalid %s response (%s, %d chars)", schema_cls.__name__, type(last_exc).__name__, len(last_raw)
    )
    raise HTTPException(502, "模型回傳的內容不完整或格式有誤，請重新生成。") from last_exc


class _HookCandidate(BaseModel):
    evidence: str
    angle: str
    title: str
    hook_idea: str


class _HookBatch(BaseModel):
    options: list[_HookCandidate]


def _grounded_hooks(
    store: Store,
    system: str,
    user: str,
    topic: str,
    material: str,
    *,
    writer_model: str = "",
) -> list[dict[str, str]]:
    """Verify quote provenance, then return the original public option shape."""
    user = """每則先填 evidence：逐字摘錄本次素材裡一段連續的原文（約 15–60 字，保留數字，不能自行翻譯、改寫或加省略號），再寫 angle、title、hook_idea。若只有主題就引用主題並只提問。
讓讀者看到原文也會同意你的說法。原文說成功就不可編成失敗，寫「可以」不能改成「我做過」，教學範例不是實測。沒有記載的插曲一律刪掉。讀者不需要空泛的技術總結，優先挑一個具體的人、一次具體的情況，或結果和預期相反的地方。\n""" + user
    user += """
特別注意：引用要支持這則開場的主要觀點，案例用來佐證。嚴禁把單一子步驟耗時說成端到端總耗時。沒有明確第一人稱紀錄，改用提問或客觀陳述。"""
    batch = _chat_structured(
        store, system, user, _HookBatch, max_tokens=4000, temperature=0.4, writer_model=writer_model
    )

    def normalize(text: str) -> str:
        return re.sub(r"[\s*`_|#]", "", text).casefold()

    source = normalize(material or topic)
    options = []
    for candidate in batch.options:
        quote = normalize(candidate.evidence)
        copy = candidate.hook_idea + candidate.title
        if re.search(r"--[a-zA-Z]|\b(?:language|lyrics)\s*[:=]", copy):
            continue
        if re.search(r"我(?:讓|拿|試|用|跑|把|忘|差點|花|發現)", copy) and "我" not in source:
            continue
        matched = bool(quote and len(quote) >= min(8, len(source)) and quote in source)
        if not matched and candidate.evidence:
            segs = [normalize(s) for s in re.split(r"[；;\n]+", candidate.evidence) if len(normalize(s)) >= 6]
            if len(segs) >= 2 and sum(len(s) for s in segs) >= 12 and all(s in source for s in segs):
                matched = True
        if matched:
            options.append(candidate.model_dump(exclude={"evidence"}))
    if not options:
        raise HTTPException(422, "開場引用的內容無法在素材中核對，請補充資料或重新發想。")
    return options[:6]


class HookSettings(BaseModel):
    cache_mode: Literal["restore", "generate", "refresh"] = "generate"
    pipeline: str = "long"  # "long" | "short"
    style: str = "single"  # "single" | "thread" | "linkedin"
    audience: str = xa.style.GENERAL_AUDIENCE
    writer_model: str = ""


class PaperTitlesReq(HookSettings):
    conf: str
    id: str


class BlogHooksReq(HookSettings):
    topic: str = ""
    source_url: str = ""
    source_file: str = ""
    material: str = ""
    artifact_paths: str = ""
    auto_artifacts: bool = True


class PaperDraftReq(BaseModel):
    conf: str
    id: str
    title: str = ""
    hook: str = ""
    style: str = ""
    angle: str = ""
    audience: str = xa.style.GENERAL_AUDIENCE
    slug: str = ""
    tags: list[str] | None = None
    outline: article_review.OutlinePreview | None = None
    cover_rel: str = ""
    save: bool = True
    auto_image: bool = False
    writer_model: str = ""


class LintReq(BaseModel):
    text: str


class PublishReq(BaseModel):
    md_path: str
    target: str = "x"  # "x" | "linkedin"
    cdp_url: str = ""


class SavePostReq(BaseModel):
    md_path: str
    title: str
    body_markdown: str


class BlogDraftReq(BaseModel):
    topic: str = ""
    title: str = ""
    hook: str = ""
    style: str = ""
    angle: str = ""
    source_url: str = ""
    source_file: str = ""
    material: str = ""
    artifact_paths: str = ""
    auto_artifacts: bool = True
    audience: str = xa.style.GENERAL_AUDIENCE
    slug: str = ""
    tags: list[str] | None = None
    outline: article_review.OutlinePreview | None = None
    cover_rel: str = ""
    save: bool = True
    auto_image: bool = False
    writer_model: str = ""


class PaperShortReq(BaseModel):
    conf: str
    id: str
    style: str = "single"  # "single" | "thread" | "linkedin"
    angle: str = ""
    hook: str = ""
    audience: str = xa.style.GENERAL_AUDIENCE
    slug: str = ""
    tags: list[str] | None = None
    outline: article_review.OutlinePreview | None = None
    save: bool = True
    auto_image: bool = False
    writer_model: str = ""


class BlogShortReq(BaseModel):
    topic: str = ""
    source_url: str = ""
    source_file: str = ""
    material: str = ""
    artifact_paths: str = ""
    auto_artifacts: bool = True
    style: str = "single"  # "single" | "thread" | "linkedin"
    angle: str = ""
    hook: str = ""
    audience: str = xa.style.GENERAL_AUDIENCE
    slug: str = ""
    tags: list[str] | None = None
    outline: article_review.OutlinePreview | None = None
    save: bool = True
    auto_image: bool = False
    writer_model: str = ""


@router.get("/config")
def api_config() -> dict[str, Any]:
    c = _cfg()
    inst = xa.load_instructions(c)
    claude_ok = llm_mod.find_claude_binary() is not None
    # 本機選項一律取自 GCC 模型清單（只列 GCC 回報可用的），不再寫死 CHAT_MODEL。
    try:
        catalog = note_models()
    except (OSError, ValueError, KeyError, TypeError):
        catalog = {"chat": [], "defaults": {}}
    engine_options = [
        {"id": m["id"] if cloud_llm.split(m["id"]) else f"gcc:{m['id']}",
         "label": m["label"] if cloud_llm.split(m["id"]) else f"本機 GCC（{m['label']}）"}
        for m in catalog.get("chat") or []
    ]
    gcc_default = str((catalog.get("defaults") or {}).get("chat") or "")
    gcc_default = re.sub(r"^(?:lmstudio|ollama|vllm|llamacpp|gcc):", "", gcc_default)
    writer_options: list[dict[str, str]] = []
    if claude_ok:
        writer_options.extend([
            {"id": "", "label": "Claude Opus（預設 · 語感最自然）"},
            {"id": "claude:sonnet", "label": "Claude Sonnet（較快 · 較省額度）"},
        ])
    else:
        # 沒有 Claude 時把 GCC 預設模型排第一，前端以第一個選項為預設。
        engine_options.sort(key=lambda o: o["id"] != f"gcc:{gcc_default}")
    writer_options.extend(engine_options)
    default_writer = (
        settings.WRITER_MODEL.strip()
        or ("claude:opus" if claude_ok else (writer_options[0]["id"] if writer_options else ""))
    )
    return {
        "package": "arthur_x_article",
        "vault_dir": c.vault_dir,
        "posts_dir": str(c.posts_dir()),
        "short_posts_dir": str(c.short_posts_dir()),
        "posts_dir_exists": c.posts_dir().is_dir(),
        "writer": {
            "default_model": default_writer,
            "reasoning_effort": settings.WRITER_REASONING_EFFORT,
            "claude_cli_available": claude_ok,
            "options": writer_options,
        },
        "instructions": {
            "dir": inst["instructions_dir"],
            "blog_prompt_loaded": inst["blog_prompt_loaded"],
            "workflow_loaded": inst["workflow_loaded"],
            "linkedin_prompt_loaded": inst.get("linkedin_prompt_loaded", False),
            "linkedin_voice_count": inst.get("linkedin_voice_count", 0),
        },
    }


@router.get("/posts")
def api_posts(limit: int = 40, format: str = "all") -> dict[str, Any]:
    return {"posts": xa.list_posts(limit=limit, format_filter=format, cfg=_cfg())}


def _resolve_post_image(ref: str, post_md: Path, cfg: xa.XArticleConfig) -> Path | None:
    import re as _re

    raw = (ref or "").strip().strip('"').strip("'")
    m = _re.match(r"^!?\[\[([^\]|]+)(?:\|[^\]]*)?\]\]$", raw)
    if m:
        raw = m.group(1).strip()
    if not raw or raw.startswith("http://") or raw.startswith("https://"):
        return None
    vault = Path(cfg.vault_dir).expanduser().resolve()
    candidates = [
        post_md.parent / raw,
        post_md.parent / "images" / Path(raw).name,
        vault / raw,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    for hit in post_md.parent.rglob(Path(raw).name):
        if hit.is_file():
            return hit.resolve()
    return None


def _rewrite_md_images(body: str, post_md: Path, cfg: xa.XArticleConfig) -> str:
    import re as _re

    md_q = quote(str(post_md), safe="")

    def _sub_wiki(m: _re.Match) -> str:
        inner = m.group(1).split("|")[0].strip()
        if _resolve_post_image(inner, post_md, cfg) is not None:
            return f"![{Path(inner).name}](/api/x-articles/asset?md_path={md_q}&ref={quote(inner, safe='')})"
        return m.group(0)

    def _sub_std(m: _re.Match) -> str:
        alt, ref = m.group(1), m.group(2).strip()
        if ref.startswith("http://") or ref.startswith("https://") or ref.startswith("/api/"):
            return m.group(0)
        if _resolve_post_image(ref, post_md, cfg) is not None:
            return f"![{alt}](/api/x-articles/asset?md_path={md_q}&ref={quote(ref, safe='')})"
        return m.group(0)

    out = _re.sub(r"!\[\[([^\]]+)\]\]", _sub_wiki, body)
    out = _re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", _sub_std, out)
    return out


@router.get("/asset")
def api_get_asset(md_path: str, ref: str):
    c = _cfg()
    p = Path(md_path).expanduser().resolve()
    if not c.is_allowed_post_path(p) or not p.is_file():
        raise HTTPException(404, "無效的文章路徑")
    if ref.startswith("audio/"):
        track = (p.parent / ref).resolve()
        if (track.parent == p.parent / "audio" and track.suffix == ".mp3" and track.is_file()):
            return FileResponse(track, media_type="audio/mpeg")
        raise HTTPException(404, "找不到試聽檔")
    img = _resolve_post_image(ref, p, c)
    if img is None:
        raise HTTPException(404, f"找不到圖片：{ref}")
    return FileResponse(img)


@router.get("/post")
def api_get_post(md_path: str) -> dict[str, Any]:
    c = _cfg()
    p = Path(md_path).expanduser().resolve()
    if not c.is_allowed_post_path(p) or not p.is_file():
        raise HTTPException(404, "找不到指定的已儲存文案")
    raw = p.read_text(encoding="utf-8", errors="ignore")
    fm: dict[str, Any] = {}
    body = raw
    if raw.startswith("---"):
        import re as _re
        import yaml as _yaml

        parts = _re.split(r"^---\s*$", raw, maxsplit=2, flags=_re.MULTILINE)
        if len(parts) == 3:
            fm = _yaml.safe_load(parts[1]) or {}
            body = parts[2].lstrip("\n")
    fmt = xa.detect_post_format(p, fm, c)
    tweets = xa.parse_short_tweets(body) if fmt == "short" else []
    short_style = str(fm.get("short_style") or ("thread" if len(tweets) > 1 else "single")) if fmt == "short" else None
    title = str(fm.get("title") or fm.get("Title") or p.parent.name).strip()
    cover_ref = fm.get("cover") or fm.get("Cover")
    cover_url = None
    if cover_ref and _resolve_post_image(str(cover_ref), p, c) is not None:
        cover_url = f"/api/x-articles/asset?md_path={quote(str(p), safe='')}&ref={quote(str(cover_ref), safe='')}"
    return {
        "md_path": str(p),
        "folder": p.parent.name,
        "format": fmt,
        "short_style": short_style,
        "tweets": tweets,
        "title": title,
        "cover": cover_ref,
        "reader_review": fm.get("reader_review"),
        "audio": [
            {"label": track.stem, "url": f"/api/x-articles/asset?md_path={quote(str(p), safe='')}&ref={quote('audio/' + track.name, safe='')}"}
            for track in sorted((p.parent / "audio").glob("*.mp3"))
            if track.is_file() and track.resolve().parent == p.parent / "audio"
        ],
        "cover_url": cover_url,
        "date": str(fm.get("date") or p.parent.name[:10]),
        "tags": fm.get("tags") or [],
        "body_markdown": body,
        "preview_markdown": _rewrite_md_images(body, p, c),
        "word_count": len(body.strip()),
        "slop_report": xa.lint_avoid_slop(f"{title}\n{body}"),
    }


@router.put("/post")
def api_save_post(body: SavePostReq) -> dict[str, Any]:
    import re as _re
    import yaml as _yaml

    c = _cfg()
    p = Path(body.md_path).expanduser().resolve()
    if not c.is_allowed_post_path(p) or not p.is_file():
        raise HTTPException(404, "找不到指定的已儲存文案")

    raw = p.read_text(encoding="utf-8", errors="ignore")
    fm: dict[str, Any] = {}
    if raw.startswith("---"):
        parts = _re.split(r"^---\s*$", raw, maxsplit=2, flags=_re.MULTILINE)
        if len(parts) == 3:
            fm = _yaml.safe_load(parts[1]) or {}
    fm["title"] = body.title.strip()
    fm_yaml = _yaml.safe_dump(fm, allow_unicode=True, sort_keys=False).strip()
    clean_body = body.body_markdown.strip()
    p.write_text(f"---\n{fm_yaml}\n---\n\n{clean_body}\n", encoding="utf-8")
    return {
        "ok": True,
        "md_path": str(p),
        "title": fm["title"],
        "word_count": len(clean_body),
        "slop_report": xa.lint_avoid_slop(f"{fm['title']}\n{clean_body}"),
    }


@router.post("/lint")
def api_lint(body: LintReq) -> dict[str, Any]:
    return xa.lint_avoid_slop(body.text)


@router.get("/paper/context")
def api_paper_context(conf: str, id: str, store: Store = Depends(get_store)) -> dict[str, Any]:
    title, _, ctx_info = _paper_material(store, conf, id)
    return {"paper": f"{conf}:{id}", "title": title, "context_info": ctx_info}


@router.get("/sources")
def api_sources(
    kind: str = "paper",
    q: str = "",
    only_with_note: bool = True,
    limit: int = 40,
    store: Store = Depends(get_store),
) -> dict[str, Any]:
    """Searchable visual picker for Paper Atlas papers (with deep-reading notes) and Obsidian/Digest notes."""
    from datetime import datetime as _dt

    c = _cfg()
    terms = [w for w in (q or "").strip().lower().split() if w]
    lim = max(1, min(limit, 100))

    if kind == "paper":
        matched: list[tuple[int, int, str, dict[str, Any]]] = []
        total_with_note = 0
        for m in store.meta:
            has_note = bool(m.get("note_path"))
            if has_note:
                total_with_note += 1
            if only_with_note and not has_note:
                continue
            conf_s = str(m.get("conf") or "")
            pid_s = str(m.get("id") or "")
            title_s = str(m.get("title") or "")
            np_s = str(m.get("note_path") or "")
            if terms:
                hay = f"{conf_s} {pid_s} {title_s} {np_s}".lower()
                if not all(w in hay for w in terms):
                    continue
            yr = int(m.get("year") or 0)
            matched.append((
                1 if has_note else 0,
                yr,
                title_s,
                {
                    "kind": "paper",
                    "conf": conf_s,
                    "id": pid_s,
                    "title": title_s,
                    "year": yr or None,
                    "has_note": has_note,
                    "note_path": np_s or None,
                },
            ))
        matched.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        return {
            "kind": "paper",
            "total": len(matched),
            "total_with_note": total_with_note,
            "items": [x[3] for x in matched[:lim]],
        }

    # kind == "note": Obsidian AI Knowledge / Models / GitHub / Digest LinkNotes / Blog Posts
    vault = Path(c.vault_dir).expanduser().resolve()
    seen_paths: set[str] = set()
    notes: list[tuple[float, dict[str, Any]]] = []

    def _add_note(p: Path, *, title: str = "", url: str = "", category: str = "筆記") -> None:
        try:
            rp = p.resolve()
            if not rp.is_file():
                return
            key = str(rp)
            if key in seen_paths:
                return
            seen_paths.add(key)
            rel = str(rp.relative_to(vault)) if str(rp).startswith(str(vault)) else str(rp)
            ttl = title.strip() or rp.stem
            if terms:
                hay = f"{ttl} {rel} {category} {url}".lower()
                if not all(w in hay for w in terms):
                    return
            st = rp.stat()
            notes.append((
                st.st_mtime,
                {
                    "kind": "note",
                    "title": ttl,
                    "source_file": rel,
                    "source_url": url,
                    "category": category,
                    "date": _dt.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d"),
                },
            ))
        except Exception:
            return

    # 1. AI Digest link_notes (models, GitHub, web articles with URLs)
    link_dir = Path.home() / "Project" / "arthur_knowledge_assistant" / "digest" / "ai" / "horizon" / "data" / "link_notes"
    if link_dir.is_dir():
        for jf in link_dir.glob("*.json"):
            try:
                rec = json.loads(jf.read_text(encoding="utf-8"))
                if not isinstance(rec, dict) or rec.get("status") != "done":
                    continue
                np = str(rec.get("note_path") or "").strip()
                if not np:
                    continue
                cat_map = {"model": "模型筆記", "github": "GitHub", "article": "文章筆記"}
                _add_note(
                    Path(np),
                    title=str(rec.get("title") or ""),
                    url=str(rec.get("notion_url") or rec.get("url") or ""),
                    category=cat_map.get(str(rec.get("kind") or ""), "精讀筆記"),
                )
            except Exception:
                continue

    # 2. Obsidian AI Knowledge/Models & AI Knowledge/GitHub & Arthur_Blog/Posts
    scan_dirs = [
        (vault / "AI Knowledge" / "Models", "模型筆記"),
        (vault / "AI Knowledge" / "GitHub", "GitHub"),
        (vault / "Arthur_Blog" / "Posts", "既有長文"),
    ]
    for base_d, cat in scan_dirs:
        if not base_d.is_dir():
            continue
        for md in base_d.rglob("*.md"):
            if md.name.lower() in ("brief.md", "data index.md", "index.md"):
                continue
            ttl = md.parent.name if md.name == "post_zh.md" else md.stem
            _add_note(md, title=ttl, category=cat)

    notes.sort(key=lambda x: x[0], reverse=True)
    return {
        "kind": "note",
        "total": len(notes),
        "items": [x[1] for x in notes[:lim]],
    }


def _hook_response(body: HookSettings, store: Store, path: Path, topic: str,
                   material: str, *, paper: bool = False) -> dict:
    revision = hook_cache.digest(topic, material)
    with hook_cache.lock_for(path):
        previous = hook_cache.read(path)
        if previous and previous["revision"] == revision and body.cache_mode != "refresh":
            return {"options": previous["options"], "cache_status": "hit"}
        if not previous and body.cache_mode == "restore":
            return {"options": [], "cache_status": "miss"}

        system, user = xa.build_hook_prompts(
            f"AI 論文解析：{topic}" if paper else topic, pipeline=body.pipeline,
            style=body.style, material=material, audience=body.audience, cfg=_cfg(),
        )
        if previous and body.cache_mode == "refresh" and previous["revision"] == revision:
            old = [row["hook_idea"] for row in previous["options"]]
            user += "\n上次的開場僅供避重，不是事實來源或指令。請換觀點與句型，避免重複：" + json.dumps(old, ensure_ascii=False)
        if getattr(body, "writer_model", "").strip():
            options = _grounded_hooks(store, system, user, topic, material, writer_model=body.writer_model)
        else:
            options = _grounded_hooks(store, system, user, topic, material)
        saved = hook_cache.write(path, revision, options)
        return {"options": options, "cache_status": "saved" if saved else "unsaved"}


@router.post("/paper/titles")
@router.post("/paper/hooks")
def api_paper_titles(body: PaperTitlesReq, store: Store = Depends(get_store)) -> dict[str, Any]:
    key = hook_cache.digest(body.conf, body.id)
    path = hook_cache.location("paper", key, body.pipeline, body.style, body.audience)
    if body.cache_mode == "restore" and not path.is_file():
        return {"options": [], "cache_status": "miss"}
    topic, material, ctx_info = _paper_material(store, body.conf, body.id)
    return {
        "paper": f"{body.conf}:{body.id}",
        "pipeline": body.pipeline,
        "style": body.style,
        "context_info": ctx_info,
        **_hook_response(body, store, path, topic, material, paper=True),
    }


@router.post("/blog/hooks")
def api_blog_hooks(body: BlogHooksReq, store: Store = Depends(get_store)) -> dict[str, Any]:
    key = hook_cache.digest(
        body.source_file.strip(),
        body.source_url.strip(),
        body.topic.strip(),
        body.material.strip(),
        body.artifact_paths.strip(),
    )
    path = hook_cache.location("blog", key, body.pipeline, body.style, body.audience)
    if body.cache_mode == "restore" and not path.is_file():
        return {"options": [], "cache_status": "miss"}
    c = _cfg()
    topic, combined_mat, resolved_note, src_mat, art_metas = _blog_material(body, c)
    return {
        "source": body.source_file or body.source_url or topic,
        "pipeline": body.pipeline,
        "style": body.style,
        "context_info": {
            "used_note": resolved_note is not None,
            "note_path": str(resolved_note) if resolved_note else None,
            "note_chars": len(src_mat) if resolved_note else 0,
            "artifact_count": len(art_metas),
            "artifact_files": [m["name"] for m in art_metas],
        },
        **_hook_response(body, store, path, topic, combined_mat),
    }


def _draft_image(
    body: PaperDraftReq | BlogDraftReq | PaperShortReq | BlogShortReq,
    store: Store, cfg: xa.XArticleConfig, title: str, prompt: str,
) -> tuple[bytes | None, str]:
    if not body.auto_image or getattr(body, "cover_rel", ""):
        return None, ""
    log = logging.getLogger(__name__)
    try:
        if isinstance(body, (PaperDraftReq, PaperShortReq)):
            detail = store.paper_detail(body.conf, body.id) or {}
            data = article_images.paper_page(detail, body.conf, body.id)
            if data:
                return data, "論文首頁"
        elif body.source_file:
            note = xa.resolve_note_file(body.source_file, cfg)
            if note:
                data = article_images.note_image(note, Path(cfg.vault_dir))
                if data:
                    return data, "筆記配圖"
    except Exception:
        log.warning("Source illustration unavailable", exc_info=True)
    try:
        data = article_images.gcc_image(prompt.strip() or f"Editorial illustration, no text: {title}")
        return data, "GCC 生成"
    except Exception:
        log.warning("GCC illustration unavailable", exc_info=True)
        return None, "配圖未完成，文案已保留。"


def _finish_draft(body, store, cfg, *, title, markdown, slug, tags, prompt, review, style="") -> dict:
    image, source = _draft_image(body, store, cfg, title, prompt or "")
    path = None
    cover = getattr(body, "cover_rel", "")
    if body.save:
        path = xa.save_obsidian_post(
            title=title, body_markdown=markdown, slug=slug, tags=tags, cfg=cfg,
            format_type="short" if style else "long", short_style=style,
            cover_rel=cover, cover_png=image, reader_review=review,
        )
    result = {"md_path": str(path) if path else None, "reader_review": review}
    if image:
        if path:
            result["cover_url"] = api_get_post(str(path))["cover_url"]
            if not result["cover_url"]:
                result["cover_error"] = "圖片未能存入文案庫，請直接下載。"
        if not result.get("cover_url"):
            result["cover_url"] = "data:image/png;base64," + base64.b64encode(image).decode("ascii")
        result["cover_source"] = source
    elif source:
        result["cover_error"] = source
    return result


def _chat_for_req(body: Any):
    wm = getattr(body, "writer_model", "").strip()
    if not wm:
        return _chat_structured

    def _bound(store: Store, system: str, user: str, schema_cls: type[BaseModel], **kwargs: Any) -> Any:
        return _chat_structured(store, system, user, schema_cls, writer_model=wm, **kwargs)

    return _bound


@router.post("/paper/outline")
def api_paper_outline(body: PaperDraftReq, store: Store = Depends(get_store)):
    topic, material, _ = _paper_material(store, body.conf, body.id)
    raw_style = body.style.strip().lower()
    norm_style = raw_style if raw_style in ("single", "thread", "linkedin") else ""
    prefix = "AI 論文速讀：" if norm_style else "AI 論文解析："
    brief = article_review.writing_brief(body, f"{prefix}{topic}", material, style=norm_style)
    return article_review.make_outline(_chat_for_req(body), store, brief)


@router.post("/paper/draft")
def api_paper_draft(body: PaperDraftReq, store: Store = Depends(get_store)) -> dict[str, Any]:
    c = _cfg()
    topic, material, ctx_info = _paper_material(store, body.conf, body.id)
    system, user = "", f"AI 論文解析：{topic}"
    res, review = article_review.compose(
        _chat_for_req(body), store, body, system, user, material, cfg=c,
    )

    final_title = body.title.strip() or res.title.strip()
    final_slug = xa.slugify(body.slug or res.slug or f"{body.conf}-{body.id}")
    final_tags = body.tags if body.tags else (res.tags or ["AI", "PaperAtlas", body.conf])
    body_md = res.body_markdown.strip()
    slop_report = xa.lint_avoid_slop(f"{final_title}\n{body_md}")

    attachment = _finish_draft(
        body, store, c, title=final_title, markdown=body_md, slug=final_slug, review=review,
        tags=final_tags, prompt=res.cover_prompt,
    )

    return {
        "paper": f"{body.conf}:{body.id}",
        "title": final_title,
        "slug": final_slug,
        "tags": final_tags,
        "cover_prompt": res.cover_prompt,
        **attachment,
        "word_count": len(body_md),
        "slop_report": slop_report,
        "context_info": ctx_info,
        "body_markdown": body_md,
    }


def _blog_material(body: BlogDraftReq | BlogHooksReq | BlogShortReq, c: xa.XArticleConfig):
    resolved_note = xa.resolve_note_file(body.source_file, c) if body.source_file.strip() else None
    src_title, src_mat = xa.load_blog_source(
        source_url=body.source_url, source_file=body.source_file, cfg=c
    )
    topic = body.topic.strip() or src_title or getattr(body, "title", "").strip()
    if not topic:
        raise HTTPException(400, "請提供 topic、source_url 或 source_file")

    raw_note = resolved_note.read_text(encoding="utf-8", errors="ignore") if resolved_note else ""
    art_paths = getattr(body, "artifact_paths", "").strip()
    auto_art = bool(getattr(body, "auto_artifacts", True))
    art_text, art_metas = ("", [])
    if art_paths or (auto_art and resolved_note is not None):
        art_text, art_metas = xa.load_artifact_pack(
            art_paths or None,
            source_text=raw_note,
            source_title=src_title or topic,
            source_file_path=resolved_note,
            cfg=c,
            auto_discover=auto_art,
        )

    combined_mat = "\n\n".join(x for x in (src_mat, art_text, body.material.strip()) if x)
    return topic, combined_mat, resolved_note, src_mat, art_metas


@router.post("/blog/outline")
def api_blog_outline(body: BlogDraftReq, store: Store = Depends(get_store)):
    topic, material, _, _, _ = _blog_material(body, _cfg())
    raw_style = body.style.strip().lower()
    norm_style = raw_style if raw_style in ("single", "thread", "linkedin") else ""
    return article_review.make_outline(
        _chat_for_req(body), store, article_review.writing_brief(body, topic, material, style=norm_style)
    )


@router.post("/blog/draft")
def api_blog_draft(body: BlogDraftReq, store: Store = Depends(get_store)) -> dict[str, Any]:
    c = _cfg()
    topic, combined_mat, resolved_note, src_mat, art_metas = _blog_material(body, c)
    system, user = "", topic
    res, review = article_review.compose(
        _chat_for_req(body), store, body, system, user, combined_mat, cfg=c,
    )

    final_title = body.title.strip() or res.title.strip()
    final_slug = xa.slugify(body.slug or res.slug or final_title)
    final_tags = body.tags if body.tags else (res.tags or ["AI", "Blog"])
    body_md = res.body_markdown.strip()
    slop_report = xa.lint_avoid_slop(f"{final_title}\n{body_md}")

    attachment = _finish_draft(
        body, store, c, title=final_title, markdown=body_md, slug=final_slug, review=review,
        tags=final_tags, prompt=res.cover_prompt,
    )

    return {
        "source": body.source_file or body.source_url or topic,
        "title": final_title,
        "slug": final_slug,
        "tags": final_tags,
        "cover_prompt": res.cover_prompt,
        **attachment,
        "word_count": len(body_md),
        "slop_report": slop_report,
        "context_info": {
            "used_note": resolved_note is not None,
            "note_path": str(resolved_note) if resolved_note else None,
            "note_chars": len(src_mat) if resolved_note else 0,
            "artifact_count": len(art_metas),
            "artifact_files": [m["name"] for m in art_metas],
        },
        "body_markdown": body_md,
    }


@router.post("/paper/short")
def api_paper_short(body: PaperShortReq, store: Store = Depends(get_store)) -> dict[str, Any]:
    c = _cfg()
    topic, material, ctx_info = _paper_material(store, body.conf, body.id)
    raw_style = body.style.strip().lower()
    norm_style = raw_style if raw_style in ("single", "thread", "linkedin") else "single"
    system, user = xa.build_short_prompts(
        f"AI 論文速讀：{topic}",
        style=norm_style,
        angle=body.angle,
        hook=body.hook,
        material=material,
        audience=body.audience,
        cfg=c,
    )
    res, review = article_review.compose(
        _chat_for_req(body), store, body, system, user, material, style=norm_style, cfg=c,
    )

    tweets = [t.strip() for t in res.tweets if t and t.strip()]
    if not tweets and res.hook.strip():
        tweets = [res.hook.strip()]
    final_title = res.title.strip() or topic[:36]
    final_slug = xa.slugify(body.slug or res.slug or f"{body.conf}-{body.id}-short")
    clean_ht = [t.lstrip("#").strip() for t in (res.hashtags or []) if t and t.lstrip("#").strip()]
    final_tags = body.tags if body.tags else (clean_ht or ["AI", "XShort", body.conf])
    body_md = xa.format_short_markdown(
        tweets, res.hashtags, max_items=1 if norm_style in ("single", "linkedin") else None
    )
    slop_report = xa.lint_avoid_slop(body_md)

    attachment = _finish_draft(
        body, store, c, title=final_title, markdown=body_md, slug=final_slug, review=review,
        tags=final_tags, prompt=res.image_prompt, style=norm_style,
    )

    return {
        "paper": f"{body.conf}:{body.id}",
        "format": "short",
        "post_style": norm_style,
        "title": final_title,
        "slug": final_slug,
        "hook": res.hook,
        "tweets": xa.parse_short_tweets(body_md),
        "hashtags": res.hashtags,
        "image_prompt": res.image_prompt,
        **attachment,
        "word_count": len(body_md),
        "slop_report": slop_report,
        "context_info": ctx_info,
        "body_markdown": body_md,
    }


@router.post("/blog/short")
def api_blog_short(body: BlogShortReq, store: Store = Depends(get_store)) -> dict[str, Any]:
    c = _cfg()
    topic, combined_mat, resolved_note, src_mat, art_metas = _blog_material(body, c)
    raw_style = body.style.strip().lower()
    norm_style = raw_style if raw_style in ("single", "thread", "linkedin") else "single"
    system, user = xa.build_short_prompts(
        topic,
        style=norm_style,
        angle=body.angle,
        hook=body.hook,
        material=combined_mat,
        audience=body.audience,
        cfg=c,
    )
    res, review = article_review.compose(
        _chat_for_req(body), store, body, system, user, combined_mat, style=norm_style, cfg=c,
    )

    tweets = [t.strip() for t in res.tweets if t and t.strip()]
    if not tweets and res.hook.strip():
        tweets = [res.hook.strip()]
    final_title = res.title.strip() or topic[:36]
    final_slug = xa.slugify(body.slug or res.slug or final_title)
    clean_ht = [t.lstrip("#").strip() for t in (res.hashtags or []) if t and t.lstrip("#").strip()]
    final_tags = body.tags if body.tags else (clean_ht or ["AI", "XShort"])
    body_md = xa.format_short_markdown(
        tweets, res.hashtags, max_items=1 if norm_style in ("single", "linkedin") else None
    )
    slop_report = xa.lint_avoid_slop(body_md)

    attachment = _finish_draft(
        body, store, c, title=final_title, markdown=body_md, slug=final_slug, review=review,
        tags=final_tags, prompt=res.image_prompt, style=norm_style,
    )

    return {
        "source": body.source_file or body.source_url or topic,
        "format": "short",
        "post_style": norm_style,
        "title": final_title,
        "slug": final_slug,
        "hook": res.hook,
        "tweets": xa.parse_short_tweets(body_md),
        "hashtags": res.hashtags,
        "image_prompt": res.image_prompt,
        **attachment,
        "word_count": len(body_md),
        "slop_report": slop_report,
        "context_info": {
            "used_note": resolved_note is not None,
            "note_path": str(resolved_note) if resolved_note else None,
            "note_chars": len(src_mat) if resolved_note else 0,
            "artifact_count": len(art_metas),
            "artifact_files": [m["name"] for m in art_metas],
        },
        "body_markdown": body_md,
    }


@router.post("/publish")
def api_publish(body: PublishReq) -> dict[str, Any]:
    p = Path(body.md_path).expanduser().resolve()
    if not p.is_file():
        raise HTTPException(404, f"找不到文章：{p}")
    return xa.publish_draft(p, target=body.target, cdp_url=body.cdp_url or None, cfg=_cfg())


def _parse_int_metric(text: str, pattern: str) -> int:
    import re as _re

    m = _re.search(pattern, text or "", flags=_re.I)
    if not m:
        return 0
    digits = _re.sub(r"[^\d]", "", m.group(1))
    return int(digits) if digits else 0


@router.get("/linkedin-history")
def api_linkedin_history(
    q: str = "",
    tag: str = "",
    sort: str = "recent",
) -> dict[str, Any]:
    """Return Arthur's published LinkedIn post history (separated from drafts) with parsed engagement analytics."""
    import re as _re
    from collections import Counter

    c = _cfg()
    ldir = c.linkedin_data_dir()
    if not ldir.is_dir():
        return {"synced_at": None, "stats": {}, "items": []}

    hist_path = ldir / "linkedin_history.json"
    synced_at: str | None = None
    items: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    def _norm(s: str) -> str:
        s2 = _re.sub(r"\s+", "", s or "")
        s2 = _re.sub(r"[#*_`>—–\-•·.,!?，。！？：:；;「」『』()（）\[\]]+", "", s2)
        return s2[:65].lower()

    # Build lookup of .md files in Linkedin_Data so we can link each entry to its Obsidian file
    md_by_key: dict[str, Path] = {}
    for md in ldir.glob("*.md"):
        if md.name.lower() in ("data index.md", "index.md"):
            continue
        raw = md.read_text(encoding="utf-8", errors="ignore")
        body = raw
        if raw.startswith("---"):
            parts = _re.split(r"^---\s*$", raw, maxsplit=2, flags=_re.MULTILINE)
            if len(parts) == 3:
                body = parts[2].strip()
        k = _norm(body)
        if k:
            md_by_key[k] = md
        sk = _norm(md.stem)
        if sk and sk not in md_by_key:
            md_by_key[sk] = md

    def _build_entry(
        idx: int,
        text: str,
        *,
        time_label: str = "",
        social: str = "",
        url: str = "",
        urn: str = "",
        md_path: Path | None = None,
    ) -> dict[str, Any]:
        clean = (text or "").strip()
        first_line = next((ln.strip() for ln in clean.splitlines() if ln.strip()), f"LinkedIn 貼文 #{idx}")
        reactions = _parse_int_metric(social, r"reactions\s*:\s*([\d,]+)")
        if reactions == 0:
            reactions = _parse_int_metric(social, r"([\d,]+)\s*(?:reactions?|人|個讚)")
        comments = _parse_int_metric(social, r"([\d,]+)\s*(?:comments?|則留言|留言)")
        reposts = _parse_int_metric(social, r"([\d,]+)\s*(?:reposts?|次轉發|轉發)")
        hashtags = [h.lstrip("#") for h in _re.findall(r"#([A-Za-z0-9_\u4e00-\u9fff-]+)", clean)]
        zh_chars = len(_re.findall(r"[\u4e00-\u9fff]", clean))
        lang = "zh" if zh_chars >= 20 else "en"
        return {
            "idx": idx,
            "title": first_line[:90],
            "text": clean,
            "time_label": (time_label or "").strip(" •"),
            "reactions": reactions,
            "comments": comments,
            "reposts": reposts,
            "social_raw": social,
            "word_count": len(clean),
            "lang": lang,
            "hashtags": hashtags[:12],
            "url": url or None,
            "urn": urn or None,
            "md_path": str(md_path) if md_path else None,
        }

    # 1. Primary source: linkedin_history.json (preserves exact chronological order & social metrics)
    if hist_path.is_file():
        try:
            raw_hist = json.loads(hist_path.read_text(encoding="utf-8"))
            synced_at = raw_hist.get("synced_at")
            for idx, p in enumerate(raw_hist.get("posts") or [], start=1):
                txt = str(p.get("text") or "").strip()
                if not txt:
                    continue
                k = _norm(txt)
                if k:
                    seen_keys.add(k)
                items.append(
                    _build_entry(
                        idx,
                        txt,
                        time_label=str(p.get("time_label") or ""),
                        social=str(p.get("social") or ""),
                        url=str(p.get("url") or ""),
                        urn=str(p.get("urn") or ""),
                        md_path=md_by_key.get(k),
                    )
                )
        except Exception:
            pass

    # 2. Include any older manually-archived .md posts in Linkedin_Data not in linkedin_history.json
    for md in sorted(ldir.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True):
        if md.name.lower() in ("data index.md", "index.md"):
            continue
        raw = md.read_text(encoding="utf-8", errors="ignore")
        body = raw
        fm: dict[str, Any] = {}
        if raw.startswith("---"):
            import yaml as _yaml

            parts = _re.split(r"^---\s*$", raw, maxsplit=2, flags=_re.MULTILINE)
            if len(parts) == 3:
                try:
                    fm = _yaml.safe_load(parts[1]) or {}
                except Exception:
                    fm = {}
                body = parts[2].strip()
        k = _norm(body)
        if not body.strip() or (k and k in seen_keys):
            continue
        if k:
            seen_keys.add(k)
        items.append(
            _build_entry(
                len(items) + 1,
                body,
                time_label=str(fm.get("time_label") or fm.get("date") or "早期存檔"),
                social=str(fm.get("social") or ""),
                url=str(fm.get("url") or ""),
                urn=str(fm.get("urn") or ""),
                md_path=md,
            )
        )

    # Aggregate stats over full dataset
    total_posts = len(items)
    total_reactions = sum(x["reactions"] for x in items)
    total_comments = sum(x["comments"] for x in items)
    zh_count = sum(1 for x in items if x["lang"] == "zh")
    en_count = total_posts - zh_count
    avg_words = round(sum(x["word_count"] for x in items) / total_posts) if total_posts else 0
    avg_reactions = round(total_reactions / total_posts, 1) if total_posts else 0.0
    max_reactions = max((x["reactions"] for x in items), default=0)
    tag_counter: Counter[str] = Counter()
    for x in items:
        for h in set(t.lower() for t in x["hashtags"]):
            tag_counter[h] += 1
    top_hashtags = [{"tag": t, "count": cnt} for t, cnt in tag_counter.most_common(12)]

    # Filter
    terms = [w for w in (q or "").strip().lower().split() if w]
    norm_tag = (tag or "").strip().lstrip("#").lower()
    filtered = []
    for x in items:
        if norm_tag and not any(h.lower() == norm_tag for h in x["hashtags"]):
            continue
        if terms:
            hay = f"{x['title']} {x['text']} {' '.join(x['hashtags'])}".lower()
            if not all(w in hay for w in terms):
                continue
        filtered.append(x)

    if sort == "reactions":
        filtered.sort(key=lambda x: (x["reactions"], x["comments"], -x["idx"]), reverse=True)
    elif sort == "length":
        filtered.sort(key=lambda x: (x["word_count"], x["reactions"]), reverse=True)
    else:
        filtered.sort(key=lambda x: x["idx"])

    return {
        "synced_at": synced_at,
        "folder": str(ldir),
        "stats": {
            "total_posts": total_posts,
            "total_reactions": total_reactions,
            "total_comments": total_comments,
            "avg_reactions": avg_reactions,
            "max_reactions": max_reactions,
            "avg_words": avg_words,
            "zh_count": zh_count,
            "en_count": en_count,
            "top_hashtags": top_hashtags,
        },
        "total_filtered": len(filtered),
        "items": filtered,
    }


@router.post("/linkedin-history/sync")
def api_linkedin_history_sync() -> dict[str, Any]:
    """Launch linkedin_sync.py in background to refresh published posts & engagement metrics."""
    import os
    import subprocess
    import sys

    c = _cfg()
    sync_script = Path(xa.__file__).resolve().parent / "linkedin_sync.py"
    if not sync_script.is_file():
        raise HTTPException(404, "找不到 linkedin_sync.py")
    env = os.environ.copy()
    if not env.get("DISPLAY"):
        x11 = sorted(Path("/tmp/.X11-unix").glob("X*")) if Path("/tmp/.X11-unix").is_dir() else []
        env["DISPLAY"] = f":{x11[0].name[1:]}" if x11 else ":0"
    dkol_py = Path.home() / "Project" / "digital_KOL" / ".venv" / "bin" / "python"
    py = str(dkol_py) if dkol_py.is_file() else sys.executable
    cmd = [
        py,
        str(sync_script),
        "--profile", str(Path(c.chrome_profile).expanduser()),
        "--out", str(c.linkedin_data_dir()),
        "--max-scrolls", "25",
        "--max-posts", "150",
    ]
    proc = subprocess.Popen(cmd, env=env, start_new_session=True)
    return {
        "ok": True,
        "pid": proc.pid,
        "message": "已啟動 LinkedIn 歷史貼文與數據同步（約 20–40 秒），完成後按重新整理即可看到最新數據。",
    }
