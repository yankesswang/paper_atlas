"""Thin re-export of shared `arthur_x_article.composer` for Paper Atlas X Articles pipeline."""
from __future__ import annotations

from arthur_x_article.composer import (
    LONG,
    PLANNER,
    REVIEW,
    WRITING,
    ArticleDraft,
    ArticleEdit,
    ArticleText,
    ComposeError,
    HookPlan,
    OutlinePreview,
    PostEdit,
    ReaderNotes,
    SectionPlan,
    _render,
    compose,
    make_outline,
    writing_brief,
)

__all__ = [
    "ArticleDraft",
    "ArticleEdit",
    "ArticleText",
    "ComposeError",
    "HookPlan",
    "LONG",
    "OutlinePreview",
    "PLANNER",
    "PostEdit",
    "REVIEW",
    "ReaderNotes",
    "SectionPlan",
    "WRITING",
    "_render",
    "compose",
    "make_outline",
    "writing_brief",
]
