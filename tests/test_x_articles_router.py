"""Tests for Paper Atlas X Articles router powered by shared `arthur_x_article` package."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest import mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import arthur_x_article as xa
from app.deps import get_store
from app.routers import x_articles


@pytest.fixture(autouse=True)
def isolate_hook_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(x_articles.hook_cache, "CACHE_DIR", tmp_path / "hooks")


PLAN = {"hook": "開場", "question": "如何編曲？", "answer": "先試一小段。",
        "sections": [{"heading": "怎麼改？", "claim": "能改和弦", "evidence": "ABC 譜"}]}
TALK = {"talk": "欸我跟你講這件事。"}  # 一般讀者版在大綱之後、寫稿之前會先口述一次


class _FakeLLM:
    def __init__(self, reply: dict):
        self._reply = reply

    def chat(self, system: str, user: str, max_tokens: int = 2500) -> str:
        if "HookPlan" in system:
            return json.dumps(PLAN)
        if "ArticleDraft" in system and "body_markdown" in self._reply:
            return json.dumps({**self._reply, "bridge": "", "paragraphs": [self._reply["body_markdown"]],
                               "closing": "先試一小段。"})
        return json.dumps(self._reply, ensure_ascii=False)


class _FakeStore:
    def __init__(self, reply: dict):
        self.llm = _FakeLLM(reply)

    def paper_detail(self, conf: str, paper_id: str):
        if conf == "ICLR2026" and paper_id == "demo01":
            return {
                "title": "Towards Looped Models Done Right",
                "authors": ["Benhao Huang", "Xuezhe Ma"],
                "abstract": "Looped language models reuse physical Transformer blocks across logical depth.",
                "note": "## 核心發現\n用少 75% 實體參數達到超深層網路表現。",
                "url": "https://arxiv.org/abs/2610.23036",
            }
        return None


def _make_client(reply: dict) -> TestClient:
    app = FastAPI()
    app.include_router(x_articles.router)
    fake_store = _FakeStore(reply)
    app.dependency_overrides[get_store] = lambda: fake_store
    return TestClient(app)


def test_config_and_lint():
    client = _make_client({})
    r = client.get("/api/x-articles/config")
    assert r.status_code == 200
    d = r.json()
    assert d["package"] == "arthur_x_article"
    assert d["instructions"]["blog_prompt_loaded"] is True
    assert d["instructions"]["workflow_loaded"] is True

    r_lint = client.post("/api/x-articles/lint", json={"text": "這篇論文用 75% 更少參數追平基線。"})
    assert r_lint.status_code == 200
    assert r_lint.json()["clean"] is True


def test_paper_titles_and_draft(tmp_path: Path):
    titles_reply = {
        "options": [
            {
                "evidence": "用少 75% 實體參數達到超深層網路表現",
                "angle": "數字衝擊型",
                "title": "少 75% 參數卻更強：Looped Transformer 怎麼做到的？",
                "hook_idea": "從 24 層權重跑出 32 層深度開場",
            }
        ]
    }
    client_t = _make_client(titles_reply)
    rt = client_t.post("/api/x-articles/paper/titles", json={"conf": "ICLR2026", "id": "demo01"})
    assert rt.status_code == 200
    assert len(rt.json()["options"]) == 1

    draft_reply = {
        "title": "少 75% 參數卻更強：Looped Transformer 論文拆解",
        "slug": "looped-models-done-right",
        "tags": ["AI", "LLM", "PaperAtlas"],
        "cover_prompt": "Minimalist glowing infinity loop over dark walnut studio desk, 16:9, no text",
        "body_markdown": "24 層權重，跑出 32 層的智商。\n\n這篇 ICLR 論文把三明治循環架構拆得很乾淨。",
    }
    client_d = _make_client(draft_reply)
    fake_cfg = xa.XArticleConfig(vault_dir=str(tmp_path), posts_rel="Arthur_Blog/Posts")
    with mock.patch.object(x_articles, "_cfg", return_value=fake_cfg):
        rd = client_d.post("/api/x-articles/paper/draft", json={"conf": "ICLR2026", "id": "demo01", "save": True})

    assert rd.status_code == 200
    out = rd.json()
    assert out["slop_report"]["clean"] is True
    md = Path(out["md_path"])
    assert md.is_file()
    assert "少 75% 參數卻更強" in md.read_text(encoding="utf-8")


def test_hook_prompts_select_real_openings_for_both_formats(tmp_path: Path):
    cfg = xa.XArticleConfig(vault_dir=str(tmp_path), instructions_dir=str(tmp_path))
    folder = cfg.linkedin_data_dir()
    folder.mkdir(parents=True)
    lead = "手上的顯卡也能在本機跑這個模型嗎？"
    for index, opening in enumerate([lead, lead, "今天試了一個新的搜尋工具，速度快了不少。"]):
        (folder / f"{index}.md").write_text(
            "---\nprivate: hidden\n---\n" + opening + "\n\n" + "舊文內文不應帶入。" * 20, encoding="utf-8"
        )
    for pipeline in ("short", "long"):
        system, user = xa.build_hook_prompts("本機顯卡實測", pipeline=pipeline, material="這次的實驗", cfg=cfg)
        assert user.count(lead) == 1
        assert user.index(lead) < user.index("今天試了")
        assert "hidden" not in user and "舊文內文" not in user
        assert "這次的實驗" in user
        assert "6 個" in system


def test_hook_prompts_without_history(tmp_path: Path):
    cfg = xa.XArticleConfig(vault_dir=str(tmp_path), instructions_dir=str(tmp_path))
    system, user = xa.build_hook_prompts("新研究", pipeline="short", style="linkedin", cfg=cfg)
    assert "LinkedIn 貼文" in system
    assert "過去 LinkedIn" not in user
    assert "新研究" in user


def test_hooks_drop_unmatched_quotes_and_keep_public_shape():
    option = {"angle": "參數", "title": "模型大小", "hook_idea": "少了多少參數？"}
    fake = _FakeStore({"options": [
        {**option, "evidence": "實測結果完全不存在"},
        {**option, "evidence": "實體參數減少 75%", "hook_idea": "我試了就成功了"},
        {**option, "evidence": "實體參數減少 75%", "hook_idea": "先輸入 --flag"},
        {**option, "evidence": "實體參數減少 75%"},
    ]})
    assert x_articles._grounded_hooks(
        fake, "system", "user", "研究", "論文中實體參數減少 **75%**。"
    ) == [option]


def test_hooks_return_error_when_no_quote_matches():
    client = _make_client({"options": [
        {"angle": "測試", "title": "測試", "hook_idea": "測試", "evidence": "虛構的結果完全沒有出現在素材中"},
    ]})
    result = client.post("/api/x-articles/paper/hooks", json={"conf": "ICLR2026", "id": "demo01"})
    assert result.status_code == 422


def test_music_hooks_lead_with_model_capabilities(tmp_path: Path):
    cfg = xa.XArticleConfig(vault_dir=str(tmp_path), instructions_dir=str(tmp_path))
    for pipeline in ("short", "long"):
        for topic, material in [("ACE-Music-V1-Flash", ""), ("新模型", "開源音樂生成模型")]:
            _, prompt = xa.build_hook_prompts(topic, material=material, pipeline=pipeline, cfg=cfg)
            assert "主角是音樂生成模型" in prompt
            assert "限定在該評測" in prompt and "改和弦" in prompt
            assert "第一則就從最有意思的那次開始" not in prompt
    _, other = xa.build_hook_prompts("本機推論實測", material="用 AI 進行音樂分類", cfg=cfg)
    assert "主角是音樂生成模型" not in other


def _illustration():
    import io
    from PIL import Image
    image = Image.new("RGB", (640, 360), "white")
    image.paste("navy", (5, 5, 300, 160))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def test_article_image_from_note_round_trip(tmp_path: Path):
    cfg = xa.XArticleConfig(vault_dir=str(tmp_path))
    (tmp_path / "sample.md").write_text("# 筆記\n![[overview.png|800]]")
    (tmp_path / "overview.png").write_bytes(_illustration())
    client = _make_client({"title": "測試", "slug": "sample", "cover_prompt": "example",
                           "body_markdown": "文案", "tags": ["AI"]})
    with mock.patch.object(x_articles, "_cfg", return_value=cfg), mock.patch.object(
        x_articles.article_images, "gcc_image"
    ) as gcc:
        response = client.post("/api/x-articles/blog/draft", json={"source_file": "sample.md", "auto_image": True})
        result = response.json()
        assert result["cover_source"] == "筆記配圖"
        assert client.get(result["cover_url"]).content.startswith(b"\x89PNG")
        saved = client.get("/api/x-articles/post", params={"md_path": result["md_path"]}).json()
        assert saved["cover_url"] == result["cover_url"]
        gcc.assert_not_called()


def test_paper_image_priority_and_fallback(tmp_path: Path):
    client = _make_client({"title": "測試", "slug": "short", "hook": "開場", "tweets": ["內文"],
                           "image_prompt": "An editorial illustration"})
    params = {"conf": "ICLR2026", "id": "demo01", "auto_image": True, "save": False}
    with mock.patch.object(x_articles, "_cfg", return_value=xa.XArticleConfig(vault_dir=str(tmp_path))), \
            mock.patch.object(x_articles.article_images, "paper_page", return_value=_illustration()) as page, \
            mock.patch.object(x_articles.article_images, "gcc_image", return_value=_illustration()) as gcc:
        def generate():
            return client.post("/api/x-articles/paper/short", json=params).json()

        result = generate()
        assert result["cover_source"] == "論文首頁"
        assert result["cover_url"].startswith("data:image/png;base64,")
        assert not list(tmp_path.iterdir())
        gcc.assert_not_called()
        page.return_value = None
        params["save"] = True
        result = generate()
        gcc.assert_called_once_with("An editorial illustration")
        assert result["cover_source"] == "GCC 生成"
        assert client.get(result["cover_url"]).content == _illustration()
        gcc.side_effect = TimeoutError()
        result = generate()
        assert result["cover_error"] and "內文" in Path(result["md_path"]).read_text()
        params["auto_image"] = False
        assert "cover_url" not in generate()
        assert gcc.call_count == 2 and page.call_count == 3


def test_note_image_confined_to_vault(tmp_path: Path):
    vault = tmp_path / "vault"
    vault.mkdir()
    (tmp_path / "other.png").write_bytes(_illustration())
    note = vault / "note.md"
    note.write_text("![[../other.png]]")
    assert x_articles.article_images.note_image(note, vault) is None


def test_hook_cache_restore_refresh_and_failed_refresh():
    client = _make_client({})
    params = {"conf": "ICLR2026", "id": "demo01"}
    first = [{"angle": "參數", "title": "第一版", "hook_idea": "問題一"}]
    second = [{"angle": "深度", "title": "第二版", "hook_idea": "問題二"}]
    with mock.patch.object(x_articles, "_grounded_hooks", side_effect=[
        first, second, x_articles.HTTPException(422, "失敗")
    ]) as generate:
        def call(mode, **changes):
            return client.post("/api/x-articles/paper/hooks", json={**params, "cache_mode": mode, **changes})
        assert call("restore").json()["cache_status"] == "miss"
        generate.assert_not_called()
        assert call("generate").json()["options"] == first
        assert call("restore").json()["cache_status"] == "hit"
        assert call("generate", style="thread").json()["options"] == first
        assert call("restore", pipeline="short").json()["cache_status"] == "miss"
        assert call("restore", audience="不同讀者").json()["cache_status"] == "miss"
        assert generate.call_count == 1
        assert call("refresh").json()["options"] == second
        assert "問題一" in generate.call_args.args[2]
        assert call("refresh").status_code == 422
        assert call("restore").json()["options"] == second
        assert generate.call_count == 3


def test_blog_cache_refreshes_changed_note_only(tmp_path):
    cfg = xa.XArticleConfig(vault_dir=str(tmp_path))
    note = tmp_path / "案例.md"
    note.write_text("初版")
    client = _make_client({})
    params = {"source_file": note.name, "pipeline": "short", "style": "thread"}
    options = [{"angle": "案例", "title": "標題", "hook_idea": "內容"}]
    with mock.patch.object(x_articles, "_cfg", return_value=cfg), \
            mock.patch.object(x_articles, "_grounded_hooks", return_value=options) as generate:
        def call(**changes):
            return client.post("/api/x-articles/blog/hooks", json={**params, **changes}).json()
        assert call()["cache_status"] == "saved"
        assert call(cache_mode="restore")["cache_status"] == "hit"
        assert call(cache_mode="restore", style="linkedin")["cache_status"] == "miss"
        assert call(cache_mode="restore", material="其他想法")["cache_status"] == "miss"
        note.write_text("更新後的內容")
        assert call(cache_mode="restore")["cache_status"] == "saved"
        assert "更新後的內容" in generate.call_args.args[-1]
        assert call()["cache_status"] == "hit"
        assert generate.call_count == 2


def test_draft_preserves_embedded_markdown_fences():
    fence = chr(96) * 3
    body = f'指令範例\n{fence}bash\necho "hello"\n{fence}\n{fence}json\n{{"key": "value"}}\n{fence}\n後文'
    draft = {"title": "音樂", "slug": "music", "tags": [], "cover_prompt": "piano", "body_markdown": body}
    raw = json.dumps(draft, ensure_ascii=False)
    for wrapped in (raw, f"{fence}json\n{raw}\n{fence}", f"<think>{{}}</think>\n{raw}"):
        assert xa.extract_json_block(wrapped) == draft
    response = _make_client(draft).post("/api/x-articles/blog/draft", json={"topic": "音樂", "save": False})
    assert response.status_code == 200
    assert body in response.json()["body_markdown"]


@pytest.mark.parametrize("output", ["", '{"title": "未完成', '{"title":"缺少正文"}'])
def test_invalid_model_response_is_explained(output):
    with mock.patch.object(_FakeLLM, "chat", return_value=output):
        response = _make_client({}).post("/api/x-articles/blog/draft", json={"topic": "音樂", "save": False})
    assert response.status_code == 502
    assert "模型回傳" in response.json()["detail"]


def test_reader_review_applied_before_save_and_visible_after_reload(tmp_path):
    draft = {"title": "初稿", "slug": "reader", "tags": [], "cover_prompt": "piano", "bridge": "太多術語", "paragraphs": ["初稿案例"], "closing": "結尾"}
    notes = {"takeaway": "能改和弦", "changes": ["把譜放前面"], "checks": ["確認音檔"]}
    edit = {"review": notes, "title": "改稿", "bridge": "先看樂譜",
            "paragraphs": ["更換和弦。"], "closing": "先試一小段。"}
    expected = "開場\n\n先看樂譜\n\n## 怎麼改？\n\n更換和弦。\n\n先試一小段。"
    cfg = xa.XArticleConfig(vault_dir=str(tmp_path))
    with mock.patch.object(x_articles, "_cfg", return_value=cfg), mock.patch.object(
        _FakeLLM, "chat", side_effect=[json.dumps(PLAN), json.dumps(TALK), json.dumps(draft), json.dumps(edit)]
    ) as chat:
        client = _make_client({})
        r = client.post("/api/x-articles/blog/draft", json={"topic": "編曲", "hook": "開場", "title": "指定標題", "material": "ABC 譜"}).json()
        assert chat.call_count == 4
        assert "HookPlan" in chat.call_args_list[0].args[0]
        for step in chat.call_args_list[2:]:
            assert "怎麼改？" in step.args[1] and "如何編曲？" in step.args[1]
        assert "ABC 譜" in chat.call_args.args[1] and "太多術語" in chat.call_args.args[1]
        assert r["title"] == "指定標題" and r["body_markdown"] == expected
        post = client.get("/api/x-articles/post", params={"md_path": r["md_path"]}).json()
        assert post["reader_review"] == {**notes, "status": "reviewed", "outline": PLAN}
        assert post["body_markdown"].strip() == expected


def test_short_reader_edit_and_fallback_for_changed_hook():
    draft = {"title": "初稿", "slug": "reader", "hook": "開場", "tweets": ["開場，一"]}
    edit = {"review": {"takeaway": "具體", "changes": ["精簡"], "checks": []}, "title": "改稿", "tweets": ["開場，二"]}
    req = {"conf": "ICLR2026", "id": "demo01", "save": False, "hook": "開場"}
    for reply, status, ending in [(json.dumps(edit), "reviewed", "二"),
                                  (json.dumps({**edit, "tweets": ["其他"]}), "fallback", "一"),
                                  ("bad json", "fallback", "一")]:
        with mock.patch.object(_FakeLLM, "chat", side_effect=[json.dumps(PLAN), json.dumps(TALK), json.dumps(draft), reply]):
            r = _make_client({}).post("/api/x-articles/paper/short", json=req).json()
            assert r["reader_review"]["status"] == status
            assert ending in r["body_markdown"]


@pytest.mark.parametrize("specified", ["", "開場"])
def test_review_corrects_only_model_written_opening(specified):
    draft = {"title": "初稿", "slug": "reader", "hook": "開場", "tweets": ["開場，一"]}
    fixed = {"review": {"takeaway": "具體", "changes": ["改正開場"], "checks": []}, "title": "改稿",
             "hook": "改正後的開頭", "tweets": ["改正後的開頭，二"]}
    long_draft = {"title": "初稿", "slug": "reader", "tags": [], "cover_prompt": "demo",
                  "bridge": "", "paragraphs": ["正文"], "closing": "收尾"}
    long_fixed = {**long_draft, "hook": fixed["hook"], "review": fixed["review"]}
    req = {"conf": "ICLR2026", "id": "demo01", "save": False, "hook": specified}
    options = [{"move": "怪事", "evidence": "事實", "hook": h} for h in ("沒選上", "開場")]
    contest = [] if specified else [{"options": options}, {"reactions": ["普通", "蛤"], "best": 2}]
    for path, first, reply in [("short", draft, fixed), ("draft", long_draft, long_fixed)]:
        with mock.patch.object(_FakeLLM, "chat", side_effect=[json.dumps(x) for x in (*contest, PLAN, TALK, first, reply)]):
            r = _make_client({}).post(f"/api/x-articles/paper/{path}", json=req).json()
        assert r["body_markdown"].startswith("開場" if specified else "改正後的開頭")


def test_hook_contest_picks_blind_and_never_blocks_writing():
    options = [{"move": "怪事", "evidence": "素材細節", "hook": h, "beats": ["後來更扯"]} for h in ("第一個", "第二個")]
    brief = {"主題": "題", "原始素材": "素材細節"}
    for best, expected in ((2, "第二個"), (9, "第一個")):
        seen = []

        def chat(store, system, user, schema, **_):
            seen.append(user)
            return schema(options=options) if schema.__name__ == "HookBatch" else schema(reactions=[], best=best)

        assert xa.composer.pick_story(chat, None, brief).hook == expected
        assert "素材細節" not in seen[1]  # 挑的人看不到素材，只看得到開場和故事
        assert "後來更扯" in seen[1]

    def broken(*_, **__):
        raise RuntimeError("額度用完")

    assert xa.composer.pick_story(broken, None, brief) is None


def test_spoken_take_feeds_the_writer_and_is_optional():
    draft = {"title": "初稿", "slug": "reader", "hook": "開場", "tweets": ["開場，一"]}
    edit = {"review": {"takeaway": "具體", "changes": ["改錯"], "checks": []}, "title": "改稿", "tweets": ["開場，二"]}
    req = {"conf": "ICLR2026", "id": "demo01", "save": False, "hook": "開場"}
    for talk, used in ((json.dumps(TALK), True), (RuntimeError("額度用完"), False)):
        with mock.patch.object(_FakeLLM, "chat", side_effect=[json.dumps(PLAN), talk, json.dumps(draft), json.dumps(edit)]) as chat:
            r = _make_client({}).post("/api/x-articles/paper/short", json=req).json()
        assert "二" in r["body_markdown"]
        assert (TALK["talk"] in chat.call_args_list[2].args[1]) is used
    with mock.patch.object(_FakeLLM, "chat", side_effect=[json.dumps(x) for x in (PLAN, draft, edit)]) as chat:
        _make_client({}).post("/api/x-articles/paper/short", json={**req, "audience": xa.style.TECHNICAL_AUDIENCE})
    assert chat.call_count == 3  # 技術版不口述


def test_reader_lint_flags_bookish_words_asides_and_punchline_endings():
    from arthur_x_article import style
    talky = "他只教它推箱子，結果它買東西也變厲害了。" * 8
    assert style.lint_reader(talky) == []
    found = " ".join(style.lint_reader(talky + "該模型透過訓練獲得提升。（老實說我也嚇到了）。它贏了。"))
    assert "嘴巴不會這樣講" in found and "括號" in found and "裝帥" in found
    assert "嘴巴" not in " ".join(style.lint_reader("該模型透過訓練獲得提升。", audience=style.TECHNICAL_AUDIENCE))


def test_reader_lint_flags_question_ending_formula():
    from arthur_x_article import style
    assert any("我想問的是" in i for i in style.lint_reader("模型沒換。我最想問的是，下一版會不會變？"))


def test_audio_in_saved_preview_stays_with_post(tmp_path):
    cfg = xa.XArticleConfig(vault_dir=str(tmp_path))
    path = xa.save_obsidian_post(title="試聽", body_markdown="正文", slug="audio", cfg=cfg)
    folder = path.parent / "audio"
    folder.mkdir()
    (folder / "範例.mp3").write_bytes(b"sample")
    (path.parent / "outside.mp3").write_bytes(b"unrelated")
    (folder / "other.mp3").symlink_to(path.parent / "outside.mp3")
    with mock.patch.object(x_articles, "_cfg", return_value=cfg):
        client = _make_client({})
        post = client.get("/api/x-articles/post", params={"md_path": str(path)}).json()
        assert [t["label"] for t in post["audio"]] == ["範例"]
        assert client.get(post["audio"][0]["url"]).content == b"sample"
        for ref in ("audio/other.mp3", "audio/../outside.mp3"):
            assert client.get("/api/x-articles/asset", params={"md_path": str(path), "ref": ref}).status_code == 404


@pytest.mark.parametrize("kind,source", [
    ("paper", {"conf": "ICLR2026", "id": "demo01"}),
    ("blog", {"source_file": "demo.md"}),
])
def test_preview_reuses_edited_plan_and_rejects_stale_source(tmp_path, kind, source):
    (tmp_path / "demo.md").write_text("首次內容")
    cfg = xa.XArticleConfig(vault_dir=str(tmp_path))
    payload = {**source, "hook": "作者的開場", "save": False}
    draft = {"title": "標題", "slug": "demo", "tags": [], "cover_prompt": "demo",
             "bridge": "要回答什麼", "paragraphs": ["逐節實證"], "closing": "回扣結論"}
    bad_review = {**draft, "paragraphs": ["第一節", "自創第二節"],
                  "review": {"takeaway": "帶走", "changes": ["加了離題段落"], "checks": []}}
    with mock.patch.object(x_articles, "_cfg", return_value=cfg), mock.patch.object(
        _FakeLLM, "chat", side_effect=list(map(json.dumps, [PLAN, TALK, draft, bad_review]))
    ) as chat:
        client = _make_client({})
        path = f"/api/x-articles/{kind}"
        outline = client.post(path + "/outline", json=payload).json()
        assert outline["plan"]["hook"] == payload["hook"]
        outline["plan"]["sections"][0]["heading"] = "作者改過的小標"
        payload["outline"] = outline
        result = client.post(path + "/draft", json=payload).json()
        assert result["reader_review"]["status"] == "fallback"
        assert result["body_markdown"].startswith("作者的開場")
        assert "## 作者改過的小標" in result["body_markdown"]
        assert "自創" not in result["body_markdown"]
        assert "作者改過的小標" in chat.call_args_list[2].args[1]
        if kind == "blog":
            (tmp_path / "demo.md").write_text("已經更改")
        else:
            payload["hook"] = "新的開場"
        assert client.post(path + "/draft", json=payload).status_code == 409
        assert chat.call_count == 4


def test_review_preserves_technical_evidence():
    section = {**PLAN["sections"][0], "evidence": "檢查 `--score-output` 的輸出"}
    plan = {**PLAN, "sections": [section]}
    draft = {"title": "實測", "slug": "demo", "tags": [], "cover_prompt": "demo",
             "bridge": "", "paragraphs": ["用 --score-output 存譜"], "closing": "再比一次"}
    edit = {**draft, "paragraphs": ["使用先進的功能"],
            "review": {"takeaway": "易用", "changes": ["精簡"], "checks": []}}
    with mock.patch.object(_FakeLLM, "chat", side_effect=list(map(json.dumps, [plan, draft, edit]))):
        result = _make_client({}).post("/api/x-articles/paper/draft",
            json={"conf": "ICLR2026", "id": "demo01", "save": False, "audience": "AI 工程師與研究員"}).json()
    assert result["reader_review"]["status"] == "fallback"
    assert "--score-output" in result["body_markdown"]


def test_artifact_pack_compacts_json_abc_logs_and_blocks_secrets(tmp_path: Path):
    exp = tmp_path / "exp"
    exp.mkdir()
    (exp / ".env").write_text("API_TOKEN=secret123", encoding="utf-8")
    (exp / "benchmark_results.json").write_text(
        json.dumps([
            {
                "name": "04_jazz",
                "wall_seconds": 56.4,
                "stdout": "duplicate noisy stdout",
                "stderr": "duplicate noisy stderr",
                "json": {"plan": {"bpm": 188, "keyscale": "F major", "caption": "A" * 300}, "seed": 777},
            }
        ]),
        encoding="utf-8",
    )
    (exp / "take.abc").write_text("X:1\nM:2/4\nL:1/32\nQ:1/4=96\nK:C\nz12\"C\"z4|\n", encoding="utf-8")
    (exp / "audio.log").write_text(
        "12:23:07.587 | INFO | low-VRAM mode: the DiT and decoder take turns on cuda\n"
        "12:25:13.538 | INFO | low-VRAM mode: the DiT and decoder take turns on cuda\n"
        "[transformers] `causal_conv1d_fn` is falling back to its reference PyTorch implementation\n",
        encoding="utf-8",
    )

    pack_text, metas = xa.load_artifact_pack(str(exp), auto_discover=False)
    names = {m["name"] for m in metas}
    assert names == {"benchmark_results.json", "take.abc", "audio.log"}
    assert "secret123" not in pack_text
    assert "duplicate noisy stdout" not in pack_text
    assert '"bpm": 188' in pack_text
    assert "Q:1/4=96" in pack_text
    assert pack_text.count("take turns on cuda") == 1


def test_expanded_slop_and_technical_depth_linter():
    slop_post = (
        "開場。\n\n這就有意思了。\n\n"
        "## 0.74 分，差在好聽還是聽話？\n\n試想你連按兩次生成。\n\n"
        "## 同一段歌詞只跑一次，還會贏嗎？\n\n值得注意的是這套核心黑科技。\n\n"
        "**那我會把 Suno 換掉嗎？** 是哪一秒讓你決定留下它？"
    )
    rep = xa.lint_avoid_slop(slop_post)
    assert rep["clean"] is False
    cats = {i["category"] for i in rep["issues"]}
    assert "問句小標過多（小標應直接寫具體發現或數字）" in cats
    assert "粗體自問自答轉場" in cats
    assert "假想讀者與邀留言套話" in cats
    assert "AI 懸念轉場" in cats

    depth = xa.lint_technical_depth("只有純文字摘要，沒有貼任何產物。", material='{"bpm": 188}\nQ:1/4=96')
    assert depth["ok"] is False
    assert any("程式碼或原始產物區塊" in msg for msg in depth["issues"])


def test_short_plaintext_cleaner_and_short_outline_routing(tmp_path: Path):
    dirty = "## 標題\n\n1. **2B Looped LM**：用 `25 Hz` 輸出，詳見 [官方報告](https://example.com/r)\n```bash\nacemusic run\n```"
    cleaned = xa.clean_social_plaintext(dirty)
    assert "**" not in cleaned and "##" not in cleaned and "```" not in cleaned and "`25 Hz`" not in cleaned
    assert "官方報告（https://example.com/r）" in cleaned

    bad_li = xa.lint_short_post(
        ["場景 04 太短而且有 **粗體**\n▸ 架構分工：A\n▸ 核心技巧：B"],
        style="linkedin",
        material="x" * 900,
    )
    assert bad_li["ok"] is False
    assert any("Markdown" in m for m in bad_li["issues"])
    assert any("規格表條列" in m for m in bad_li["issues"])
    assert any("測試報告用語" in m for m in bad_li["issues"])

    (tmp_path / "note.md").write_text("實測 4090 耗時 53.39 秒", encoding="utf-8")
    cfg = xa.XArticleConfig(vault_dir=str(tmp_path))
    with mock.patch.object(x_articles, "_cfg", return_value=cfg), mock.patch.object(
        _FakeLLM, "chat", return_value=json.dumps(PLAN)
    ) as chat:
        client = _make_client({})
        r = client.post("/api/x-articles/blog/outline", json={"source_file": "note.md", "style": "linkedin", "hook": "開場"})
        assert r.status_code == 200
        assert "讓人滑過去會停下來的社群貼文" in chat.call_args.args[0]


def test_prompts_follow_the_reader_and_carry_no_article_specifics(tmp_path: Path):
    cfg = xa.XArticleConfig(vault_dir=str(tmp_path), instructions_dir=str(tmp_path))
    composer = xa.composer
    for audience, own, other in [(xa.style.GENERAL_AUDIENCE, "不在這一行", "給同行看"),
                                 (xa.style.TECHNICAL_AUDIENCE, "給同行看", "不在這一行")]:
        system, _ = xa.build_short_prompts("新研究", audience=audience, cfg=cfg)
        assert own in system and other not in system
        everything = system + "".join((composer.PLANNER, composer.LONG, composer.REVIEW,
                                       composer.SHORT_PLANNER, composer.FACT_REVIEW, composer.REPAIR,
                                       composer.HOOK_WRITER, composer.HOOK_READER, composer.TALK,
                                       xa.style.HOOK, xa.style.CONTENT, xa.style.VOICE, xa.style.SPOKEN))
        for leaked in ("BPM", "樂譜", "4090", "LM Studio", "seed", "顯存", "副歌"):
            assert leaked not in everything


def test_reader_lint_flags_dense_ai_sounding_text_only_for_general_readers():
    dense = "模型在 GSM8K 的 AUROC 是 0.41，SciQ 是 0.700，G-NLL 是 0.663，差距 0.037。" * 5 + "這些數字放在一起看得出模型的把握和人不一樣。" * 5
    general = " ".join(xa.style.lint_reader(dense, audience=xa.style.GENERAL_AUDIENCE))
    assert "數字太密" in general and "英文詞太密" in general
    assert "太密" not in " ".join(xa.style.lint_reader(dense, audience=xa.style.TECHNICAL_AUDIENCE))
    assert any("查證過程" in i for i in xa.style.lint_reader("素材沒有交代樣本數，標為待驗證。"))
    assert xa.style.lint_reader("這支影片的素材是朋友拍的。") == []
    assert any("下次" in i for i in xa.style.lint_reader("它常常漏掉答案。\n\n名單最重要。下次有人誇它，我會先問漏了多少。"))


def test_reader_lint_checks_numbers_and_experience_against_source():
    source = "The score rose from 0.41 to 0.60 on 1,204 questions."
    assert xa.style.lint_reader("GPT-5 從 41% 升到 60%，一共 1204 題，2026 年發表。", material=source) == []
    assert any("87" in i for i in xa.style.lint_reader("準確率到了 87%。", material=source))
    assert any("親自動手" in i for i in xa.style.lint_reader("我試了一個晚上。", material=source))
    assert xa.style.lint_reader("我試了一個晚上。", material="本機實測紀錄") == []


@pytest.mark.parametrize("repair_reply,ending,flagged", [
    ("開場，朋友看得懂的版本。", "開場，朋友看得懂的版本。", False),
    ("不合格的開頭", "原因很簡單：它猜錯了。", True),
])
def test_review_result_is_rechecked_and_repaired_once(repair_reply, ending, flagged):
    draft = {"title": "初稿", "slug": "reader", "hook": "開場", "tweets": ["開場，一"]}
    notes = {"takeaway": "具體", "changes": ["精簡"], "checks": []}
    edits = [{"review": notes, "title": "改稿", "tweets": [t]} for t in ("開場，原因很簡單：它猜錯了。", repair_reply)]
    replies = [json.dumps(x, ensure_ascii=False) for x in (PLAN, TALK, draft, *edits)]
    req = {"conf": "ICLR2026", "id": "demo01", "save": False, "hook": "開場"}
    with mock.patch.object(_FakeLLM, "chat", side_effect=replies) as chat:
        r = _make_client({}).post("/api/x-articles/paper/short", json=req).json()
    assert chat.call_count == 5 and "還沒改好的地方" in chat.call_args.args[1]
    assert r["reader_review"]["status"] == "reviewed"
    assert r["body_markdown"].endswith(ending)
    assert bool(r["reader_review"]["checks"]) is flagged


def test_engine_outage_keeps_written_draft_and_explains_itself():
    draft = {"title": "初稿", "slug": "reader", "hook": "開場", "tweets": ["開場，一"]}
    req = {"conf": "ICLR2026", "id": "demo01", "save": False, "hook": "開場"}
    outage = RuntimeError("額度用完")
    with mock.patch.object(_FakeLLM, "chat", side_effect=[json.dumps(PLAN), json.dumps(TALK), json.dumps(draft), outage]):
        kept = _make_client({}).post("/api/x-articles/paper/short", json=req).json()
    assert kept["reader_review"]["status"] == "fallback" and kept["body_markdown"] == "開場，一"
    with mock.patch.object(_FakeLLM, "chat", side_effect=outage):
        failed = _make_client({}).post("/api/x-articles/paper/short", json=req)
    assert failed.status_code == 503 and "額度用完" in failed.json()["detail"]
