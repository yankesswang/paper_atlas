from pipelines.notes import official, paper_notes
from scripts.migrate_official_figures import transform, save
from scripts.backfill_note_figures import real_embeds

PAPER = "2605.15871v2"
URL = "https://arxiv.org/html/2605.15871v2/plot.svg"
NAME = "arxiv_2605_15871_fig01.png"
LOCAL = "arxiv_2605_15871_fig02.png"
MD = f"""---
url: https://arxiv.org/abs/{PAPER}
---
![[arxiv_2605_15871_overview.png]]
*一圖看懂（科普總覽圖卡）*
![[{NAME}|600]]
*圖 4：原說明*
![[{LOCAL}]]
"""


def test_convert_mixed_and_skip_ambiguous():
    result = transform(MD, PAPER, {"1": URL})
    assert f"![原論文圖 1]({URL})" in result
    assert "*圖 4：原說明*" in result and LOCAL in result
    assert "overview" not in result and "一圖看懂" not in result
    assert transform(result, PAPER, {"1": URL}) == result
    assert transform(MD, PAPER, {}) == MD
    assert transform(MD, PAPER[:-1]+"1", {"1": URL}) == MD
    assert URL in real_embeds(result)
    assert official.apply_urls(f"```\n![[{NAME}]]\n```", {NAME:URL}).startswith("```\n![[")


def test_new_notes_link_every_figure_and_save_no_images(tmp_path, monkeypatch):
    monkeypatch.setattr(paper_notes, 'NOTES_ROOT', tmp_path)
    md = f"""# 三、實驗
![[{NAME}|600]]
*Figure 1: A*

![[{LOCAL}]]
*Figure 2: B*

![[drawn.png]]
*Figure A.3: C*

![[nowhere.png]]
*Figure 4: D*
後面的文字，`![[{NAME}]]` 是程式碼。
"""
    page = "https://arxiv.org/html/2605.15871v2#A1.F3"
    figs = [dict(fname=NAME, caption="Figure 1: A", links=[URL], page="p", data=b'x'),
            dict(fname=LOCAL, caption="Figure 2: B", links=[URL, URL.replace("plot", "b")], page="p", data=b'x'),
            dict(fname="drawn.png", caption="Figure A.3: C", links=[], page=page, data=b'x'),
            dict(fname="nowhere.png", caption="Figure 4: D", data=b'x')]
    paper_notes._write_note(dict(title='Example', id='1'), ('test', md, figs))
    note = next(tmp_path.rglob('*.md')).read_text()
    assert f"![原論文圖 1]({URL})\n*Figure 1: A*" in note
    assert f"![原論文圖 2]({URL}) ![原論文圖 2]({URL.replace('plot', 'b')})\n*Figure 2: B*" in note
    assert f"[看原論文 Figure A.3]({page})\n*Figure A.3: C*" in note
    assert "Figure 4" not in note and "nowhere" not in note
    assert f"`![[{NAME}]]` 是程式碼" in note
    assert [p.name for p in tmp_path.rglob('*') if p.is_file()] == ['Example.md']
    assert page in real_embeds(note)


def test_overview_card_is_the_only_saved_image(tmp_path, monkeypatch):
    monkeypatch.setattr(paper_notes, 'NOTES_ROOT', tmp_path)
    figs = [dict(fname="x_overview.png", caption="一圖看懂本篇論文", data=b'card', card=True)]
    paper_notes._write_note(dict(title='Example', id='1'), ('test', "![[x_overview.png]]\n", figs))
    assert "![[x_overview.png]]" in next(tmp_path.rglob('*.md')).read_text()
    assert [p.name for p in tmp_path.rglob('*.png')] == ["x_overview.png"]


def test_panels_need_every_part():
    def fig(html):
        return paper_notes.html_figures(html)[0]
    two = '<figure><img src="a.png"></figure><figure><img src="b.png"></figure>'
    cap = '<figcaption>Figure 2: X</figcaption>'
    root = f"https://arxiv.org/html/{PAPER}/"
    assert official.panels(PAPER, fig(f"<figure>{two}{cap}</figure>")) == [root + "a.png", root + "b.png"]
    assert not official.panels(PAPER, fig(f"<figure>{two}<figure><table></table></figure>{cap}</figure>"))
    assert not official.panels(PAPER, fig(f'<figure><svg><image/></svg><img src="a.png">{cap}</figure>'))
    assert not official.panels(PAPER, fig(f"<figure>{two}<figcaption>Table 1: X</figcaption></figure>"))
    # 沒指定版本的論文,圖檔路徑仍帶版本
    assert official.asset_url("2605.15871", f"{PAPER}/a.png") == root + "a.png"


def test_backup_and_conflict(tmp_path):
    path = tmp_path/'paper.md'
    (tmp_path/'originals').mkdir()
    path.write_text(MD)
    assert save(path, MD.encode(), 'updated', tmp_path) == 'converted'
    assert save(path, MD.encode(), 'stale', tmp_path) == 'conflict'
    assert path.read_text() == 'updated'
    assert next((tmp_path/'originals').iterdir()).read_text() == MD


def test_only_unique_official_assets():
    f = dict(caption='Figure 1: A', images=['plot.svg'], nested=False)
    assert official.numbered([f], PAPER) == {1:URL}
    assert not official.numbered([f,f], PAPER)
    for image in ['../wrong.png','//example.org/x.png','data:image/png,foo','https://arxiv.org/html/2605.15871v1/x.png']:
        assert not official.asset_url(PAPER,image)


def test_search_without_local_dir(monkeypatch, tmp_path):
    from backend.app import store
    path = tmp_path/'test.md'
    path.write_text(transform(MD, PAPER, {'1':URL}))
    monkeypatch.setattr(store, 'resolve_note', lambda _:path)
    assert store.Store._gather_figures([dict(note_path='test.md')])[0]['url']==URL
    path.write_text(f"![原論文圖 A.1]({URL}) ![原論文圖 A.1]({URL.replace('plot', 'b')})\n*Figure A.1: Two panels.*\n")
    [fig] = store.Store._gather_figures([dict(note_path='test.md')])
    assert fig['url'] == URL and fig['caption'] == 'Figure A.1: Two panels.'


def test_revisit_converted_note_without_second_marker():
    first = transform(MD, PAPER, {"1": URL})
    url2 = "https://arxiv.org/html/2605.15871v2/x2.png"
    again = transform(first, PAPER, {"1": URL, "2": url2})
    assert f"![原論文圖 2]({url2})" in again and LOCAL not in again
    assert again.count(official.MARKER) == 1
    assert transform(again, PAPER, {"1": URL, "2": url2}) == again


def test_wrapper_figure_splits_numbered_inner_figures():
    html = """<figure class="wrapper">
      <figure id="F3"><img src="x3.png"><figcaption>Figure 3: Left.</figcaption></figure>
      <figure id="F4"><img src="x4.png"><figcaption>Figure 4: Right.</figcaption></figure>
    </figure>"""
    parsed = paper_notes.html_figures(html)
    assert [(f["caption"], f["images"], f["nested"]) for f in parsed] == [
        ("Figure 3: Left.", ["x3.png"], False), ("Figure 4: Right.", ["x4.png"], False)]
    assert official.numbered(parsed, PAPER) == {
        3: "https://arxiv.org/html/2605.15871v2/x3.png", 4: "https://arxiv.org/html/2605.15871v2/x4.png"}
