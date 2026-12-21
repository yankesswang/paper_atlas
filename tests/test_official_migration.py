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


def test_new_notes_save_only_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(paper_notes, 'NOTES_ROOT', tmp_path)
    figs = [dict(fname=NAME, source_url=URL, data=b'local'), dict(fname=LOCAL, data=b'pdf')]
    paper_notes._write_note(dict(title='Example', id='1'), ('test', MD, figs))
    note = next(tmp_path.rglob('*.md'))
    assert URL in note.read_text()
    assert sorted(p.name for p in tmp_path.rglob('*.png')) == [LOCAL]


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
