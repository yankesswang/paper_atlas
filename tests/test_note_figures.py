from urllib.error import HTTPError

import fitz
import pytest

from pipelines.notes import paper_notes


def _http_error(code):
    return HTTPError("https://example.org", code, "err", {}, None)


def test_get_retry_retries_transient_errors(monkeypatch):
    monkeypatch.setattr(paper_notes.time, "sleep", lambda _s: None)
    calls = []

    def flaky(url, timeout=60):
        calls.append(url)
        if len(calls) < 3:
            raise _http_error(429)
        return b"ok"

    assert paper_notes.get_retry("u", fetch=flaky) == b"ok"
    assert len(calls) == 3


def test_get_retry_gives_up_immediately_on_404(monkeypatch):
    monkeypatch.setattr(paper_notes.time, "sleep", lambda _s: None)
    calls = []

    def missing(url, timeout=60):
        calls.append(url)
        raise _http_error(404)

    with pytest.raises(HTTPError):
        paper_notes.get_retry("u", fetch=missing)
    assert len(calls) == 1


def test_fetch_figures_survives_rate_limited_image(monkeypatch):
    monkeypatch.setattr(paper_notes.time, "sleep", lambda _s: None)
    html = (b'<figure><img src="x1.png"><figcaption>Figure 1: Overview</figcaption></figure>')
    png = b"\x89PNG" + b"0" * 5000
    hits = {"img": 0}

    def fetch(url, timeout=60):
        if url.endswith("x1.png"):
            hits["img"] += 1
            if hits["img"] == 1:
                raise _http_error(503)
            return png
        return html

    figs = paper_notes.fetch_figures("2601.00001v1", fetch=fetch, pdf_fallback=False)
    assert [f["caption"] for f in figs] == ["Figure 1: Overview"]


def _vector_figure_pdf() -> bytes:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 90), "Body text paragraph above the figure.", fontsize=10)
    # 向量圖:座標軸 + 長條,沒有任何點陣圖 → pdfimages 抽不到
    page.draw_line((80, 150), (80, 380))
    page.draw_line((80, 380), (500, 380))
    for i, h in enumerate((120, 200, 80, 160)):
        page.draw_rect(fitz.Rect(110 + i * 90, 380 - h, 170 + i * 90, 380), fill=(0.2, 0.4, 0.8))
    page.insert_text((72, 400), "Figure 1: Accuracy of four methods on the benchmark.", fontsize=9)
    page.insert_text((72, 440), "More body text after the caption.", fontsize=10)
    return doc.tobytes()


def test_pdf_caption_crop_extracts_vector_figure():
    figs = paper_notes._figs_from_pdf_bytes(_vector_figure_pdf(), "conf_1", url="https://example.org/p.pdf")
    assert figs[0]["page"] == "https://example.org/p.pdf#page=1"
    assert len(figs) == 1
    fig = figs[0]
    assert fig["fname"] == "conf_1_fig01.png"
    assert fig["caption"].startswith("Figure 1: Accuracy")
    pix = fitz.Pixmap(fig["data"])
    assert pix.width > pix.height  # 只截到圖區,不是整頁


def test_insert_figs_places_block_under_section_three():
    body = "## TL;DR\nx\n\n# 三、實驗證明了什麼？\n原本內容\n"
    out = paper_notes.insert_figs(body, [{"fname": "a.png", "caption": "Figure 1: c"}])
    assert "# 三、實驗證明了什麼？\n\n![[a.png]]\n*Figure 1: c*\n原本內容" in out


def test_main_figs_first_moves_appendix_figures_last():
    figs = [{"caption": "Figure S1: app"}, {"caption": "Figure 2: main"}, {"caption": ""}]
    assert [f["caption"] for f in paper_notes.main_figs_first(figs)] == ["Figure 2: main", "", "Figure S1: app"]


def _two_column_pdf() -> bytes:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    para = " ".join(["word"] * 60)
    for x0 in (40, 310):
        page.insert_textbox(fitz.Rect(x0, 60, x0 + 245, 140), para, fontsize=9)
    page.insert_textbox(fitz.Rect(310, 400, 555, 480), para, fontsize=9)
    # 左欄圖、右欄同高度另一塊繪圖(不該被截進左欄的圖);畫細線讓 PNG 有足夠細節
    for x0, x1, rgb in ((50, 270, (0.9, 0.3, 0.3)), (330, 540, (0.3, 0.3, 0.9))):
        for i in range(34):
            page.draw_line((x0, 160 + i * 5), (x1 - (i * 37) % 120, 160 + i * 5), color=rgb, width=2)
    page.insert_text((45, 350), "Figure 1: Left column plot.", fontsize=9)
    return doc.tobytes()


def test_pdf_caption_crop_respects_two_column_layout():
    figs = paper_notes._figs_from_pdf_bytes(_two_column_pdf(), "c")
    assert len(figs) == 1
    pix = fitz.Pixmap(figs[0]["data"])
    # 只含左欄圖(寬約 220pt),不會橫跨到右欄
    assert pix.width / pix.height < 1.6


def test_insert_figs_prefers_figure_section_in_legacy_template():
    body = "# 三、方法細節\nm\n# 四、實驗結果\nr\n# 六、關鍵圖表解讀\nk\n"
    out = paper_notes.insert_figs(body, [{"fname": "a.png", "caption": ""}])
    assert "# 六、關鍵圖表解讀\n\n![[a.png]]\nk" in out
    assert out.index("![[a.png]]") > out.index("四、實驗結果")


def test_nested_html_subfigures_keep_parent_caption(monkeypatch):
    html = b"""<figure id="F1">
      <figure><img src="a.png"><figcaption>(a) OT</figcaption></figure>
      <figure><img src="b.png"><figcaption>(b) FM</figcaption></figure>
      <figcaption>Figure 1: Comparison of OT and FM.</figcaption>
    </figure>"""
    parsed = paper_notes.html_figures(html.decode())
    assert len(parsed) == 1
    assert parsed[0]["images"] == ["a.png", "b.png"]
    assert parsed[0]["caption"] == "Figure 1: Comparison of OT and FM."
    monkeypatch.setattr(paper_notes, "_figures_from_pdf", lambda *_: [
        {"caption": "Figure 1: Comparison of OT and FM.", "data": b"full-comparison"}])
    figs = paper_notes.fetch_figures("2601.00001", fetch=lambda *_args, **_kwargs: html)
    assert len(figs) == 1
    assert figs[0]["data"] == b"full-comparison"
    assert figs[0]["caption"].startswith("Figure 1:")
    # An unavailable full figure must not silently become a single misleading panel.
    [fig] = paper_notes.fetch_figures("2601.00001", fetch=lambda *_args, **_kwargs: html, pdf_fallback=False)
    root = "https://arxiv.org/html/2601.00001"
    assert fig["links"] == [f"{root}/a.png", f"{root}/b.png"] and fig["page"] == f"{root}#F1" and not fig["data"]


def test_pdf_labels_bridge_gap_and_preserve_original_number():
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    for i in range(35):
        page.draw_line((80, 150 + i * 4), (480 - i % 4 * 30, 150 + i * 4), color=(0.2, 0.4, 0.8), width=2)
    page.insert_text((140, 304), "(a) First panel       (b) Second panel", fontsize=9)
    page.insert_text((72, 327), "Figure 7: Shared caption below panel labels.", fontsize=9)
    figs = paper_notes._crop_figures_by_caption(doc.tobytes(), "test", 8)
    assert len(figs) == 1
    assert figs[0]["fname"] == "test_fig07.png"
    assert figs[0]["caption"].startswith("Figure 7:")
    assert fitz.Pixmap(figs[0]["data"]).height > 300


def test_html_download_failure_does_not_renumber_later_figure(monkeypatch):
    monkeypatch.setattr(paper_notes.time, "sleep", lambda _: None)
    html = b"""<figure><img src="missing.png"><figcaption>Figure 1: Missing</figcaption></figure>
    <figure><img src="ok.png"><figcaption>Figure 3: Available</figcaption></figure>"""
    def fetch(url, **kwargs):
        if url.endswith("missing.png"):
            raise _http_error(404)
        return b"x" * 5000 if url.endswith("ok.png") else html
    figs = paper_notes.fetch_figures("2601.00001", fetch=fetch, pdf_fallback=False)
    assert len(figs) == 1
    assert figs[0]["fname"] == "arxiv_2601_00001_fig03.png"
