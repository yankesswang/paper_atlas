"""詳細版補丁:呼叫次數、程式檢查、套用規則(不呼叫模型)。"""
import json

import pytest

from pipelines.notes import full_notes as fn
from pipelines.notes import patch_notes as pn
from test_full_notes import NOTE, QUOTE, src  # noqa: F401


def _line(text):
    rows = [ln for t in fn.split_note(NOTE)[1].values() for ln in t.split("\n")]
    return next(i for i, ln in enumerate(rows, 1) if text in ln)


def _propose(monkeypatch, src, fixes, more, review):
    calls = []

    def ask(system, *_):
        calls.append(system)
        return json.dumps({fn.CHECK_SYS: fixes, pn.ADD_SYS: more}.get(system, review), ensure_ascii=False)

    monkeypatch.setattr(fn, "ask", ask)
    return *pn.propose("Demo", fn.split_note(NOTE)[1], src, []), calls


def test_three_calls_and_failed_reviews_are_dropped(src, monkeypatch):
    fix = {"line": _line("84.75"), "old": "84.75%", "new": "81.93%", "why": "配錯", "q": QUOTE}
    more = {"add": [{"after": _line("說明。"), "text": "訓練 25 分鐘。", "q": QUOTE}, {"after": _line("比喻。"), "text": "- 準確率 77.77。", "q": QUOTE}],
            "caveat": {"text": "在 GTEA 輸給 ABD。", "q": QUOTE}}
    ops, dropped, calls = _propose(monkeypatch, src, [fix], more, {"P1": "ok", "P2": "ok", "P3": "說得太滿"})
    assert len(calls) == 3
    assert [o["op"] for o in ops] == ["fix", "add"]
    assert {d["rejected"] for d in dropped} == {"論文沒有這些數字:77.77", "說得太滿"}


def test_quote_must_exist(src, monkeypatch):
    more = {"add": [{"after": _line("比喻。"), "text": "很好。", "q": "this sentence is not in the paper at all"}]}
    ops, dropped, calls = _propose(monkeypatch, src, [], more, {})
    assert ops == [] and dropped[0]["rejected"] == "論文原句對不上" and len(calls) == 2


def test_apply_keeps_every_original_line_and_needs_no_model(monkeypatch):
    monkeypatch.setattr(fn, "ask", lambda *_: pytest.fail("套用不應該呼叫模型"))
    patch = {"label": "依據。", "ops": [
        {"op": "fix", "section": "30", "line": "- **最亮眼的結果**: 準確率 84.75%。", "to": "- **最亮眼的結果**: 準確率 81.93%。"},
        {"op": "caveat", "text": "在 GTEA 輸給 ABD。"},
        {"op": "add", "section": "2.2", "after": "   說明。", "text": "- **補充**：x。"},
        {"op": "add", "section": "2.2", "after": "這行已經被改掉", "text": "- y"},
        {"op": "table", "section": "三", "table": "Table 1", "title": "主要結果", "md": "| a |\n| :- |\n| 1 |"},
        {"op": "section", "parent": "三", "title": "新發現", "found": "x。", "so": "y。"}]}
    text, problems = pn.apply(NOTE, patch)
    assert problems == ["找不到插入位置:這行已經被改掉"]
    assert "準確率 81.93%。\n- **但要注意**: 在 GTEA 輸給 ABD。" in text
    assert "   說明。\n\n   - **補充**：x。" in text
    assert "<summary>主要結果（表 1）</summary>" in text and "## 3.2 新發現" in text


def test_hand_edited_file_is_never_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(pn, "PATCHES", tmp_path / "p")
    patch = {"label": "依據。", "ops": []}
    assert "通過" in pn.write("c:1", NOTE, patch, tmp_path, False)
    assert "通過" in pn.write("c:1", NOTE, patch, tmp_path, False)
    (tmp_path / "c_1.md").write_text("人工改過")
    assert "沒有覆蓋" in pn.write("c:1", NOTE, patch, tmp_path, False)
    assert (tmp_path / "c_1.md").read_text() == "人工改過"


def test_latex_in_json_survives(monkeypatch):
    monkeypatch.setattr(fn, "ask", lambda *_: r'{"text": "$\theta$ 與 $\frac{1}{2}$"}')
    assert pn._json("s", "u", dict, 1, 0)["text"] == r"$\theta$ 與 $\frac{1}{2}$"


def test_properly_escaped_json_is_not_asked_again(monkeypatch):
    calls = []
    monkeypatch.setattr(fn, "ask", lambda *a: calls.append(a) or r'[{"why": "他說 \"好\"", "q": "| $\\checkmark$ | 40 |\n| x |", "n": "\nabla"}]')
    assert pn._json("s", "u", list, 1, 0) == [{"why": '他說 "好"', "q": "| $\\checkmark$ | 40 |\n| x |", "n": "\\nabla"}]
    assert len(calls) == 1


def test_numbers_already_in_the_note_are_allowed(src, monkeypatch):
    more = {"add": [{"after": _line("比喻。"), "text": "- **補充**：準確率 84.75 以外還要看速度。", "q": QUOTE}]}
    ops, dropped, _ = _propose(monkeypatch, src, [], more, {"P1": "ok"})
    assert len(ops) == 1 and not dropped


def test_fix_that_admits_nothing_is_wrong_is_ignored(src, monkeypatch):
    fix = {"line": _line("84.75"), "old": "84.75%", "new": "81.93%", "why": "再看一次,這裡沒有錯。", "q": QUOTE}
    assert _propose(monkeypatch, src, [fix], {}, {})[0] == []


def test_table_heading_has_no_latex_or_citations():
    assert pn.heading(r"Impact of the weight ( $\lambda$) on GTEA [14]. The best results.") == "Impact of the weight (λ) on GTEA"


def test_tables_are_copied_without_a_model(src, monkeypatch):
    monkeypatch.setattr(fn, "ask", lambda *_: pytest.fail("表格不應該呼叫模型"))
    assert pn.plain("| Method | A |\n| :--- | :--- |\n| Group |  |\n| X | 1± 2 |") == "| 方法 | A |\n| :--- | :--- |\n| **Group** |  |\n| X | 1 ± 2 |"


def test_thirty_second_summary_only_gets_the_caveat(src, monkeypatch):
    more = {"add": [{"after": _line("84.75"), "text": "- **評測**：訓練 25 分鐘。", "q": QUOTE}]}
    assert _propose(monkeypatch, src, [], more, {"P1": "ok"})[0][0]["section"] == "三"


def test_blank_anchor_moves_to_the_line_above(src, monkeypatch):
    rows = [ln for t in fn.split_note(NOTE)[1].values() for ln in t.split("\n")]
    blank = _line("## 2.2") + 1
    assert not rows[blank - 1].strip()
    more = {"add": [{"after": blank, "text": "訓練 25 分鐘。", "q": QUOTE}]}
    ops, _, _ = _propose(monkeypatch, src, [], more, {"P1": "ok"})
    assert ops[0]["after"] == rows[blank - 2]


def test_section_read_line_escapes_money():
    text = pn.section_text({"md": "| a |", "read": "成本從 $0.2778 降至 $0.1813。", "found": "x"})
    assert r"\$0.2778 降至 \$0.1813" in text


def test_squeezed_table_is_not_usable():
    assert pn.usable("| a | b |\n| :- | :- |\n| 1 | 2 |\n| 3 | 4 |")
    assert not pn.usable("| " + "x " * 200 + "| b |\n| :- | :- |\n| 1 | 2 |\n| 3 | 4 |")
    assert not pn.usable("| a | b |\n| :- | :- |")
