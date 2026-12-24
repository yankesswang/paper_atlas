"""完整版筆記:原文保留、查證與插入規則(不呼叫模型)。"""
import json

import pytest

from pipelines.notes import full_notes as fn
from pipelines.notes import paper_source as ps

NOTE = """---
title: "Demo"
authors: "A et al."
source: "ICLR 2026"
url: https://arxiv.org/abs/2501.00001v1
code_url: "https://github.com/a/demo"
---

## 30 秒看懂這篇論文

- **在做什麼**: 測試。
- **最亮眼的結果**: 準確率 84.75%。

# 一、這篇想解決什麼痛點？

痛點。

# 二、怎麼做到的？（先看直覺，再看細節）

## 2.1 生活比喻秒懂核心思路

比喻。

## 2.2 運作流程

1. **步驟**\\
   說明。

# 三、實驗證明了什麼？（主要發現與圖表解讀）

## 3.1 發現

- **結論**：很好。

# 四、限制、風險與使用前要注意的事

> [!warning]
> - **限制**：有。

# 五、對研究與工程的啟發

- 啟發。

<!--fusion:start-->
# 附二、跨文獻知識融合(系統生成)
融合。
<!--fusion:end-->
<!-- paper-atlas-id: x -->
<!--graph:start-->
## 相關論文
<!--graph:end-->
"""

HTML = """<article><h1>Demo</h1><div class="ltx_abstract"><p>We study demos.</p></div>
<section class="ltx_section"><h2>1 Introduction</h2><p>Our method reaches 81.93 F1 at the two second threshold, as shown in Table 1.</p></section>
<section class="ltx_section"><h2>2 Results</h2><p>It loses to ABD on GTEA with 73.12 against 81.92 points. It costs $0.22 per query.</p>
<figure class="ltx_table"><figcaption>Table 1: Main results.</figcaption>
<table class="ltx_tabular"><tr><td rowspan="2">Method</td><td colspan="2">GTEA</td></tr><tr><td>F1@5s</td><td>F1@2s</td></tr>
<tr><td>ABD</td><td><math alttext="\\mathbf{81.92}"></math></td><td>74.23</td></tr><tr><td>Ours</td><td>73.12</td><td>63.20</td></tr></table></figure>
<figure class="ltx_figure"><img src="2501.00001v1/fig.png"><figcaption>Figure 2: Overview.</figcaption></figure></section>
<section class="ltx_appendix"><h2>Appendix A Details</h2><p>We train for 25 minutes on one GPU using random seeds.</p></section></article>"""


@pytest.fixture
def src():
    return ps.parse_html(HTML, "https://arxiv.org/html/2501.00001v1")


def test_html_keeps_sections_tables_and_figures(src):
    assert [(s.num, s.appendix) for s in src.sections] == [("abstract", False), ("1", False), ("2", False), ("A", True)]
    rows = src.tables["Table 1"].md.split("\n")
    assert rows[0] == "| Method | GTEA / F1@5s | GTEA / F1@2s |"
    assert rows[2] == "| ABD | 81.92 | 74.23 |"
    assert src.figures["Figure 2"].src == "https://arxiv.org/html/2501.00001v1/fig.png"
    assert "\\$0.22" in src.text()


def test_split_drops_system_tail_but_keeps_fusion():
    front, sections, fusion = fn.split_note(NOTE)
    assert list(sections) == ["30", "一", "二", "2.1", "2.2", "三", "3.1", "四", "五"]
    assert "附二" in fusion and "相關論文" not in "".join(sections.values()) + fusion
    assert front.startswith("---") and "paper-atlas-id" not in sections["五"]


def test_extract_drops_unverifiable_quotes(src, monkeypatch):
    reply = [{"k": "結果", "p": "F1 為 81.93", "q": "reaches 81.93 F1 at the two second threshold", "w": 3},
             {"k": "結果", "p": "F1 為 99.9", "q": "reaches 81.93 F1 at the two second threshold", "w": 3},
             {"k": "結果", "p": "捏造", "q": "this sentence is nowhere in the paper", "w": 3}]
    monkeypatch.setattr(fn, "chunks", lambda s: [("1", False, "x")])
    monkeypatch.setattr(fn, "ask", lambda *a: json.dumps(reply, ensure_ascii=False))
    with fn.ThreadPoolExecutor(1) as pool:
        facts, dropped = fn.extract("Demo", src, pool)
    assert [f.p for f in facts] == ["F1 為 81.93"] and dropped == 2


def _correct(monkeypatch, src, items, verdict):
    _, sections, _ = fn.split_note(NOTE)
    monkeypatch.setattr(fn, "ask", lambda system, *_: json.dumps(items if system == fn.CHECK_SYS else verdict, ensure_ascii=False))
    with fn.ThreadPoolExecutor(1) as pool:
        return fn.correct("Demo", sections, src, pool)


def _line(text):
    _, sections, _ = fn.split_note(NOTE)
    return next(i for i, ln in enumerate("\n".join(sections.values()).split("\n"), 1) if text in ln)


QUOTE = "reaches 81.93 F1 at the two second threshold"


def test_correction_needs_quote_and_known_numbers(src, monkeypatch):
    good = {"line": _line("84.75"), "old": "84.75%", "new": "81.93%", "why": "配錯", "q": QUOTE}
    items = [good, {**good, "old": "準確率", "new": "召回率 12.34"}, {**good, "q": "not a sentence in the paper"}]
    fixed, done, rejected = _correct(monkeypatch, src, items, {"original_wrong": True, "fixed_ok": True})
    assert "準確率 81.93%" in fixed["30"] and len(done) == 1
    assert {r["rejected"] for r in rejected} == {"更正後的數字論文沒有", "論文原句對不上"}


def test_correction_is_judged_on_the_whole_line(src, monkeypatch):
    good = {"line": _line("84.75"), "old": "84.75%", "new": "81.93%", "why": "配錯", "q": QUOTE}
    better = "- **最亮眼的結果**: F1@2s 為 81.93，但輸給 ABD 的 74.23。"
    fixed, done, _ = _correct(monkeypatch, src, [good], {"original_wrong": True, "fixed_ok": False, "better": better})
    assert better in fixed["30"] and done[0]["after"] == better
    fixed, done, rejected = _correct(monkeypatch, src, [good], {"original_wrong": True, "fixed_ok": False, "better": better.replace("74.23", "99.99")})
    assert "84.75%" in fixed["30"] and not done and rejected
    fixed, done, _ = _correct(monkeypatch, src, [good], {"original_wrong": False, "fixed_ok": True})
    assert "84.75%" in fixed["30"] and not done


def test_correction_accepts_header_and_row_quoted_together(src, monkeypatch):
    item = {"line": _line("84.75"), "old": "84.75%", "new": "81.93%", "why": "配錯", "q": "| 自己寫的表頭 | A | B |\n" + QUOTE}
    _, done, rejected = _correct(monkeypatch, src, [item], {"original_wrong": True, "fixed_ok": True})
    assert done and not rejected


def test_correction_may_not_drop_other_true_numbers(src, monkeypatch):
    line = "- **最亮眼的結果**: 準確率 84.75%，GTEA 為 73.12。"
    monkeypatch.setitem(globals(), "NOTE", NOTE.replace("- **最亮眼的結果**: 準確率 84.75%。", line))
    item = {"line": _line("84.75"), "old": "84.75%", "new": "81.93%", "why": "配錯", "q": QUOTE}
    verdict = {"original_wrong": True, "fixed_ok": False, "better": "- **最亮眼的結果**: 準確率 81.93%，在 GTEA 也不錯。"}
    fixed, done, rejected = _correct(monkeypatch, src, [item], verdict)
    assert line in fixed["30"] and not done and rejected


@pytest.mark.parametrize("lines, at, end", [
    (["- **能量**：", "  $E$", "", "  **白話說就是**：距離。", "", "- **下一條**：x"], 2, 4),   # 公式與白話不拆開
    (["- **設定**：", "  - 高層：7B", "  - 低層：3B", "- **下一條**：x"], 1, 3),                  # 不搶走子項
    (["| a | b |", "| :- | :- |", "| 1 | 2 |", "", "> **一句話讀表**：x", "", "文字"], 1, 5),
    (["![圖](u)", "*圖 1：x*", "- **怎麼看這張圖**：y", "- **結論**：z"], 1, 3),
    (["1. **步驟**\\", "   說明。", "", "2. **步驟**"], 1, 2),
    (["- **結論**：很好。", "", "> [!warning]"], 1, 1),
])
def test_insert_point_keeps_groups_together(lines, at, end):
    assert fn.settle(lines, at, "- **補充**：y") == end


def test_insert_under_a_step_stays_inside_the_step():
    out = fn.insert(["1. **甲**：x。", "", "2. **乙**：y。"], {1: ["- **補充**：z。"]})
    assert out == "1. **甲**：x。\n   - **補充**：z。\n\n2. **乙**：y。"


def test_insert_after_a_quote_inside_a_step_is_indented():
    lines = ["1. **甲**\\", "   說明", "", "   > 原因", "", "2. **乙**"]
    assert fn.insert(lines, {4: ["- **補充**：z。"]}).split("\n")[3:] == ["   > 原因", "", "   - **補充**：z。", "", "2. **乙**"]


def test_group_can_extend_an_existing_section(src, monkeypatch):
    facts = _facts(src)
    group = {"caveat": [], "new": [{"parent": "3.1", "title": "同一件事", "facts": [facts[0].id], "table": "Table 1"}], "tables": []}
    monkeypatch.setattr(fn, "ask_json", lambda system, *_: {facts[0].id: "新三"} if system == fn.PLACE_SYS else group)
    with fn.ThreadPoolExecutor(1) as pool:
        got = fn.plan("Demo", {"三": "x", "3.1": "y"}, facts, src, pool)
    assert got["new"] == [] and [f.id for f in got["add"]["3.1"]] == [facts[0].id]
    assert [(x["section"], x["table"]) for x in got["tables"]] == [("3.1", "Table 1")]


def test_repeated_caveat_is_dropped(src, monkeypatch):
    draft = "- **論文發現**：文字記憶無法記錄看過的物體。\n- **解讀時要注意**：文字記憶無法記錄看過的物體。"
    monkeypatch.setattr(fn, "ask", lambda system, *_: '{"problems": []}' if system == fn.JUDGE_SYS else draft)
    item = {"parent": "三", "title": "發現", "facts": [fn.Fact(**{**vars(f), "k": "限制"}) for f in _facts(src)], "table": None, "figure": None}
    assert fn.write_new("Demo", item, src, [])[1] == "- **論文發現**：文字記憶無法記錄看過的物體。"


def test_spacing_only_where_the_line_uses_it():
    assert fn.spaced("係數從 A 提升", "係數從Attention 提升") == "係數從 Attention 提升"
    assert fn.spaced("係數從A提升", "係數從Attention提升") == "係數從Attention提升"


def test_insert_never_touches_original_lines():
    lines = ["- **結論**：很好。", "", "> [!warning]", "> - **限制**：有。"]
    out = fn.insert(lines, {1: ["- **解讀時要注意**:只測一次。"], 4: ["> - **範圍**：小。"]})
    assert out.split("\n") == ["- **結論**：很好。", "- **解讀時要注意**：只測一次。", "", "> [!warning]", "> - **限制**：有。", "> - **範圍**：小。"]


def test_assemble_numbers_new_sections_after_existing_ones():
    front, sections, fusion = fn.split_note(NOTE)
    out = fn.assemble(front, sections, {"二": [("新方法", "內容")], "三": [("新發現", "內容")]}, fusion, fn.references(front, "依據。"))
    heads = [ln for ln in out.split("\n") if ln.startswith("#")]
    assert heads.index("## 2.3 新方法") == heads.index("## 2.2 運作流程") + 1
    assert heads.index("## 3.2 新發現") == heads.index("## 3.1 發現") + 1
    assert heads[-1] == "# 參考資料" and "https://github.com/a/demo" in out
    assert fn.check(NOTE, out, []) == []
    assert fn.check(NOTE, out.replace("痛點。", ""), [])


def test_table_translation_must_keep_every_number(src, monkeypatch):
    tab = src.tables["Table 1"]
    monkeypatch.setattr(fn, "ask", lambda *a: tab.md.replace("Method", "方法"))
    assert fn.render_table(tab, False).startswith("| 方法 |")
    monkeypatch.setattr(fn, "ask", lambda *a: tab.md.replace("81.92", "81.9"))
    assert fn.render_table(tab, False) == tab.md


@pytest.mark.parametrize("raw,want", [
    ("**結論**:模型,好", "**結論**：模型，好"),
    ("見 `a:b` 與 https://a.b/c:d", "見 `a:b` 與 https://a.b/c:d"),
    ("公式 $f(x),y$ 中", "公式 $f(x),y$ 中"),
    ("表2在GTEA達73%以上", "表 2 在 GTEA 達 73% 以上"),
    ("在Table 4中,Breakfast (公開)", "在表 4 中，Breakfast（公開）"),
])
def test_wide_punctuation(raw, want):
    assert fn.wide(raw) == want


def test_money_is_escaped_but_math_is_not():
    assert fn.money(r"滿足 $0 < r \leq 1$。") == r"滿足 $0 < r \leq 1$。"
    assert fn.money("成本 $0.22 比 $0.95 低") == "成本 \\$0.22 比 \\$0.95 低"
    assert fn.money("設 $0.15$ 與 $x=1$") == "設 $0.15$ 與 $x=1$"


def _facts(src):
    return [fn.Fact("F1", "結果", "F1@2s 為 81.93", QUOTE, 3, "1", False)]


def test_verify_rewrites_then_deletes_what_stays_wrong(src, monkeypatch):
    calls = []

    def ask(system, user, *_):
        calls.append(system)
        if system == fn.JUDGE_SYS:
            return json.dumps({"problems": [{"text": "全面領先", "why": "輸給 ABD"}] if "全面領先" in user else []}, ensure_ascii=False)
        return "- 修好了。" if "甲" in user.split("<筆記>")[1] else "- 乙仍然全面領先。\n- F1@2s 為 81.93。"
    monkeypatch.setattr(fn, "ask", ask)
    drafts = [("- 甲全面領先。", _facts(src), ""), ("- 乙全面領先。\n- F1@2s 為 81.93。", _facts(src), ""), ("- 沒問題。", _facts(src), "")]
    texts, log = fn.verify(drafts, src)
    assert texts == ["- 修好了。", "- F1@2s 為 81.93。", "- 沒問題。"]
    assert calls.count(fn.JUDGE_SYS) == 2 and [x["action"] for x in log] == ["重寫", "重寫", "刪除"]


def test_verify_flags_numbers_missing_from_the_paper(src, monkeypatch):
    monkeypatch.setattr(fn, "ask", lambda system, *_: '{"problems": []}' if system == fn.JUDGE_SYS else "- 準確率 77.77。")
    texts, log = fn.verify([("- 準確率 77.77。", _facts(src), "")], src)
    assert texts == [""] and "77.77" in log[0]["why"]


def test_additions_keep_step_indent(src, monkeypatch):
    reply = "<<<AFTER 2 | F1>>>\n   只在工業資料上成立。\n<<<END>>>"
    monkeypatch.setattr(fn, "ask", lambda system, *_: '{"problems": []}' if system == fn.JUDGE_SYS else reply)
    out = fn.write_additions("Demo", "2.2", "1. **步驟**\\\n   說明。", _facts(src), src, [])
    assert out == "1. **步驟**\\\n   說明。\n\n   只在工業資料上成立。"


def test_new_section_title_is_checked_with_its_body(src, monkeypatch):
    item = {"parent": "三", "title": "證明全面勝出", "facts": _facts(src), "table": None, "figure": None}
    seen = []

    def ask(system, user, *_):
        if system == fn.JUDGE_SYS:
            seen.append(user)
            return json.dumps({"problems": [{"text": "證明全面勝出", "why": "太滿"}] if "證明全面勝出" in user.split("<筆記>")[1] else []}, ensure_ascii=False)
        return "標題：工業資料上領先\n\n- **結論**：只看工業資料。" if system == fn.FIX_SYS else "- **結論**：只看工業資料。"

    monkeypatch.setattr(fn, "ask", ask)
    assert fn.write_new("Demo", item, src, []) == ("工業資料上領先", "- **結論**：只看工業資料。")
    assert "標題：證明全面勝出" in seen[0]


def test_template_text_is_never_kept(src, monkeypatch):
    item = {"parent": "三", "title": "發現", "facts": _facts(src), "table": None, "figure": None}
    monkeypatch.setattr(fn, "ask", lambda system, *_: '{"problems": []}' if system == fn.JUDGE_SYS else "- **舊直覺**：一般人會怎麼想（一句）")
    assert fn.write_new("Demo", item, src, [])[1] == ""


def test_plan_accepts_bare_numbers_as_fact_ids(src, monkeypatch):
    facts = _facts(src)
    n = int(facts[0].id[1:])
    monkeypatch.setattr(fn, "ask_json", lambda system, *_: {facts[0].id: "已有"} if system == fn.PLACE_SYS else {"caveat": [n], "new": [], "tables": []})
    with fn.ThreadPoolExecutor(1) as pool:
        got = fn.plan("Demo", {"30": "x", "三": "y"}, facts, src, pool)
    assert [f.id for f in got["caveat"]] == [facts[0].id]


def test_sum_of_a_table_row_counts_as_known(src):
    assert "77" in fn.sums("| MemER | 59 | 57 | 1 | 20 | 19 | 18 | 20 |") and "76" not in fn.sums("| 20 | 19 | 18 | 20 |")


def test_caveat_line_needs_a_limit_from_the_paper(src, monkeypatch):
    draft = "- **結論**：只看工業資料。\n- **解讀時要注意**：只測一個視角。"
    monkeypatch.setattr(fn, "ask", lambda system, *_: '{"problems": []}' if system == fn.JUDGE_SYS else draft)
    facts = _facts(src)
    item = {"parent": "三", "title": "發現", "facts": [fn.Fact(**{**vars(f), "k": "結果"}) for f in facts], "table": None, "figure": None}
    assert "解讀時要注意" not in fn.write_new("Demo", item, src, [])[1]
    item["facts"] = [fn.Fact(**{**vars(f), "k": "限制"}) for f in facts]
    assert "解讀時要注意" in fn.write_new("Demo", item, src, [])[1]
