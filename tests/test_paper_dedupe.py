from pipelines.paper_dedupe import dedupe_rows, group_duplicates, title_key


def row(pid, title, typ="poster", authors="Ada Lovelace; Alan Turing", url="", **kw):
    return {"conf": "neurips2026", "id": pid, "title": title, "type": typ, "authors": authors, "url": url, **kw}


def test_oral_listed_twice_is_merged_keeping_first_row():
    rows = [
        row("1", "MLS-Bench: A Holistic Assessment", "spotlight", url="https://neurips.cc/virtual/2026/poster/1"),
        row("2", "Other paper"),
        row("3", "MLS-Bench: a holistic assessment!", "oral", url="https://openreview.net/forum?id=X",
            abstract="longer abstract"),
    ]
    out, dropped = dedupe_rows(rows)
    assert dropped == 1
    assert [r["id"] for r in out] == ["1", "2"]
    assert out[0]["type"] == "oral"
    assert out[0]["url"] == "https://openreview.net/forum?id=X"
    assert out[0]["abstract"] == "longer abstract"


def test_same_title_different_authors_is_not_merged():
    rows = [row("1", "Attention", authors="A One"), row("2", "Attention", authors="B Two")]
    assert group_duplicates(rows) == []


def test_same_title_in_different_conferences_is_not_merged():
    rows = [row("1", "Same"), {**row("2", "Same"), "conf": "icml2026"}]
    assert group_duplicates(rows) == []


def test_title_key_normalises_case_and_punctuation():
    assert title_key("c", "KVzip: Query-Agnostic") == title_key("c", "kvzip query agnostic")
