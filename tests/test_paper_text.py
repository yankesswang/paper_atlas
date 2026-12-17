import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app import paper_text
from app.routers import papers


@pytest.fixture
def document(tmp_path, monkeypatch):
    monkeypatch.setattr(paper_text, "ROOT", tmp_path)
    calls = []
    def pdf(*args):
        calls.append(args)
        yield b"%PDF-test"
    monkeypatch.setattr(paper_text, "paper_pdfs", pdf)
    pages = [
        "Introduction and abstract about the experiments and the method. See Table 12. (3) sample",
        "", "Objective and loss function     (3)\n", "APPENDIX\nD Analysis   6",
        "Table 12: Comparison of models\nA    91.4\nB   82.3", "D Analysis\nSupplementary results",
    ]
    monkeypatch.setattr(paper_text.subprocess, "run", lambda *a, **k: SimpleNamespace(
        stdout="\f".join(pages).encode()))
    return calls


def test_pdf_page_retrieval_and_reuse(document):
    for question, page in [("解釋公式 (3)", 3), ("表 12 的數據", 5), ("附錄 D", 6), ("第 4 頁", 4)]:
        key, passages = paper_text.retrieve({}, "conf", "123", question)
        assert next(iter(passages)) == page
        assert 2 not in passages
    assert len(document) == 1
    app = FastAPI()
    app.include_router(papers.fig_router)
    client = TestClient(app)
    assert client.get(f"/api/original/{key}.pdf").content == b"%PDF-test"
    assert client.get("/api/original/bad.pdf").status_code == 404


def test_no_pdf(monkeypatch, tmp_path):
    monkeypatch.setattr(paper_text, "ROOT", tmp_path)
    monkeypatch.setattr(paper_text, "paper_pdfs", lambda *a: [b"not PDF"])
    assert paper_text.retrieve({}, "conf", "123", "test") is None
