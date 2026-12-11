import json
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Queue
from threading import Event

import pytest

from pipelines.notes import paper_notes


def test_batch_pauses_and_resizes_without_interrupting_papers(tmp_path, monkeypatch, capsys):
    started = Queue()
    release = [Event() for _ in range(4)]
    control = tmp_path / "control.json"
    jobs = [("conf", "venue", {"id": i}) for i in range(4)]

    def set_control(**fields):
        pending = control.with_suffix(".tmp")
        pending.write_text(json.dumps(fields), encoding="utf-8")
        pending.replace(control)

    def make_note(row, *_args, **_kwargs):
        index = row["id"]
        started.put(index)
        assert release[index].wait(timeout=8)
        return ("folder", "note", [])

    monkeypatch.setattr(paper_notes, "make_note", make_note)
    monkeypatch.setattr(paper_notes, "_write_note", lambda *_args, **_kwargs: "saved")
    set_control(size=2)
    with ThreadPoolExecutor(1) as executor:
        task = executor.submit(paper_notes.run_batch, jobs, ["api"], {"api": "model"}, None, 2, 2, control)
        try:
            assert {started.get(timeout=3), started.get(timeout=3)} == {0, 1}
            set_control(size=1, paused=True)
            release[0].set()
            release[1].set()
            with pytest.raises(Empty):
                started.get(timeout=1.2)

            set_control(size=1, paused=False)
            assert started.get(timeout=3) == 2
            with pytest.raises(Empty):
                started.get(timeout=1.2)

            set_control(size=2, paused=False)
            assert started.get(timeout=3) == 3
        finally:
            for event in release:
                event.set()
        task.result(timeout=5)
    assert "done: 4/4 notes" in capsys.readouterr().out


def test_conference_batch_uses_library_metadata_and_selected_models(monkeypatch):
    from threading import Lock

    from backend.app import jobs

    record = {
        "conf": "new-conference", "id": "paper-1", "title": "A paper without a CSV entry",
        "venue": "New Conference", "url": "https://openreview.net/forum?id=paper-1",
        "topic": "Learning->Agents",
    }

    def select(conf, ai_only, limit, *, paper_type, topic, tech_tags):
        assert (conf, ai_only, limit, paper_type, topic) == ("new-conference", True, 1, "oral", "Learning")
        assert tech_tags == ["Reasoning", "Retrieval"]
        return [record]

    runner = object.__new__(jobs.JobRunner)
    runner._lock = Lock()
    runner._cancel = Event()
    runner._batch_control_file = None
    runner.get = lambda _id: {"batch": {"size": 4, "paused": False}}
    refreshed = []
    runner._refresh_batch_notes = refreshed.extend
    monkeypatch.setattr(jobs, "conference_papers", select)

    def verify_command(args, _emit, env):
        from pathlib import Path

        assert args[:2] == ["-m", "pipelines.notes.paper_notes"]

        payload = json.loads(Path(args[args.index("--batch-papers") + 1]).read_text())
        assert payload == [record]
        conf, venue, row = paper_notes.library_note_jobs(payload)[0]
        assert (conf, venue, row["openreview"]) == ("new-conference", "New Conference", record["url"])
        assert (row["topic_top"], row["topic_sub"]) == ("Learning", "Agents")
        assert args[args.index("--model") + 1] == "chosen-chat"
        assert args[args.index("--vlm-model") + 1] == "chosen-vision"
        assert "--picks" not in args

    runner._cmd = verify_command
    runner._run_batch({
        "_id": "job",
        "batch_conference": {"key": "new-conference", "ai_only": True, "limit": 1,
                             "paper_type": "oral", "topic": "Learning", "tech_tags": ["Reasoning", "Retrieval"]},
        "models": {"chat": "chosen-chat", "vision": "chosen-vision"},
    }, print)
    assert refreshed == [record]
    assert runner._batch_control_file is None


@pytest.mark.parametrize(("command", "recognized"), [
    (["-u", "-m", "pipelines.notes.paper_notes", "--picks", "custom.csv"], True),
    (["-m", "paper_atlas.notes.paper_notes"], True),
    (["paper_notes.py"], True),
    (["-m", "pipelines.notes.paper_notes_v2"], False),
    (["-m", "pipelines.notes.paper_notes", "--batch-control=managed.json"], False),
])
def test_standalone_batch_detection(tmp_path, command, recognized):
    import os

    from backend.app.local_batch import _inspect

    root = tmp_path / "repo"
    root.mkdir()
    proc = tmp_path / "123"
    proc.mkdir()
    (proc / "cwd").symlink_to(root, target_is_directory=True)
    (proc / "cmdline").write_bytes(b"\0".join(os.fsencode(part) for part in ["python3", *command]))
    (proc / "stat").write_text("123 (python3) S " + "0 " * 18 + "42")

    state = _inspect(root, proc)
    if recognized:
        assert state["id"] == "123-42"
        assert state["list_path"] == root / ("custom.csv" if "--picks" in command else "note_picks.csv")
    else:
        assert state is None


@pytest.mark.parametrize(("outcomes", "code"), [
    ([True, True], 0),
    ([True, False], paper_notes.note_progress.BATCH_PARTIAL_EXIT),
    ([False, False], paper_notes.note_progress.BATCH_FAILED_EXIT),
])
def test_batch_exit_and_progress_count_only_registered_notes(tmp_path, monkeypatch, capsys, outcomes, code):
    control = tmp_path / "control.json"
    control.write_text("{}")
    monkeypatch.setattr(paper_notes, "make_note", lambda *_args, **_kwargs: ("category", "body", []))

    def register(row, *_args, **_kwargs):
        if not outcomes[row["id"]]:
            raise paper_notes.note_progress.NoteTrackingError("MongoDB registration failed")
        return "registered"

    monkeypatch.setattr(paper_notes, "_write_note", register)
    jobs = [("demo", "Demo", {"id": idx, "title": str(idx)}) for idx in range(len(outcomes))]
    assert paper_notes.run_batch(jobs, ["api"], {"api": "model"}, None, 2, 2, control) == code
    prefix = paper_notes.note_progress.BATCH_PROGRESS_PREFIX
    progress = [json.loads(line.removeprefix(prefix)) for line in capsys.readouterr().out.splitlines()
                if line.startswith(prefix)]
    assert progress[-1] == {"total": 2, "completed": sum(outcomes), "failed": 2 - sum(outcomes),
                            "running": 0, "waiting_for_network": False}


def test_cancelled_batch_uses_cancellation_exit_code(tmp_path, monkeypatch):
    control = tmp_path / "control.json"
    control.write_text('{"stopped": true}')
    monkeypatch.setattr(paper_notes, "make_note", lambda *_a, **_kw: pytest.fail("paper was dispatched"))
    jobs = [("demo", "Demo", {"id": "1", "title": "Demo"})]
    assert paper_notes.run_batch(jobs, ["api"], {"api": "model"}, None, 1, 1, control) == (
        paper_notes.note_progress.CANCEL_EXIT
    )


def test_distinct_same_title_notes_and_registration_retry(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from rag import db

    database = MagicMock()
    database.papers.update_one.side_effect = [
        SimpleNamespace(matched_count=0), SimpleNamespace(matched_count=1), SimpleNamespace(matched_count=1),
    ]
    monkeypatch.setattr(db, "get_db", lambda: database)
    monkeypatch.setattr(paper_notes, "NOTES_ROOT", tmp_path / "conference")
    first, second = {"title": "Same title", "id": "1"}, {"title": "Same title", "id": "2"}
    with pytest.raises(paper_notes.note_progress.NoteTrackingError):
        paper_notes._write_note(first, ("topic", "first attempt", []), conf="demo")
    paper_notes._write_note(first, ("topic", "first paper", []), conf="demo")
    paper_notes._write_note(second, ("topic", "second paper", []), conf="demo")
    files = sorted((tmp_path / "conference" / "topic").glob("*.md"))
    assert len(files) == 2
    assert {file.read_text().splitlines()[0] for file in files} == {"first paper", "second paper"}
    calls = database.papers.update_one.call_args_list
    assert calls[0] == calls[1]
    assert calls[1].args[1] != calls[2].args[1]


@pytest.mark.parametrize(("code", "status"), [
    (paper_notes.note_progress.BATCH_PARTIAL_EXIT, "partial"),
    (paper_notes.note_progress.BATCH_FAILED_EXIT, "failed"),
    (paper_notes.note_progress.CANCEL_EXIT, "cancelled"),
])
def test_batch_exit_codes_reach_the_job_status(code, status):
    from unittest.mock import MagicMock

    from backend.app import jobs

    runner = object.__new__(jobs.JobRunner)
    runner._cancel = Event()
    from threading import Lock
    runner._lock = Lock()
    runner.col = MagicMock()
    runner._process = lambda *_args: code
    runner._run_batch = lambda _doc, emit: runner._cmd(["-m", "pipelines.notes.paper_notes"], emit)
    runner._run({"_id": "batch", "venue": "demo", "kind": "note_batch", "log": [],
                 "steps": [{"key": "note_batch", "label": "Batch", "status": "pending"}]}, None)
    last = runner.col.update_one.call_args.args[1]["$set"]
    assert last["status"] == status
