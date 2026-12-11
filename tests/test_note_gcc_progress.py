import copy
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app import jobs
from backend.app.routers import papers, venues


class Collection:
    def __init__(self):
        self.history = []

    def update_one(self, query, update):
        self.history.append(copy.deepcopy(update["$set"]))


@pytest.fixture
def gcc():
    remote = {}
    submissions = []
    cancelled = []
    hold = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def respond(self, data, status=200):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path == "/api/v1/jobs":
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                key = self.headers["Idempotency-Key"]
                submissions.append((key, payload))
                already_accepted = key in remote
                job = remote.setdefault(key, {"id": key, "status": "queued"})
                # Simulate the server committing a request before its gateway returns 503.
                self.respond(job if already_accepted else {}, 201 if already_accepted else 503)
            elif self.path.endswith("/cancel"):
                key = self.path.split("/")[-2]
                cancelled.append(key)
                remote[key]["status"] = "cancelling"
                self.respond(remote[key])
            else:
                self.send_error(404)

        def do_GET(self):
            job = remote[self.path.rsplit("/", 1)[-1]]
            if job["status"] == "cancelling":
                job["status"] = "cancelled"
            elif hold.is_set():
                job.update(status="running", progress=20, node_id="gpu-host",
                           runtime_state={"phase": "generating"})
            else:
                job.update(status="completed", progress=100, result={"text": "generated"})
            self.respond(job)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", submissions, cancelled, hold
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@pytest.fixture
def runner(monkeypatch):
    col = Collection()
    monkeypatch.setattr(jobs, "get_db", lambda: type("DB", (), {"jobs": col})())
    monkeypatch.setattr(jobs, "PY", sys.executable)
    worker = jobs.JobRunner(None)
    worker._active_id = "note"
    return worker


def test_figure_and_compose_progress_survive_retried_submission(gcc, runner):
    api, submissions, _, _ = gcc
    script = """
import os
from paper_atlas.notes import note_progress
from paper_atlas.notes import paper_notes
api = os.environ["TEST_GCC"]
note_progress.stage("figures", figure_total=1)
figures = [{"data": b"png", "fname": "figure.png", "caption": ""}]
paper_notes.describe_figures(api, "vision", figures, "Paper", on_figure=note_progress.figure_finished)
assert figures[0]["vision"] == "generated"
note_progress.stage("compose")
assert paper_notes.chat(api, "text", "system", "user", max_tokens=9000, num_ctx=16384) == "generated"
"""
    runner._note_cmd("note", ["-c", script], lambda _: None,
                     {"TEST_GCC": api, "TAG_GCC_SOURCE": "paper-atlas-test"})
    first, replay, compose, compose_replay = submissions
    assert first == replay and compose == compose_replay and first[0] != compose[0]
    assert first[1]["messages"][1]["content"][1]["type"] == "image_url"
    assert compose[1]["max_tokens"] >= 9000 and compose[1]["num_ctx"] == 16384
    states = [row["note_progress"] for row in runner.col.history if "note_progress" in row]
    assert any(s["stage"] == "figures" and s["figures_done"] == 1 for s in states)
    assert any(s["stage"] == "compose" and any(j["status"] == "queued" for j in s["gcc_jobs"]) for s in states)
    assert not states[-1]["gcc_jobs"]


def test_cancel_waits_for_all_in_flight_gcc_jobs(gcc, runner, monkeypatch):
    api, submissions, cancelled, hold = gcc
    hold.set()
    script = """
import os
from concurrent.futures import ThreadPoolExecutor
from paper_atlas.notes import note_progress
from tagging.llm import gcc_chat
note_progress.stage("extract")
try:
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda i: gcc_chat(os.environ["TEST_GCC"], {"prompt": str(i)}), range(2)))
except note_progress.NoteCancelled:
    raise SystemExit(note_progress.CANCEL_EXIT)
"""
    outcome = []

    def work():
        try:
            runner._note_cmd("note", ["-c", script], lambda _: None,
                             {"TEST_GCC": api, "TAG_GCC_SOURCE": "paper-atlas-test"})
        except Exception as exc:
            outcome.append(exc)

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if any(
            sum(item["status"] == "running" for item in row["note_progress"]["gcc_jobs"]) == 2
            for row in runner.col.history if "note_progress" in row
        ):
            break
        time.sleep(.025)
    else:
        pytest.fail(f"Both inferences failed to reach running: {outcome}")
    def latest_note(conf, pid):
        progress = [row["note_progress"] for row in runner.col.history if "note_progress" in row][-1]
        return {"_id": "note", "status": "running", "note_progress": progress}

    monkeypatch.setattr(runner, "latest_note", latest_note)
    monkeypatch.setattr(runner, "get", lambda job_id: {"_id": job_id})
    app = FastAPI()
    app.state.jobs = runner
    app.include_router(papers.router)
    app.include_router(venues.router)
    with TestClient(app) as api_client:
        result = api_client.get("/api/paper/note", params={"conf": "test", "id": "paper"})
        assert result.json()["job"]["note_progress"]["stage"] == "extract"
        response = api_client.post("/api/jobs/note/cancel")
        assert response.status_code == 200 and response.json() == {"ok": True}
    thread.join(10)
    assert not thread.is_alive()
    assert len(outcome) == 1 and isinstance(outcome[0], jobs.Cancelled)
    assert len(cancelled) == 2 and set(cancelled) == {key for key, _ in submissions}
    assert any(row.get("cancel_requested") for row in runner.col.history)
    assert not [row["note_progress"] for row in runner.col.history if "note_progress" in row][-1]["gcc_jobs"]
