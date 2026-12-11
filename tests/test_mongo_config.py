import os
from shutil import copytree, ignore_patterns
import subprocess
import sys
from threading import Event, Lock

from pipelines.paths import ROOT


def test_mongo_settings_resolve_the_same_checkout_env_from_both_launch_directories(tmp_path):
    for folder in ("backend", "pipelines", "rag", "tagging", "scripts"):
        copytree(ROOT / folder, tmp_path / folder,
                 ignore=ignore_patterns(".env", "__pycache__", "cache", "data", "reports", "eval"))
    (tmp_path / "backend" / ".env").write_text(
        "PAPER_PIPELINE_DB=dotenv_test_db\n"
        "PAPER_PIPELINE_MONGO_URI='mongodb://dotenv.invalid:27017'\n",
        encoding="utf-8",
    )
    env = {key: value for key, value in os.environ.items() if key not in {
        "PAPER_PIPELINE_DB", "PAPER_PIPELINE_MONGO_URI", "PYTHONPATH",
    }}
    checks = """
from rag import db
from pipelines.knowledge import fusion_engine, topic_agent, topic_hierarchy, topic_synthesis
from scripts import dedupe_papers
assert all(module.get_db is db.get_db for module in (fusion_engine, topic_agent, topic_hierarchy, topic_synthesis))
assert dedupe_papers.db is db
assert (settings.PAPER_PIPELINE_DB, settings.PAPER_PIPELINE_MONGO_URI) == (db.DB_NAME, db.MONGO_URI)
"""
    for cwd, config, expected in (
        (tmp_path, "backend.app.config", "dotenv_test_db"),
        (tmp_path / "backend", "app.config", "dotenv_test_db"),
        (tmp_path, "backend.app.config", "env_override_db"),
    ):
        if expected == "env_override_db":
            env["PAPER_PIPELINE_DB"] = expected
        subprocess.run(
            [sys.executable, "-c",
             f"from {config} import settings\n" + checks +
             f"\nassert db.DB_NAME == {expected!r}\nassert db.MONGO_URI == 'mongodb://dotenv.invalid:27017'"],
            cwd=cwd, env=env, check=True, capture_output=True, text=True,
        )


def test_background_process_uses_the_web_services_mongo_settings(tmp_path, monkeypatch):
    from backend.app import jobs

    monkeypatch.setattr(jobs.settings, "PAPER_PIPELINE_DB", "worker_test_db")
    monkeypatch.setattr(jobs.settings, "PAPER_PIPELINE_MONGO_URI", "mongodb://worker.invalid:27017")
    monkeypatch.setattr(jobs, "REPO", tmp_path)
    monkeypatch.setattr(jobs, "PY", sys.executable)
    runner = object.__new__(jobs.JobRunner)
    runner._lock = Lock()
    runner._runner_lock_fd = None
    runner._cancel = Event()
    output = []
    code = ("import os; print(os.environ['PAPER_PIPELINE_DB']); "
            "print(os.environ['PAPER_PIPELINE_MONGO_URI'])")
    assert runner._process(["-c", code], output.append, None) == 0
    assert [line.strip() for line in output[1:]] == ["worker_test_db", "mongodb://worker.invalid:27017"]
