import subprocess
import sys
from uuid import uuid4

import pytest
from pymongo import MongoClient

from backend.app.runner_lock import RUNNER_ID, runner_lock


@pytest.fixture
def database():
    with MongoClient("mongodb://localhost:27017", serverSelectionTimeoutMS=2000) as client:
        name = f"paper_atlas_test_runner_{uuid4().hex}"
        try:
            yield client[name]
        finally:
            client.drop_database(name)


def test_second_runner_cannot_recover_jobs_from_a_live_owner(database, tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    database.jobs.insert_one({"_id": "active", "status": "running"})
    with runner_lock(database, first):
        with pytest.raises(RuntimeError, match="工作目錄"):
            with runner_lock(database, first):
                pytest.fail("a second local runner acquired the lock")
        with pytest.raises(RuntimeError, match="另一個"):
            with runner_lock(database, second):
                pytest.fail("a second installation acquired the lock")
        assert database.jobs.find_one({"_id": "active"})["status"] == "running"

    with runner_lock(database, second):
        assert database.runner_locks.count_documents({}) == 1
    assert database.runner_locks.count_documents({}) == 0


def test_interrupted_owner_can_recover_only_from_original_installation(database, tmp_path):
    first = tmp_path / "first"
    with runner_lock(database, first):
        owner = database.runner_locks.find_one({"_id": RUNNER_ID})
    database.runner_locks.insert_one(owner)  # abrupt exit leaves its DB ownership record

    with pytest.raises(RuntimeError, match="另一個"):
        with runner_lock(database, tmp_path / "second"):
            pytest.fail("a different installation took over the interrupted runner")
    with runner_lock(database, first):
        assert database.runner_locks.find_one({"_id": RUNNER_ID}) == owner
    assert database.runner_locks.find_one({"_id": RUNNER_ID}) is None


def test_subprocess_holds_local_lock_after_parent_file_closes(database, tmp_path):
    with runner_lock(database, tmp_path) as fd:
        child = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"],
                                 stdin=subprocess.PIPE, pass_fds=(fd,))
    try:
        with pytest.raises(RuntimeError, match="背景子程序"):
            with runner_lock(database, tmp_path):
                pytest.fail("local lock did not survive in the child")
    finally:
        child.communicate(timeout=10)
    with runner_lock(database, tmp_path):
        assert database.runner_locks.count_documents({}) == 1
