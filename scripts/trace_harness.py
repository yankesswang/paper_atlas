"""Regenerate the starter replay with the same recorder used in the browser."""
import json
import runpy
from pathlib import Path

folder = Path(__file__).resolve().parents[1] / "frontend/src/components"
replay = runpy.run_path(str(folder / "harness_runner.py"))["replay"]
source = (folder / "harness_replay.py").read_text()
result = replay(source)
assert "error" not in result, result
steps = result["steps"]
assert [s["edge"] for s in steps] == [3, 4] + list(range(5, 14)) * 3 + list(range(5, 9))
assert steps[17]["delta"]["title"] == "# 项目说明"
assert steps[-1]["delta"]["response"] == result["output"].strip()
(folder / "harnessTrace.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
