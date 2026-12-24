"""可中斷續跑的批次升級腳本：透過 GCC 全面重跑 7 篇問題融合 + 全庫 scope=all 全部 458 個主題整合。

特性：
- 預設以低優先序 GCC_PRIORITY=3 執行，避免阻塞日常互動問答與其他高優先序工作。
- Phase 1（問題融合）：逐篇升級現有 synthesis-v2 融合筆記，保留原 _id、檔名、user_notes、revisions 與 _overview.png 圖卡；
  完成進度寫入 cache/upgrade_all_knowledge_state.json，重跑自動跳過已完成項目。
- Phase 2（主題整合）：以新版 topic_agent（硬性閱讀閘門、離群論文分流、跨篇發現強制門檻、兩段撰寫與 Critic）重跑 scope=all；
  已升級為 style="agent" 的主題自動跳過，可隨時中斷與續跑。

用法：
  python3 scripts/upgrade_all_knowledge.py [--workers 2] [--priority 3] [--only-fusion | --only-topics]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE_FILE = ROOT / "cache" / "upgrade_all_knowledge_state.json"


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _load_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass
    return {"fusions_done": [], "fusions_failed": {}}


def _save_state(state: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(STATE_FILE)


def run_fusions(model: str) -> None:
    sys.path.insert(0, str(ROOT))
    from rag.db import get_db
    from pipelines.knowledge import fusion_engine

    db = get_db()
    docs = list(db.topics.find({"style": "synthesis-v2"}, {"_id": 1, "name": 1, "question": 1, "papers": 1}).sort("_id", 1))
    state = _load_state()
    done_set = set(state.get("fusions_done") or [])

    print(f"[{_ts()}] === Phase 1: 問題融合重跑（共 {len(docs)} 篇，已完成 {len(done_set)} 篇） ===", flush=True)
    for i, d in enumerate(docs, 1):
        tid = d["_id"]
        name = d.get("name") or tid
        if tid in done_set:
            print(f"[{_ts()}] [{i}/{len(docs)}] SKIP (already upgraded): {name}", flush=True)
            continue
        t0 = time.time()
        print(f"[{_ts()}] [{i}/{len(docs)}] START fusion: {name} ({len(d.get('papers') or [])} papers)", flush=True)
        try:
            out = fusion_engine.run_fusion_job(
                question=d.get("question") or name,
                paper_ids=list(d.get("papers") or []),
                title=name,
                model=model,
                existing_topic_id=tid,
                force_claims=False,
                emit=lambda msg: print(f"    {msg}", flush=True),
            )
            ver = out.get("verification") or {}
            rels = out.get("relations") or []
            single_rel = sum(1 for r in rels if len(r.get("source_ids") or []) < 2)
            print(
                f"[{_ts()}] [{i}/{len(docs)}] DONE fusion: {name} "
                f"(rev={out.get('revision')}, rels={len(rels)}, single_src={single_rel}, "
                f"unsup={ver.get('unsupported_before')}->{ver.get('unsupported_after')}, "
                f"{time.time() - t0:.1f}s)",
                flush=True,
            )
            done_set.add(tid)
            state["fusions_done"] = sorted(done_set)
            state.get("fusions_failed", {}).pop(tid, None)
            _save_state(state)
        except Exception as exc:  # noqa: BLE001
            print(f"[{_ts()}] [{i}/{len(docs)}] FAIL fusion: {name}: {exc}", flush=True)
            state.setdefault("fusions_failed", {})[tid] = str(exc)[:300]
            _save_state(state)


def run_topics(scope: str, workers: int, env: dict[str, str]) -> int:
    print(f"[{_ts()}] === Phase 2: 主題整合 topic_agent 重跑（scope={scope}, workers={workers}） ===", flush=True)
    cmd = [
        sys.executable, "-u", "-m", "pipelines.knowledge.topic_agent",
        "run", "--conf", scope, "--all", "--workers", str(workers),
    ]
    # 自動最多重跑 2 輪（若有少數主題因暫時性 504/超時被略過，第二輪自動補齊，已完成的 style="agent" 會跳過）
    rc = 0
    for round_idx in (1, 2):
        print(f"[{_ts()}] topic_agent round {round_idx}: {' '.join(cmd)}", flush=True)
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
        rc = proc.returncode
        # 檢查還剩多少尚未升級
        sys.path.insert(0, str(ROOT))
        from rag.db import get_db
        db = get_db()
        done_n = db.topics.count_documents({"scope": scope, "style": "agent"})
        total_n = db.topics.count_documents({"scope": scope})
        print(f"[{_ts()}] round {round_idx} finished (rc={rc}): agent={done_n}/{total_n}", flush=True)
        if done_n >= total_n:
            break
    return rc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", default="all")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--priority", type=int, default=3)
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--only-fusion", action="store_true")
    ap.add_argument("--only-topics", action="store_true")
    args = ap.parse_args()

    # 統一導向本機 GCC 閘道（低優先序背景排程）
    env_overrides = {
        "LLM_API_BASE": "http://127.0.0.1:8088/v1",
        "TAG_CHAT_API": "http://127.0.0.1:8088/v1",
        "TAG_CHAT_MODEL": args.model,
        "TAG_REASONING_EFFORT": "none",
        "TAG_EMB_API": "http://127.0.0.1:8088/v1",
        "TAG_EMB_MODEL": "lmstudio:text-embedding-qwen3-embedding-0.6b",
        "TAG_GCC_SOURCE": "paper-atlas-upgrade",
        "GCC_PRIORITY": str(args.priority),
        "PYTHONUNBUFFERED": "1",
    }
    os.environ.update(env_overrides)
    sub_env = {**os.environ, **env_overrides}

    print(f"[{_ts()}] Upgrade batch started: scope={args.scope}, model={args.model}, workers={args.workers}, priority={args.priority}", flush=True)
    if not args.only_topics:
        run_fusions(args.model)
    if not args.only_fusion:
        run_topics(args.scope, args.workers, sub_env)
    print(f"[{_ts()}] Upgrade batch finished.", flush=True)


if __name__ == "__main__":
    main()
