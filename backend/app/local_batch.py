"""Discover and pause standalone note batches running as this local user."""
from __future__ import annotations

import os
import signal
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import Request

PROC = Path("/proc")
LOOPBACK = {"localhost", "127.0.0.1", "::1", "::ffff:127.0.0.1"}


def local_controls(request: Request) -> bool:
    try:
        origin = urlsplit(request.headers.get("origin", ""))
        forwarded = request.headers.get("x-forwarded-for", "").split(",")[-1].strip()
        return (
            request.client is not None
            and request.client.host in LOOPBACK
            and request.url.hostname in LOOPBACK
            and origin.hostname in LOOPBACK
            and origin.scheme in {"http", "https"}
            and (not forwarded or forwarded in LOOPBACK)
        )
    except ValueError:
        return False


def _option(args: list[str], flag: str) -> str | None:
    for index, arg in enumerate(args):
        if arg.startswith(f"{flag}="):
            return arg.split("=", 1)[1]
        if arg == flag and index + 1 < len(args):
            return args[index + 1]
    return None


def _inspect(root: Path, proc: Path) -> dict | None:
    try:
        if proc.stat().st_uid != os.getuid():
            return None
        cwd = (proc / "cwd").resolve(strict=True)
        if cwd != root:
            return None
        args = [os.fsdecode(arg) for arg in (proc / "cmdline").read_bytes().split(b"\0") if arg]
        if not args or not Path(args[0]).name.startswith("python"):
            return None
        # Python permits interpreter flags such as -u before the entry point.
        entry = next((index for index, arg in enumerate(args[1:], 1)
                      if arg in {"-m", "-c"} or not arg.startswith("-")), len(args))
        # A standalone batch started before either move can still be running.
        note_modules = {"pipelines.notes.paper_notes", "paper_atlas.notes.paper_notes"}
        is_note_module = (
            args[entry:entry + 1] == ["-m"]
            and entry + 1 < len(args)
            and args[entry + 1] in note_modules
        )
        if not is_note_module:
            if entry == len(args) or (cwd / args[entry]).resolve() != root / "paper_notes.py":
                return None
        if any(arg == "--batch-control" or arg.startswith("--batch-control=") for arg in args):
            return None
        stat = (proc / "stat").read_text().rsplit(")", 1)[1].split()
        if stat[0] in {"X", "Z"}:
            return None
        picks = (cwd / (_option(args, "--picks") or "note_picks.csv")).resolve()
        size = _option(args, "--batch-size")
        return {
            "id": f"{proc.name}-{stat[19]}",
            "picks": picks.name,
            "list_path": picks,
            "size": int(size) if size and size.isdecimal() and int(size) > 0 else None,
            "paused": stat[0] in {"T", "t"},
        }
    except (OSError, RuntimeError, IndexError, ValueError):
        return None


def standalone_batches(root: Path) -> list[dict]:
    if not (hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal")):
        return []
    root = root.resolve()
    states = [state for proc in PROC.glob("[0-9]*") if proc.name.isdecimal()
              if (state := _inspect(root, proc)) is not None]
    return sorted(states, key=lambda state: state["id"])


def set_standalone_paused(root: Path, batch_id: str, paused: bool) -> bool:
    pid, sep, started = batch_id.partition("-")
    if not sep or not pid.isdecimal() or not started.isdecimal() or len(pid) > 10:
        return False
    try:
        fd = os.pidfd_open(int(pid))
    except (OSError, AttributeError, OverflowError):
        return False
    try:
        batch = _inspect(root.resolve(), PROC / pid)
        if batch is None or batch["id"] != batch_id:
            return False
        if batch["paused"] != paused:
            signal.pidfd_send_signal(fd, signal.SIGSTOP if paused else signal.SIGCONT)
        return True
    except (OSError, AttributeError):
        return False
    finally:
        os.close(fd)
