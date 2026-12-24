"""Mirror Digest reading material separately from the live generation queue."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

HOME = Path.home()
DATA = Path(os.getenv("AI_DIGEST_DATA", HOME / "Project/arthur_knowledge_assistant/digest/ai/horizon/data"))
ROOT = Path(os.getenv("AI_DIGEST_VAULT", HOME / "Documents/arthurwang_DB/AI Knowledge"))
MIRROR = Path(os.getenv("AI_DIGEST_MIRROR", HOME / ".local/share/paper_atlas/digest"))
EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".bmp", ".avif", ".pdf"}


def copy_file(source, target, root):
    if not source.is_file() or not source.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Missing file or outside allowed directory: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def stage(data, root, dest):
    for folder in ("note_sources", "link_notes", "paper_notes", "summaries"):
        if not (data / folder).resolve().is_relative_to(data.resolve()):
            raise ValueError(f"Invalid Digest directory: {folder}")
    for source in (data / "note_sources").glob("*.json"):
        copy_file(source, dest / source.relative_to(data), data / "note_sources")
    for image in (data / "note_sources/images").glob("*"):
        if image.suffix.lower() in EXTENSIONS:
            copy_file(image, dest / image.relative_to(data), data / "note_sources")

    # Atlas only needs URL -> publication day, not the complete news feed.
    for day in (data / "summaries").glob("*/_all_items.json"):
        if not day.resolve().is_relative_to(data.resolve()):
            continue
        urls = [item["url"] for item in json.loads(day.read_text())["items"] if item.get("url")]
        target = dest / day.relative_to(data)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"items": [{"url": url} for url in urls]}))

    missing = set()
    wanted = set()
    for folder in ("link_notes", "paper_notes"):
        for job in (data / folder).glob("*.json"):
            record = dest / folder / job.name
            copy_file(job, record, data / folder)
            log = job.with_suffix(".log")
            if log.is_file():
                copy_file(log, record.with_suffix(".log"), data / folder)
            try:
                state = json.loads(record.read_text())
                if not isinstance(state, dict):
                    raise ValueError("expected job object")
            except ValueError:
                record.unlink()
                missing.add(str(job.relative_to(data)) + " (invalid JSON)")
                continue
            # Native Atlas papers already travel in transfer/. Never run mirrored jobs.
            if state.get("status") != "done" or state.get("atlas"):
                continue
            note = Path(state.get("note_path") or ".").resolve()
            if not note.is_file():
                missing.add(str(job.relative_to(data)) + " (note missing)")
                continue
            if note.suffix != ".md" or not note.is_relative_to(root.resolve()):
                raise ValueError(f"Invalid Digest note in {job.name}")
            saved = dest / "notes" / folder / job.with_suffix(".md").name
            copy_file(note, saved, root)
            for ref in re.findall(r"!\[\[([^\]|#]+)", saved.read_text()):
                name = Path(ref.strip()).name
                if Path(name).suffix.lower() in EXTENSIONS:
                    wanted.add(name)

    # Match Digest's Obsidian resolver, including attachments beside individual notes.
    vault = Path(os.getenv("VAULT", root.parent)).resolve()
    for directory, dirs, files in os.walk(vault):
        if not wanted:
            break
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "node_modules"]
        for name in wanted.intersection(files):
            copy_file(Path(directory) / name, dest / "attachments" / name, vault)
            wanted.remove(name)
    return missing | wanted


def transfer(mode, remote, rclone):
    target = remote.rstrip("/") + "/digest"
    opts = ["--checksum", "--fast-list", "--transfers", "8", "--checkers", "16"]
    if mode == "import":
        MIRROR.mkdir(mode=0o700, parents=True, exist_ok=True)
        subprocess.run([rclone, "copy", target, str(MIRROR), *opts], check=True)
    elif DATA.is_dir():
        with tempfile.TemporaryDirectory() as tmp:
            missing = stage(DATA, ROOT, Path(tmp))
            subprocess.run([rclone, "copy", tmp, target, *opts], check=True)
            if missing:
                raise RuntimeError(f"Missing Digest files: {sorted(missing)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["export", "import"])
    args = parser.parse_args()
    transfer(args.mode, os.getenv("SYNC_REMOTE", "gdrive:paper_atlas_sync"),
             os.getenv("RCLONE") or shutil.which("rclone") or str(HOME / ".local/bin/rclone"))
