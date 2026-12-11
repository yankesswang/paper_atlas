"""Send batches of staged PDFs to the paper library NAS."""
import subprocess
from pathlib import Path

NAS_ROOT = "/volume1/public/ailab_intern/PaperLibrary"
_NAS = "Arthur@10.8.22.42"
_PASSWORD_FILE = str(Path.home() / ".nas_pw")
_SSH = ["sshpass", "-f", _PASSWORD_FILE, "ssh", "-p", "22", _NAS]


def mkdir(destination: str, *, timeout: int) -> None:
    subprocess.run([*_SSH, f"mkdir -p {destination}"], capture_output=True, timeout=timeout)


def push_batch(stage: Path, files: list[Path], destination: str) -> bool:
    names = [path.name for path in files]
    with subprocess.Popen(
        ["tar", "-C", str(stage), "-cf", "-", "--", *names],
        stdout=subprocess.PIPE,
    ) as tar:
        assert tar.stdout is not None
        with tar.stdout:
            upload = subprocess.run(
                [*_SSH, f"tar -xf - -C {destination}"],
                stdin=tar.stdout, capture_output=True, timeout=1800,
            )
        return tar.wait() == 0 and upload.returncode == 0
