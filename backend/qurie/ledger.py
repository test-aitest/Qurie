import shutil
import subprocess
from pathlib import Path

IDENTITY = ("-c", "user.name=Qurie", "-c", "user.email=qurie@localhost", "-c", "commit.gpgsign=false")


def _git(folder: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(folder), *IDENTITY, *args], capture_output=True, text=True, check=True).stdout.strip()


def commit(home: Path, job: str, message: str) -> str:
    if shutil.which("git") is None:
        return ""
    folder = home / "jobs"
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / ".git").exists():
        _git(folder, "init", "--quiet", "--initial-branch=main")
    _git(folder, "add", "--", job)
    if _git(folder, "status", "--porcelain", "--", job):
        _git(folder, "commit", "--quiet", "-m", message, "--", job)
    head = subprocess.run(["git", "-C", str(folder), "rev-parse", "--verify", "--quiet", "HEAD"], capture_output=True, text=True, check=False)
    return head.stdout.strip()
