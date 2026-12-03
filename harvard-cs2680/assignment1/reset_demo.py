"""Copy demo_template/ to a scratch directory and make it a fresh git repository.

    python reset_demo.py [DEST]     (default: ./scratch/minicsv)

The agent works on the copy, so the template stays pristine and `git diff` shows only its edits.
"""

import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def reset(dest: Path) -> Path:
    if dest.exists():
        shutil.rmtree(dest, onerror=lambda f, p, e: (Path(p).chmod(0o700), f(p)))
    shutil.copytree(HERE / "demo_template", dest)
    git = ["git", "-c", "user.email=lens@local", "-c", "user.name=lens"]
    subprocess.run(["git", "init", "-q"], cwd=dest, check=True)
    subprocess.run(git + ["add", "-A"], cwd=dest, check=True)
    subprocess.run(git + ["commit", "-qm", "baseline"], cwd=dest, check=True)
    return dest


if __name__ == "__main__":
    print(reset(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "scratch" / "minicsv"))
