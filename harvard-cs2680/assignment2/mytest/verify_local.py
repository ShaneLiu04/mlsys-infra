"""verify.sh without Docker: the same grading steps in a temp checkout, using this machine's Python.

    python mytest/verify_local.py <instance_id> <patch.diff|--gold|--empty>

For checking tasks and the grader where no Docker daemon is available; the dependency set is whatever is
installed here, so verify.sh in the task image remains the reference.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grade import grade  # noqa: E402

HERE = Path(__file__).resolve().parent
GIT = ["git", "-c", "user.email=g@l", "-c", "user.name=g", "-c", "core.autocrlf=false"]


def verify(iid: str, patch: str) -> dict:
    task = HERE / "tasks" / iid
    entry = json.loads((HERE / "task_test.json").read_text(encoding="utf-8"))[iid]
    with tempfile.TemporaryDirectory() as tmp:
        app = Path(tmp) / "app"
        app.mkdir()
        with tarfile.open(task / "src.tar.gz") as tar:
            tar.extractall(app, filter="data")
        run = lambda *a, **kw: subprocess.run(a, cwd=app, check=True, capture_output=True, **kw)  # noqa: E731
        run(*GIT, "init", "-q")
        run(*GIT, "add", "-A")
        run(*GIT, "commit", "-qm", "base")
        diff = {"--gold": task / "gold.diff", "--empty": None}.get(patch, Path(patch))
        if diff is not None and diff.stat().st_size:
            p = subprocess.run([*GIT, "apply", "--exclude=tests/*", "--exclude=*/tests/*", "--whitespace=nowarn",
                                str(diff)], cwd=app, capture_output=True, text=True)
            if p.returncode:
                return {"instance_id": iid, "resolved": False, "error": "patch_apply_failed: " + p.stderr[-500:]}
            run(*GIT, "add", "-A")
            run(*GIT, "commit", "-qm", "model")
        for cmd in entry["before_repo_set_cmd"].replace("/mytest_task/", str(task).replace("\\", "/") + "/") \
                .splitlines():
            run(*GIT, *cmd.split()[1:])
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **json.loads(entry.get("test_env", "{}")))
        out = subprocess.run([sys.executable, "-m", "pytest", "-rA", "-q", "-p", "no:cacheprovider",
                              "--continue-on-collection-errors", *json.loads(entry["selected_test_files_to_run"])],
                             cwd=app, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
        return {"instance_id": iid, **grade(entry, out.stdout)}


def main(argv: list[str]) -> int:
    r = verify(argv[0], argv[1])
    print(json.dumps({k: v for k, v in r.items() if k not in ("still_failing", "broken")}))
    return 0 if r["resolved"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
