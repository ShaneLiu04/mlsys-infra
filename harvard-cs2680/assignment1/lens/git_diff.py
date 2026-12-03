"""The working directory's uncommitted changes, for the diff panel."""

import subprocess


def workdir_diff(cwd: str, limit: int = 200_000) -> str:
    try:
        inside = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], cwd=cwd,
                                capture_output=True, text=True, timeout=10)
        if inside.returncode != 0:
            return "(not a git repository: no diff to show)"
        subprocess.run(["git", "add", "-N", "."], cwd=cwd, capture_output=True, timeout=10)
        p = subprocess.run(["git", "diff", "--no-color"], cwd=cwd, capture_output=True, text=True,
                           timeout=30, encoding="utf-8", errors="replace")
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"(git diff failed: {exc})"
    out = p.stdout or "(no uncommitted changes)"
    return out if len(out) <= limit else out[:limit] + f"\n... [{len(out) - limit} more bytes]"
