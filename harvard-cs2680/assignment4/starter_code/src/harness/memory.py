"""Memory carried from one task to the next: what earlier tasks learnt about the same repository.

SWE-bench Pro draws several tasks from each repository, and every task container of a repository has the same
toolchain and test layout. The expensive discovery at the start of a task is mostly "how do I build and test
this here" (which runner, which flags, how long a package takes). So every build/test command an earlier task
got to run is kept, with its exit code, duration and last output line, and handed to the next task of the same
repository as notes. No model call is needed: the notes are the commands the agent itself ran.

Repositories are told apart by `git remote get-url origin`, falling back to a hash of the top-level listing.
"""

from __future__ import annotations

import threading

MAX_NOTES = 8


def repo_key(sh) -> str:
    r = sh("git remote get-url origin 2>/dev/null || true; ls -1A | md5sum 2>/dev/null | cut -c1-12", 30)
    lines = [l.strip() for l in r["output"].splitlines() if l.strip()]
    return lines[0] if lines else ""


def _norm(cmd: str) -> str:
    return " ".join(cmd.split())[:160]


class RepoMemory:
    def __init__(self, max_notes: int = MAX_NOTES):
        self._lock = threading.Lock()
        self._notes: dict[str, dict[str, dict]] = {}
        self.max_notes = max_notes

    def record(self, key: str, commands: list[dict]) -> None:
        if not key:
            return
        with self._lock:
            book = self._notes.setdefault(key, {})
            for h in commands:
                book.pop(_norm(h["command"]), None)  # re-insert: the most recent use goes last
                book[_norm(h["command"])] = h
            while len(book) > self.max_notes:
                book.pop(next(iter(book)))

    def notes_for(self, key: str) -> str:
        with self._lock:
            book = dict(self._notes.get(key, {}))
        lines = []
        for cmd, h in book.items():
            res = "timed out" if h.get("timed_out") else f"exit {h.get('exit_code')}"
            tail = f": {h['last_line']}" if h.get("last_line") else ""
            lines.append(f"- `{cmd}` ({res}, {h.get('seconds', '?')} s){tail}")
        return "\n".join(lines)
