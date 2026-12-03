"""Where tools act. The loop only sees this interface, so the same harness runs on a local checkout
(Assignment 2, inside the task container) or through the HTTP sandbox (Assignments 3-5).

    exec(command, timeout_s, cwd=None) -> {"output": str, "exit_code": int, "timed_out": bool}
    read_text(path) -> str
    write_text(path, content) -> bool  (True if the file existed)
"""

from __future__ import annotations

import os
import signal
import subprocess

MAX_OUTPUT_BYTES = 1_000_000


def _bash() -> str:
    """bash for tool commands; on Windows (local tests only) Git's bash, never WSL's System32 stub."""
    if os.environ.get("MADS_BASH"):
        return os.environ["MADS_BASH"]
    if os.name == "nt":
        for c in (r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files (x86)\Git\bin\bash.exe"):
            if os.path.exists(c):
                return c
    return "bash"


class WorkspaceError(Exception):
    """A model-visible refusal: bad path, missing file, a directory, ..."""


class LocalWorkspace:
    """The repository on this machine. Paths must stay inside the workdir or the scratch roots."""

    def __init__(self, workdir: str, scratch_roots=("/tmp",)):
        self.workdir = os.path.realpath(workdir)
        self.roots = [self.workdir] + [os.path.realpath(r) for r in scratch_roots if r]

    def resolve(self, path: str) -> str:
        if not path:
            raise WorkspaceError("empty path")
        real = os.path.realpath(path if os.path.isabs(path) else os.path.join(self.workdir, path))
        if not any(real == r or real.startswith(r.rstrip(os.sep) + os.sep) for r in self.roots):
            raise WorkspaceError(f"path outside the repository and /tmp: {path}")
        return real

    def exec(self, command: str, timeout_s: int, cwd: str | None = None) -> dict:
        cwd = self.resolve(cwd) if cwd else self.workdir
        kw = {"start_new_session": True} if os.name == "posix" else {}
        proc = subprocess.Popen([_bash(), "-c", command], cwd=cwd, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **kw)
        timed_out = False
        try:
            out, _ = proc.communicate(timeout=max(1, int(timeout_s)))
        except subprocess.TimeoutExpired:
            timed_out = True
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                proc.kill()
            out, _ = proc.communicate()
        if len(out) > MAX_OUTPUT_BYTES:
            half = MAX_OUTPUT_BYTES // 2
            out = out[:half] + f"\n[... {len(out) - MAX_OUTPUT_BYTES} bytes elided ...]\n".encode() + out[-half:]
        return {"output": out.decode("utf-8", errors="replace"), "exit_code": proc.returncode, "timed_out": timed_out}

    def read_text(self, path: str) -> str:
        real = self.resolve(path)
        if not os.path.isfile(real):
            raise WorkspaceError(f"file not found: {path}")
        with open(real, "r", encoding="utf-8", errors="replace", newline="") as f:
            return f.read()

    def write_text(self, path: str, content: str) -> bool:
        real = self.resolve(path)
        if os.path.isdir(real):
            raise WorkspaceError(f"{path} is a directory")
        existed = os.path.isfile(real)
        os.makedirs(os.path.dirname(real), exist_ok=True)
        with open(real, "w", encoding="utf-8", newline="") as f:
            f.write(content)
        return existed
