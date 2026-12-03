"""Offline stand-ins for Assignment 5's course infrastructure, enforcing the same rules as run_all.py:

- FakeDispatcher: next_task / done / logger. next_task hands out an `instruction` (free text for a
  Terminal-Bench task, run_all.py's Assignment 4 template for a repository task) with time_limit_s, refuses
  beyond max_live (A3_MAX_LIVE); done grades the final state without reporting it, and says timed_out after
  the task's own limit. Every task's hidden test is a Python function over its directory.
- LocalSandbox: the Sandbox API (exec / read_text / write_text) over a temporary directory.
- ScriptedClient: an OpenAI client whose replies are scripted per task (routed by a marker in the task's
  instruction), safe to call from several worker threads.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
from types import SimpleNamespace as NS


def _bash() -> str:
    if os.environ.get("MADS_BASH"):
        return os.environ["MADS_BASH"]
    for c in (r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files (x86)\Git\bin\bash.exe"):
        if os.name == "nt" and os.path.exists(c):
            return c
    return "bash"


from dispatcher import DispatcherError, DispatcherShutdown  # noqa: E402  (the course's own classes)


class ListLogger:
    def __init__(self):
        self.events = []

    def __getattr__(self, name):
        return lambda *a, **k: self.events.append((name, a))


class LocalSandbox:
    def __init__(self, url: str, workdir: str):
        self.url, self.workdir = url, workdir

    def exec(self, command: str, timeout_s: int, cwd: str | None = None) -> dict:
        try:
            p = subprocess.run([_bash(), "-c", command], cwd=cwd or self.workdir, capture_output=True,
                               timeout=timeout_s, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired as e:
            return {"output": (e.stdout or b"").decode(errors="replace"), "exit_code": -9, "timed_out": True}
        return {"output": (p.stdout + p.stderr).decode("utf-8", errors="replace"), "exit_code": p.returncode,
                "timed_out": False}

    def _path(self, path):
        return path if os.path.isabs(path) else os.path.join(self.workdir, path)

    def read_text(self, path: str) -> str:
        p = self._path(path)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"file not found: {path}")
        with open(p, encoding="utf-8", newline="") as f:
            return f.read()

    def write_text(self, path: str, content: str) -> bool:
        p = self._path(path)
        existed = os.path.isfile(p)
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write(content)
        return existed


def make_repo(files: dict[str, str], origin: str = "https://example.com/repo.git") -> str:
    d = tempfile.mkdtemp(prefix="a3task_")
    for rel, text in files.items():
        p = os.path.join(d, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write(text)
    g = ["git", "-c", "user.email=t@t", "-c", "user.name=t", "-c", "core.autocrlf=false"]
    subprocess.run([*g, "init", "-q"], cwd=d, check=True)
    subprocess.run([*g, "remote", "add", "origin", origin], cwd=d, check=True)
    subprocess.run([*g, "add", "-A"], cwd=d, check=True)
    subprocess.run([*g, "commit", "-qm", "base"], cwd=d, check=True)
    return d


def make_dir(files: dict[str, str]) -> str:
    """A Terminal-Bench-like working directory: plain files, no git repository."""
    d = tempfile.mkdtemp(prefix="a5tb_")
    for rel, text in files.items():
        p = os.path.join(d, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write(text)
    return d


A4_INSTRUCTION = ("A code repository is available in the `{wd}` directory. Your task is to implement the changes "
                  "necessary to satisfy the following Pull Request (PR) description:\n\n<pr_description>\n{body}\n"
                  "</pr_description>\n\nConstraints:\n\n* Do not reference, look up, or copy existing solutions, "
                  "external PRs, or online workarounds. The implementation must be entirely your own independent work.\n")


def a4_instruction(wd: str, problem: str, requirements: str = "", interface: str = "") -> str:
    """run_all.py's a4_instruction(), over plain fields."""
    parts = [problem.strip()]
    for title, text in (("Requirements", requirements), ("New Interfaces", interface)):
        if text.strip():
            parts.append(f"## {title}\n{text.strip()}")
    return A4_INSTRUCTION.format(wd=wd, body="\n\n".join(parts))


class FakeTask:
    """kind "terminal": files in a plain directory, instruction free text; kind "swe": a git repository and an
    Assignment 4 instruction. hidden_test(dir) -> bool grades the final state."""

    def __init__(self, kind, files, hidden_test, text="", interface="", requirements="", time_limit_s=900):
        self.kind, self.files, self.hidden_test = kind, files, hidden_test
        self.text, self.interface, self.requirements, self.time_limit_s = text, interface, requirements, time_limit_s


class FakeDispatcher:
    """Assignment 5's dispatcher: next_task / done / logger. done() grades the task's final state and reports
    nothing back (only timed_out after the task's own limit); max_live > 0 refuses next_task beyond it."""

    def __init__(self, tasks: list[FakeTask], max_live: int = 0, shutdown_after: int | None = None,
                 clock=None):
        import time as _time
        self.tasks = tasks
        self.max_live = max_live
        self.shutdown_after = shutdown_after
        self.clock = clock or _time.monotonic
        self.next_k = 0
        self.live: dict[int, str] = {}
        self.opened: dict[int, float] = {}
        self.results: dict[int, bool] = {}
        self.calls: list[tuple] = []
        self.loggers: dict[int, ListLogger] = {}
        self.max_live_seen = 0
        self.refusals = 0
        self.lock = threading.Lock()
        self._log_enabled = False

    def _log(self, *c):
        with self.lock:
            self.calls.append(c)
            if self.shutdown_after is not None and len(self.calls) > self.shutdown_after:
                raise DispatcherShutdown("the dispatcher ended the run")

    def next_task(self):
        self._log("next_task")
        with self.lock:
            if self.max_live and len(self.live) >= self.max_live:
                self.refusals += 1
                raise DispatcherError(f"{self.max_live} tasks are live")
            if self.next_k >= len(self.tasks):
                return None
            k = self.next_k
            self.next_k += 1
            t = self.tasks[k]
            d = make_repo(t.files) if t.kind == "swe" else make_dir(t.files)
            self.live[k] = d
            self.opened[k] = self.clock()
            self.max_live_seen = max(self.max_live_seen, len(self.live))
        marker = f"TASK-{k}"
        if t.kind == "swe":
            instruction = a4_instruction(d, f"{marker}\n{t.text}", t.requirements, t.interface)
        else:
            instruction = f"{marker}\n{t.text}"
        return {"task": k, "instruction": instruction, "sandbox_url": f"local://{k}", "workdir": d,
                "time_limit_s": t.time_limit_s}

    def done(self, k, reason="done", iterations=None):
        self._log("done", k, reason, iterations)
        with self.lock:
            d = self.live.pop(k)
        t = self.tasks[k]
        timed_out = t.time_limit_s is not None and self.clock() - self.opened[k] > t.time_limit_s
        self.results[k] = bool(t.hidden_test(d))
        shutil.rmtree(d, ignore_errors=True)
        return {"ok": True, "timed_out": True} if timed_out else {"ok": True}

    def logger(self, k):
        with self.lock:
            return self.loggers.setdefault(k, ListLogger())


def call(_tool, **args):
    return ("call", _tool, args)


class ScriptedClient:
    """scripts: task marker -> list of steps; a step is a call(...) / list of calls / str / Exception, or a
    callable(messages) -> step. A task whose script ran out answers with done."""

    def __init__(self, scripts: dict[str, list], default=None):
        self.scripts = {k: list(v) for k, v in scripts.items()}
        self.default = default
        self.lock = threading.Lock()
        self.requests: list[dict] = []
        self.n = 0
        self.chat = NS(completions=NS(create=self.create))

    def _marker(self, messages):
        user = messages[1]["content"]
        for m in self.scripts:
            if m in user:
                return m
        return None

    def create(self, **kw):
        messages = kw["messages"]
        with self.lock:
            self.requests.append({"model": kw["model"], "messages": json.loads(json.dumps(messages))})
            m = self._marker(messages)
            steps = self.scripts.get(m, [])
            step = steps.pop(0) if steps else (self.default or call("done", summary="nothing more"))
        if isinstance(step, Exception):
            raise step
        if callable(step):
            step = step(messages)
        content, calls = "", []
        for it in (step if isinstance(step, list) else [step]):
            if isinstance(it, str):
                content = it
            else:
                with self.lock:
                    self.n += 1
                    cid = f"call_{self.n}"
                calls.append(NS(id=cid, type="function", function=NS(name=it[1], arguments=json.dumps(it[2]))))
        prompt = sum(len(json.dumps(x)) for x in messages) // 4
        return NS(choices=[NS(message=NS(content=content, tool_calls=calls or None, reasoning_content=None),
                              finish_reason="tool_calls" if calls else "stop")],
                  usage=NS(prompt_tokens=prompt, completion_tokens=20, total_tokens=prompt + 20,
                           prompt_tokens_details=NS(cached_tokens=prompt // 2)))
