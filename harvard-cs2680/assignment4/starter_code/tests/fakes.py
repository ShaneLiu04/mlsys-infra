"""Offline stand-ins for the course infrastructure, enforcing the same rules as run_all.py:

- FakeDispatcher: next_task / extract_patch / evaluate / continue_task / done / logger, at most MAX_LIVE tasks
  open (DispatcherError beyond), evaluate refuses an empty patch, done grades a submitted but unevaluated
  patch; every task's hidden test is a Python function over its repository.
- LocalSandbox: the Sandbox API (exec / read_text / write_text) over a temporary git repository.
- ScriptedClient: an OpenAI client whose replies are scripted per task (routed by a marker in the task's
  problem statement), safe to call from several worker threads.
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


class FakeTask:
    def __init__(self, files, hidden_test, problem="", interface="", origin="https://example.com/repo.git"):
        self.files, self.hidden_test, self.problem, self.interface, self.origin = \
            files, hidden_test, problem, interface, origin


class FakeDispatcher:
    MAX_LIVE = 5

    def __init__(self, tasks: list[FakeTask], shutdown_after: int | None = None):
        self.tasks = tasks
        self.next_k = 0
        self.live: dict[int, str] = {}
        self.patches: dict[int, str | None] = {}
        self.results: dict[int, dict] = {}
        self.evaluated: set[int] = set()
        self.calls: list[tuple] = []
        self.loggers: dict[int, ListLogger] = {}
        self.max_live_seen = 0
        self.lock = threading.Lock()
        self.shutdown_after = shutdown_after
        self._log_enabled = False
        self.dirs: list[str] = []

    def _log(self, *c):
        with self.lock:
            self.calls.append(c)
            if self.shutdown_after is not None and len(self.calls) > self.shutdown_after:
                raise DispatcherShutdown("run limit")

    def next_task(self):
        self._log("next_task")
        with self.lock:
            if len(self.live) >= self.MAX_LIVE:
                raise DispatcherError("5 tasks are live")
            if self.next_k >= len(self.tasks):
                return None
            k = self.next_k
            self.next_k += 1
            t = self.tasks[k]
            d = make_repo(t.files, t.origin)
            self.dirs.append(d)
            self.live[k] = d
            self.patches[k] = None
            self.max_live_seen = max(self.max_live_seen, len(self.live))
        return {"task": k, "problem_statement": t.problem or f"TASK-{k}", "requirements": "",
                "interface": t.interface, "sandbox_url": f"local://{k}", "workdir": d}

    def extract_patch(self, k):
        self._log("extract", k)
        d = self.live[k]
        sb = LocalSandbox("", d)
        diff = sb.exec("git add -N . && git -c core.autocrlf=false diff", 60)["output"]
        self.patches[k] = diff
        return len(diff)

    def _grade(self, k):
        failed, total = self.tasks[k].hidden_test(self.live[k])
        return {"tests_failed": failed, "tests_total": total}

    def evaluate(self, k):
        self._log("evaluate", k)
        if not self.patches.get(k):
            raise DispatcherError("no patch")
        ev = self._grade(k)
        self.results[k] = ev
        self.evaluated.add(k)
        return {**ev, "attempt": sum(1 for c in self.calls if c[:2] == ("evaluate", k))}

    def continue_task(self, k):
        self._log("continue", k)
        self.patches[k] = None
        self.evaluated.discard(k)

    def done(self, k, reason="done", iterations=None):
        self._log("done", k, reason, iterations)
        if self.patches.get(k) and k not in self.evaluated:
            self.results[k] = self._grade(k)
        elif k not in self.results:
            self.results[k] = {"tests_failed": None, "tests_total": 0}
        with self.lock:
            d = self.live.pop(k)
        shutil.rmtree(d, ignore_errors=True)
        return self.results[k]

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
