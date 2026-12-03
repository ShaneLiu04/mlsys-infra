"""A deterministic stand-in for `claude -p --output-format stream-json`.

It is not an agent: there is no model and no loop deciding what to do. It walks a fixed script chosen
by keywords in the prompt, but every tool result is real (files are really listed and read, the test
command really runs), and the events have Claude Code's shapes, so the frontend can be exercised end
to end on a machine without Claude Code. Scripted edits come from `.lens_mock_fix.json` in the working
directory: [{"path", "old_string", "new_string"}].
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

MODEL = "mock-claude (scripted)"
TOOLS = ["Task", "Bash", "Glob", "Grep", "Read", "Edit", "Write", "TodoWrite"]
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "node_modules", ".venv"}


def _tid() -> str:
    return "toolu_" + uuid.uuid4().hex[:20]


class MockAgent:
    def __init__(self, cwd: str, history: list[str] | None = None, pace_s: float = 0.35):
        self.cwd = Path(cwd)
        self.history = list(history or [])
        self.pace_s = pace_s
        self.turns = 0
        self.in_tokens = 0
        self.out_tokens = 0
        self.session_id = ""
        self.stop: threading.Event | None = None

    # -- event builders --------------------------------------------------------
    def _assistant(self, content: list, parent: str | None) -> dict:
        self.turns += parent is None
        out = sum(len(json.dumps(c)) for c in content) // 4
        self.out_tokens += out
        self.in_tokens += 900 + 300 * self.turns
        return {"type": "assistant", "parent_tool_use_id": parent, "session_id": self.session_id,
                "message": {"id": "msg_" + uuid.uuid4().hex[:16], "role": "assistant", "model": MODEL,
                            "content": content, "stop_reason": None,
                            "usage": {"input_tokens": 900, "output_tokens": out,
                                      "cache_read_input_tokens": 300 * self.turns}}}

    def _result_block(self, tool_id: str, text: str, is_error: bool, parent: str | None) -> dict:
        return {"type": "user", "parent_tool_use_id": parent, "session_id": self.session_id,
                "message": {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": tool_id, "content": text, "is_error": is_error}]}}

    def _sleep(self, k: float = 1.0) -> None:
        if self.stop is not None:
            self.stop.wait(self.pace_s * k)
        else:
            time.sleep(self.pace_s * k)

    def _tool(self, name: str, inp: dict, fn, parent: str | None = None, text: str | None = None):
        tid = _tid()
        content = ([{"type": "text", "text": text}] if text else []) + [
            {"type": "tool_use", "id": tid, "name": name, "input": inp}]
        yield self._assistant(content, parent)
        self._sleep(2)
        try:
            out, err = fn()
        except Exception as exc:  # surface tool failures the way Claude Code does
            out, err = f"<tool_use_error>{type(exc).__name__}: {exc}</tool_use_error>", True
        yield self._result_block(tid, out, err, parent)
        self._sleep()

    # -- real tool implementations ------------------------------------------------
    def _files(self) -> list[str]:
        found = []
        for root, dirs, files in os.walk(self.cwd):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
            for f in sorted(files):
                found.append(str(Path(root, f).relative_to(self.cwd)).replace("\\", "/"))
        return found

    def _glob(self):
        return "\n".join(self._files()) or "No files found", False

    def _read(self, rel: str):
        lines = (self.cwd / rel).read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(f"{i:>6}\u2192{l}" for i, l in enumerate(lines, 1)), False

    def _bash(self, cmd: list[str]):
        p = subprocess.run(cmd, cwd=self.cwd, capture_output=True, text=True, timeout=120,
                           encoding="utf-8", errors="replace")
        out = (p.stdout + p.stderr).strip()
        return out or f"(exit {p.returncode})", p.returncode != 0

    def _edit(self, fix: dict):
        path = self.cwd / fix["path"]
        text = path.read_text(encoding="utf-8")
        if fix["old_string"] not in text:
            raise ValueError(f"String to replace not found in file: {fix['path']}")
        path.write_text(text.replace(fix["old_string"], fix["new_string"], 1), encoding="utf-8")
        return f"The file {path} has been updated.", False

    def _tests(self):
        return [sys.executable, "-m", "pytest", "-q", "--no-header", "-p", "no:cacheprovider"]

    # -- the script ----------------------------------------------------------------
    def run(self, prompt: str, session_id: str | None = None, stop: threading.Event | None = None):
        self.stop = stop
        self.session_id = session_id or str(uuid.uuid4())
        t0 = time.time()
        yield {"type": "system", "subtype": "init", "session_id": self.session_id, "cwd": str(self.cwd),
               "model": MODEL, "tools": TOOLS, "permissionMode": "bypassPermissions"}
        self._sleep()
        p = prompt.lower()
        final = ""
        is_error = False
        steps = []
        if self.history and any(w in p for w in ("previous", "earlier", "last", "again", "上一", "刚才")):
            final = ("In the previous turn you asked: **" + self.history[-1] + "**.\n\nI am continuing in the same "
                     f"session (`{self.session_id[:8]}`), so that context carries over.")
            steps.append(self._tool("Bash", {"command": "git status --short", "description": "Show what changed"},
                                    lambda: self._bash(["git", "status", "--short"]),
                                    text="Let me check what the last turn changed."))
        elif "error" in p or "crash" in p:
            steps.append(self._tool("Read", {"file_path": str(self.cwd / "does_not_exist.py")},
                                    lambda: self._read("does_not_exist.py"),
                                    text="I'll open the module the prompt mentions."))
            final, is_error = "The run hit an unrecoverable error: the requested file does not exist.", True
        if "subagent" in p or "survey" in p:
            steps.append(self._subagent())
            final = final or "The subagent surveyed the directory; its report is nested under the **Task** call."
        if any(w in p for w in ("fix", "bug", "test", "修")):
            steps.append(self._fix_flow())
            final = final or ("I ran the tests, found the failing case, fixed it with a minimal edit, and re-ran "
                              "the suite.\n\n- **Root cause:** see the edit above\n- **Verification:** `pytest -q` passes")
        if not steps:
            steps.append(self._tool("Glob", {"pattern": "**/*"}, self._glob, text="Let me look around first."))
            final = "I listed the project. Ask me to *fix a bug*, *use a subagent to survey*, or *recall the previous turn*."
        for step in steps:
            for ev in step:
                if stop is not None and stop.is_set():
                    return
                yield ev
        yield self._assistant([{"type": "text", "text": final}], None)
        self._sleep()
        self.history.append(prompt)
        dur = int((time.time() - t0) * 1000)
        cost = round(self.in_tokens * 3e-6 + self.out_tokens * 15e-6, 6)
        yield {"type": "result", "subtype": "error_during_execution" if is_error else "success",
               "is_error": is_error, "duration_ms": dur, "duration_api_ms": int(dur * 0.7),
               "num_turns": self.turns, "result": final, "session_id": self.session_id, "total_cost_usd": cost,
               "usage": {"input_tokens": self.in_tokens, "output_tokens": self.out_tokens}}

    def _subagent(self):
        tid = _tid()
        yield self._assistant([{"type": "text", "text": "I'll delegate the survey to a subagent."},
                               {"type": "tool_use", "id": tid, "name": "Task",
                                "input": {"description": "Survey the directory", "subagent_type": "Explore",
                                          "prompt": "List every file, read the main modules, and summarize."}}],
                              None)
        self._sleep()
        files = self._files()
        yield from self._tool("Glob", {"pattern": "**/*"}, self._glob, parent=tid)
        py = [f for f in files if f.endswith(".py")][:3]
        for f in py:
            yield from self._tool("Read", {"file_path": str(self.cwd / f)}, lambda f=f: self._read(f), parent=tid)
        report = f"The directory holds {len(files)} files; Python modules: " + ", ".join(f"`{f}`" for f in py)
        yield self._assistant([{"type": "text", "text": report}], tid)
        self._sleep()
        yield self._result_block(tid, report, False, None)

    def _fix_flow(self):
        yield from self._tool("Bash", {"command": "python -m pytest -q", "description": "Run the test suite"},
                              lambda: self._bash(self._tests()), text="First I'll run the tests to see what fails.")
        fix_file = self.cwd / ".lens_mock_fix.json"
        fixes = json.loads(fix_file.read_text(encoding="utf-8")) if fix_file.exists() else []
        for fix in fixes:
            yield from self._tool("Grep", {"pattern": fix["old_string"].splitlines()[0].strip()[:40], "path": "."},
                                  lambda fix=fix: (fix["path"], False))
            yield from self._tool("Read", {"file_path": str(self.cwd / fix["path"])},
                                  lambda fix=fix: self._read(fix["path"]))
            yield from self._tool("Edit", {"file_path": str(self.cwd / fix["path"]), "old_string": fix["old_string"],
                                           "new_string": fix["new_string"]}, lambda fix=fix: self._edit(fix),
                                  text="Found it. Making the minimal change:")
        yield from self._tool("Bash", {"command": "python -m pytest -q", "description": "Re-run the tests"},
                              lambda: self._bash(self._tests()))
