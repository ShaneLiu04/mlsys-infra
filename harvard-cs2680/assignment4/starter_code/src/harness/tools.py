"""Tool definitions (what the model may ask for) and their executors (what the harness does).

Everything acts on the task container through a Sandbox (exec / read_text / write_text); nothing here
touches the agent container's own files. Every executor returns (text, is_error); the text is clipped
before it reaches the model, and the trace logs exactly that clipped text.
"""

from __future__ import annotations

import json
import re
import shlex
import time

from .checks import PICK_PY, PY_PARSE

DEFAULT_BASH_TIMEOUT = 180
MAX_BASH_TIMEOUT = 900
READ_WINDOW = 400
SCRATCH = "/work"

TEST_COMMAND = re.compile(r"\b(pytest|py\.test|unittest|go test|go vet|go build|jest|vitest|mocha|yarn (?:run )?test"
                          r"|npm (?:run )?test|npx (?:jest|tsc|vitest)|tsc\b|cargo test|mvn |gradle|make test|tox)\b")


def clip(text: str, limit: int) -> str:
    """Keep the head and the tail: errors usually sit at the end, context at the start."""
    if len(text) <= limit:
        return text
    head = int(limit * 0.4)
    tail = limit - head
    cut = len(text) - head - tail
    return f"{text[:head]}\n\n[... {cut} characters elided; narrow the command (grep, head, tail, sed -n) to see them ...]\n\n{text[-tail:]}"


def _fn(name, description, props, required):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": props, "required": required}}}


def build_tools(mode: str = "swe", scratch: str = SCRATCH) -> list[dict]:
    """The tool schemas the model sees. mode "swe": fix an issue in a repository (A2-A4, and A5's repository
    tasks); mode "terminal": a Terminal-Bench task in a container (the working directory need not be a repo)."""
    swe = mode == "swe"
    where = "the repository root" if swe else "the task's working directory"
    bash = _fn("bash",
               f"Run a shell command (bash -c) in {where}. Use it to search (grep -rn, find), inspect (ls, "
               "sed -n 'a,bp'), install, build, and run tests, scripts or programs. Output is stdout+stderr; long "
               "output is clipped in the middle. No stdin: never start editors, pagers or interactive programs in "
               f"the foreground. One call runs at most {MAX_BASH_TIMEOUT} s: start anything longer, and any server or "
               "daemon, in the background with its output redirected (`cmd > /tmp/cmd.log 2>&1 < /dev/null &`), then "
               "poll its log.",
               {"command": {"type": "string", "description": "The command to run."},
                "timeout": {"type": "integer",
                            "description": f"Seconds (default {DEFAULT_BASH_TIMEOUT}, max {MAX_BASH_TIMEOUT})."}},
               ["command"])
    read = _fn("read_file",
               f"Read a text file with line numbers. Reads at most {READ_WINDOW} lines per call; use start_line/end_line "
               "to page through long files.",
               {"path": {"type": "string", "description": f"Path relative to {where}, or absolute."},
                "start_line": {"type": "integer", "description": "First line (1-based, default 1)."},
                "end_line": {"type": "integer", "description": "Last line, inclusive."}},
               ["path"])
    edit = _fn("edit_file",
               "Replace an exact string in a file. old_string must match the file exactly, including indentation, and "
               "must be unique unless replace_all is true; include a few surrounding lines to make it unique. Do not "
               "include the line-number prefix that read_file shows.",
               {"path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"},
                "replace_all": {"type": "boolean", "description": "Replace every occurrence (default false)."}},
               ["path", "old_string", "new_string"])
    write = _fn("write_file",
                "Create a file, or overwrite one completely. Prefer edit_file for changes to existing files."
                + (f" Scratch files (reproduction scripts, notes) belong under {scratch}/, never in the repository."
                   if swe else ""),
                {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"])
    search = _fn("search",
                 "Search file contents with an extended regular expression. Returns path:line:text, at most 200 matches.",
                 {"pattern": {"type": "string"},
                  "path": {"type": "string", "description": "Directory or file (default '.')."},
                  "glob": {"type": "string", "description": "Only files matching this glob, e.g. '*.go'."}},
                 ["pattern"])
    if swe:
        check = _fn("repro_check",
                    "Register a reproduction check: a shell command that exits non-zero while the issue is present and "
                    f"zero once it is fixed (e.g. `python {scratch}/repro_x.py`, or one targeted test). The harness runs "
                    "it now and again whenever you call done, so register checks before editing, from the issue's "
                    "stated requirements.",
                    {"name": {"type": "string", "description": "Short identifier."},
                     "command": {"type": "string", "description": "Shell command run from the repository root."}},
                    ["name", "command"])
        done = _fn("done",
                   "Declare the task finished. The harness then re-runs your registered checks, compiles what you "
                   "changed and checks the interface names; if anything fails, or nothing in the repository changed, "
                   "you are asked to continue.",
                   {"summary": {"type": "string", "description": "What you changed and how you verified it."}},
                   ["summary"])
    else:
        check = _fn("repro_check",
                    "Register a check: a shell command that exits zero only when one requirement of the task holds "
                    "(a file exists with the right content, a service answers, a program prints the expected output). "
                    "The harness runs it now and again whenever you call done.",
                    {"name": {"type": "string", "description": "Short identifier."},
                     "command": {"type": "string", "description": "Shell command run from the working directory."}},
                    ["name", "command"])
        done = _fn("done",
                   "Declare the task finished; its final state is then graded and you cannot change it any more. The "
                   "harness first re-runs your registered checks and may ask you to verify the requirements once.",
                   {"summary": {"type": "string", "description": "What you did and how you verified each requirement."}},
                   ["summary"])
    return [bash, read, edit, write, search, check, done]


TOOLS = build_tools()

# No bytecode caches: an edit that keeps a file's size within the same second leaves a stale .pyc that Python
# still trusts, and __pycache__ directories would otherwise land in the patch. CI=1 keeps jest/yarn out of
# watch mode and interactive prompts.
ENV_PREFIX = "export PYTHONDONTWRITEBYTECODE=1 CI=1 GIT_PAGER=cat PAGER=cat; "


class ToolBox:
    def __init__(self, ws, max_result_chars: int = 12000, syntax_check: bool = True, env_prefix: str = ENV_PREFIX,
                 use_bash: bool = True, clock=time.monotonic):
        self.env_prefix = env_prefix
        self.ws = ws
        self.max_result_chars = max_result_chars
        self.syntax_check = syntax_check
        self.use_bash = use_bash
        self._bash: str | None = None if use_bash else ""
        self.clock = clock
        self.checks: dict[str, str] = {}
        self.edits = 0
        self.history: list[dict] = []   # every bash call: command, exit code, seconds, last output line

    # -- shell ---------------------------------------------------------------------------------
    def sh(self, command: str, timeout_s: int) -> dict:
        """The sandbox runs `sh -c`; tool commands get bash (pipefail, [[ ]], arrays) when the image has it."""
        cmd = self.env_prefix + command
        if self.use_bash:
            if self._bash is None:
                probe = self.ws.exec("command -v bash", timeout_s=30)
                self._bash = probe.get("exit_code") == 0 and probe["output"].strip() or ""
            if self._bash:
                cmd = f"{self._bash} -c {shlex.quote(cmd)}"
        return self.ws.exec(cmd, timeout_s=timeout_s)

    # -- dispatch ----------------------------------------------------------------------------
    def run(self, name: str, args: dict) -> tuple[str, bool]:
        fn = getattr(self, f"t_{name}", None)
        if fn is None:
            return f"unknown tool {name!r}; available: {', '.join(t['function']['name'] for t in TOOLS)}", True
        try:
            text, err = fn(**args)
        except TypeError as exc:
            return f"bad arguments for {name}: {exc}", True
        except Exception as exc:  # the sandbox refused (bad path, missing file) or is unreachable: the model must see it
            return f"{type(exc).__name__}: {exc}", True
        return clip(text, self.max_result_chars), err

    # -- executors ----------------------------------------------------------------------------
    def t_bash(self, command: str, timeout: int | None = None):
        t = max(1, min(int(timeout or DEFAULT_BASH_TIMEOUT), MAX_BASH_TIMEOUT))
        t0 = self.clock()
        r = self.sh(command, t)
        out = r["output"].rstrip("\n")
        code = r.get("exit_code")
        last = next((l.strip() for l in reversed(out.splitlines()) if l.strip()), "")
        self.history.append({"command": command, "exit_code": code, "timed_out": bool(r.get("timed_out")),
                             "seconds": round(self.clock() - t0, 1), "last_line": last[:200]})
        if r.get("timed_out"):
            return f"{out}\n[timed out after {t} s; the process group was killed]", True
        return (f"{out}\n[exit code {code}]" if code else out) or "(no output)", bool(code)

    def t_read_file(self, path: str, start_line: int | None = None, end_line: int | None = None):
        text = self.ws.read_text(path)
        lines = text.splitlines()
        n = len(lines)
        a = max(1, int(start_line or 1))
        b = min(n, int(end_line or (a + READ_WINDOW - 1)), a + READ_WINDOW - 1)
        if n == 0:
            return f"{path} is empty", False
        if a > n:
            return f"{path} has only {n} lines", True
        body = "\n".join(f"{i:>6}\t{lines[i - 1]}" for i in range(a, b + 1))
        more = f"\n[lines {a}-{b} of {n}; read more with start_line={b + 1}]" if b < n else ""
        return body + more, False

    def _check_syntax(self, path: str) -> str:
        if not self.syntax_check:
            return ""
        q = shlex.quote(path)
        if path.endswith(".py"):
            cmd = f"{PICK_PY}; $PY -c {PY_PARSE} {q} 2>&1 | tail -5"
        elif path.endswith(".go"):
            cmd = f"command -v gofmt >/dev/null && gofmt -e -l {q} 2>&1 >/dev/null | head -5"
        else:
            return ""
        out = self.ws.exec(cmd, timeout_s=30)["output"].strip()
        return f"\nWARNING: the file no longer parses:\n{out}" if out else ""

    def t_edit_file(self, path: str, old_string: str, new_string: str, replace_all: bool = False):
        text = self.ws.read_text(path)
        if old_string == new_string:
            return "old_string and new_string are identical; nothing to do", True
        if not old_string:
            return "old_string is empty; use write_file to create a file", True
        count = text.count(old_string)
        if count == 0:
            stripped = re.sub(r"^\s*\d+\t", "", old_string, flags=re.M)
            if stripped != old_string and text.count(stripped) >= 1:
                old_string, count = stripped, text.count(stripped)
            else:
                return self._no_match(text, old_string, path), True
        if count > 1 and not replace_all:
            lines = [text[:m.start()].count("\n") + 1 for m in re.finditer(re.escape(old_string), text)]
            return (f"old_string occurs {count} times in {path} (lines {lines[:10]}); add surrounding context to "
                    f"make it unique, or set replace_all=true"), True
        start = text[: text.find(old_string)].count("\n") + 1
        new_text = text.replace(old_string, new_string) if replace_all else text.replace(old_string, new_string, 1)
        self.ws.write_text(path, new_text)
        self.edits += 1
        lines = new_text.splitlines()
        lo, hi = max(1, start - 3), min(len(lines), start + new_string.count("\n") + 3)
        snippet = "\n".join(f"{i:>6}\t{lines[i - 1]}" for i in range(lo, hi + 1))
        return f"edited {path} ({count if replace_all else 1} replacement(s)). Now lines {lo}-{hi}:\n{snippet}" + \
            self._check_syntax(path), False

    def _no_match(self, text: str, old: str, path: str) -> str:
        first = next((l.strip() for l in old.splitlines() if l.strip()), "")
        hits = [i + 1 for i, l in enumerate(text.splitlines()) if first and first in l][:5]
        hint = f" The first non-blank line of old_string appears at lines {hits}; re-read them and copy the text exactly." \
            if hits else " Re-read the file: the text may have changed or the indentation differs."
        return f"old_string was not found in {path}.{hint}"

    def t_write_file(self, path: str, content: str):
        existed = self.ws.write_text(path, content)
        self.edits += 1
        return f"{'overwrote' if existed else 'created'} {path} ({content.count(chr(10)) + 1} lines)" + \
            self._check_syntax(path), False

    def t_search(self, pattern: str, path: str = ".", glob: str | None = None):
        inc = f"--include={shlex.quote(glob)} " if glob else ""
        cmd = (f"grep -rnIE {inc}--exclude-dir=.git --exclude-dir=node_modules --exclude-dir=__pycache__ "
               f"-e {shlex.quote(pattern)} {shlex.quote(path)} 2>/dev/null | cut -c1-300 | head -200")
        out = self.ws.exec(cmd, timeout_s=60)["output"].strip()
        return out or f"no matches for /{pattern}/ in {path}", False

    def run_check(self, name: str) -> tuple[bool, str]:
        r = self.sh(self.checks[name], 600)
        return (r.get("exit_code") == 0 and not r.get("timed_out")), r["output"]

    def t_repro_check(self, name: str, command: str):
        self.checks[name] = command
        ok, out = self.run_check(name)
        state = "PASSES already (it does not reproduce the issue; tighten it)" if ok else "fails now, as expected"
        return f"registered check {name!r}: {state}.\n{clip(out, 3000)}", False

    def run_all_checks(self) -> list[tuple[str, bool, str]]:
        return [(n, *self.run_check(n)) for n in self.checks]

    def t_done(self, summary: str = ""):
        return "done acknowledged", False

    def test_commands(self) -> list[dict]:
        """bash calls that ran a build or test tool and got as far as running it (for the repository notes)."""
        bad = ("command not found", "no such file", "not found", "cannot find", "unknown command")
        return [h for h in self.history if TEST_COMMAND.search(h["command"]) and not h["timed_out"]
                and not any(b in h["last_line"].lower() for b in bad)]


def parse_arguments(raw) -> tuple[dict | None, str | None]:
    """Tool-call arguments arrive as a JSON string; a model sometimes emits almost-JSON."""
    if isinstance(raw, dict):
        return raw, None
    if raw is None or raw == "":
        return {}, None
    try:
        val = json.loads(raw)
        return (val, None) if isinstance(val, dict) else (None, "arguments must be a JSON object")
    except json.JSONDecodeError as exc:
        try:
            val = json.loads(raw.strip().rstrip(",") + ("}" if raw.count("{") > raw.count("}") else ""))
            if isinstance(val, dict):
                return val, None
        except json.JSONDecodeError:
            pass
        return None, f"arguments are not valid JSON ({exc}); send a JSON object matching the tool's schema"
