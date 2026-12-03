"""Tool definitions (what the model may ask for) and their executors (what the harness does).

Every executor returns (text, is_error). The text is truncated by `clip` before it reaches the
model, and the trace logs exactly that clipped text.
"""

from __future__ import annotations

import json
import re
import shlex

from .workspace import WorkspaceError

DEFAULT_BASH_TIMEOUT = 180
MAX_BASH_TIMEOUT = 900
READ_WINDOW = 400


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


BASH = _fn("bash",
           "Run a shell command (bash -c) in the repository root. Use it to search (grep -rn, find), inspect "
           "(ls, sed -n 'a,bp'), and run tests or scripts. Output is stdout+stderr; long output is clipped in the "
           "middle. No stdin: never start editors, pagers or interactive programs.",
           {"command": {"type": "string", "description": "The command to run."},
            "timeout": {"type": "integer", "description": f"Seconds (default {DEFAULT_BASH_TIMEOUT}, max {MAX_BASH_TIMEOUT})."}},
           ["command"])
READ = _fn("read_file",
           f"Read a text file with line numbers. Reads at most {READ_WINDOW} lines per call; use start_line/end_line "
           "to page through long files.",
           {"path": {"type": "string", "description": "Path relative to the repository root, or absolute."},
            "start_line": {"type": "integer", "description": "First line (1-based, default 1)."},
            "end_line": {"type": "integer", "description": "Last line, inclusive."}},
           ["path"])
EDIT = _fn("edit_file",
           "Replace an exact string in a file. old_string must match the file exactly, including indentation, and "
           "must be unique unless replace_all is true; include a few surrounding lines to make it unique. Do not "
           "include the line-number prefix that read_file shows.",
           {"path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"},
            "replace_all": {"type": "boolean", "description": "Replace every occurrence (default false)."}},
           ["path", "old_string", "new_string"])
WRITE = _fn("write_file",
            "Create a file, or overwrite one completely. Prefer edit_file for changes to existing files.",
            {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"])
SEARCH = _fn("search",
             "Search file contents with an extended regular expression. Returns path:line:text, at most 200 matches.",
             {"pattern": {"type": "string"}, "path": {"type": "string", "description": "Directory or file (default '.')."},
              "glob": {"type": "string", "description": "Only files matching this glob, e.g. '*.py'."}},
             ["pattern"])
REPRO = _fn("repro_check",
            "Register a reproduction check: a shell command that exits non-zero while the issue is present and zero "
            "once it is fixed (e.g. `python /tmp/repro_x.py`). The harness runs it now and again whenever you call "
            "done, so register checks before editing, from the issue's stated requirements.",
            {"name": {"type": "string", "description": "Short identifier."},
             "command": {"type": "string", "description": "Shell command run from the repository root."}},
            ["name", "command"])
DONE = _fn("done",
           "Declare the task finished. The harness then re-runs your registered checks; if any fails, or nothing in "
           "the repository changed, you will be asked to continue.",
           {"summary": {"type": "string", "description": "What you changed and how you verified it."}},
           ["summary"])

TOOLS = [BASH, READ, EDIT, WRITE, SEARCH, REPRO, DONE]


# No bytecode caches: an edit that keeps a file's size within the same second leaves a stale .pyc that
# Python still trusts, and __pycache__ directories would otherwise land in `git status` and the patch.
ENV_PREFIX = "export PYTHONDONTWRITEBYTECODE=1; "


class ToolBox:
    def __init__(self, ws, max_result_chars: int = 12000, syntax_check: bool = True, env_prefix: str = ENV_PREFIX):
        self.env_prefix = env_prefix
        self.ws = ws
        self.max_result_chars = max_result_chars
        self.syntax_check = syntax_check
        self.checks: dict[str, str] = {}
        self.edits = 0

    # -- dispatch ----------------------------------------------------------------------------
    def run(self, name: str, args: dict) -> tuple[str, bool]:
        fn = getattr(self, f"t_{name}", None)
        if fn is None:
            return f"unknown tool {name!r}; available: {', '.join(t['function']['name'] for t in TOOLS)}", True
        try:
            text, err = fn(**args)
        except TypeError as exc:
            return f"bad arguments for {name}: {exc}", True
        except WorkspaceError as exc:
            return str(exc), True
        except Exception as exc:  # the sandbox may be unreachable or refuse; the model must see it
            return f"{type(exc).__name__}: {exc}", True
        return clip(text, self.max_result_chars), err

    # -- executors ----------------------------------------------------------------------------
    def t_bash(self, command: str, timeout: int | None = None):
        t = max(1, min(int(timeout or DEFAULT_BASH_TIMEOUT), MAX_BASH_TIMEOUT))
        r = self.ws.exec(self.env_prefix + command, timeout_s=t)
        out = r["output"].rstrip("\n")
        if r.get("timed_out"):
            return f"{out}\n[timed out after {t} s; the process group was killed]", True
        code = r.get("exit_code")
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
        if not self.syntax_check or not path.endswith(".py"):
            return ""
        q = shlex.quote(path)
        # compile() in memory: py_compile would write __pycache__/*.pyc into the repository (and the patch).
        parse = shlex.quote("import sys; compile(open(sys.argv[1], encoding='utf-8').read(), sys.argv[1], 'exec')")
        r = self.ws.exec(f"PY=python3; $PY -c '' 2>/dev/null || PY=python; $PY -c {parse} {q} 2>&1 | tail -5",
                         timeout_s=30)
        out = r["output"].strip()
        return f"\nWARNING: the file no longer compiles:\n{out}" if out else ""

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
        r = self.ws.exec(cmd, timeout_s=60)
        out = r["output"].strip()
        return out or f"no matches for /{pattern}/ in {path}", False

    def run_check(self, name: str) -> tuple[bool, str]:
        r = self.ws.exec(self.env_prefix + self.checks[name], timeout_s=300)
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
