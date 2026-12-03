"""Checks the harness runs on its own before a patch is accepted: they cost no grading attempt.

- changed_files / compile_errors: Go packages and Python files touched by the change must still build.
  A Go package that does not compile fails every hidden test in it, so this is the cheapest catch there is.
- interface_gaps: every `Path:` / `Name:` pair in the task's interface must exist in the repository. The
  hidden tests call those names; a missing or misspelt one is again a compile or import error.
- clean_untracked: scratch files, build outputs and binaries the agent left in the repository are removed so
  they do not end up in the patch (`git add -N . && git diff` takes every untracked file).
"""

from __future__ import annotations

import posixpath
import re
import shlex

JUNK_NAME = re.compile(r"^(repro|reproduce|debug|scratch|tmp|temp)[_\-.]|\.(orig|rej|bak|pyc|swp|test|out|prof|log)$"
                       r"|^(coverage\.\w+|nohup\.out)$", re.I)
MAX_NEW_FILE_BYTES = 1_000_000
# The first interpreter that actually runs: a `python3` stub that only prints "not found" must not count.
PICK_PY = "PY=python3; $PY -c '' 2>/dev/null || PY=python"
# Syntax check without py_compile, which writes __pycache__/*.pyc into the repository.
PY_PARSE = shlex.quote("import sys; compile(open(sys.argv[1], encoding='utf-8').read(), sys.argv[1], 'exec')")


def changed_files(sh) -> list[str]:
    """Tracked files modified plus untracked files added, relative to the repository root."""
    out = sh("git status --porcelain --untracked-files=all --ignore-submodules 2>/dev/null", 60)["output"]
    files = []
    for line in out.splitlines():
        if len(line) < 4:
            continue
        path = line[3:].split(" -> ")[-1].strip().strip('"')
        if line[:2].strip() != "D":
            files.append(path)
    return files


def compile_errors(sh, files: list[str], timeout_s: int = 420) -> str:
    """Build what changed; '' when everything compiles (or no checker applies)."""
    problems = []
    go_dirs = sorted({posixpath.dirname(f) or "." for f in files if f.endswith(".go")})
    if go_dirs and sh("command -v go >/dev/null 2>&1 && test -f go.mod", 30).get("exit_code") == 0:
        pkgs = " ".join(shlex.quote("./" + d) for d in go_dirs)
        # `go vet` also type-checks the packages' test files, which is where hidden tests will live.
        r = sh(f"go build {pkgs} 2>&1 | head -40; go vet {pkgs} 2>&1 | grep -v '^#' | head -40", timeout_s)
        out = r["output"].strip()
        if r.get("timed_out"):
            out = ""  # a slow build is not evidence of an error
        if out:
            problems.append(f"go build / go vet {pkgs}:\n{out}")
    py = [f for f in files if f.endswith(".py")]
    if py:
        qs = " ".join(shlex.quote(f) for f in py)
        r = sh(f"{PICK_PY}; for f in {qs}; do [ -f \"$f\" ] && \"$PY\" -c {PY_PARSE} \"$f\" 2>&1; done | tail -20", 120)
        if r["output"].strip():
            problems.append(f"python -m py_compile:\n{r['output'].strip()}")
    return "\n\n".join(problems)


_PATH = re.compile(r"(?i)\bPath\s*:\s*`?([\w./\-]+\.\w+)`?")
_NAME = re.compile(r"(?i)\bName\s*:\s*`?([^`\n]+?)`?\s*(?:$|-\s|\n|\|)", re.M)


_FILE_TYPE = re.compile(r"(?i)\bType\s*:\s*`?file\b")


def interface_entries(interface: str) -> list[tuple[str, str]]:
    """(path, identifier) pairs from a SWE-bench Pro style interface ('- Path: a/b.go - Name: Foo - Type: ...').
    A `Type: file` entry names the file itself: its identifier is '' (only the file must exist). Entries are split
    at whichever key comes first in the text, so 'Name: ... Path: ...' entries parse as well."""
    entries = []
    interface = interface or ""
    first_path, first_name = _PATH.search(interface), _NAME.search(interface)
    if not first_path:
        return entries
    anchor = _NAME if first_name and first_name.start() < first_path.start() else _PATH
    starts = [m.start() for m in anchor.finditer(interface)]
    for i, s in enumerate(starts):
        seg = interface[s: starts[i + 1] if i + 1 < len(starts) else len(interface)]
        p, m = _PATH.search(seg), _NAME.search(seg)
        if not (p and m):
            continue
        path = p.group(1).removeprefix("./")
        name = m.group(1).strip().strip("`")
        if _FILE_TYPE.search(seg) or name == posixpath.basename(path):
            entries.append((path, ""))
            continue
        ident = re.findall(r"[A-Za-z_$][\w$]*", name)
        if ident:
            entries.append((path, ident[-1]))
    return entries


def interface_gaps(sh, interface: str) -> list[str]:
    gaps = []
    for path, ident in dict.fromkeys(interface_entries(interface)):
        q = shlex.quote(path)
        probe = f"test -f {q} || echo MISSING_FILE"
        if ident:
            probe += f"; grep -qw -- {shlex.quote(ident)} {q} 2>/dev/null || echo MISSING_NAME"
        out = sh(probe, 30)["output"]
        if "MISSING_FILE" in out:
            gaps.append(f"{path} does not exist" + (f" (the interface puts {ident} there)" if ident else ""))
        elif "MISSING_NAME" in out:
            gaps.append(f"{ident} does not appear in {path}")
    return gaps


def clean_untracked(sh) -> list[str]:
    """Delete untracked scratch files and large or binary files from the repository; returns what was removed."""
    listing = sh("git ls-files --others --exclude-standard -z 2>/dev/null | "
                 "xargs -0 -r -I{} sh -c 'printf \"%s\\t%s\\t%s\\n\" \"$(wc -c < \"{}\")\" "
                 "\"$(grep -Iq . \"{}\" && echo text || echo binary)\" \"{}\"'", 60)["output"]
    remove = []
    for line in listing.splitlines():
        parts = line.split("\t", 2)
        if len(parts) != 3 or not parts[0].strip().isdigit():
            continue
        size, kind, path = int(parts[0]), parts[1], parts[2]
        name = posixpath.basename(path)
        if JUNK_NAME.search(name) or size > MAX_NEW_FILE_BYTES or (kind == "binary" and size > 0):
            remove.append(path)
    if remove:
        sh("rm -f -- " + " ".join(shlex.quote(p) for p in remove), 60)
    return remove
