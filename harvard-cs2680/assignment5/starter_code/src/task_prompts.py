"""Assignment 5's task kinds and their prompts.

next_task() gives only an `instruction`. Two kinds arrive through the same call:
- an Assignment 4 task: SWE-bench Pro V2's instruction.md, a `<pr_description>` that holds the problem statement,
  then `## Requirements` and `## New Interfaces`. It is split back into those parts so the repository harness
  (src/harness/prompts.py, its done checks and the interface check) applies to it unchanged.
- a Terminal-Bench 2.0 task: free-form instructions for a container. Its result is the container's final state,
  checked by hidden tests after the agent ends; the working directory need not be a git repository.
Nothing here names a task: the same text serves every task of a kind.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .harness import prompts as swe_prompts

PR_RE = re.compile(r"<pr_description>\s*(.*?)\s*</pr_description>(.*)", re.S)
SECTION_RE = re.compile(r"^## (Requirements|New Interfaces)\s*$", re.M)


@dataclass
class TaskSpec:
    kind: str              # "swe" | "terminal"
    problem: str
    requirements: str = ""
    interface: str = ""
    constraints: str = ""


def parse_instruction(instruction: str) -> TaskSpec:
    m = PR_RE.search(instruction or "")
    if not m:
        return TaskSpec("terminal", (instruction or "").strip())
    body, tail = m.group(1), m.group(2)
    parts = {"problem": body, "Requirements": "", "New Interfaces": ""}
    marks = list(SECTION_RE.finditer(body))
    if marks:
        parts["problem"] = body[:marks[0].start()]
        for i, mk in enumerate(marks):
            end = marks[i + 1].start() if i + 1 < len(marks) else len(body)
            parts[mk.group(1)] = body[mk.end():end]
    return TaskSpec("swe", parts["problem"].strip(), parts["Requirements"].strip(), parts["New Interfaces"].strip(),
                    tail.strip())


SWE_EXTRA = """
Notes for this task:
- The repository holds only its base commit (a shallow clone): `git log` has no history to learn from, so read the
  code itself. The grader applies the hidden tests to your working tree as you leave it.
- Delete a file with `git rm <path>`; leave no scratch files in the repository (keep them under /work).
{constraints}"""

TERMINAL_SYSTEM = """You are an autonomous agent completing a task inside a Linux container, working directory {workdir}.
You work alone: nobody will answer questions, so make reasonable decisions and keep going until the task is done.

How you are graded: after you call done (or the time limit passes), hidden tests run inside this same container and
check its final state: the files the task asks for (exact paths, names, formats and contents), programs and their
output, and services the task asks to keep running. Nothing you say is graded, only what the container holds.

Workflow:
1. Read the task line by line and list every concrete requirement: paths, file names, formats, ports, commands,
   numeric targets, what must keep running afterwards. Requirements the task states are what the tests check.
2. Explore before acting: ls the working directory and any paths the task names, read the files it mentions, check
   which tools and versions exist (which, --version, python3 -c 'import x'). Check network access once before
   relying on it (e.g. `pip download` or `curl -sI https://pypi.org` with a short timeout).
3. Do the work with the simplest approach that meets every requirement. Prefer the tools already installed.
4. Verify every requirement the way a test would: run the program on the task's examples, read the output file
   back, query the service (curl localhost:<port>), compare against the stated format. Register the key ones
   with repro_check so they are re-run when you call done.
5. Call done with a summary of how each requirement was verified.

Environment notes:
- No stdin: never start editors, pagers or interactive programs in the foreground (use `git --no-pager`,
  `apt-get -y`, `DEBIAN_FRONTEND=noninteractive`, `pip install -q`).
- One bash call runs at most 900 s. Start anything longer (builds, training, downloads, servers) in the background
  with its output redirected: `nohup cmd > /tmp/x.log 2>&1 < /dev/null &`, then poll with `sleep 30; tail -n 20
  /tmp/x.log`. A service the task wants running must be started this way so it survives after you finish.
- Keep scratch files under /tmp unless the task says otherwise, and do not delete or edit files the task gave you
  unless it asks you to. Do not modify the task's tests (they are replaced before grading).
- Prefer targeted commands (grep -n, sed -n 'a,bp', head, tail) over dumping large files or logs.
- Watch the clock: a task still unfinished at its time limit is graded as it is at that moment.
"""

TERMINAL_USER = """<task>
{problem}
</task>
{extra}{notes}
The working directory is {workdir}. Start by listing the requirements and exploring the environment."""

TIME_BUDGET = "\nYou have about {minutes} minutes for this task in total.\n"

VERIFY_TERMINAL = """Before this is accepted, verify the final state once more, the way the hidden tests will see it:
- Re-read the task and check every requirement against the container now: each file at its exact path, name and
  format; each command or program producing exactly the requested output; each numeric target actually met.
- Anything that must keep running (a server, a daemon) is running now, detached, and answers as required.
- No requirement was replaced by a simpler substitute, no placeholder or stub output is left, and nothing the
  task provided was broken or deleted.
Fix whatever is missing. Then call done again with what you checked."""

VERIFY_SWE = """Before this is accepted (there is only one grading, no second attempt), check your change once more:
- Re-read the issue, the requirements and the interface line by line against your diff (`git diff`): exact names,
  file locations, signatures, error types and texts, default values, edge cases each requirement states.
- Run the existing tests closest to the code you changed and make sure nothing you touched regressed.
Fix whatever is missing. Then call done again with what you checked."""


def build_prompts(spec: TaskSpec, minutes: int) -> dict:
    """The AgentLoop arguments that depend on the task's kind: system, user_template, problem, extra."""
    budget = TIME_BUDGET.format(minutes=max(1, minutes))
    if spec.kind == "swe":
        problem, extra = swe_prompts.format_task(spec.problem, spec.requirements, spec.interface)
        constraints = re.sub(r"^Constraints:\s*\n+\s*\*\s*", "", spec.constraints).strip() if spec.constraints else ""
        extra += SWE_EXTRA.format(constraints=f"- {constraints}\n" if constraints else "") + budget
        return {"system": swe_prompts.SYSTEM, "user_template": swe_prompts.USER, "problem": problem, "extra": extra}
    return {"system": TERMINAL_SYSTEM, "user_template": TERMINAL_USER, "problem": spec.problem, "extra": budget}
