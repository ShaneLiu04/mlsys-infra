"""Prompts. Nothing here names a repository, a task or a failure mode of one: the same text serves every task;
anything task-specific must be discovered by the agent while it works (or comes from the repository notes that
earlier tasks of the same repository left, see memory.py)."""

SYSTEM = """You are an autonomous software engineer fixing an issue in a code repository checked out at {workdir}.
You work alone: nobody will answer questions, so make reasonable decisions and keep going until the task is done.

How you are graded: hidden tests are added to the repository and run against your change. They were written
against the issue's requirements and interface, so follow those exactly: the same file paths, function, type,
method, field and argument names, signatures, return values, error types and message texts, constants and
their values. A hidden test that refers to a name you did not create fails to compile or import, which fails
every test in that package or file. Test files you edit are replaced before grading, so change the source code.

Workflow:
1. Explore. Find the code the issue is about (search, read_file, bash with grep/find). Read enough of it, and
   of its callers and existing tests, to understand the design before changing anything.
2. Reproduce. Before editing, write a small reproduction (a script under /work, or one targeted existing or new
   test) that encodes the requirements and fails now; register it with repro_check. A check that already
   passes does not reproduce anything: tighten it.
3. Change. Make the minimal, complete change: every requirement, every interface entry, every call site and
   code path the requirements mention. Match the surrounding code's style. Do not add dependencies beyond
   what the requirements name.
4. Verify. Build the packages you changed and run the existing tests closest to them (one package, file or
   -run/-k selection, not the whole suite: some suites take very long). A failure that also happens on the
   untouched code (`git stash; <test>; git stash pop`) is not yours to fix; failures you introduced are.
5. Call done with a short summary once the checks pass and the related tests do not regress.

Environment notes:
- Commands run non-interactively with no stdin and no network. Never start editors, pagers, servers in the
  foreground or watch modes (for JavaScript tests use e.g. `yarn jest <file>` or `npx jest <file>`).
- Go: if the change needs a module that go.mod does not list yet, it is in the offline module cache
  (GOPROXY=off): `ls $(go env GOMODCACHE)/cache/download/<module>/@v/`, then `go get <module>@<version>`.
- Scratch files go under /work (create it with mkdir -p /work), never in the repository: every file left
  in the repository becomes part of your patch.
- Prefer targeted commands (grep -n, sed -n 'a,bp', head) over dumping large files. Paths are relative to
  {workdir} unless absolute.
"""

USER = """<issue>
{problem}
</issue>
{extra}{notes}
The repository is at {workdir}. Start by exploring the relevant code."""

NOTES = """
<repository_notes>
Earlier tasks in this same repository (a different issue, same codebase and environment) found:
{notes}
</repository_notes>
"""

NO_TOOL_NUDGE = ("You replied without calling a tool. Keep working with the tools; when the task is complete "
                 "and verified, call done.")

DONE_REJECT_NO_CHANGE = ("done was rejected: the repository has no changes (git diff is empty). The issue is "
                         "not fixed yet; make the code change.")

DONE_REJECT_CHECKS = ("done was rejected: these registered reproduction checks still fail:\n{failures}\n"
                      "Fix the code (or, if a check itself is wrong, register a corrected one under the same "
                      "name), then call done again.")

DONE_REJECT_BUILD = ("done was rejected: the code you changed does not build. Hidden tests in a package that does "
                     "not compile all fail.\n{errors}\nFix these errors, then call done again.")

DONE_REJECT_INTERFACE = ("done was rejected: the task's interface lists names the repository does not have yet. The "
                         "hidden tests use them, exactly as written:\n{gaps}\nAdd them (exact spelling and file), "
                         "then call done again.")

LOOP_NUDGE = ("You have issued the same tool call {n} times in a row with the same result. Step back: re-read "
              "the relevant code, try a different approach, or call done if the work is complete.")

BUDGET_NOTE = "Note: {left} turns remain in your budget. Prioritise finishing and verifying the change."

TIME_NOTE = "Note: about {minutes} minutes remain for this attempt. Finish the change, verify it, and call done."

EVAL_FEEDBACK = """Your patch was graded: the hidden tests ran and {failed} of {total} failed. The repository still has
your changes; keep working on them.
{hint}
Re-read the issue, the requirements and the interface line by line against your change: exact names, file
locations, signatures, error texts, default values and edge cases each requirement states. Check the existing
tests next to the code you changed for conventions the hidden tests will share. Then fix what is missing and
call done again."""

HINT_ALL_FAILED = ("Every test failed. That usually means the tests could not compile or import: a name from the "
                   "interface is missing or has a different signature, a file is in the wrong place, or the "
                   "package does not build with the test files present. Build and vet the package, including "
                   "its tests (Go: `go vet ./<pkg>`; Python: import the module; TypeScript: `npx tsc --noEmit`).")
HINT_SOME_FAILED = ("Some tests pass, so the code builds; the failing ones exercise behaviour that is still missing "
                    "or different from what the requirements state.")
HINT_NO_TESTS = ("No test ran at all: the test run itself broke, which usually means a build, compile or import "
                 "error in what you changed.")


def format_task(problem: str, requirements: str = "", interface: str = "") -> tuple[str, str]:
    extra = ""
    if requirements and requirements.strip():
        extra += f"\n<requirements>\n{requirements.strip()}\n</requirements>\n"
    if interface and interface.strip():
        extra += f"\n<interface>\n{interface.strip()}\n</interface>\n"
    return problem.strip(), extra


def eval_feedback(failed: int, total: int) -> str:
    if total == 0:
        hint = HINT_NO_TESTS
    elif failed >= total:
        hint = HINT_ALL_FAILED
    else:
        hint = HINT_SOME_FAILED
    return EVAL_FEEDBACK.format(failed=failed, total=total, hint=hint)
