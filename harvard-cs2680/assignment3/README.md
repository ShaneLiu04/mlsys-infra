# Assignment 3: madsOpt

A parallel agent for SWE-bench Pro through the course dispatcher: up to 5 live tasks, 4 hours from the first task,
three model tiers with different prices, and an `evaluate()` that grades a patch while the task stays open. The
target is the leaderboard baseline: 16 tasks solved for under $10 within 4 hours.

Everything is in `starter_code/src/`: `agentic_loop.py` (orchestration), `config.py` (every knob, overridable by
`CS2680_MADS_<NAME>`) and `harness/` (the per-task loop, shared byte-for-byte with A4 and A5 through
`tools/sync_harness.py`).

```bash
cd starter_code
python3 evaluation_scripts/run_all.py --limit 0     # preflight
python3 evaluation_scripts/run_all.py               # the run; agent summary in madsOpt_logs/agent_summary.jsonl
python -m pytest -q tests                           # 16 offline tests (+2 that need a POSIX sandbox server)
```

## How a run is spent

| Decision | Setting | Why |
|---|---|---|
| Parallelism | 5 worker threads, each takes a task, works it to the end, takes the next | The dispatcher allows 5 live tasks; per-worker queues keep all five slots busy while a slow task runs. A refused `next_task` is retried. |
| Attempt plan | `standard:110:40, standard:40:15, expert:35:15` (tier : turns : minutes) | The standard tier is 25x cheaper than expert per input token. Most fixable tasks are fixed by the first attempt; a failed grade is fed back into the *same* conversation (prefix still cached), then an expert attempt picks up the standard tier's work instead of starting over. |
| Feedback | `evaluate()` only between attempts; the last patch is graded by `done()` | An evaluation of the final patch would be paid twice. The feedback says how many tests failed, and what "all failed" usually means (the package does not compile, an interface name is missing). |
| Budgets | run deadline = first task + 4 h − 8 min; a further attempt needs 10 min left; no new task with < 5 min; $9 total, expert attempts stop at $6.50 | The meter prices every request by tier with cached-input rates, so the run never crosses the $10 line, and expert money is not spent before the standard attempts of the queue have run. |
| Memory | build/test commands that worked are passed to later tasks of the same repository (8 at most) | Many tasks share a repository; the right `go test ./pkg/...` or `pytest` invocation is then found once per repository instead of once per task. |

## The done-guard (per task, `harness/loop.py`, `harness/checks.py`)

`done` is accepted only after, in order:
1. the repository changed (`git status`, untracked included);
2. every registered reproduction check passes;
3. the changed code builds: `go build` + `go vet` of the changed Go packages, an in-memory parse of changed Python
   files (no `.pyc` written into the patch);
4. every name of the task's `interface` exists in the file it names (asked once; the free-form interface parser can be
   wrong). A missing interface name is the most expensive mistake there is: the hidden test file fails to compile and
   every test in it fails.

Patch hygiene before every extraction: untracked scratch names, files over 1 MB and binaries are deleted from the
repository, and bytecode caches are never written (`PYTHONDONTWRITEBYTECODE=1`).

## Tools

The A2 tools over the HTTP sandbox, plus: commands run under `bash` (probed once, `sh` fallback), every edit of a
`.py` or `.go` file is syntax-checked on the spot, scratch work goes to `/work` (outside the patch), and every bash
call is recorded so the memory can keep the commands that worked.

## Tests (`starter_code/tests/`)

A fake dispatcher with the course's rules (5 live tasks, evaluate refuses an empty patch, shutdown), local git
sandboxes and a scripted model client test: a first-attempt solve, feedback continuation, expert escalation, the
expert budget, the live-task limit, interface and build rejection, scratch-file cleanup, repository memory, the run
deadline, a sandbox crash, shutdown, both interface formats of the course data (and a Name-first variant), the
in-flight request gate, and model ids.
