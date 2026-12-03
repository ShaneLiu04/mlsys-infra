# Assignment 5: madsStack

One agent for two benchmarks through the same dispatcher: Terminal-Bench 2.0 (89 tasks, 6 h, each task with its own
limit of 10-200 minutes) and SWE-bench Pro tasks as in Assignment 4 (26 hidden ones on the leaderboard). The
dispatcher gives only an `instruction`, a sandbox URL, a working directory and `time_limit_s`; there is no
`evaluate()` and `done()` reports nothing back. Baseline: 20 tasks within 2 hours, or 30 within 6.

```bash
cd starter_code
A3_TASK_ORDER=random python3 evaluation_scripts/run_all.py --tasks tb2 --limit 0   # preflight
A3_TASK_ORDER=random python3 evaluation_scripts/run_all.py --tasks tb2             # Terminal-Bench 2.0
A3_TASK_ORDER=random python3 evaluation_scripts/run_all.py --tasks a4              # the A4 task set
python -m pytest -q tests                                                          # 16 offline tests (+3 POSIX)
```

## Generalizing the harness

The per-task loop (`src/harness/`) is the A3/A4 one, byte for byte (`tools/sync_harness.py --check`). What differs
per task is chosen from the instruction (`src/task_prompts.py`):

| | repository task (a `<pr_description>`) | Terminal-Bench task (anything else) |
|---|---|---|
| prompt | the instruction split back into problem / requirements / interface, the A3 prompts, plus: shallow clone (no history), `git rm` for deletions, the no-copying constraint | container task: list the requirements, explore the environment, verify each requirement as a test would; background jobs and services with `nohup ... > log 2>&1 < /dev/null &` |
| done-guard | repository changed, checks pass, changed code builds, interface names exist | registered checks pass |
| verification | once: re-read requirements and interface against `git diff`, run the nearest tests | once: every file at its exact path and format, services running and answering, no placeholders |
| after the loop | scratch files and binaries removed from the repository | nothing deleted: the container's state is the answer |
| tools | the A3 tools, scratch in `/work` | the same tools, worded for a working directory, scratch in `/tmp` |

The one-time verification replaces A3/A4's evaluate-and-continue loop: with a single grading and no feedback, the
cheapest second look is a checklist on the first `done`. It costs a few turns and targets the premature finish (a
requirement silently skipped, an output file at the wrong path), the failure the done-guard has been built against
since A2. Whether it pays for its turns is the first A/B of the real runs (`CS2680_MADS_VERIFY=0`).

## Time

- A task's loop stops `END_MARGIN_S` (45 s) before `min(time_limit_s, TASK_CAP_S)` from the moment `next_task()`
  returned it; a 5-minute warning is injected before that. `done()` is then called at once, so the task is graded
  immediately and its slot frees for the next one.
- `TASK_CAP_S` (60 min) frees a worker from a hopeless long task: unopened tasks count as unsolved, so throughput over
  the 6 hours matters more than the last 2 % chance on one task.
- 16 workers by default (`CS2680_MADS_WORKERS`); a refused `next_task` (`A3_MAX_LIVE`) is retried, and
  `DispatcherShutdown` at the run's limit ends every worker.

## Tests (`starter_code/tests/`)

The fake dispatcher follows A5's protocol: instructions (Terminal-Bench free text, or `run_all.py`'s A4 template,
checked against the real one by parsing `run_all.py`), `time_limit_s`, `max_live` refusals, `done()` grading the
final state with `timed_out` after the limit. Tests cover: the instruction parser on all 25 real A4 tasks, a
Terminal-Bench task in a plain directory, files a terminal task created surviving (also inside a git repository), a
registered check blocking `done`, the per-task time limit and cap, a repository task's no-change rejection,
interface gap and scratch cleanup, `A3_MAX_LIVE` retries, a mixed run, shutdown, a sandbox crash, and the tool
wording per mode. `test_sandbox_integration.py` runs the real `sandbox_server.py` on POSIX (any path, background
jobs that return at once, timeouts that kill the process group).

## Engine

`starter_code/engine/` is the course's basic SGLang setup; it changes only with an A4 variant that won end to end
(`../assignment4/EXPERIMENTS.md`). The blog post covering Assignments 2-5 is `../docs/blog.md`.
