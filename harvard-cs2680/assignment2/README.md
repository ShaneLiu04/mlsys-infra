# Assignment 2: madsLoop

A coding-agent harness in the standard library plus `openai`: the model, a handful of tools, and a loop. It runs one
SWE-bench Pro task inside the task's own container (`evaluation_scripts/run_task.sh`), and the same loop, through an
HTTP sandbox, is the core of Assignments 3-5 (`assignment3/starter_code/src/harness/`).

```bash
export CS2680_API_KEY=...  CS2680_BASE_URL=http://172.17.0.1:30000/v1  MADSLOOP_MODEL=<served model>
bash evaluation_scripts/run_task.sh 3          # one task; logs in madsLoop_logs/<instance_id>/
bash evaluation_scripts/run_all.sh             # all 25, then evaluate.sh -> run_all_results.md
python madsLoop.py -p "<problem>" --log <dir>  # directly, on any checkout
```

## Design

| Part | File | Choice, and the failure that motivated it |
|---|---|---|
| Loop | `src/agentic_loop.py` | `done` is verified, not trusted: registered reproduction checks are re-run and an empty `git status` is rejected, at most twice. Models declare victory early far more often than they loop forever. |
| Tools | `src/tools.py` | `bash`, `read_file` (400-line windows), `edit_file` (exact unique match), `write_file`, `search`, `repro_check`, `done`. Output is clipped head + tail (errors are at the end). Python edits are parse-checked in memory at once, so a syntax error is reported on the edit, not three turns later. |
| Context | `src/context.py` | Append-only until `compact_at` tokens, then one sweep that elides old tool output and keeps every call paired with its result. Append-only keeps the server's prefix cache warm; frequent trimming would re-prefill the whole prompt each turn. |
| Model client | `src/llm.py` | Retries with backoff on connection errors, 408/409/429 and 5xx; context-overflow detection; almost-JSON tool arguments (a trailing comma, a missing closing brace) repaired, anything else answered with a readable error; every request logged with its usage. |
| Workspace | `src/workspace.py` | One interface (`exec`, `read_text`, `write_text`) over a local checkout here, over the HTTP sandbox in A3-A5. |
| Prompts | `src/prompts.py` | Graded by hidden tests written against the requirements and interface: the prompt says so, and asks for the exact names and signatures, because a missing name fails every test in a file. |
| Container setup | `docker_env.sh`, `run_task.sh` | Only a staged copy of the harness (`madsLoop.py`, `src/`, `docker_env.sh`) is mounted, never this folder, so the agent cannot see `mytest/`'s gold patches or the hidden test lists; logs are copied back after the run. |

## mytest: four tasks of my own

`mytest/` builds SWE-bench-Pro-format tasks from real commits of my own repositories (`arbiter`), each with
`fail_to_pass` / `pass_to_pass` lists, the gold patch and test patch, and a Dockerfile:

| task | fail_to_pass | pass_to_pass |
|---|---|---|
| arbiter-replay-cap | 2 | 11 |
| arbiter-mobile-reach | 4 | 14 |
| arbiter-safe-subdir | 5 | 40 |
| arbiter-protocol-structure | 24 | 253 |

```bash
python mytest/build_task.py                  # regenerate all_tasks.json, task_test.json, tasks/<iid>/
bash mytest/build_images.sh                  # one image per task
bash mytest/verify.sh <iid> --gold           # gold patch: must resolve
bash mytest/verify.sh <iid> --empty          # no patch: must not resolve
bash mytest/verify.sh <iid> <model.diff>     # grade an agent's patch (tests/ in the patch are ignored)
python mytest/verify_local.py <iid> --gold   # the same grading without Docker
python mytest/verify_local.py <iid> --empty
```

`verify_local.py` uses the host Python; install the task image's set
(`numpy pydantic pyyaml jsonschema fastapi httpx pytest`) first. `grade.py` marks a task resolved only if every
`fail_to_pass` and every `pass_to_pass` test passed. All four tasks were checked both ways (gold resolves,
empty does not) with `verify_local.py`.

## Tests

```bash
python -m pytest -q tests     # 17 tests: loop, done verification, tool pairing, clipping, compaction, retries
```
