# Verification

## Verified (Windows 10 / Python 3.11.7 with Git for Windows, 2026-12-03)

| what | how | result |
|---|---|---|
| A1 server and UI | `assignment1`: `pytest tests`; browser run on the mock backend (screenshots in `assignment1/docs/`) | 10 passed |
| A2 harness | `assignment2`: `pytest tests` (scripted model, local git workspaces) | 17 passed |
| A2 own tasks | `mytest/verify_local.py`: gold patch resolves, empty patch does not, all 4 tasks; needs the task image's Python set (`numpy pydantic pyyaml jsonschema fastapi httpx pytest`) | 4 / 4 both ways |
| A3 agent | `assignment3/starter_code`: `pytest tests` against a fake dispatcher with the course rules | 16 passed, 2 skipped (POSIX) |
| A4 agent | `assignment4/starter_code`: `pytest tests` | 16 passed, 2 skipped (POSIX) |
| A4 measurement | `assignment4/measure`: `pytest tests` (Prometheus parsing, trace statistics) | 4 passed |
| A5 agent | `assignment5/starter_code`: `pytest tests`, incl. the instruction parser on all 25 real A4 tasks and the A4 template checked against `run_all.py` | 16 passed, 3 skipped (POSIX) |
| harness identity | `python tools/sync_harness.py --check` | A4 and A5 copies equal A3's |
| shell scripts | `bash -n` on `infra/**/*.sh`; the idle guard's metric parsing on sample SGLang/vLLM output | pass |

`verify_local.py` uses the host Python. Without the task image's dependency set, some tasks fail at collection;
with `numpy pydantic pyyaml jsonschema fastapi httpx pytest` installed, all four resolve with gold and reject
empty (re-run 2026-12-03).

## Verified on WSL2 Ubuntu (2026-12-03)

WSL2 Ubuntu, Python 3.14.4, pytest 9.2.0, openai 3.62.2, matplotlib 3.11.2, git 2.53.0. `/work` is
writable, and a `python -> python3` shim is on `PATH` for the A3/A4 repository-memory test, which invokes
`python` inside the sandbox. The exact steps are in [`infra/wsl/README.md`](infra/wsl/README.md).

| what | how | result |
|---|---|---|
| A1 server and UI | `assignment1`: `pytest tests` | 10 passed |
| A2 harness | `assignment2`: `pytest tests` | 17 passed |
| A3 agent + POSIX sandbox | `assignment3/starter_code`: `pytest tests`, including `test_sandbox_integration.py` | 18 passed |
| A4 agent + POSIX sandbox | `assignment4/starter_code`: `pytest tests`, including `test_sandbox_integration.py` | 18 passed |
| A4 measurement | `assignment4/measure`: `pytest tests` | 4 passed |
| A5 agent + POSIX sandbox | `assignment5/starter_code`: `pytest tests`, including `test_sandbox_integration.py` | 19 passed |
| **all six suites** | the six commands above | **86 passed, 0 skipped** |

The seven POSIX cases that Windows skipped (`test_sandbox_integration.py`: A3 2, A4 2, A5 3) all pass here.
This exercises the real `sandbox_server.py` over HTTP and process-group kills, but not Docker task containers
or GPU serving.

## Not yet verified: needs Docker/GPU infrastructure (`infra/README.md`)

- **A2 in task containers** (`run_task.sh`), and `mytest/verify.sh` with Docker (the Docker twin of
  `verify_local.py`).
- **Real runs** of A2-A5 against a served model: tasks solved, end-to-end time, the A4 engine and agent A/B tables
  (`assignment4/EXPERIMENTS.md`), the A5 verification A/B (`CS2680_MADS_VERIFY=0`), and the blog's results table.
- **Serving on the target GPU**: `nvidia/Qwen3.6-35B-A3B-NVFP4` needs Blackwell FP4 kernels (RTX 5090 or RTX PRO).
- **Course-only deliverables**: the leaderboard submissions and A5's 3-minute video, which needs the student.

Real runs need a Linux machine with Docker (AutoDL containers cannot run Docker) and a GPU server; none was
available to this workspace. The WSL2 run above covers the POSIX sandbox tests only, not the Docker or GPU parts.
