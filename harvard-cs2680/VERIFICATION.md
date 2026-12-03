# Verification

## Verified (Windows 10 / Python 3.11.7 with Git for Windows, 2026-12-03)

| what | how | result |
|---|---|---|
| A1 server and UI | `assignment1`: `pytest tests`; browser run on the mock backend (screenshots in `assignment1/docs/`) | 10 passed |
| A2 harness | `assignment2`: `pytest tests` (scripted model, local git workspaces) | 17 passed |
| A2 own tasks | `mytest/verify_local.py`: gold patch resolves, empty patch does not, all 4 tasks | 4 / 4 both ways |
| A3 agent | `assignment3/starter_code`: `pytest tests` against a fake dispatcher with the course rules | 16 passed, 2 skipped (POSIX) |
| A4 agent | `assignment4/starter_code`: `pytest tests` | 16 passed, 2 skipped (POSIX) |
| A4 measurement | `assignment4/measure`: `pytest tests` (Prometheus parsing, trace statistics) | 4 passed |
| A5 agent | `assignment5/starter_code`: `pytest tests`, incl. the instruction parser on all 25 real A4 tasks and the A4 template checked against `run_all.py` | 16 passed, 3 skipped (POSIX) |
| harness identity | `python tools/sync_harness.py --check` | A4 and A5 copies equal A3's |
| shell scripts | `bash -n` on `infra/**/*.sh`; the idle guard's metric parsing on sample SGLang/vLLM output | pass |

## Not yet verified: needs the real infrastructure (`infra/README.md`)

- **POSIX sandbox tests** (`test_sandbox_integration.py` in A3-A5): the real `sandbox_server.py` over HTTP,
  process-group kills. Run on the Docker host: `bootstrap.sh` runs every suite.
- **A2 in task containers** (`run_task.sh`), and `mytest/verify.sh` with Docker (the Docker twin of
  `verify_local.py`).
- **Real runs** of A2-A5 against a served model: tasks solved, end-to-end time, the A4 engine and agent A/B tables
  (`assignment4/EXPERIMENTS.md`), the A5 verification A/B (`CS2680_MADS_VERIFY=0`), and the blog's results table.
- **Serving on the target GPU**: `nvidia/Qwen3.6-35B-A3B-NVFP4` needs Blackwell FP4 kernels (RTX 5090 or RTX PRO).
- **Course-only deliverables**: the leaderboard submissions and A5's 3-minute video, which needs the student.

Real runs need a Linux machine with Docker (AutoDL containers cannot run Docker) and a GPU server; none was
available to this workspace, which is why every agent is tested against fakes that enforce the course's rules.
