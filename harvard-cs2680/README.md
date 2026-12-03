# Harvard CS2680 — Modern AI Systems: the five projects

> MLSys-Infra 的 Agent Systems 分线。主线仍是 CS149 / CS229S / 15-849 的 18 个模块；这里单列 CS2680 的五个项目，
> 不计入主线的实验、报告和 claims。课程讲义与 starter archive 不随本仓库分发，入口见
> [UPSTREAM.md](../UPSTREAM.md)。

Self-study implementations of the course's five assignments. The course handouts and starter archives are not
mirrored here; get them from the course site (<https://cs2680.com/>) and the official assignments repository.
One coding agent grows through them: a UI that watches an
agent (A1), the agent's loop (A2), a parallel, budget-aware orchestrator (A3), the same agent on a self-served
model (A4), and a harness for Terminal-Bench 2.0 as well as SWE-bench Pro (A5).

| | project | what is here | offline tests |
|---|---|---|---|
| [A1](assignment1/README.md) | Mads-Lens: a web UI for a headless coding agent | stdlib server, live SSE trajectory, tool results, subagent tree, resume, diff; claude / replay / mock backends | 10 |
| [A2](assignment2/README.md) | madsLoop: a minimal harness for one SWE-bench Pro task | loop with verified `done`, tools, prefix-cache-friendly context; 4 own tasks from my repositories (`mytest/`) | 17 |
| [A3](assignment3/README.md) | madsOpt: 5 live tasks, 3 price tiers, 4 h, $10 | workers, attempt plan with feedback and tier escalation, budgets, repository memory, build/interface done-guard | 16 (+2 POSIX) |
| [A4](assignment4/README.md) | madsServe: our own GPU, 25 tasks at once | agent tuned for serving, engine variants with hypotheses, `/metrics` measurement and benchmarks ([experiments](assignment4/EXPERIMENTS.md)) | 16 (+2) and 4 |
| [A5](assignment5/README.md) | madsStack: Terminal-Bench 2.0 + SWE-bench Pro | one harness, two task modes, time-limit handling, one-shot verification | 16 (+3 POSIX) |

- `docs/blog.md`: the write-up the course asks for (techniques, lessons and mistakes over A2-A5).
- `infra/`: how to run everything for real: GPU serving with an idle auto-shutdown, a Docker host, the tunnel.
- `tools/sync_harness.py`: A3's `src/harness/` is the canonical per-task loop; A4 and A5 carry identical copies
  (each assignment's submission zips its own `src/`). `--check` fails if they drift.
- `VERIFICATION.md`: what has been verified and how, and what still needs the real runs.

Prerequisites: Python 3.11+, `pytest`, `openai`, and `git` on `PATH` (the root
[requirements.txt](../requirements.txt) installs the Python ones).

```bash
python tools/sync_harness.py --check
for a in assignment3 assignment4 assignment5; do (cd $a/starter_code && python -m pytest -q tests); done
(cd assignment2 && python -m pytest -q tests); (cd assignment1 && python -m pytest -q tests)
(cd assignment4/measure && python -m pytest -q tests)
```

On Windows PowerShell, run each suite from its own directory, or use the repository-level
`./scripts/run-all-tests.ps1 -Only cs2680`. The Windows run is 79 passed and 7 skipped; in WSL2 Ubuntu all
six suites pass with **86 passed, 0 skipped**, including the seven POSIX sandbox cases. The exact steps are in
[`infra/wsl/README.md`](infra/wsl/README.md). On a minimal Linux image, add a `python -> python3` shim: A3/A4's
repository-memory test invokes `python` inside the sandbox. The Docker and GPU runs are still pending
(`VERIFICATION.md`).

Source: imported from <https://gitee.com/liu-xingyan04/harvard-cs2680> at commit `0ea8a33` (2026-12-03).
Course handouts, assignment text and starter archives remain the copyright of their authors; they are linked from
[UPSTREAM.md](../UPSTREAM.md) rather than mirrored here. The starter files kept in this folder are the base the
self-study implementations and tests run on.
