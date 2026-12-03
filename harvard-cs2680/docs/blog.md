# From a while-loop to a full stack: building coding agents in CS2680 (Assignments 2-5)

Four assignments, one agent that grew: a minimal loop that fixes one SWE-bench Pro issue (A2), a parallel,
budget-aware orchestrator on a paid API (A3), the same agent against a GPU we serve ourselves (A4), and finally a
harness general enough for Terminal-Bench 2.0 as well (A5). This post is about the techniques that mattered, the
order in which they mattered, and the mistakes on the way.

## 1. The loop is easy; trusting it is not (A2)

The handout's loop is twenty lines: ask the model, run the tool calls, append results, repeat. Everything beyond
that came from asking "how does this end badly?":

- **The model finishes too early.** `done` is a claim, not a fact. The harness re-runs the reproduction checks the
  model registered and refuses `done` on an unchanged repository. This one rule is the backbone of everything later:
  by A3 it also compiles the changed packages and checks that every interface name exists.
- **Tool calls without results.** An OpenAI-style conversation in which a tool call has no result message is
  rejected by the server. Every call gets exactly one result, even malformed ones and those issued after `done`.
- **The context grows.** Trimming a little every turn destroys the server's prefix cache: every request becomes a
  cold prefill. The conversation is append-only until a threshold, then compacted in one sweep.
- **Syntax errors found three turns late.** Each edit of a Python file is parsed on the spot, and the error comes
  back as the edit's result.

Making my own four tasks (`assignment2/mytest/`) from commits of my own repositories was the most instructive part.
A task is only valid if the gold patch resolves it and the empty patch does not, and getting there taught me what
a grader actually sees. One commit I picked imported a module that did not exist at that commit (replaced). A test
collection error at the base commit failed every test until pytest ran with `--continue-on-collection-errors`.
And `git archive` on Windows wrote CRLF files that made every patch fail to apply.

## 2. Parallelism and money (A3)

Five live tasks, three model tiers (expert costs 25x the standard tier per input token), 4 hours, and an
`evaluate()` that grades without closing the task. The design that came out:

- **Workers, not batches.** Five threads, each takes a task, works it to the end and takes the next. A slow task
  never holds up the queue.
- **An attempt plan that keeps the conversation.** Standard tier first; a failed grade goes back into the same
  conversation ("12 of 40 tests failed; when all fail it is usually a compile error…"), then an expert attempt
  continues from where the standard one stopped. Restarting from scratch would throw away the exploration *and*
  the cached prefix.
- **Never evaluate the last patch.** `done()` grades it anyway, so evaluating it first pays twice.
- **Budgets as hard stops**: a dollar meter with cached-input pricing, a cap for expert spending below the total, a
  run deadline with a safety margin, a minimum time for any further attempt.
- **Repository memory**: build and test commands that worked in one task are given to later tasks of the same
  repository, so the right test invocation is discovered once per repository rather than once per task.

The biggest single lesson was about the `interface` field. Hidden tests use the interface's names; if one is
missing, the test *file* fails to import or compile, and every test in it fails, including ones the patch would
have passed. A check that these names exist before accepting `done` is cheap and catches this. Writing its parser
taught humility: entries come inline (`- Path: x - Name: y`), as blocks, as `Type: file` entries whose "name" is the
file itself (my first parser read `.go` and `.ts` as identifiers), and in principle with `Name:` before `Path:`.
The check therefore rejects only once: a wrong parser must not trap the model.

## 3. Serving it ourselves (A4)

With our own GPU, the score is tasks solved and end-to-end time, and the question becomes where the time goes. The
work was mostly measurement:

- a `/metrics` scraper (running and queued requests, KV usage, cache hit rate, prompt/cached/generated counters),
  per-request token statistics from the agent traces, and a four-panel plot per run;
- an agent-like benchmark (`bench_serving` with generated shared prefixes: long shared prompts, short outputs) to
  screen engine variants before spending a 4-hour agent run on one;
- engine variants that each change one thing and carry their hypothesis and prediction in the file (FP8 KV cache to
  double the resident prefixes, MTP speculative decoding for decode-bound phases, LPM scheduling, larger prefill
  chunks);
- agent-side knobs measured the same way: live workers, a global gate on in-flight requests, thinking on/off, the
  compaction threshold.

The agent's own contribution to serving efficiency is its prompt discipline: append-only conversations and
continuing the same conversation across attempts keep the radix cache hit rate high. With 25 agents on one card the
real risk is that their working sets together exceed the KV cache, at which point every turn re-prefills; that is
the hypothesis the FP8-KV and the worker/gate experiments test. (Numbers: `assignment4/EXPERIMENTS.md`.)

## 4. One harness, two benchmarks (A5)

Terminal-Bench tasks are not repository fixes: "set up a server on port 8080", "train a model to 90 %", "recover the
data from this disk image". The dispatcher hands over only an instruction. The generalization kept the loop and
changed what is *around* it, per task kind, decided from the instruction itself:

- a SWE-bench Pro task arrives as `<pr_description>` text; parsing it back into problem / requirements / interface
  lets the A3 prompts and done-guard apply unchanged;
- a terminal task gets its own prompt (enumerate requirements, explore the environment, verify as a test would),
  background-job discipline (`nohup cmd > log 2>&1 < /dev/null &`, then poll: one call is capped at 900 s and a
  service must outlive the agent), no "repository must change" rule, and no cleanup: the container's final state
  *is* the answer;
- with no `evaluate()`, the first `done` gets one verification checklist instead of a second attempt;
- time comes from `time_limit_s` with a cap, because a task never opened scores zero and throughput over 6 hours
  beats the last percent on one task.

Keeping the harness identical across A3-A5 (`tools/sync_harness.py --check`) and putting all per-assignment behavior
in `config.py`, the orchestrator and the prompts was worth it: every fix to the loop landed in all three.

## Mistakes worth sharing

- **Line endings.** `git archive` with `core.autocrlf=true` produced CRLF sources; patches made on LF did not apply.
  Every git helper now passes `-c core.autocrlf=false`.
- **Stale bytecode.** `py_compile` for the syntax check wrote `.pyc` files: into the patch, and worse, an edit that
  kept a file's size within the same second left a stale `.pyc` that Python trusted. The check now compiles in memory
  and the environment sets `PYTHONDONTWRITEBYTECODE=1`.
- **A fake that lied.** My fake dispatcher removed a task from the live set before grading it, so `done()` crashed
  only in tests, hiding the real ordering question. Fakes must enforce the real rules (live limit, refusals,
  shutdown) or they test nothing.
- **Shell details.** `GROUPS` is a read-only bash variable (a benchmark script silently ignored it); some images
  have a `python3` that exits with an error message, so the harness picks a working interpreter first; commands with
  bash syntax broke under `sh` until the harness probed for bash once per sandbox.
- **Timing tests.** A concurrency test that relied on a 50 ms overlap passed repeatedly and then failed on a busy
  machine; it now holds the slot until the second request arrives.

## Results

The offline test suites (65 agent and harness tests across A2-A5, plus the A1 UI tests and the measurement tests)
pass. The real runs need a Linux Docker host and a GPU server (`infra/README.md`); their numbers go here and into
`assignment4/EXPERIMENTS.md` when they are done:

| run | tasks solved | end-to-end time |
|---|---|---|
| A2, 25 tasks | | |
| A3, leaderboard set | | |
| A4, basic engine | | |
| A4, best variant | | |
| A5, Terminal-Bench 2.0 | | |
| A5, A4 tasks | | |
