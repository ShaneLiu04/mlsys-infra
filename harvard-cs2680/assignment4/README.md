# Assignment 4: madsServe

The agent now talks to our own server: one 32 GB GPU serving `nvidia/Qwen3.6-35B-A3B-NVFP4` with SGLang, 25 tasks
open at once, scored on tasks solved and the run's end-to-end time (4 h limit from the start). The work splits
into the agent (what it asks the server for), the engine (how the server answers) and measurement (finding out
which of the two is the bottleneck).

| folder | what |
|---|---|
| `starter_code/src/` | the A3 agent with A4 settings: 25 workers, clock from the run's start, no dollar budget, a three-attempt plan on the one served model, 64k-token compaction (`config.py`) |
| `starter_code/engine/` | the submitted engine: `flags.txt` stays the course's basic setup until a variant wins end to end |
| `engine_variants/` | one-change flag files, each with its hypothesis, metrics to watch and prediction |
| `measure/` | `/metrics` scraper, trace statistics, run plots and summaries, the agent-like benchmark and the A/B driver |
| `EXPERIMENTS.md` | method, and the tables the runs fill in |

```bash
# GPU box: ENGINE_DIR=assignment4/starter_code/engine bash infra/gpu/serve.sh     (../infra/README.md)
# Docker host, from assignment4/, tunnel up and A3_API_UPSTREAM / CS2680_* exported:
ENGINE_VARIANT=00-basic bash measure/run_experiment.sh basic                       # agent on 25 tasks + metrics
LAUNCH=plain MODEL_PATH=<weights> bash measure/ab_engine.sh engine_variants/*.txt   # bench_serving per variant
bash measure/run_experiment.sh nothink CS2680_MADS_THINKING=off                    # one agent knob
python measure/summarize_run.py runs/*                                             # one table row per run
```

## What the agent does for the server

- **Prefix-cache friendliness.** The conversation is append-only until it passes `COMPACT_AT`; compaction elides
  old tool output in one sweep. Every turn therefore resends a prompt whose prefix the server's radix cache holds,
  and only the new tool result is prefilled.
- **Same conversation across attempts.** A failed grade continues the conversation instead of restarting it, so
  attempt 2 starts with its whole prefix cached.
- **Load shaping knobs.** `MAX_INFLIGHT` gates concurrent requests over all tasks (a semaphore around the model
  call), `WORKERS` bounds live tasks, `THINKING` turns reasoning off through `chat_template_kwargs`. Each is
  measured, not assumed (`EXPERIMENTS.md`).
- **Robust client.** Retries with backoff on 429/5xx and connection errors, no per-request SDK retries stacked on
  top (`max_retries=0`), a 600 s HTTP timeout for long prefills under load.

## Measurement (`measure/`)

- `scrape_metrics.py <origin>`: Prometheus text from `/metrics` every 10 s into JSONL (running and queued requests,
  KV token usage, cache hit rate, prompt / cached / generated token counters).
- `trace_stats.py`: from the agent traces, per-request prompt/cached/generated tokens and the concurrency over time;
  also summarises a `bench_serving` result file.
- `plot_run.py`: four panels: requests running/queued, KV usage, hit rate, token rates.
- `bench_agentlike.sh`: `sglang.bench_serving` with `generated-shared-prefix` (agent-like: long shared prefixes,
  short answers) and a no-prefix control; `ab_engine.sh` runs it per engine variant; `compare_bench.py` tabulates.
- `python -m pytest -q measure/tests`: 4 tests of the parsers and statistics.

## Tests

```bash
cd starter_code && python -m pytest -q tests      # 16 offline agent tests (+2 POSIX sandbox tests)
```
