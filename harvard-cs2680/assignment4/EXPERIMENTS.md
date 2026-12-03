# Assignment 4 experiments

One change at a time against the starting run, each with its hypothesis written down *before* the measurement
(the engine variants' headers in `engine_variants/`, the agent knobs below). The tables are filled from
`runs/<name>/summary.md`, which `measure/run_experiment.sh` writes; a row without numbers has not been run yet.

## Method

1. **Starting run.** Basic engine flags (`00-basic.txt`), the A3 agent adapted to A4 (`starter_code/src`), all 25
   tasks. `/metrics` is scraped every 10 s (`measure/scrape_metrics.py`) and the agent traces give per-request
   prompt, cached and generated tokens (`measure/trace_stats.py`).
2. **Find the bottleneck** from the starting run, before changing anything: is the GPU busy (running requests,
   token usage), and is its time going to prefill (prompt-token rate, cache hit rate) or decode (generation rate,
   requests running)? Is there a queue? How much of the end-to-end time is model time versus tool time inside the
   sandboxes?
3. **Benchmark first, then the agent.** `measure/ab_engine.sh` runs `sglang.bench_serving` with the agent-like
   generated-shared-prefix workload (long shared prefixes, short outputs) for each engine variant; only variants
   that win there get an end-to-end agent run, because the run is 4 hours of GPU time.
4. **Keep what wins end to end.** `starter_code/engine/flags.txt` changes only when a variant beats the basic setup
   on the 25-task run (tasks solved not lower, end-to-end time lower), not on the benchmark alone.

## Engine variants (`engine_variants/`)

| variant | hypothesis (short) | bench: output tok/s | bench: TTFT p50 | agent run: solved / 25 | end-to-end | kept |
|---|---|---|---|---|---|---|
| 00-basic | starting point | | | | | yes |
| 10-lpm | cache-aware admission helps when requests queue | | | | | |
| 20-fp8kv | 2x resident prefixes, fewer re-prefills | | | | | |
| 30-mtp | decode-bound: 3-4 drafted tokens per step | | | | | |
| 40-chunk16k | faster cold prefills | | | | | |

## Agent-side knobs (`starter_code/src/config.py`, set per run with `CS2680_MADS_<NAME>`)

| knob | default | alternative | hypothesis | solved | end-to-end | kept |
|---|---|---|---|---|---|---|
| `WORKERS` | 25 (all tasks at once) | 12 | at 25 the working set exceeds the KV cache and every agent's prefix is evicted between its turns; fewer concurrent agents finish sooner each | | | |
| `MAX_INFLIGHT` | 0 (no gate) | 12 | a gate on concurrent requests keeps the running batch within the cache without idling the sandboxes' tool time | | | |
| `THINKING` | server default | `off` | reasoning tokens are decode time; for tool-driven edits they rarely change the outcome | | | |
| `COMPACT_AT` | 64k tokens | 100k | a smaller per-agent context keeps more agents resident; a larger one re-reads less | | | |
| `PLAN` | `standard:110:45,standard:45:20,standard:30:15` | one 160-turn attempt | the feedback attempts solve tasks the first attempt missed, at the price of tokens | | | |

## Notes

- The model may not change in A4 (NVFP4 weights as given); KV-cache dtype and speculative decoding with the model's
  own MTP head are engine settings and allowed.
- Everything that could make a run unreproducible is written next to it: `settings.txt` (engine variant, all
  `CS2680_MADS_*`), the scraped metrics, the agent summary, and `run_all_results.md`.
