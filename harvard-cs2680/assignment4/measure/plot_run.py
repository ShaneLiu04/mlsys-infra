#!/usr/bin/env python3
"""Plot one run over its whole length: the server's /metrics readings and the agent's traces.

    python3 measure/plot_run.py runs/<run>/metrics.jsonl --logs starter_code/madsServe_logs -o runs/<run>/run.png

Panels (all against minutes since the run started):
1. requests running / queued on the server, and tasks in a model call vs running tools (from the traces);
2. KV cache usage (token_usage) and the prefix cache hit rate;
3. generation and prompt throughput (tokens/s, from the counters' rate);
4. tasks finished over time (from run_end events).
Works with SGLang's metric names and falls back to vLLM's.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trace_stats import _ts, concurrency, load_requests  # noqa: E402

SERIES = {  # what to plot -> candidate metric names (first present wins)
    "running": ["sglang:num_running_reqs", "vllm:num_requests_running"],
    "queued": ["sglang:num_queue_reqs", "vllm:num_requests_waiting"],
    "token_usage": ["sglang:token_usage", "vllm:gpu_cache_usage_perc", "vllm:kv_cache_usage_perc"],
    "cache_hit_rate": ["sglang:cache_hit_rate"],
    "gen_tokens": ["sglang:generation_tokens_total", "vllm:generation_tokens_total"],
    "prompt_tokens": ["sglang:prompt_tokens_total", "vllm:prompt_tokens_total"],
    "cached_tokens": ["sglang:cached_tokens_total", "vllm:prefix_cache_hits_total"],
}


def load_metrics(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if "m" in rec:
                rows.append(rec)
    return rows


def pick(m: dict, names: list[str]):
    for n in names:
        vals = [v for k, v in m.items() if k == n or k.startswith(n + "{")]
        if vals:
            return sum(vals)
    return None


def series(rows: list[dict], key: str):
    t, v = [], []
    for r in rows:
        x = pick(r["m"], SERIES[key])
        if x is not None:
            t.append(r["t"])
            v.append(x)
    return t, v


def rate(t, v):
    out_t, out_v = [], []
    for (t0, v0), (t1, v1) in zip(zip(t, v), zip(t[1:], v[1:])):
        if t1 > t0 and v1 >= v0:  # a counter reset (server restart) gives no point
            out_t.append(t1)
            out_v.append((v1 - v0) / (t1 - t0))
    return out_t, out_v


def run_ends(log_dir: str) -> list[float]:
    ends = []
    for k in os.listdir(log_dir):
        p = os.path.join(log_dir, k, "run.jsonl")
        if not os.path.isfile(p):
            continue
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if '"run_end"' in line:
                    ends.append(_ts(json.loads(line)["timestamp"]))
    return sorted(ends)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("metrics")
    ap.add_argument("--logs", help="the agent's trace folder (madsServe_logs)")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--title", default="")
    args = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = load_metrics(args.metrics)
    reqs = load_requests(args.logs) if args.logs else []
    t0 = min([r["t"] for r in rows] + [r["t_start"] for r in reqs]) if (rows or reqs) else 0
    mins = lambda ts: [(x - t0) / 60 for x in ts]  # noqa: E731

    fig, ax = plt.subplots(4, 1, figsize=(12, 13), sharex=True)
    for key, style in (("running", "-"), ("queued", "--")):
        t, v = series(rows, key)
        if t:
            ax[0].plot(mins(t), v, style, label=f"server {key}")
    if reqs:
        conc = concurrency(reqs)
        base = min(r["t_start"] for r in reqs)
        ct = [base + c["t"] for c in conc]
        ax[0].plot(mins(ct), [c["in_model"] for c in conc], label="tasks in a model call")
        ax[0].plot(mins(ct), [c["in_tools"] for c in conc], label="tasks running tools")
    ax[0].set_ylabel("count")
    ax[0].legend(loc="upper right")

    for key in ("token_usage", "cache_hit_rate"):
        t, v = series(rows, key)
        if t:
            ax[1].plot(mins(t), v, label=key)
    ax[1].set_ylabel("fraction")
    ax[1].set_ylim(0, 1.05)
    ax[1].legend(loc="upper right")

    for key in ("gen_tokens", "prompt_tokens", "cached_tokens"):
        t, v = rate(*series(rows, key))
        if t:
            ax[2].plot(mins(t), v, label=f"{key} / s")
    ax[2].set_ylabel("tokens / s")
    ax[2].legend(loc="upper right")

    if args.logs:
        ends = run_ends(args.logs)
        ax[3].step(mins(ends), range(1, len(ends) + 1), where="post")
    ax[3].set_ylabel("tasks finished")
    ax[3].set_xlabel("minutes since the run started")
    if args.title:
        fig.suptitle(args.title)
    fig.tight_layout()
    fig.savefig(args.output, dpi=110)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
