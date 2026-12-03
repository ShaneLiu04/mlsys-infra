#!/usr/bin/env python3
"""One row per run folder (runs/<name>/ from run_experiment.sh): the two scored numbers and the serving
numbers that explain them.

    python3 measure/summarize_run.py runs/basic runs/lpm ...   ->  a markdown table on stdout

Columns: tasks solved; end-to-end time (first trace event to the last task done); model requests; prompt
tokens sent vs actually computed (prompt minus cached, from the server's counters: the prefill work);
cache hit rate; mean KV usage; mean running / queued requests; generation throughput; share of task-time
spent waiting on the model vs running tools (from the traces).
"""

from __future__ import annotations

import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_run import SERIES, load_metrics, pick  # noqa: E402
from trace_stats import _ts, load_requests, summarize  # noqa: E402


def counter_delta(rows, key):
    vals = [(r["t"], pick(r["m"], SERIES[key])) for r in rows]
    vals = [(t, v) for t, v in vals if v is not None]
    if len(vals) < 2:
        return None
    total = 0.0
    for (_, a), (_, b) in zip(vals, vals[1:]):
        total += b - a if b >= a else b  # a reset (restart) starts the counter from 0
    return total


def gauge_mean(rows, key):
    vals = [pick(r["m"], SERIES[key]) for r in rows]
    vals = [v for v in vals if v is not None]
    return statistics.mean(vals) if vals else None


def e2e_seconds(log_dir):
    first, last = None, None
    for k in os.listdir(log_dir):
        p = os.path.join(log_dir, k, "run.jsonl")
        if not os.path.isfile(p):
            continue
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                ev = json.loads(line)
                t = _ts(ev["timestamp"])
                first = t if first is None else min(first, t)
                if ev.get("event") == "run_end":
                    last = t if last is None else max(last, t)
    return (last - first) if first is not None and last is not None else None


def row(run_dir):
    name = os.path.basename(os.path.normpath(run_dir))
    solved = "-"
    res = os.path.join(run_dir, "run_all_results.md")
    if os.path.isfile(res):
        m = re.search(r"(\d+)/(\d+) passed", open(res, encoding="utf-8").read())
        solved = f"{m.group(1)}/{m.group(2)}" if m else "-"
    logs = os.path.join(run_dir, "madsServe_logs")
    reqs = load_requests(logs) if os.path.isdir(logs) else []
    s = summarize(reqs) if reqs else {}
    e2e = e2e_seconds(logs) if os.path.isdir(logs) else None
    mp = os.path.join(run_dir, "metrics.jsonl")
    rows = load_metrics(mp) if os.path.isfile(mp) else []
    prompt = counter_delta(rows, "prompt_tokens")
    cached = counter_delta(rows, "cached_tokens")
    gen = counter_delta(rows, "gen_tokens")
    span = (rows[-1]["t"] - rows[0]["t"]) if len(rows) > 1 else None
    f = lambda x, p=0: "-" if x is None else f"{x:,.{p}f}"  # noqa: E731
    model_share = None
    if s:
        tot = s["model_s_total"] + s["tool_s_per_turn"]["total"]
        model_share = s["model_s_total"] / tot if tot else None
    return [name, solved, f(e2e / 60 if e2e else None, 1), f(s.get("requests")),
            f(prompt / 1e6 if prompt else None, 2), f((prompt - cached) / 1e6 if prompt and cached is not None else None, 2),
            f(gauge_mean(rows, "cache_hit_rate"), 2), f(gauge_mean(rows, "token_usage"), 2),
            f(gauge_mean(rows, "running"), 1), f(gauge_mean(rows, "queued"), 1),
            f(gen / span if gen and span else None, 0), f(model_share, 2)]


HEAD = ["run", "solved", "e2e min", "requests", "prompt Mtok", "computed Mtok", "hit rate", "KV usage",
        "running", "queued", "gen tok/s", "model share"]


def main(argv=None) -> int:
    dirs = (argv if argv is not None else sys.argv[1:])
    if not dirs:
        print(__doc__)
        return 2
    print("| " + " | ".join(HEAD) + " |")
    print("|" + "---|" * len(HEAD))
    for d in dirs:
        print("| " + " | ".join(row(d)) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
