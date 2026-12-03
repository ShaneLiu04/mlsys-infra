#!/usr/bin/env python3
"""What the agent asked of the server in one run, from its traces (madsServe_logs/<k>/run.jsonl).

    python3 measure/trace_stats.py starter_code/madsServe_logs -o runs/<run>/workload.json

Per model request it reconstructs the task, the time it was answered, prompt / completion tokens and the time
the agent spent between requests (tools: tests, builds, greps), then summarizes:
- request count, prompt and completion token distributions (p50/p90/p99), total tokens;
- the prefix structure: how much of each prompt the previous request of the same task already sent
  (the share a prefix cache can reuse), and the per-task context length at the end;
- concurrency: tasks in a model call vs in tools, over time (from the trace timestamps, 1 s resolution);
- the turn loop: model time vs tool time per turn;
- suggested sglang.bench_serving settings that mimic this workload (generated-shared-prefix dataset).
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import statistics
import sys


def _ts(s: str) -> float:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, int(round(p / 100 * (len(xs) - 1)))))
    return xs[i]


def load_requests(log_dir: str) -> list[dict]:
    """One dict per api_request: task, t_end, t_start (end of the agent's previous step), tokens, model."""
    reqs = []
    for path in sorted(glob.glob(os.path.join(log_dir, "*", "run.jsonl"))):
        task = os.path.basename(os.path.dirname(path))
        last_t = None
        prev_prompt = 0
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                t = _ts(ev["timestamp"])
                kind = ev.get("event")
                if kind == "run_start":
                    last_t = t
                elif kind == "api_request":
                    p = ev.get("prompt_tokens") or 0
                    reqs.append({"task": task, "t_start": last_t if last_t is not None else t, "t_end": t,
                                 "prompt": p, "completion": ev.get("completion_tokens") or 0,
                                 "reused": min(prev_prompt, p), "model": ev.get("model_id")})
                    prev_prompt = p + (ev.get("completion_tokens") or 0)
                    last_t = t
                elif kind in ("tool_result", "run_end"):
                    last_t = t
    return reqs


def concurrency(reqs: list[dict], step: float = 10.0) -> list[dict]:
    if not reqs:
        return []
    t0 = min(r["t_start"] for r in reqs)
    t1 = max(r["t_end"] for r in reqs)
    by_task: dict[str, list[dict]] = {}
    for r in reqs:
        by_task.setdefault(r["task"], []).append(r)
    spans = {k: (min(r["t_start"] for r in v), max(r["t_end"] for r in v)) for k, v in by_task.items()}
    out = []
    t = t0
    while t <= t1:
        in_model = sum(1 for r in reqs if r["t_start"] <= t < r["t_end"])
        live = sum(1 for a, b in spans.values() if a <= t <= b)
        out.append({"t": round(t - t0, 1), "in_model": in_model, "in_tools": max(0, live - in_model), "live": live})
        t += step
    return out


def summarize(reqs: list[dict]) -> dict:
    prompts = [r["prompt"] for r in reqs]
    comps = [r["completion"] for r in reqs]
    model_s = [r["t_end"] - r["t_start"] for r in reqs]
    by_task: dict[str, list[dict]] = {}
    for r in reqs:
        by_task.setdefault(r["task"], []).append(r)
    tool_s = []  # per turn: from a response to the next request of the same task (the agent running tools)
    for rs in by_task.values():
        rs.sort(key=lambda r: r["t_end"])
        tool_s += [b["t_start"] - a["t_end"] for a, b in zip(rs, rs[1:])]
    total_prompt = sum(prompts) or 1
    conc = concurrency(reqs)
    final_ctx = [rs[-1]["prompt"] for rs in by_task.values()]
    turns = [len(rs) for rs in by_task.values()]
    s = {
        "requests": len(reqs), "tasks": len(by_task),
        "span_s": round(max(r["t_end"] for r in reqs) - min(r["t_start"] for r in reqs), 1) if reqs else 0,
        "prompt_tokens": {"total": sum(prompts), "p50": pct(prompts, 50), "p90": pct(prompts, 90), "p99": pct(prompts, 99)},
        "completion_tokens": {"total": sum(comps), "p50": pct(comps, 50), "p90": pct(comps, 90), "p99": pct(comps, 99),
                              "mean": round(statistics.mean(comps), 1) if comps else None},
        "prefix_reuse_share": round(sum(r["reused"] for r in reqs) / total_prompt, 4),
        "new_tokens_per_request": {"p50": pct([r["prompt"] - r["reused"] for r in reqs], 50),
                                   "p90": pct([r["prompt"] - r["reused"] for r in reqs], 90)},
        "request_span_s": {"p50": pct(model_s, 50), "p90": pct(model_s, 90)},
        "turns_per_task": {"p50": pct(turns, 50), "max": max(turns) if turns else None},
        "final_context_tokens": {"p50": pct(final_ctx, 50), "max": max(final_ctx) if final_ctx else None},
        "peak_in_model": max((c["in_model"] for c in conc), default=0),
        "mean_in_model": round(statistics.mean(c["in_model"] for c in conc), 2) if conc else 0,
        "mean_in_tools": round(statistics.mean(c["in_tools"] for c in conc), 2) if conc else 0,
        "tool_s_per_turn": {"p50": pct(tool_s, 50), "p90": pct(tool_s, 90),
                            "total": round(sum(tool_s), 1)},
        "model_s_total": round(sum(model_s), 1),
    }
    p50_ctx = s["prompt_tokens"]["p50"] or 0
    new = s["new_tokens_per_request"]["p50"] or 0
    s["bench_serving"] = {
        "dataset-name": "generated-shared-prefix",
        "gsp-num-groups": len(by_task) or 25,                     # one group per task: its conversation prefix
        "gsp-prompts-per-group": max(1, (s["turns_per_task"]["p50"] or 1)),
        "gsp-system-prompt-len": max(0, p50_ctx - new),           # the cached part of a typical request
        "gsp-question-len": max(1, new),                          # what each turn appends
        "gsp-output-len": int(s["completion_tokens"]["mean"] or 256),
        "max-concurrency": max(1, int(round(s["mean_in_model"])) or 1),
    }
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("log_dir")
    ap.add_argument("-o", "--output")
    ap.add_argument("--timeline", help="also write the concurrency timeline (JSONL)")
    args = ap.parse_args(argv)
    reqs = load_requests(args.log_dir)
    if not reqs:
        print(f"no api_request events under {args.log_dir}", file=sys.stderr)
        return 1
    s = summarize(reqs)
    text = json.dumps(s, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    if args.timeline:
        with open(args.timeline, "w", encoding="utf-8") as fh:
            for c in concurrency(reqs):
                fh.write(json.dumps(c) + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
