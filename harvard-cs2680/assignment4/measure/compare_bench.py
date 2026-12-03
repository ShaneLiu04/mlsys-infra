#!/usr/bin/env python3
"""Table of sglang.bench_serving results over engine variants (runs/bench/<variant>/{agentlike,noprefix}.jsonl).

    python3 measure/compare_bench.py runs/bench [--md out.md]

One row per variant and dataset: request throughput, output tokens/s, median / p99 TTFT, median ITL and
median end-to-end latency, plus the change of output throughput against the first variant (the baseline).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

COLS = [("request_throughput", "req/s", 3), ("output_throughput", "out tok/s", 1), ("median_ttft_ms", "TTFT p50 ms", 0),
        ("p99_ttft_ms", "TTFT p99 ms", 0), ("median_itl_ms", "ITL p50 ms", 1), ("median_e2e_latency_ms", "E2E p50 ms", 0)]


def last_json(path: str) -> dict | None:
    if not os.path.isfile(path):
        return None
    rec = None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("{"):
                rec = json.loads(line)
    return rec


def table(root: str) -> str:
    variants = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    head = "| variant | dataset | " + " | ".join(c[1] for c in COLS) + " | out tok/s vs first |"
    lines = [head, "|" + "---|" * (len(COLS) + 3)]
    base: dict[str, float] = {}
    for v in variants:
        for ds in ("agentlike", "noprefix"):
            r = last_json(os.path.join(root, v, f"{ds}.jsonl"))
            if not r:
                continue
            cells = [f"{r.get(k, float('nan')):.{p}f}" if isinstance(r.get(k), (int, float)) else "-" for k, _, p in COLS]
            out = r.get("output_throughput")
            base.setdefault(ds, out)
            delta = f"{(out / base[ds] - 1) * 100:+.1f}%" if out and base.get(ds) else "-"
            lines.append(f"| {v} | {ds} | " + " | ".join(cells) + f" | {delta} |")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root")
    ap.add_argument("--md")
    args = ap.parse_args(argv)
    t = table(args.root)
    print(t)
    if args.md:
        with open(args.md, "w", encoding="utf-8") as fh:
            fh.write(t + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
