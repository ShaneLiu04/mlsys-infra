#!/usr/bin/env python3
"""Read the serving engine's Prometheus /metrics every few seconds and keep every reading (Part 2).

    python3 measure/scrape_metrics.py http://127.0.0.1:30000 -o runs/<run>/metrics.jsonl [--interval 10]

Each line is {"t": unix seconds, "m": {"<name>{<labels>}": value, ...}} with every sglang:* / vllm:* series
(counters, gauges and histogram buckets alike), so later analysis can derive anything without a re-run.
/metrics needs no key. Stops on Ctrl-C or SIGTERM; a failed read is recorded as {"t", "error"} and retried.
Stdlib only, so it runs on the login node, a GPU node or the Docker host.
"""

from __future__ import annotations

import argparse
import json
import re
import signal
import sys
import time
import urllib.request

_LINE = re.compile(r"^([a-zA-Z_:][\w:]*)(\{[^}]*\})?\s+(\S+)(?:\s+\d+)?$")
PREFIXES = ("sglang:", "vllm:")


def parse_prometheus(text: str, prefixes=PREFIXES) -> dict[str, float]:
    out = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line.strip())
        if not m or not m.group(1).startswith(prefixes):
            continue
        try:
            value = float(m.group(3))
        except ValueError:
            continue
        labels = m.group(2) or ""
        if labels:  # drop labels that only repeat the model name: they make every key long and equal
            labels = re.sub(r'(?:model_name|engine_type|tp_rank|pp_rank|dp_rank)="[^"]*",?', "", labels)
            labels = labels.replace(",}", "}").replace("{}", "")
        out[m.group(1) + labels] = value
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("url", help="server origin, e.g. http://127.0.0.1:30000")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--interval", type=float, default=10.0)
    args = ap.parse_args(argv)
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    url = args.url.rstrip("/") + "/metrics"
    n = 0
    with open(args.output, "a", buffering=1, encoding="utf-8") as fh:
        try:
            while not stop:
                t = time.time()
                try:
                    with urllib.request.urlopen(url, timeout=max(5, args.interval)) as r:
                        rec = {"t": round(t, 3), "m": parse_prometheus(r.read().decode("utf-8", "replace"))}
                except Exception as exc:  # noqa: BLE001 - the server may be restarting; keep going
                    rec = {"t": round(t, 3), "error": f"{type(exc).__name__}: {exc}"}
                fh.write(json.dumps(rec) + "\n")
                n += 1
                time.sleep(max(0.0, args.interval - (time.time() - t)))
        except KeyboardInterrupt:
            pass
    print(f"{n} readings written to {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
