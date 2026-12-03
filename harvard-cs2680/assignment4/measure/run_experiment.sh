#!/bin/bash
# One end-to-end measurement: the agent on the 25 tasks against the running server, /metrics read every 10 s,
# then the workload statistics and the run plot. Everything the write-up cites lands in runs/<name>/.
#
#   bash measure/run_experiment.sh <name> [KEY=VALUE ...]
#
# Run on the Docker host from assignment4/, with the tunnel up and A3_API_UPSTREAM / CS2680_API_KEY /
# CS2680_MODEL_* exported (starter_code/README.md). KEY=VALUE pairs set agent knobs for this run only, e.g.
#   bash measure/run_experiment.sh inflight12 CS2680_MADS_MAX_INFLIGHT=12
#   bash measure/run_experiment.sh nothink CS2680_MADS_THINKING=off
# (run_all.py passes every CS2680_* variable into the agent container). Record which engine variant the server
# runs in ENGINE_VARIANT; it is written next to the results.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NAME="${1:?usage: run_experiment.sh <name> [KEY=VALUE ...]}"; shift
for kv in "$@"; do export "${kv?}"; done
: "${A3_API_UPSTREAM:?export A3_API_UPSTREAM (the tunnelled server origin)}"
OUT="$HERE/../runs/$NAME"
[[ -e "$OUT" ]] && { echo "error: $OUT exists; pick a new name" >&2; exit 1; }
mkdir -p "$OUT"
{ echo "engine_variant=${ENGINE_VARIANT:-unrecorded}"; env | grep '^CS2680_MADS_' || true; date -u +%FT%TZ; } > "$OUT/settings.txt"

python3 "$HERE/scrape_metrics.py" "$A3_API_UPSTREAM" -o "$OUT/metrics.jsonl" --interval 10 &
SCRAPER=$!
trap 'kill $SCRAPER 2>/dev/null || true' EXIT
cd "$HERE/../starter_code"
t0=$(date +%s)
python3 evaluation_scripts/run_all.py 2>&1 | tee "$OUT/run_all.log" || true
echo "wall_s=$(( $(date +%s) - t0 ))" >> "$OUT/settings.txt"
kill $SCRAPER 2>/dev/null || true

cp -r madsServe_logs "$OUT/" 2>/dev/null || true
cp run_all_results.md results.json "$OUT/" 2>/dev/null || true
python3 "$HERE/trace_stats.py" "$OUT/madsServe_logs" -o "$OUT/workload.json" --timeline "$OUT/timeline.jsonl" >/dev/null
python3 "$HERE/plot_run.py" "$OUT/metrics.jsonl" --logs "$OUT/madsServe_logs" -o "$OUT/run.png" --title "$NAME"
python3 "$HERE/summarize_run.py" "$OUT" | tee "$OUT/summary.md"
