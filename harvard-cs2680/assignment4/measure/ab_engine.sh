#!/bin/bash
# One engine variant at a time: start the server with its flags, wait until ready, smoke-test it, scrape
# /metrics during the agent-like benchmark, stop it. Results go to runs/bench/<variant>/.
#
#   bash measure/ab_engine.sh engine_variants/00-basic.txt engine_variants/10-lpm.txt ...
#
# How the server is started (LAUNCH):
#   course cluster (default): a4-serve --flags-file <file>   (inside a job, after setup.sh; adds model/key/port)
#   anywhere else:            LAUNCH=plain MODEL_PATH=<weights> python3 -m sglang.launch_server ... <flags>
# Env: PORT (30000), KEY_FILE (~/a4/serve.key), MODEL (served name), TOKENIZER (for the bench), WORKLOAD
# (workload.json from trace_stats.py, optional), READY_TIMEOUT_S (2700).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-30000}"
KEY_FILE="${KEY_FILE:-$HOME/a4/serve.key}"
MODEL="${MODEL:-qwen3.6-35b-a3b-fp4}"
LAUNCH="${LAUNCH:-a4-serve}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-2700}"
export OPENAI_API_KEY="$(cat "$KEY_FILE")" MODEL
URL="http://127.0.0.1:$PORT"

flags_of() { sed 's/#.*//' "$1" | tr '\n' ' '; }

for VARIANT in "$@"; do
  NAME="$(basename "$VARIANT" .txt)"
  OUT="${RUNS_DIR:-runs/bench}/$NAME"
  mkdir -p "$OUT"
  cp "$VARIANT" "$OUT/flags.txt"
  echo "== $NAME: starting server" >&2
  if [[ "$LAUNCH" == "a4-serve" ]]; then
    A4_PORT="$PORT" A4_KEY_FILE="$KEY_FILE" a4-serve --flags-file "$VARIANT" > "$OUT/server.log" 2>&1 &
  else
    # shellcheck disable=SC2046
    python3 -m sglang.launch_server --model-path "${MODEL_PATH:?MODEL_PATH}" --served-model-name "$MODEL" \
      --host 127.0.0.1 --port "$PORT" --api-key "$OPENAI_API_KEY" $(flags_of "$VARIANT") > "$OUT/server.log" 2>&1 &
  fi
  PID=$!
  t0=$(date +%s)
  until curl -sf "$URL/health" >/dev/null 2>&1; do
    if ! kill -0 "$PID" 2>/dev/null; then echo "== $NAME: server exited; see $OUT/server.log" >&2; continue 2; fi
    if (( $(date +%s) - t0 > READY_TIMEOUT_S )); then echo "== $NAME: not ready in time" >&2; kill "$PID"; continue 2; fi
    sleep 10
  done
  echo "$(( $(date +%s) - t0 ))" > "$OUT/ready_s"
  python3 "$HERE/scrape_metrics.py" "$URL" -o "$OUT/metrics.jsonl" --interval 5 &
  SCRAPER=$!
  bash "$HERE/bench_agentlike.sh" "$URL" "$OUT" "${WORKLOAD:-}" || echo "== $NAME: bench failed" >&2
  kill "$SCRAPER" 2>/dev/null || true
  kill "$PID"; wait "$PID" 2>/dev/null || true
  echo "== $NAME: done -> $OUT" >&2
done
python3 "$HERE/compare_bench.py" "${RUNS_DIR:-runs/bench}"
