#!/usr/bin/env bash
# Power the GPU box off once it has been idle for IDLE_MIN minutes: no running or queued requests on the server
# and GPU utilisation under IDLE_GPU_PCT, at every check. Logs are copied to the persistent disk first.
#
#   bash infra/gpu/idle_guard.sh [port]     (serve.sh starts it)
#
# A run that only pauses (between A/B variants, while the Docker host rebuilds images) keeps the box alive by
# touching $KEEP_FILE; the guard ignores a KEEP_FILE older than KEEP_MAX_MIN, so a forgotten one cannot pin it.
set -uo pipefail

PORT="${1:-30000}"
IDLE_MIN="${IDLE_MIN:-20}"
IDLE_GPU_PCT="${IDLE_GPU_PCT:-5}"
CHECK_S="${CHECK_S:-60}"
KEEP_FILE="${KEEP_FILE:-/root/KEEP_ALIVE}"
KEEP_MAX_MIN="${KEEP_MAX_MIN:-60}"
ARCHIVE="${ARCHIVE:-/root/autodl-tmp/serve/archive}"

busy_requests() {
  # SGLang: sglang:num_running_reqs / num_queue_reqs; vLLM: vllm:num_requests_running / waiting
  curl -sf "http://127.0.0.1:$PORT/metrics" 2>/dev/null | awk '
    /^(sglang:num_running_reqs|sglang:num_queue_reqs|vllm:num_requests_running|vllm:num_requests_waiting)/ {s += $NF}
    END {print (s > 0) ? 1 : 0}'
}

gpu_busy() {
  nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null |
    awk -v t="$IDLE_GPU_PCT" '$1 >= t {b = 1} END {print b + 0}'
}

idle=0
while true; do
  keep=0
  if [ -f "$KEEP_FILE" ] && [ -n "$(find "$KEEP_FILE" -mmin -"$KEEP_MAX_MIN" 2>/dev/null)" ]; then keep=1; fi
  if [ "$(busy_requests)" = 1 ] || [ "$(gpu_busy)" = 1 ] || [ "$keep" = 1 ]; then
    idle=0
  else
    idle=$((idle + CHECK_S))
  fi
  echo "$(date -u +%FT%TZ) idle_s=$idle keep=$keep"
  if [ "$idle" -ge $((IDLE_MIN * 60)) ]; then
    echo "== idle for $IDLE_MIN min: archiving logs and powering off"
    mkdir -p "$ARCHIVE"
    cp -f /root/autodl-tmp/serve/*.log "$ARCHIVE/" 2>/dev/null
    sync
    shutdown -h now 2>/dev/null || poweroff 2>/dev/null || kill -TERM 1
    exit 0
  fi
  sleep "$CHECK_S"
done
