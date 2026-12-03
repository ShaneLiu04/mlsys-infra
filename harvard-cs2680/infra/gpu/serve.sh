#!/usr/bin/env bash
# Start the course model on a rented GPU box (AutoDL) as an OpenAI-compatible server, with the launch flags of an
# assignment's engine/ folder, then start the idle guard so the box cannot sit idle and bill.
#
#   ENGINE_DIR=~/harvard-cs2680/assignment5/starter_code/engine bash infra/gpu/serve.sh
#
# Environment (all optional):
#   ENGINE_DIR   folder with engine.json + flags.txt (default: assignment5's)
#   VARIANT      a file from assignment4/engine_variants/ whose flags replace flags.txt (A/B runs)
#   PORT         default 30000;  HOST default 127.0.0.1 (reach it through the SSH tunnel, never expose it)
#   KEY_FILE     file holding the API key (created with a random key if missing; never commit it)
#   MODEL_DIR    local model copy (default: downloaded into /root/autodl-tmp/models via HF_ENDPOINT)
#   HF_ENDPOINT  default https://hf-mirror.com (AutoDL reaches it; huggingface.co often not)
#   IDLE_MIN     minutes without requests and with an idle GPU before the guard powers the box off (default 20)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
ENGINE_DIR="${ENGINE_DIR:-$REPO/assignment5/starter_code/engine}"
PORT="${PORT:-30000}"
HOST="${HOST:-127.0.0.1}"
KEY_FILE="${KEY_FILE:-/root/.cs2680_api_key}"
DATA="${DATA:-/root/autodl-tmp}"
LOG="$DATA/serve/server.log"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
mkdir -p "$DATA/serve" "$DATA/models"

engine=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['engine'])" "$ENGINE_DIR/engine.json")
model=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['model'])" "$ENGINE_DIR/engine.json")
repo_id="${model%@*}"; revision="${model#*@}"; [ "$revision" = "$model" ] && revision=main
served_name="${SERVED_NAME:-$repo_id}"

if [ ! -s "$KEY_FILE" ]; then
  umask 077; python3 -c "import secrets; print(secrets.token_hex(24))" > "$KEY_FILE"
fi

MODEL_DIR="${MODEL_DIR:-$DATA/models/${repo_id//\//__}}"
if [ ! -f "$MODEL_DIR/config.json" ]; then
  echo "== downloading $repo_id@$revision to $MODEL_DIR (via $HF_ENDPOINT)"
  python3 -m pip install -q -U "huggingface_hub[hf_transfer]" >/dev/null
  HF_HUB_ENABLE_HF_TRANSFER=1 python3 -c "
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], max_workers=16)" \
    "$repo_id" "$revision" "$MODEL_DIR"
fi

flags_file="$ENGINE_DIR/flags.txt"
[ -n "${VARIANT:-}" ] && flags_file="$VARIANT"
# flags.txt: flags may span lines, '#' starts a comment
read -r -a flags <<< "$(sed 's/#.*//' "$flags_file" | tr '\n' ' ')"

echo "== $engine serving $served_name from $MODEL_DIR on $HOST:$PORT with $(basename "$flags_file")"
case "$engine" in
  sglang)
    nohup python3 -m sglang.launch_server --model-path "$MODEL_DIR" --served-model-name "$served_name" \
      --host "$HOST" --port "$PORT" --api-key "$(cat "$KEY_FILE")" "${flags[@]}" > "$LOG" 2>&1 < /dev/null & ;;
  vllm)
    nohup vllm serve "$MODEL_DIR" --served-model-name "$served_name" --host "$HOST" --port "$PORT" \
      --api-key "$(cat "$KEY_FILE")" "${flags[@]}" > "$LOG" 2>&1 < /dev/null & ;;
  *) echo "engine $engine: start it by hand (infra/README.md)"; exit 2 ;;
esac
echo $! > "$DATA/serve/server.pid"

for _ in $(seq 1 180); do
  if curl -sf -H "Authorization: Bearer $(cat "$KEY_FILE")" "http://$HOST:$PORT/v1/models" > /dev/null; then
    echo "== up: http://$HOST:$PORT/v1 serving $served_name (log $LOG)"
    nohup bash "$HERE/idle_guard.sh" "$PORT" > "$DATA/serve/idle_guard.log" 2>&1 < /dev/null &
    echo "== idle guard started (IDLE_MIN=${IDLE_MIN:-20}); on the Docker host export CS2680_API_KEY from $KEY_FILE"
    exit 0
  fi
  if ! kill -0 "$(cat "$DATA/serve/server.pid")" 2>/dev/null; then
    echo "== server exited during startup:"; tail -n 40 "$LOG"; exit 1
  fi
  sleep 10
done
echo "== not healthy after 30 min:"; tail -n 40 "$LOG"; exit 1
