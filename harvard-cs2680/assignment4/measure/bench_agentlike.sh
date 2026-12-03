#!/bin/bash
# sglang.bench_serving against a running server, shaped like the agent's workload (Part 2).
#
#   bash measure/bench_agentlike.sh <url> <out_dir> [workload.json]
#
# Needs: the server's key in OPENAI_API_KEY, the model's tokenizer in TOKENIZER (a local path or HF id; on the
# course cluster: the model folder under $A4/hf), MODEL (served name, default qwen3.6-35b-a3b-fp4), and a
# python with sglang importable (course cluster: `source $A4/bin/np.sh && a4sh bash --norc` first).
#
# Two runs, same token budget:
#   agentlike  generated-shared-prefix: one group per task whose shared "system prompt" stands for the task's
#              conversation so far (cached), and per-turn "questions" for what each turn appends. Sizes come
#              from measure/trace_stats.py's bench_serving block when a workload.json is given.
#   noprefix   random prompts of the same total length and outputs: what a plain benchmark would report,
#              with nothing for the prefix cache to reuse.
set -euo pipefail
URL="${1:?usage: bench_agentlike.sh <url> <out_dir> [workload.json]}"
OUT="${2:?usage: bench_agentlike.sh <url> <out_dir> [workload.json]}"
WL="${3:-}"
MODEL="${MODEL:-qwen3.6-35b-a3b-fp4}"
: "${OPENAI_API_KEY:?export OPENAI_API_KEY (the server key)}"
: "${TOKENIZER:?export TOKENIZER (path or HF id of the model tokenizer)}"
mkdir -p "$OUT"

read -r NGROUPS PER SYS Q OUTLEN CONC < <(python3 - "$WL" <<'EOF'
import json, sys
b = {"gsp-num-groups": 25, "gsp-prompts-per-group": 8, "gsp-system-prompt-len": 30000,
     "gsp-question-len": 1500, "gsp-output-len": 600, "max-concurrency": 12}
if sys.argv[1]:
    b.update(json.load(open(sys.argv[1]))["bench_serving"])
print(b["gsp-num-groups"], b["gsp-prompts-per-group"], b["gsp-system-prompt-len"], b["gsp-question-len"],
      b["gsp-output-len"], b["max-concurrency"])
EOF
)
echo "== agent-like: $NGROUPS groups x $PER prompts, prefix $SYS + $Q new tokens, $OUTLEN out, concurrency $CONC" >&2

common=(--backend sglang-oai-chat --base-url "$URL" --model "$MODEL" --tokenizer "$TOKENIZER"
        --max-concurrency "$CONC" --disable-tqdm)
python3 -m sglang.bench_serving "${common[@]}" --dataset-name generated-shared-prefix \
  --gsp-num-groups "$NGROUPS" --gsp-prompts-per-group "$PER" --gsp-system-prompt-len "$SYS" \
  --gsp-question-len "$Q" --gsp-output-len "$OUTLEN" \
  --output-file "$OUT/agentlike.jsonl" 2>&1 | tee "$OUT/agentlike.txt"

N=$((NGROUPS * PER)); IN=$((SYS + Q))
echo "== no shared prefix: $N prompts of $IN tokens, $OUTLEN out, concurrency $CONC" >&2
python3 -m sglang.bench_serving "${common[@]}" --dataset-name random --num-prompts "$N" \
  --random-input-len "$IN" --random-output-len "$OUTLEN" --random-range-ratio 1.0 \
  --output-file "$OUT/noprefix.jsonl" 2>&1 | tee "$OUT/noprefix.txt"
