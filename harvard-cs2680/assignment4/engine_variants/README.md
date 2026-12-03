# Engine variants

One change per file against `00-basic.txt` (the course's basic SGLang setup). Every file starts with the
hypothesis, what to watch in `/metrics`, and the prediction, so the write-up's optimization table can be filled
in from the measurements without rewriting the reasoning after the fact.

| file | change | expected to help when |
|---|---|---|
| `00-basic.txt` | none (the starting run) | |
| `10-lpm.txt` | `--schedule-policy lpm` | requests queue and their prefixes compete for the cache |
| `20-fp8kv.txt` | `--kv-cache-dtype fp8_e4m3` | the 25 conversations do not fit the KV cache (evictions, re-prefill) |
| `30-mtp.txt` | NEXTN speculative decoding with the model's MTP head | decode dominates GPU time |
| `40-chunk16k.txt` | `--chunked-prefill-size 16384` | cold prefills of long conversations dominate |

Run them with `bash measure/ab_engine.sh engine_variants/*.txt` from `assignment4/` (benchmark only) and then with the agent on the 25 tasks
(`../measure/run_experiment.sh`). `starter_code/engine/flags.txt` is what gets submitted: it stays the basic setup until a variant
has beaten it on the end-to-end agent run, not just on the benchmark.
