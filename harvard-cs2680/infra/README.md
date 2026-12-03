# infra — running the assignments for real

Every assignment's agent is tested offline (fakes of the dispatcher, sandbox and model; see `../VERIFICATION.md`).
If you only need the seven POSIX sandbox tests that Windows skips, a WSL2 Ubuntu VM is enough:
[`wsl/README.md`](wsl/README.md) runs all six suites with 86 passed, 0 skipped. The rest of this file is for the
Docker host and the GPU box.

A real run needs two machines, because rented GPU containers (AutoDL) cannot run Docker and the course harness
starts one Docker container per task:

```
 Docker host (Linux, >= 16 cores, >= 64 GB RAM, >= 300 GB disk)            GPU box (AutoDL, >= 32 GB VRAM)
 ┌──────────────────────────────────────────────────────────┐            ┌───────────────────────────────┐
 │ run_all.py ── agent container ── egress proxy ───────────┼─ docker0 ─▶│ tunnel.sh ─ssh─▶ 127.0.0.1:30000 │
 │            └─ task containers (sandbox_server.py)        │ :30000     │   SGLang / vLLM  (serve.sh)   │
 └──────────────────────────────────────────────────────────┘            │   idle_guard.sh  (auto-off)   │
                                                                         └───────────────────────────────┘
```

The model server listens on the GPU box's localhost only; the SSH tunnel publishes it on the Docker host's docker0
address, which is the one address the course's egress-proxy container can reach (`A3_API_UPSTREAM` may not be
localhost: the proxy has its own).

## 1. GPU box

Hardware: the course model `nvidia/Qwen3.6-35B-A3B-NVFP4` needs Blackwell FP4 kernels (RTX 5090 32 GB, RTX PRO
4500/6000). On an older card use another model in `engine.json` (A5 allows changing the model; A4 does not).

```bash
# on the GPU box (password typed interactively; never stored)
git clone https://gitee.com/<you>/harvard-cs2680.git && cd harvard-cs2680
source /etc/network_turbo 2>/dev/null || true          # AutoDL academic acceleration, if offered
pip install -q "sglang[all]==0.5.20"                    # or: pip install vllm (engine.json "engine": "vllm")
ENGINE_DIR=assignment5/starter_code/engine bash infra/gpu/serve.sh
# A/B of an engine variant (assignment4/engine_variants/*.txt):
VARIANT=assignment4/engine_variants/20-fp8kv.txt bash infra/gpu/serve.sh
```

`serve.sh` downloads the model once to `/root/autodl-tmp/models`, starts the server with the engine folder's
`flags.txt`, waits for `/v1/models`, writes the API key to `/root/.cs2680_api_key` (mode 600) and starts
`idle_guard.sh`. The guard powers the box off after `IDLE_MIN` (20) minutes with no running or queued request and an
idle GPU, after copying the server logs to the persistent disk. `touch /root/KEEP_ALIVE` holds it off for up to an
hour (between A/B variants); an older keep-file is ignored.

## 2. Docker host

```bash
bash infra/docker_host/bootstrap.sh --images     # docker, python deps, task images, offline test suites
AUTODL_HOST=connect.xxx.seetacloud.com AUTODL_PORT=12345 bash infra/docker_host/tunnel.sh &   # asks the password
export A3_API_UPSTREAM=http://172.17.0.1:30000
export CS2680_API_KEY=$(ssh -p $AUTODL_PORT root@$AUTODL_HOST cat /root/.cs2680_api_key)
export CS2680_MODEL_STANDARD=nvidia/Qwen3.6-35B-A3B-NVFP4      # the served model name
export CS2680_MODEL_EXPERT=$CS2680_MODEL_STANDARD CS2680_MODEL_STARTER=$CS2680_MODEL_STANDARD
```

## 3. Runs

| assignment | command (from the folder named) | what it measures |
|---|---|---|
| A2 | `assignment2`: `CS2680_BASE_URL=http://172.17.0.1:30000/v1 MADSLOOP_MODEL=$CS2680_MODEL_STANDARD bash evaluation_scripts/run_all.sh` | resolved tasks of the 25, one at a time |
| A2 mytest | `assignment2`: `bash mytest/verify.sh <iid> --gold` (and `--empty`), then on the agent's patch | the 4 own tasks are gradable |
| A3 | `assignment3/starter_code`: `python3 evaluation_scripts/run_all.py` | solved in 4 h; tier costs are nominal on a self-hosted model |
| A4 | `assignment4`: `ENGINE_VARIANT=00-basic bash measure/run_experiment.sh basic`, then one run per variant | solved and end-to-end time; `/metrics` scraped every 10 s |
| A5 | `assignment5/starter_code`: `A3_TASK_ORDER=random python3 evaluation_scripts/run_all.py --tasks tb2` and `--tasks a4` | Terminal-Bench 2.0 (6 h) and A4 tasks (4 h) |

Start each with `--limit 0` (preflight: sandboxes, egress, model reachable) and then `--limit 3` before a full run.
Agent settings are overridden per run with `CS2680_MADS_*` variables (each assignment's `src/config.py`), e.g.
`CS2680_MADS_WORKERS=8 CS2680_MADS_THINKING=off`.

## 4. Shutdown discipline (billing)

1. Queue the next run before the current one ends (A/B variants back to back); the GPU never waits on a human.
2. When the last run ends: copy `run_logs/`, `madsServe_logs/` and `results.json` off the Docker host, commit and
   push, then on the GPU box `shutdown -h now` (or let `idle_guard.sh` do it), and check in the AutoDL console that
   billing stopped.
3. No secrets in files: the SSH password is typed, the API key lives only in `/root/.cs2680_api_key` on the GPU box
   and in the shell environment of the Docker host.
