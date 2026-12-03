#!/bin/bash
# docker_env.sh: container setup, runs before madsLoop.py (run_task.sh also ensures openai for the
# harness interpreter). The agent needs only the standard library and openai.
pip install -q "openai>=1.40" 2>/dev/null || python3 -m pip install -q "openai>=1.40" 2>/dev/null || true
command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git) >/dev/null 2>&1 || true
