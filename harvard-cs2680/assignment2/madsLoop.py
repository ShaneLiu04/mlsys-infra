#!/usr/bin/env python3
"""madsLoop: a minimal coding-agent harness.

    python madsLoop.py -p "<problem statement>" [--log] <workdir>

The -p text may also be a JSON object {"problem_statement", "requirements", "interface"}, which is
what our run_task.sh passes, so the agent sees the full task specification. The model API is read
from the environment: CS2680_API_KEY, CS2680_BASE_URL (default https://api.cs2680.com/v1) and
MADSLOOP_MODEL (default qwen3.6-35b-a3b).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import prompts  # noqa: E402
from src.agentic_loop import AgentLoop  # noqa: E402
from src.llm import LLM  # noqa: E402
from src.tools import ToolBox  # noqa: E402
from src.trace import RunLogger  # noqa: E402
from src.workspace import LocalWorkspace  # noqa: E402


def _unquote(s) -> str:
    """Task fields arrive JSON-encoded (a quoted string with escaped newlines) in some task files."""
    if not isinstance(s, str):
        return "" if s is None else json.dumps(s)
    t = s.strip()
    if len(t) >= 2 and t[0] == '"' and t[-1] == '"':
        try:
            return json.loads(t)
        except json.JSONDecodeError:
            pass
    return s


def parse_task(text: str) -> tuple[str, str, str]:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return _unquote(text), "", ""
    if isinstance(obj, dict) and "problem_statement" in obj:
        return (_unquote(obj.get("problem_statement")), _unquote(obj.get("requirements", "")),
                _unquote(obj.get("interface", "")))
    return (obj if isinstance(obj, str) else text), "", ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-p", "--problem", required=True)
    ap.add_argument("--log", action="store_true")
    ap.add_argument("workdir")
    args = ap.parse_args(argv)

    from openai import OpenAI

    model = os.environ.get("MADSLOOP_MODEL", "qwen3.6-35b-a3b")
    client = OpenAI(base_url=os.environ.get("CS2680_BASE_URL", "https://api.cs2680.com/v1"),
                    api_key=os.environ["CS2680_API_KEY"], timeout=float(os.environ.get("MADSLOOP_HTTP_TIMEOUT", 900)),
                    max_retries=0)
    workdir = os.path.realpath(args.workdir)
    logger = RunLogger(args.log)
    logger.run_start(model, workdir)
    problem, requirements, interface = parse_task(args.problem)
    problem, extra = prompts.format_task(problem, requirements, interface)
    max_minutes = float(os.environ.get("MADSLOOP_MAX_MINUTES", 75))
    llm = LLM(client, model, logger, max_tokens=int(os.environ.get("MADSLOOP_MAX_TOKENS", 16384)))
    loop = AgentLoop(llm, ToolBox(LocalWorkspace(workdir)), logger, workdir=workdir,
                     max_iterations=int(os.environ.get("MADSLOOP_MAX_ITERATIONS", 150)),
                     deadline=time.monotonic() + max_minutes * 60)
    reason, iterations = "error", 0
    try:
        reason, iterations = loop.run(problem, extra)
    finally:
        logger.run_end(reason, iterations)
        logger.close()
    print(f"[madsLoop] {reason} after {iterations} iterations; {llm.calls} model calls, "
          f"{llm.prompt_tokens} prompt + {llm.completion_tokens} completion tokens. {loop.summary[:500]}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
