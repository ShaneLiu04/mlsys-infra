"""Harness settings. Every value can be overridden by an environment variable of the same name prefixed with
CS2680_MADS_ (e.g. CS2680_MADS_WORKERS=3, CS2680_MADS_PLAN="standard:100:35,expert:30:15"). run_all.py passes
every CS2680_* variable into the agent container, so these overrides work in real runs, not only locally.

The course API settings are environment variables, not config: CS2680_API_KEY and
CS2680_MODEL_EXPERT / CS2680_MODEL_STANDARD / CS2680_MODEL_STARTER (exported on the host,
passed in by run_all.py) and CS2680_BASE_URL (set by run_all.py to the egress proxy, the agent
container's only way to the API). Read them with os.environ; never hard-code the URL.
"""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Step:
    tier: str        # expert | standard | starter
    turns: int       # model turns this attempt may use
    minutes: float   # wall-clock cap of this attempt


def _env(name, default, cast=str):
    v = os.environ.get("CS2680_MADS_" + name)
    return cast(v) if v not in (None, "") else default


def parse_plan(text: str) -> list[Step]:
    steps = []
    for part in text.split(","):
        tier, turns, minutes = (part.strip().split(":") + ["", ""])[:3]
        steps.append(Step(tier.strip(), int(turns or 60), float(minutes or 20)))
    return steps


# Attempt plan per task. Attempt 1 does the work on the standard tier; a failing grade continues the same
# conversation with the grading feedback, first once more on standard (cheap: the prefix is cached), then on
# expert. The last attempt's patch is not evaluated separately: done() grades it.
PLAN = parse_plan(_env("PLAN", "standard:110:40,standard:40:15,expert:35:15"))

WORKERS = _env("WORKERS", 5, int)                      # tasks open at once (the dispatcher allows 5)
CLOCK_FROM = _env("CLOCK_FROM", "first_task")           # first_task (A3) | start (A4, A5: the run's start)
RUN_LIMIT_S = _env("RUN_LIMIT_S", 4 * 3600, int)        # the whole run, from CLOCK_FROM
SAFETY_S = _env("SAFETY_S", 8 * 60, int)                # stop starting work this long before the limit
MIN_ATTEMPT_S = _env("MIN_ATTEMPT_S", 10 * 60, int)     # a further attempt needs at least this much time left
OPEN_MIN_S = _env("OPEN_MIN_S", 5 * 60, int)            # do not open a new task with less time left

BUDGET_USD = _env("BUDGET_USD", 9.0, float)             # leaderboard stops at $10 per submission
EXPERT_BUDGET_USD = _env("EXPERT_BUDGET_USD", 6.5, float)  # no new expert attempts once the run spent this

MAX_INFLIGHT = _env("MAX_INFLIGHT", 0, int)             # model requests in flight over all tasks (0: no gate)
THINKING = _env("THINKING", "")                         # "" server default | on | off (chat_template_kwargs)
COMPACT_AT = _env("COMPACT_AT", 100_000, int)            # prompt tokens before old tool output is elided
MAX_TOKENS = _env("MAX_TOKENS", 16384, int)
TEMPERATURE = _env("TEMPERATURE", 0.6, float)
TOP_P = _env("TOP_P", 0.95, float)
HTTP_TIMEOUT_S = _env("HTTP_TIMEOUT_S", 600, float)
TOOL_RESULT_CHARS = _env("TOOL_RESULT_CHARS", 12000, int)
LOG_DIR = "madsOpt_logs"                                 # where the driver writes traces; the run summary goes there too

# dollars per 1M tokens: (input, cached input, output), from the assignment handout
PRICES = {
    "expert": (2.00, 0.10, 10.00),
    "standard": (0.08, 0.004, 0.28),
    "starter": (0.01, 0.0005, 0.04),
}


def model_id(tier: str) -> str:
    return os.environ.get(f"CS2680_MODEL_{tier.upper()}") or os.environ.get("CS2680_MODEL_STANDARD") or tier


def price_table() -> dict:
    return {model_id(t): p for t, p in PRICES.items()}


def extra_body() -> dict | None:
    if THINKING in ("on", "off"):
        return {"chat_template_kwargs": {"enable_thinking": THINKING == "on"}}
    return None
