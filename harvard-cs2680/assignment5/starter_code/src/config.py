"""Harness settings. Every value can be overridden by an environment variable of the same name prefixed with
CS2680_MADS_ (e.g. CS2680_MADS_WORKERS=8, CS2680_MADS_TASK_CAP_S=2400). run_all.py passes every CS2680_* variable
into the agent container, so these overrides work in real runs, not only locally.

The course API settings are environment variables, not config: CS2680_API_KEY and
CS2680_MODEL_EXPERT / CS2680_MODEL_STANDARD / CS2680_MODEL_STARTER (exported on the host,
passed in by run_all.py) and CS2680_BASE_URL (set by run_all.py to the egress proxy, the agent
container's only way to the API). Read them with os.environ; never hard-code the URL.
"""

import os


def _env(name, default, cast=str):
    v = os.environ.get("CS2680_MADS_" + name)
    return cast(v) if v not in (None, "") else default


# Assignment 5 has no evaluate(): each task gets one attempt, ended by done() or by its time limit. Its time is
# next_task()'s time_limit_s (the task's own limit, or what is left of the run's), capped at TASK_CAP_S so that a
# hopeless task frees its worker for an unopened one (tasks never opened count as not solved).
TIER = _env("TIER", "standard")                         # which CS2680_MODEL_* to use (one served model)
WORKERS = _env("WORKERS", 16, int)                      # tasks worked at once; A3_MAX_LIVE refusals are retried
TASK_CAP_S = _env("TASK_CAP_S", 60 * 60, int)           # most wall-clock seconds spent on one task
END_MARGIN_S = _env("END_MARGIN_S", 45, int)            # stop the loop this long before the task's limit
TURNS_TERMINAL = _env("TURNS_TERMINAL", 200, int)       # model turns per Terminal-Bench task
TURNS_SWE = _env("TURNS_SWE", 150, int)                 # model turns per repository (Assignment 4) task
VERIFY = _env("VERIFY", 1, int)                         # one verification checklist on the first done
RETRY_SLEEP_S = _env("RETRY_SLEEP_S", 5, float)         # wait after next_task refused (A3_MAX_LIVE reached)

MAX_INFLIGHT = _env("MAX_INFLIGHT", 0, int)             # model requests in flight over all tasks (0: no gate)
THINKING = _env("THINKING", "")                         # "" server default | on | off (chat_template_kwargs)
COMPACT_AT = _env("COMPACT_AT", 64_000, int)            # prompt tokens before old tool output is elided
MAX_TOKENS = _env("MAX_TOKENS", 16384, int)
TEMPERATURE = _env("TEMPERATURE", 0.6, float)
TOP_P = _env("TOP_P", 0.95, float)
HTTP_TIMEOUT_S = _env("HTTP_TIMEOUT_S", 600, float)
TOOL_RESULT_CHARS = _env("TOOL_RESULT_CHARS", 12000, int)
LOG_DIR = "madsServe_logs"                               # where the driver writes traces; the run summary goes there too

# dollars per 1M tokens: (input, cached input, output); self-hosted, so only reported, never a limit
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
