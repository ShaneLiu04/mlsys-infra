"""The run's cost meter, fed by every model call of every task (thread-safe).

The leaderboard charges per request from the trace; this is the harness's own running estimate of the same
number, so the orchestrator can stop escalating to the expensive tier before the per-submission limit.
"""

from __future__ import annotations

import threading


class CostMeter:
    def __init__(self, prices: dict[str, tuple[float, float, float]]):
        """prices: model id -> (input, cached input, output) dollars per 1M tokens."""
        self.prices = prices
        self._lock = threading.Lock()
        self.usd = 0.0
        self.by_model: dict[str, dict[str, float]] = {}

    def add(self, model: str, prompt_tokens: int, cached_tokens: int, completion_tokens: int) -> None:
        p_in, p_cached, p_out = self.prices.get(model, max(self.prices.values(), default=(0.0, 0.0, 0.0)))
        cached = min(cached_tokens, prompt_tokens)
        usd = ((prompt_tokens - cached) * p_in + cached * p_cached + completion_tokens * p_out) / 1e6
        with self._lock:
            self.usd += usd
            m = self.by_model.setdefault(model, {"requests": 0, "prompt": 0, "cached": 0, "completion": 0, "usd": 0.0})
            m["requests"] += 1
            m["prompt"] += prompt_tokens
            m["cached"] += cached
            m["completion"] += completion_tokens
            m["usd"] += usd

    def spent(self) -> float:
        with self._lock:
            return self.usd
