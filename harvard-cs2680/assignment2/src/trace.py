"""madsLoop_logs/ writer: exactly the fields of the assignment's schema (section 0.3), nothing more."""

from __future__ import annotations

import datetime
import json
import os


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


class RunLogger:
    def __init__(self, enabled: bool, directory: str = "madsLoop_logs"):
        self._fh = None
        if enabled:
            os.makedirs(directory, exist_ok=True)
            stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            self._fh = open(os.path.join(directory, f"run-{stamp}.jsonl"), "w", buffering=1, encoding="utf-8")

    def _emit(self, event: str, **fields) -> None:
        if self._fh:
            self._fh.write(json.dumps({"timestamp": _now(), "event": event, **fields}, ensure_ascii=False, default=str) + "\n")

    def run_start(self, model_id: str, workdir: str) -> None:
        self._emit("run_start", model_id=model_id, workdir=workdir)

    def api_request(self, iteration, prompt_tokens, completion_tokens, total_tokens, model_id=None) -> None:
        self._emit("api_request", iteration=iteration, prompt_tokens=prompt_tokens,
                   completion_tokens=completion_tokens, total_tokens=total_tokens)

    def api_retry(self, iteration, error, backoff_s) -> None:
        self._emit("api_retry", iteration=iteration, error=error, backoff_s=backoff_s)

    def tool_call(self, iteration, tool_name, arguments) -> None:
        self._emit("tool_call", iteration=iteration, tool_name=tool_name, arguments=arguments)

    def tool_result(self, iteration, tool_name, result, is_error) -> None:
        self._emit("tool_result", iteration=iteration, tool_name=tool_name, result=result, is_error=is_error)

    def run_end(self, reason, num_iterations) -> None:
        self._emit("run_end", reason=reason, num_iterations=num_iterations)

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None
