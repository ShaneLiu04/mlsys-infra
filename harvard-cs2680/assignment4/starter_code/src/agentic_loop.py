"""madsOpt agent: the orchestrator madsOpt.py runs as Agent(dispatcher).run().

Flow (all of it in this file; the per-task loop and its tools live in src/harness/):

- WORKERS threads (5, the dispatcher's limit of live tasks) each take a task, work it to the end and take the
  next one, so a slow task never holds up the others and all five slots stay busy until the queue is empty.
- Per task, an attempt plan (config.PLAN): attempt 1 on the standard tier; a failing grade is fed back into the
  same conversation (the sandbox keeps the edits, the prompt prefix stays cached) for a cheap second attempt,
  then an expert attempt. A patch that passes every hidden test ends the task at once; the last attempt's
  patch is not evaluated separately, done() grades it.
- Budgets: a run deadline (4 h from the first task opened, minus a safety margin), a wall-clock cap per
  attempt, a turn cap per attempt, and the run's dollar spend (expert attempts stop first, all further attempts
  later). Whatever happens, a task ends with its current patch extracted and done() called.
- Memory: build/test commands that worked in one task are handed to later tasks of the same repository.
- Patch hygiene: scratch files, build outputs and binaries are removed from the repository before extraction.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback

from . import config
from .harness import checks, prompts
from .harness.budget import CostMeter
from .harness.llm import LLM
from .harness.loop import AgentLoop
from .harness.memory import RepoMemory, repo_key
from .harness.tools import ToolBox
from .sandbox import Sandbox


def _debug(msg: str):
    print(f"[madsOpt] {msg}", file=sys.stderr, flush=True)


def _dispatcher_errors():
    try:
        from dispatcher import DispatcherError, DispatcherShutdown
    except ImportError:  # unit tests run without the course package on sys.path
        class DispatcherError(Exception):
            pass

        class DispatcherShutdown(Exception):
            pass
    return DispatcherError, DispatcherShutdown


class Agent:
    def __init__(self, dispatcher, *, client=None, sandbox_factory=Sandbox, clock=time.monotonic, sleep=time.sleep,
                 plan=None, workers: int | None = None, summary_path: str | None = ""):
        if client is None:
            from openai import OpenAI  # installed in the agent container
            client = OpenAI(base_url=os.environ["CS2680_BASE_URL"], api_key=os.environ["CS2680_API_KEY"],
                            timeout=config.HTTP_TIMEOUT_S, max_retries=0)
        self.dispatcher = dispatcher
        self.client = client
        self.sandbox_factory = sandbox_factory
        self.clock = clock
        self.sleep = sleep
        self.plan = plan or config.PLAN
        self.workers = workers or config.WORKERS
        self.meter = CostMeter(config.price_table())
        self.memory = RepoMemory()
        self.DispatcherError, self.DispatcherShutdown = _dispatcher_errors()
        self._open_lock = threading.Lock()
        self._summary_lock = threading.Lock()
        self._stop = threading.Event()      # the dispatcher shut the run down: no further work at all
        self._drained = threading.Event()   # no tasks left to open: open tasks still get all their attempts
        self.t0: float | None = self.clock() if config.CLOCK_FROM == "start" else None
        self.gate = threading.BoundedSemaphore(config.MAX_INFLIGHT) if config.MAX_INFLIGHT > 0 else None
        self.results: dict[int, dict] = {}
        if summary_path == "":
            summary_path = os.path.join(config.LOG_DIR, "agent_summary.jsonl")
        self.summary_path = summary_path if getattr(dispatcher, "_log_enabled", True) else None

    # -- time ----------------------------------------------------------------------------------
    def deadline(self) -> float:
        t0 = self.t0 if self.t0 is not None else self.clock()
        return t0 + config.RUN_LIMIT_S - config.SAFETY_S

    def remaining(self) -> float:
        return self.deadline() - self.clock()

    # -- the run -------------------------------------------------------------------------------
    def run(self):
        threads = [threading.Thread(target=self._worker, name=f"worker-{i}", daemon=True)
                   for i in range(self.workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self._write_summary({"event": "run_end", "spent_usd": round(self.meter.spent(), 4),
                             "by_model": self.meter.by_model,
                             "elapsed_s": round(self.clock() - self.t0, 1) if self.t0 is not None else 0,
                             "solved": sum(1 for r in self.results.values() if r.get("solved"))})

    def _worker(self):
        while not self._stop.is_set():
            task = self._open()
            if task is None:
                return
            try:
                self._solve(task)
            except self.DispatcherShutdown:
                self._stop.set()
                return
            except Exception as exc:  # noqa: BLE001 - one task's crash must not end the run
                _debug(f"task {task.get('task')}: {type(exc).__name__}: {exc}\n{traceback.format_exc()}")

    def _open(self):
        while not (self._stop.is_set() or self._drained.is_set()):
            if self.t0 is not None and self.remaining() < config.OPEN_MIN_S:
                return None
            try:
                with self._open_lock:
                    task = self.dispatcher.next_task()
                    if task is not None and self.t0 is None:
                        self.t0 = self.clock()
            except self.DispatcherShutdown:
                self._stop.set()
                return None
            except self.DispatcherError as exc:  # all live slots taken (another worker is finishing up)
                _debug(f"next_task refused: {exc}; retrying")
                self.sleep(5)
                continue
            if task is None:
                self._drained.set()
                return None
            return task
        return None

    # -- one task ------------------------------------------------------------------------------
    def _solve(self, task: dict):
        k = task["task"]
        logger = self.dispatcher.logger(k)
        sb = self.sandbox_factory(task["sandbox_url"], task["workdir"])
        toolbox = ToolBox(sb, max_result_chars=config.TOOL_RESULT_CHARS)
        llm = LLM(self.client, config.model_id(self.plan[0].tier), logger, temperature=config.TEMPERATURE,
                  top_p=config.TOP_P, max_tokens=config.MAX_TOKENS, extra_body=config.extra_body(),
                  on_usage=self.meter.add, gate=self.gate)
        loop = AgentLoop(llm, toolbox, logger, workdir=task["workdir"], interface=task.get("interface", ""),
                         compact_at=config.COMPACT_AT, clock=self.clock)
        record = {"event": "task", "task": k, "attempts": [], "solved": False}
        t_start = self.clock()
        key = ""
        reason = "error"
        extracted = False
        try:
            key = repo_key(toolbox.sh)
            problem, extra = prompts.format_task(task.get("problem_statement", ""), task.get("requirements", ""),
                                                 task.get("interface", ""))
            notes = self.memory.notes_for(key)
            feedback = ""
            for i, step in enumerate(self.plan):
                if i > 0 and not self._may_attempt(step):
                    break
                deadline = min(self.clock() + step.minutes * 60, self.deadline())
                model = config.model_id(step.tier)
                if i == 0:
                    reason = loop.start(problem, extra, prompts.NOTES.format(notes=notes) if notes else "",
                                        max_iterations=step.turns, deadline=deadline)
                else:
                    reason = loop.resume(feedback, max_iterations=step.turns, deadline=deadline, model=model)
                self.memory.record(key, toolbox.test_commands())
                removed = checks.clean_untracked(toolbox.sh)
                size = self.dispatcher.extract_patch(k)
                extracted = True
                att = {"tier": step.tier, "reason": reason, "turns_total": loop.it, "patch_bytes": size,
                       "removed": removed, "seconds": round(self.clock() - t_start, 1)}
                record["attempts"].append(att)
                if not size:
                    feedback = ("Your attempt ended without any change in the repository, so there was nothing to "
                                "grade. Make the code change the issue asks for, verify it, then call done.")
                    continue
                if i == len(self.plan) - 1 or not self._may_attempt(self.plan[i + 1]):
                    break  # final patch: done() grades it, no separate evaluation needed
                ev = self.dispatcher.evaluate(k)
                att["tests_failed"], att["tests_total"] = ev["tests_failed"], ev["tests_total"]
                if ev["tests_total"] > 0 and ev["tests_failed"] == 0:
                    record["solved"] = True
                    break
                self.dispatcher.continue_task(k)
                extracted = False
                feedback = prompts.eval_feedback(ev["tests_failed"], ev["tests_total"])
        finally:
            self._finish(k, toolbox, loop, reason, extracted, record, t_start)

    def _may_attempt(self, step) -> bool:
        if self._stop.is_set() or self.remaining() < config.MIN_ATTEMPT_S:
            return False
        spent = self.meter.spent()
        if spent >= config.BUDGET_USD:
            return False
        return not (step.tier == "expert" and spent >= config.EXPERT_BUDGET_USD)

    def _finish(self, k, toolbox, loop, reason, extracted, record, t_start):
        """Always end the task: extract whatever is in the sandbox (if not already) and call done()."""
        if not extracted:
            try:
                checks.clean_untracked(toolbox.sh)
                self.dispatcher.extract_patch(k)
            except self.DispatcherShutdown:
                raise
            except Exception as exc:  # noqa: BLE001 - the sandbox may be gone; done() still has to happen
                _debug(f"task {k}: final extract failed: {type(exc).__name__}: {exc}")
        resp = self.dispatcher.done(k, reason, loop.it)
        if isinstance(resp, dict) and "tests_failed" in resp:
            total, failed = resp.get("tests_total") or 0, resp.get("tests_failed")
            record["final"] = {"tests_failed": failed, "tests_total": total}
            record["solved"] = bool(total) and failed == 0
        record.update(reason=reason, turns=loop.it, seconds=round(self.clock() - t_start, 1),
                      spent_usd_run=round(self.meter.spent(), 4))
        self.results[k] = record
        self._write_summary(record)
        _debug(f"task {k}: {'SOLVED' if record['solved'] else 'unsolved'} after {len(record['attempts'])} attempt(s), "
               f"{loop.it} turns; run spend ${self.meter.spent():.2f}")

    def _write_summary(self, record: dict):
        if not self.summary_path:
            return
        with self._summary_lock:
            os.makedirs(os.path.dirname(self.summary_path), exist_ok=True)
            with open(self.summary_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, default=str) + "\n")
