"""madsStack agent: madsServe.py runs it as Agent(dispatcher).run(), for Terminal-Bench 2.0 and Assignment 4 tasks.

Flow (orchestration here; the per-task loop and its tools live in src/harness/, shared with Assignments 3 and 4):

- WORKERS threads each open a task, work it to the end and open the next, so a slow task never holds the others
  up. A refused next_task() (A3_MAX_LIVE tasks live) is retried; DispatcherShutdown (the run's limit) ends all.
- Each task's instruction decides its kind (task_prompts.py): a `<pr_description>` is an Assignment 4 repository
  task and gets the repository harness (change/build/interface checks on done, patch hygiene); anything else is a
  Terminal-Bench task and gets the terminal harness (no repository assumptions, background-job guidance).
- One attempt per task (there is no evaluate() in this assignment): the loop ends at done, at its turn budget, or
  shortly before min(time_limit_s, TASK_CAP_S) from the moment next_task() returned it. The first done is met
  with one verification checklist, since nothing will report back whether the task passed.
- Whatever happens, done() is called, so the task is graded at once instead of at its time limit and the next
  task opens sooner.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback

from . import config, task_prompts
from .harness import checks
from .harness.budget import CostMeter
from .harness.llm import LLM
from .harness.loop import AgentLoop
from .harness.memory import RepoMemory, repo_key
from .harness.prompts import NOTES
from .harness.tools import ToolBox, build_tools
from .sandbox import Sandbox


def _debug(msg: str):
    print(f"[madsServe] {msg}", file=sys.stderr, flush=True)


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
                 workers: int | None = None, summary_path: str | None = ""):
        if client is None:
            from openai import OpenAI  # installed in the agent container
            client = OpenAI(base_url=os.environ["CS2680_BASE_URL"], api_key=os.environ["CS2680_API_KEY"],
                            timeout=config.HTTP_TIMEOUT_S, max_retries=0)
        self.dispatcher = dispatcher
        self.client = client
        self.sandbox_factory = sandbox_factory
        self.clock = clock
        self.sleep = sleep
        self.workers = workers or config.WORKERS
        self.meter = CostMeter(config.price_table())
        self.memory = RepoMemory()
        self.DispatcherError, self.DispatcherShutdown = _dispatcher_errors()
        self._open_lock = threading.Lock()
        self._summary_lock = threading.Lock()
        self._stop = threading.Event()   # the dispatcher ended the run, or no tasks are left to open
        self.gate = threading.BoundedSemaphore(config.MAX_INFLIGHT) if config.MAX_INFLIGHT > 0 else None
        self.t0 = self.clock()
        self.results: dict[int, dict] = {}
        if summary_path == "":
            summary_path = os.path.join(config.LOG_DIR, "agent_summary.jsonl")
        self.summary_path = summary_path if getattr(dispatcher, "_log_enabled", True) else None

    # -- the run -------------------------------------------------------------------------------
    def run(self):
        threads = [threading.Thread(target=self._worker, name=f"worker-{i}", daemon=True)
                   for i in range(self.workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        kinds = [r.get("kind") for r in self.results.values()]
        self._write_summary({"event": "run_end", "tasks": len(self.results), "terminal": kinds.count("terminal"),
                             "swe": kinds.count("swe"), "elapsed_s": round(self.clock() - self.t0, 1),
                             "tokens_cost_usd_equiv": round(self.meter.spent(), 4), "by_model": self.meter.by_model})

    def _worker(self):
        while not self._stop.is_set():
            task, opened = self._open()
            if task is None:
                return
            try:
                self._solve(task, opened)
            except self.DispatcherShutdown:
                self._stop.set()
                return
            except Exception as exc:  # noqa: BLE001 - one task's crash must not end the run
                _debug(f"task {task.get('task')}: {type(exc).__name__}: {exc}\n{traceback.format_exc()}")

    def _open(self):
        while not self._stop.is_set():
            try:
                with self._open_lock:
                    task = self.dispatcher.next_task()
                    opened = self.clock()
            except self.DispatcherShutdown:
                self._stop.set()
                return None, 0.0
            except self.DispatcherError as exc:  # A3_MAX_LIVE tasks are live: another worker finishes soon
                _debug(f"next_task refused: {exc}; retrying")
                self.sleep(config.RETRY_SLEEP_S)
                continue
            if task is None:
                self._stop.set()
                return None, 0.0
            return task, opened
        return None, 0.0

    # -- one task ------------------------------------------------------------------------------
    def task_deadline(self, task: dict, opened: float) -> float:
        limit = task.get("time_limit_s")
        span = config.TASK_CAP_S if limit is None else min(float(limit), config.TASK_CAP_S)
        return opened + max(30.0, span - config.END_MARGIN_S)

    def _solve(self, task: dict, opened: float):
        k = task["task"]
        workdir = task.get("workdir") or "/app"
        logger = self.dispatcher.logger(k)
        spec = task_prompts.parse_instruction(task.get("instruction", ""))
        swe = spec.kind == "swe"
        deadline = self.task_deadline(task, opened)
        sb = self.sandbox_factory(task["sandbox_url"], workdir)
        toolbox = ToolBox(sb, max_result_chars=config.TOOL_RESULT_CHARS)
        llm = LLM(self.client, config.model_id(config.TIER), logger, temperature=config.TEMPERATURE,
                  top_p=config.TOP_P, max_tokens=config.MAX_TOKENS, extra_body=config.extra_body(),
                  on_usage=self.meter.add, gate=self.gate)
        verify = ""
        if config.VERIFY:
            verify = task_prompts.VERIFY_SWE if swe else task_prompts.VERIFY_TERMINAL
        p = task_prompts.build_prompts(spec, int((deadline - self.clock()) // 60))
        loop = AgentLoop(llm, toolbox, logger, workdir=workdir, interface=spec.interface if swe else "",
                         compact_at=config.COMPACT_AT, build_check=swe, require_change=swe, verify_text=verify,
                         tools=build_tools("swe" if swe else "terminal", scratch="/work" if swe else "/tmp"),
                         system=p["system"], user_template=p["user_template"], clock=self.clock)
        record = {"event": "task", "task": k, "kind": spec.kind, "time_limit_s": task.get("time_limit_s")}
        reason, key, removed = "error", "", []
        try:
            notes = ""
            if swe:
                toolbox.sh("mkdir -p /work", 30)
                key = repo_key(toolbox.sh)
                notes = self.memory.notes_for(key)
            reason = loop.start(p["problem"], p["extra"], NOTES.format(notes=notes) if notes else "",
                                max_iterations=config.TURNS_SWE if swe else config.TURNS_TERMINAL, deadline=deadline)
            if swe:
                self.memory.record(key, toolbox.test_commands())
                removed = checks.clean_untracked(toolbox.sh)
        except self.DispatcherShutdown:
            raise
        except Exception as exc:  # noqa: BLE001 - the sandbox may be gone; done() still has to happen
            _debug(f"task {k}: {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
        finally:
            self._finish(k, loop, reason, record, opened, removed)

    def _finish(self, k, loop, reason, record, opened, removed):
        resp = self.dispatcher.done(k, reason, loop.it)
        record.update(reason=reason, turns=loop.it, seconds=round(self.clock() - opened, 1), removed=removed,
                      timed_out=bool(isinstance(resp, dict) and resp.get("timed_out")))
        self.results[k] = record
        self._write_summary(record)
        _debug(f"task {k} ({record['kind']}): {reason} after {loop.it} turns, {record['seconds']:.0f} s"
               + (" (after its time limit)" if record["timed_out"] else ""))

    def _write_summary(self, record: dict):
        if not self.summary_path:
            return
        with self._summary_lock:
            os.makedirs(os.path.dirname(self.summary_path) or ".", exist_ok=True)
            with open(self.summary_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, default=str) + "\n")
