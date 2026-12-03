"""The agentic loop: ask the model, run the tools it asks for, feed the results back, repeat.

One AgentLoop serves one task across all of its attempts: `start()` runs the first attempt, `resume()` appends
the grading feedback to the same conversation and runs the next one (optionally on another model), so nothing
learnt in the first attempt is lost and the prompt prefix stays cached.

Departures from a minimal loop, each because a plain loop failed on real runs:
- `done` is verified, not trusted: the repository must have changed, the registered reproduction checks must
  pass, the changed code must build and the interface's names must exist (checks.py). A failure is sent back,
  at most `max_done_rejects` times per attempt. Tasks outside a repository (Terminal-Bench) skip the change and
  build checks and instead get one verification checklist (`verify_text`) on their first `done`.
- A reply without tool calls is nudged back to work twice before the attempt ends as `no_tool_calls`.
- Tool calls are paired with exactly one result each, even malformed ones and those after `done`.
- Identical repeated calls trigger a hint to change approach.
- The prompt is compacted only past a threshold (prefix-cache friendly), and once more on overflow.
- Turn and wall-clock budgets per attempt, with a warning shortly before either runs out.
"""

from __future__ import annotations

import json
import time

from . import checks, prompts
from .context import Conversation
from .llm import ContextOverflow
from .tools import TOOLS, parse_arguments


class AgentLoop:
    def __init__(self, llm, toolbox, logger, *, workdir: str, interface: str = "", compact_at: int = 100_000,
                 max_done_rejects: int = 3, build_check: bool = True, tools=None, system: str | None = None,
                 user_template: str | None = None, require_change: bool = True, verify_text: str = "",
                 clock=time.monotonic):
        self.llm = llm
        self.toolbox = toolbox
        self.logger = logger
        self.workdir = workdir
        self.interface = interface
        self.compact_at = compact_at
        self.max_done_rejects = max_done_rejects
        self.build_check = build_check
        self.tools = tools or TOOLS
        self.system = system or prompts.SYSTEM
        self.user_template = user_template or prompts.USER
        self.require_change = require_change
        self.verify_text = verify_text
        self.verified = False
        self.clock = clock
        self.it = 0                 # iterations over all attempts (the trace's iteration numbers)
        self.summary = ""
        self.conv: Conversation | None = None
        self.done_rejects = 0
        self.interface_rejected = False

    # -- done verification -----------------------------------------------------------------------
    def _sh(self, cmd: str, timeout_s: int) -> dict:
        return self.toolbox.sh(cmd, timeout_s)

    def _handle_done(self, args: dict) -> tuple[str, bool, bool]:
        """Returns (text for the model, is_error, accepted)."""
        self.summary = str(args.get("summary", ""))[:4000]
        if self.done_rejects >= self.max_done_rejects:
            return "done accepted.", False, True
        files = checks.changed_files(self._sh) if (self.require_change or self.build_check) else []
        if self.require_change and not files:
            self.done_rejects += 1
            return prompts.DONE_REJECT_NO_CHANGE, True, False
        failures = [(n, out) for n, ok, out in self.toolbox.run_all_checks() if not ok]
        if failures:
            self.done_rejects += 1
            text = "\n".join(f"- {n}:\n{out[-1500:]}" for n, out in failures)
            return prompts.DONE_REJECT_CHECKS.format(failures=text), True, False
        if self.verify_text and not self.verified:
            # Once per task: the first `done` of a task without a hidden-test proxy is often premature.
            self.verified = True
            self.done_rejects += 1
            return self.verify_text, True, False
        if self.build_check and files:
            errors = checks.compile_errors(self._sh, files)
            if errors:
                self.done_rejects += 1
                return prompts.DONE_REJECT_BUILD.format(errors=errors[-4000:]), True, False
        if self.interface and not self.interface_rejected:
            gaps = checks.interface_gaps(self._sh, self.interface)
            if gaps:
                # Only once: the parser of free-form interface text can be wrong, and the model may know better.
                self.interface_rejected = True
                self.done_rejects += 1
                return prompts.DONE_REJECT_INTERFACE.format(gaps="\n".join(f"- {g}" for g in gaps)), True, False
        return "done accepted.", False, True

    # -- attempts ------------------------------------------------------------------------------
    def start(self, problem: str, extra: str = "", notes: str = "", *, max_iterations: int = 100,
              deadline: float | None = None) -> str:
        self.conv = Conversation(self.system.format(workdir=self.workdir),
                                 self.user_template.format(problem=problem, extra=extra, workdir=self.workdir,
                                                           notes=notes),
                                 compact_at=self.compact_at)
        return self._attempt(max_iterations, deadline)

    def resume(self, text: str, *, max_iterations: int = 40, deadline: float | None = None,
               model: str | None = None) -> str:
        if model:
            self.llm.model = model
        self.conv.add_user(text)
        self.done_rejects = 0
        return self._attempt(max_iterations, deadline)

    # -- the loop ------------------------------------------------------------------------------------
    def _attempt(self, max_iterations: int, deadline: float | None) -> str:
        conv = self.conv
        nudges = 0
        last_sig, repeats = None, 0
        overflow_retries = 0
        time_warned = False
        used = 0
        while used < max_iterations:
            now = self.clock()
            if deadline is not None and now >= deadline:
                return "time_limit"
            if deadline is not None and not time_warned and deadline - now < 300:
                conv.add_user(prompts.TIME_NOTE.format(minutes=max(1, int((deadline - now) // 60))))
                time_warned = True
            used += 1
            self.it += 1
            it = self.it
            if conv.needs_compaction():
                conv.compact()
                if conv.needs_compaction():
                    conv.compact(aggressive=True)
            try:
                reply = self.llm.chat(conv.messages, self.tools, it)
            except ContextOverflow:
                overflow_retries += 1
                if overflow_retries > 3:
                    return "context_overflow"
                conv.compact(aggressive=True)
                used -= 1
                self.it -= 1
                continue
            except Exception as exc:  # noqa: BLE001 - the attempt ends, visibly, in the trace
                self.summary = f"model call failed: {type(exc).__name__}: {exc}"
                return "error"
            conv.observe_usage(reply.prompt_tokens)
            conv.add_assistant(reply.content, reply.tool_calls)

            if not reply.tool_calls:
                if reply.finish_reason == "length":
                    conv.add_user("Your reply was cut off at the output limit. Keep replies short and act through "
                                  "tool calls; write long files in several smaller edits.")
                    continue
                nudges += 1
                if nudges > 2:
                    return "no_tool_calls"
                conv.add_user(prompts.NO_TOOL_NUDGE)
                continue

            accepted = False
            sig = []
            for call in reply.tool_calls:
                args, err = parse_arguments(call.arguments)
                self.logger.tool_call(it, call.name, args if args is not None else call.arguments)
                if accepted:
                    text, is_err = "skipped: the task was already finished by done.", True
                elif err:
                    text, is_err = err, True
                elif call.name == "done":
                    text, is_err, accepted = self._handle_done(args)
                else:
                    text, is_err = self.toolbox.run(call.name, args)
                self.logger.tool_result(it, call.name, text, is_err)
                conv.add_tool(call.id, call.name, text)
                sig.append((call.name, json.dumps(args, sort_keys=True) if args is not None else call.arguments, text))
            if accepted:
                return "done"

            repeats = repeats + 1 if sig == last_sig else 0
            last_sig = sig
            if repeats >= 2:
                conv.add_user(prompts.LOOP_NUDGE.format(n=repeats + 1))
                repeats = 0
            left = max_iterations - used
            if left in (10, 3):
                conv.add_user(prompts.BUDGET_NOTE.format(left=left))
        return "max_iterations"
