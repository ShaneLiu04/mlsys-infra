"""The agentic loop: ask the model, run the tools it asks for, feed the results back, repeat.

Departures from the handout's minimal loop, each because a plain loop failed on real runs:
- `done` is verified, not trusted: the harness re-runs the registered reproduction checks and looks
  at `git status`; a failing check or an empty change is sent back (at most `max_done_rejects` times).
- A reply without tool calls is nudged back to work twice before the run ends as `no_tool_calls`.
- Tool calls are paired with exactly one result each, even malformed ones and those after `done`.
- Identical repeated calls trigger a hint to change approach.
- The prompt is compacted only past a threshold (prefix-cache friendly), and once more on overflow.
- Turn and wall-clock budgets, with a warning shortly before the turn budget runs out.
"""

from __future__ import annotations

import json
import time

from . import prompts
from .context import Conversation
from .llm import ContextOverflow
from .tools import TOOLS, parse_arguments


class AgentLoop:
    def __init__(self, llm, toolbox, logger, *, workdir: str, max_iterations: int = 150, deadline: float | None = None,
                 compact_at: int = 90_000, max_done_rejects: int = 2, tools=None, system: str | None = None,
                 user_template: str | None = None, change_probe=None, clock=time.monotonic):
        self.llm = llm
        self.toolbox = toolbox
        self.logger = logger
        self.workdir = workdir
        self.max_iterations = max_iterations
        self.deadline = deadline
        self.compact_at = compact_at
        self.max_done_rejects = max_done_rejects
        self.tools = tools or TOOLS
        self.system = system or prompts.SYSTEM
        self.user_template = user_template or prompts.USER
        self.change_probe = change_probe or self._git_changes
        self.clock = clock
        self.done_rejects = 0
        self.summary = ""
        self.conv: Conversation | None = None

    # -- done verification -----------------------------------------------------------------------
    def _git_changes(self) -> str | None:
        r = self.toolbox.ws.exec("git status --porcelain --ignore-submodules 2>/dev/null | head -50", timeout_s=60)
        if r.get("exit_code") not in (0, None):
            return None  # not a git repository: cannot tell
        return r["output"].strip()

    def _handle_done(self, args: dict) -> tuple[str, bool, bool]:
        """Returns (text for the model, is_error, accepted)."""
        self.summary = str(args.get("summary", ""))[:4000]
        if self.done_rejects >= self.max_done_rejects:
            return "done accepted.", False, True
        changes = self.change_probe()
        if changes is not None and not changes:
            self.done_rejects += 1
            return prompts.DONE_REJECT_NO_CHANGE, True, False
        failures = [(n, out) for n, ok, out in self.toolbox.run_all_checks() if not ok]
        if failures:
            self.done_rejects += 1
            text = "\n".join(f"- {n}:\n{out[-1500:]}" for n, out in failures)
            return prompts.DONE_REJECT_CHECKS.format(failures=text), True, False
        return "done accepted.", False, True

    # -- the loop ------------------------------------------------------------------------------------
    def run(self, problem: str, extra: str = "") -> tuple[str, int]:
        self.conv = conv = Conversation(self.system.format(workdir=self.workdir),
                                        self.user_template.format(problem=problem, extra=extra, workdir=self.workdir),
                                        compact_at=self.compact_at)
        nudges = 0
        last_sig, repeats = None, 0
        it = 0
        overflow_retries = 0
        while it < self.max_iterations:
            if self.deadline is not None and self.clock() >= self.deadline:
                return "time_limit", it
            it += 1
            if conv.needs_compaction():
                conv.compact()
                if conv.needs_compaction():
                    conv.compact(aggressive=True)
            try:
                reply = self.llm.chat(conv.messages, self.tools, it)
            except ContextOverflow:
                overflow_retries += 1
                if overflow_retries > 3:
                    return "context_overflow", it
                conv.compact(aggressive=True)
                it -= 1
                continue
            except Exception as exc:  # noqa: BLE001 - the run ends, visibly, in the trace
                self.summary = f"model call failed: {type(exc).__name__}: {exc}"
                return "error", it
            conv.observe_usage(reply.prompt_tokens)
            conv.add_assistant(reply.content, reply.tool_calls)

            if not reply.tool_calls:
                if reply.finish_reason == "length":
                    conv.add_user("Your reply was cut off at the output limit. Keep replies short and act through "
                                  "tool calls; write long files in several smaller edits.")
                    continue
                nudges += 1
                if nudges > 2:
                    return "no_tool_calls", it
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
                return "done", it

            repeats = repeats + 1 if sig == last_sig else 0
            last_sig = sig
            if repeats >= 2:
                conv.add_user(prompts.LOOP_NUDGE.format(n=repeats + 1))
                repeats = 0
            left = self.max_iterations - it
            if left in (10, 3):
                conv.add_user(prompts.BUDGET_NOTE.format(left=left))
        return "max_iterations", it
