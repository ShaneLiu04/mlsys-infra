# Assignment 1 write-up (self-study)

> This repository is a self-study rebuild of Harvard CS2680, not a graded submission. Claude Code was not available on the build machine, so the live runs below used the `mock` backend (real file reads and real test runs, scripted choices), and the page was built with an AI coding agent in Cursor.

## 1. What I built

Mads-Lens is a single page in front of a headless agent. You choose a directory and type a request. Every event of the agent's stream then appears as it arrives:
- assistant prose, rendered as markdown;
- each tool call, with its input and a status that starts as a spinner and becomes ✓ or ✕ when the matching `tool_result` arrives;
- the result itself, folded after 12 lines.

Subagent events nest under the `Task` call that spawned them, and an outline of every call sits beside the dialogue. A follow-up resumes the same session. A finished run shows its cost, duration and turns, and a failed run shows why.

![run in progress](docs/screenshot-running.png)

Improvements beyond the seven features:
- a stop button (`Esc`);
- a working-tree diff panel;
- tool-specific views: a red/green diff for edits, the command for Bash, a checklist for TodoWrite;
- per-call wall time and a live run timer;
- an outline filter;
- auto-follow that pauses when you scroll up;
- loss-free reload and reconnect, because the stream resumes from an event index;
- the agent's stderr in a collapsed panel;
- token-gated access for non-local binding.

## 2. What I learned

1. **How an agent run is shaped.** The first fix-the-bug run made 5 tool calls. Two of them, the test runs, took about 1.8 s each, while each read or edit took about 0.7 s. The test runs dominated wall time, and their output was the longest: 15 lines of pytest traceback. That is why a fixed folding threshold matters more for Bash than for Read. I set the threshold by line count and by bytes, because a minified file is one huge line.
2. **Pitfall: pairing and ordering.** A `tool_use` and its `tool_result` share an id. Subagent events reference their parent through `parent_tool_use_id`, and the parent's `tool_use` always arrives first. A page that only appends cannot nest anything, so the renderer keeps a map from tool id to its card and its children container. The other trap is a run that ends while a call is still pending, for example after a stop. Without an explicit "interrupted" state, the spinner turns forever and looks like a hung agent.
3. **Lesson: build against replay.** Recorded streams in `fixtures/` made the edit-and-check loop instant. Live runs were still needed for two things replay cannot show: rendering as events arrive, and session resume with a real session id. I would record the fixtures first next time, before writing any rendering code.

## 3. One thing I would change about Claude Code

The stream reports cost and turns only in the final `result` event. A long run therefore shows no running cost. Emitting a cumulative usage figure with each assistant event would let a frontend show spend while the run is still going.
