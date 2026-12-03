# Assignment 1: Mads-Lens

A web page that drives a headless coding agent and shows its trajectory as it happens. The server is Python's standard library only, and the page is plain HTML, CSS and JavaScript with no build step and no CDN.

```bash
python server.py --backend claude     # real Claude Code: claude -p ... --output-format stream-json --verbose
python server.py --backend replay     # plays fixtures/*.jsonl; the prompt's keyword (basic/subagent/error) picks the file
python server.py --backend mock       # scripted stand-in with real tool results, for machines without Claude Code
# then open http://127.0.0.1:8765/
```

- The default working directory is `scratch/minicsv`, a fresh git copy of `demo_template/`, a small CSV parser with one real bug (doubled quotes inside a quoted field) and a pytest suite. Running `python reset_demo.py` restores it.
- `--permission` sets the flag that auto-approves tools. The default is `--dangerously-skip-permissions`, which is meant for the scratch directory only. A narrower example is `--permission "--allowedTools Edit Bash(pytest:*)"`.
- The server removes `ANTHROPIC_API_KEY` from the agent's environment, so a run uses the stored Claude login and never bills an API account by accident.
- Binding to anything other than localhost requires `--token` (or `LENS_TOKEN`). Requests then need the token through `?token=` on the first load, which sets a cookie, or through the `X-Lens-Token` header.

## The seven features

| Feature | Where |
| --- | --- |
| Submit a prompt | Composer at the bottom. You choose the directory in the top bar, and a new run can start as soon as the last one ends. |
| Live trajectory | Server-Sent Events, one per agent event, rendered on arrival. Assistant text goes through `static/markdown.js`, which escapes the text first and then renders the markdown. |
| Tool results | Each result attaches to its call. Output past 12 lines or 2.4 KB is folded, with a "show all N lines (M hidden, K KB)" toggle. |
| Status | Each call shows a spinner while pending, then ✓ or a red ✕. If the run ends first, it shows "interrupted". The run itself shows a RUNNING, FINISHED, FAILED or STOPPED pill, with a red banner giving the reason. |
| Continue | "continue session" sends `--resume <session_id>`. The session id comes from the init and result events. |
| Numbers | After a run: cost, duration, turns, API time, tokens in/out, and the tool-call count. |
| Tree | Events whose `parent_tool_use_id` names a `Task`/`Agent` call nest under that call, which folds on click and folds itself when its subagent made more than 6 calls. The outline sidebar lists every call with indentation and status dots, and jumps to a call when clicked. On a narrow window it becomes an overlay. |

## Beyond the required features

- **Stop** button, also bound to `Esc`. It terminates the agent process, and the run ends as STOPPED.
- **Diff** panel showing `git diff` of the working directory, with intent-to-add for new files, colored by hunk.
- Tool-specific input views:
  - Bash shows the command.
  - Edit and MultiEdit show a red/green diff.
  - Write shows the new content.
  - TodoWrite shows a checklist.
  - Task shows the subagent's prompt.
- Per-call wall time, a live run timer, and a server-measured wall clock for each run.
- A filter box over the outline (`/` focuses it), plus `Ctrl+Enter` to run.
- Auto-follow while you are at the bottom. If you scroll up, a "new events" button appears instead of the page jumping.
- Reloading the page restores every run, because the server keeps every event and the event stream can resume from any index (`?from=N` or `Last-Event-ID`). A dropped connection reconnects the same way.
- The agent's stderr appears in a collapsed panel, so an agent crash is never silent.

## Tests

```bash
python -m pytest -q tests        # 10 tests: streaming, tool pairing, resume, subagent nesting, failures, stop, replay, token, static path
python record_fixtures.py        # regenerate fixtures/ from the mock backend
```

With Claude Code installed, record real fixtures with `claude -p "<task>" --output-format stream-json --verbose > fixtures/basic.jsonl` and replay them.

Screenshots from the mock backend are in `docs/`:
- `screenshot-running.png` shows a run in progress, with a pending Edit and a failing test run.
- `screenshot-subagent.png` shows the nested subagent tree, the outline and the numbers.
- `screenshot-followup-fail.png` shows a resumed session and a failed run caused by a bad directory.
