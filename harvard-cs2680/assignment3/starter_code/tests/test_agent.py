"""Offline tests of the madsOpt agent against a fake dispatcher, local sandboxes and a scripted model."""

import json
import os

import pytest

from fakes import FakeDispatcher, FakeTask, LocalSandbox, ScriptedClient, call, make_repo
from src import config
from src.agentic_loop import Agent
from src.config import Step
from src.harness import checks
from src.harness.tools import ToolBox

CALC = {"calc.py": "def add(a, b):\n    return a - b\n\n\ndef mul(a, b):\n    return a / b\n"}


def calc_test(d):
    text = open(os.path.join(d, "calc.py"), encoding="utf-8").read()
    failed = ("return a + b" not in text.split("def mul")[0]) + ("return a * b" not in text)
    return failed, 2


FIX_ADD = call("edit_file", path="calc.py", old_string="return a - b", new_string="return a + b")
FIX_MUL = call("edit_file", path="calc.py", old_string="return a / b", new_string="return a * b")
DONE = call("done", summary="fixed")
PLAN3 = [Step("standard", 20, 30), Step("standard", 10, 10), Step("expert", 10, 10)]


@pytest.fixture(autouse=True)
def models(monkeypatch):
    monkeypatch.setenv("CS2680_MODEL_EXPERT", "m-expert")
    monkeypatch.setenv("CS2680_MODEL_STANDARD", "m-standard")
    monkeypatch.setenv("CS2680_MODEL_STARTER", "m-starter")


def make_agent(disp, client, plan=PLAN3, workers=5, **kw):
    return Agent(disp, client=client, sandbox_factory=LocalSandbox, plan=plan, workers=workers, sleep=lambda s: None,
                 summary_path=None, **kw)


def calls_of(disp, op, k=None):
    return [c for c in disp.calls if c[0] == op and (k is None or c[1] == k)]


def test_solved_on_first_attempt_is_evaluated_once_and_closed():
    disp = FakeDispatcher([FakeTask(CALC, calc_test)])
    client = ScriptedClient({"TASK-0": [[FIX_ADD, FIX_MUL], DONE]})
    agent = make_agent(disp, client)
    agent.run()
    assert disp.results[0] == {"tests_failed": 0, "tests_total": 2}
    assert len(calls_of(disp, "evaluate")) == 1 and len(calls_of(disp, "continue")) == 0
    assert agent.results[0]["solved"] and calls_of(disp, "done")[0][2] == "done"


def test_failing_grade_continues_the_same_conversation_with_feedback():
    disp = FakeDispatcher([FakeTask(CALC, calc_test)])
    client = ScriptedClient({"TASK-0": [FIX_ADD, DONE, FIX_MUL, DONE]})
    agent = make_agent(disp, client)
    agent.run()
    assert [c[0] for c in disp.calls if c[0] != "next_task"] == ["extract", "evaluate", "continue", "extract",
                                                                 "evaluate", "done"]
    second = [r for r in client.requests if "were graded" in json.dumps(r["messages"]) or
              "was graded" in json.dumps(r["messages"])]
    assert second, "the grading feedback must reach the model"
    msgs = second[0]["messages"]
    assert "1 of 2 failed" in msgs[-1]["content"]
    assert any(m.get("tool_calls") for m in msgs), "attempt 2 keeps attempt 1's conversation"
    assert second[0]["model"] == "m-standard"
    assert agent.results[0]["solved"]


def test_escalates_to_expert_and_does_not_evaluate_the_last_attempt():
    disp = FakeDispatcher([FakeTask(CALC, calc_test)])
    client = ScriptedClient({"TASK-0": [FIX_ADD, DONE, DONE, FIX_MUL, DONE]})
    agent = make_agent(disp, client)
    agent.run()
    assert len(calls_of(disp, "evaluate")) == 2
    assert client.requests[-1]["model"] == "m-expert"
    assert disp.results[0]["tests_failed"] == 0  # done() graded the expert attempt's patch
    assert agent.results[0]["solved"]


def test_expert_attempt_is_skipped_once_the_expert_budget_is_spent(monkeypatch):
    monkeypatch.setattr(config, "EXPERT_BUDGET_USD", 0.0)
    disp = FakeDispatcher([FakeTask(CALC, calc_test)])
    client = ScriptedClient({"TASK-0": [FIX_ADD, DONE, DONE, FIX_MUL, DONE]})
    agent = make_agent(disp, client)
    agent.run()
    assert all(r["model"] != "m-expert" for r in client.requests)
    assert not agent.results[0]["solved"] and len(agent.results[0]["attempts"]) == 2


def test_never_more_than_five_live_and_every_task_closed():
    tasks = [FakeTask(CALC, calc_test) for _ in range(8)]
    disp = FakeDispatcher(tasks)
    client = ScriptedClient({f"TASK-{k}": [[FIX_ADD, FIX_MUL], DONE] for k in range(8)})
    agent = make_agent(disp, client, workers=5)
    agent.run()
    assert disp.max_live_seen <= 5
    assert sorted(c[1] for c in calls_of(disp, "done")) == list(range(8))
    assert all(r["solved"] for r in agent.results.values())


def test_done_is_rejected_until_the_interface_names_exist():
    iface = "- Path: `pkg/util.py` - Name: slugify - Type: function - Input: s (str) - Output: str"
    files = {"pkg/__init__.py": "", "pkg/core.py": "X = 1\n"}

    def hidden(d):
        ok = os.path.exists(os.path.join(d, "pkg/util.py")) and "def slugify" in open(os.path.join(d, "pkg/util.py")).read()
        return (0 if ok else 3), 3

    disp = FakeDispatcher([FakeTask(files, hidden, problem="TASK-0 add slugify", interface=iface)])
    client = ScriptedClient({"TASK-0": [
        call("edit_file", path="pkg/core.py", old_string="X = 1", new_string="X = 2"), DONE,
        call("write_file", path="pkg/util.py", content="def slugify(s):\n    return s.lower()\n"), DONE]})
    agent = make_agent(disp, client)
    agent.run()
    rejected = [r for r in client.requests if "interface lists names" in json.dumps(r["messages"])]
    assert rejected and "pkg/util.py does not exist" in json.dumps(rejected[0]["messages"])
    assert agent.results[0]["solved"]


def test_done_is_rejected_when_a_changed_python_file_does_not_parse():
    disp = FakeDispatcher([FakeTask(CALC, calc_test)])
    client = ScriptedClient({"TASK-0": [
        call("edit_file", path="calc.py", old_string="return a - b", new_string="return a + b +"), DONE,
        call("edit_file", path="calc.py", old_string="return a + b +", new_string="return a + b"), FIX_MUL, DONE]})
    agent = make_agent(disp, client)
    agent.run()
    assert any("does not build" in json.dumps(r["messages"]) for r in client.requests)
    assert agent.results[0]["solved"]


def test_scratch_files_and_binaries_never_reach_the_patch():
    d = make_repo({"a.py": "x = 1\n"})
    sb = LocalSandbox("", d)
    for name, data in {"repro_issue.py": b"print(1)\n", "new_module.py": b"y = 2\n", "app.test": b"\x7fELF\x00\x01",
                       "tool": b"\x00\x01\x02\x03", "empty_init.py": b""}.items():
        with open(os.path.join(d, name), "wb") as f:
            f.write(data)
    tb = ToolBox(sb)
    removed = checks.clean_untracked(tb.sh)
    assert sorted(removed) == ["app.test", "repro_issue.py", "tool"]
    left = sb.exec("git ls-files --others --exclude-standard", 30)["output"].split()
    assert sorted(left) == ["empty_init.py", "new_module.py"]


def test_test_commands_of_one_task_become_notes_for_the_next_task_of_the_repo():
    disp = FakeDispatcher([FakeTask(CALC, calc_test), FakeTask(CALC, calc_test)])
    probe = call("bash", command="python -c 'print(\"pytest-like run ok\")' # pytest -q tests/test_calc.py")
    client = ScriptedClient({"TASK-0": [probe, [FIX_ADD, FIX_MUL], DONE], "TASK-1": [[FIX_ADD, FIX_MUL], DONE]})
    agent = make_agent(disp, client, workers=1)
    agent.run()
    first_t1 = next(r for r in client.requests if "TASK-1" in r["messages"][1]["content"])
    user = first_t1["messages"][1]["content"]
    assert "<repository_notes>" in user and "pytest -q tests/test_calc.py" in user
    first_t0 = next(r for r in client.requests if "TASK-0" in r["messages"][1]["content"])
    assert "<repository_notes>" not in first_t0["messages"][1]["content"]


def test_no_further_attempt_when_the_run_deadline_is_near(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(config, "RUN_LIMIT_S", 3600)
    monkeypatch.setattr(config, "SAFETY_S", 0)
    monkeypatch.setattr(config, "MIN_ATTEMPT_S", 600)

    def fix_slowly(messages):
        now[0] += 3200  # attempt 1 ends with less than MIN_ATTEMPT_S left in the run
        return FIX_ADD

    disp = FakeDispatcher([FakeTask(CALC, calc_test)])
    client = ScriptedClient({"TASK-0": [fix_slowly, DONE, FIX_MUL, DONE]})
    agent = make_agent(disp, client, clock=lambda: now[0])
    agent.run()
    assert len(calls_of(disp, "evaluate")) == 0 and len(calls_of(disp, "done")) == 1
    assert disp.results[0]["tests_failed"] == 1  # the half-fixed patch was still graded by done()


def test_a_crashing_sandbox_still_ends_the_task_with_done():
    class Boom(LocalSandbox):
        n = 0

        def exec(self, command, timeout_s, cwd=None):
            Boom.n += 1
            if Boom.n > 3:
                raise ConnectionError("sandbox gone")
            return super().exec(command, timeout_s, cwd)

    disp = FakeDispatcher([FakeTask(CALC, calc_test)])
    client = ScriptedClient({"TASK-0": [call("bash", command="ls"), FIX_ADD, DONE]})
    agent = Agent(disp, client=client, sandbox_factory=Boom, plan=PLAN3, workers=1, sleep=lambda s: None,
                  summary_path=None)
    agent.run()
    assert len(calls_of(disp, "done")) == 1


def test_dispatcher_shutdown_stops_every_worker():
    tasks = [FakeTask(CALC, calc_test) for _ in range(10)]
    disp = FakeDispatcher(tasks, shutdown_after=12)
    client = ScriptedClient({f"TASK-{k}": [[FIX_ADD, FIX_MUL], DONE] for k in range(10)})
    agent = make_agent(disp, client)
    agent.run()  # returns instead of hanging or raising
    assert disp.next_k < 10


def test_interface_entries_cover_both_course_formats():
    inline = ("- Path: `openlibrary/mocks/mock_infobase.py` - Name: MockSite.regex_ilike - Type: method - Input: self\n"
              "- Path: internal/metrics/metrics.go - Name: GetExporter - Type: function - Input: ctx")
    assert checks.interface_entries(inline) == [("openlibrary/mocks/mock_infobase.py", "regex_ilike"),
                                                ("internal/metrics/metrics.go", "GetExporter")]
    blocks = ("- Path: `lib/benchmark/linear.go`\n\n- Name: `linear.go`\n\n- Type: file\n\n- Input: NA\n\n"
              "- Path: `lib/benchmark/linear.go`\n\n- Name: `Linear`\n\n- Type: struct\n\n- Input: NA\n")
    assert checks.interface_entries(blocks) == [("lib/benchmark/linear.go", ""), ("lib/benchmark/linear.go", "Linear")]
    name_first = ("Type: Function\nName: mul\nPath: calc.py\nInput: a, b\n\n"
                  "Type: Class\nName: Matrix\nPath: pkg/matrix.py\nInput: rows\n")
    assert checks.interface_entries(name_first) == [("calc.py", "mul"), ("pkg/matrix.py", "Matrix")]
    assert checks.interface_entries("No new interfaces are introduced") == []


def test_interface_entries_on_this_task_set_are_plausible():
    path = os.path.join(os.path.dirname(__file__), "..", "evaluation_scripts", "agent_task_input.json")
    tasks = json.load(open(path, encoding="utf-8"))
    for t in tasks.values():
        n_paths = t["interface"].lower().count("path:")
        entries = checks.interface_entries(t["interface"])
        assert len(entries) == n_paths, t["instance_id"]
        for p, ident in entries:
            assert "/" in p or "." in p
            assert ident == "" or (ident.isidentifier() and ident not in ("go", "py", "ts", "js")), (p, ident)


def test_inflight_gate_caps_concurrent_model_requests_over_all_tasks(monkeypatch):
    import threading
    import time as _time
    monkeypatch.setattr(config, "MAX_INFLIGHT", 2)
    monkeypatch.setattr(config, "THINKING", "off")
    state = {"now": 0, "peak": 0}
    lock = threading.Lock()
    tasks = [FakeTask(CALC, calc_test) for _ in range(6)]
    disp = FakeDispatcher(tasks)
    client = ScriptedClient({f"TASK-{k}": [[FIX_ADD, FIX_MUL], DONE] for k in range(6)})
    inner = client.create

    def slow_create(**kw):
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        end = _time.monotonic() + 2
        while state["now"] < 2 and _time.monotonic() < end:   # hold the slot until a second request overlaps
            _time.sleep(0.01)
        _time.sleep(0.05)
        try:
            assert kw["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
            return inner(**kw)
        finally:
            with lock:
                state["now"] -= 1

    client.chat.completions.create = slow_create
    agent = make_agent(disp, client, workers=6)
    agent.run()
    assert state["peak"] == 2
    assert all(r["solved"] for r in agent.results.values())


def test_plan_parsing_and_model_ids():
    assert config.parse_plan("standard:90:30, expert:20:10") == [Step("standard", 90, 30.0), Step("expert", 20, 10.0)]
    assert config.model_id("expert") == "m-expert"
    assert config.price_table()["m-standard"] == config.PRICES["standard"]
