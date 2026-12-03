"""Offline tests of the Assignment 5 agent against fakes of the course infrastructure (tests/fakes.py)."""

import ast
import json
import os

import pytest

from fakes import (A4_INSTRUCTION, FakeDispatcher, FakeTask, LocalSandbox, ScriptedClient, a4_instruction, call,
                   make_dir)
from src import config, task_prompts
from src.agentic_loop import Agent
from src.harness import checks

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DONE = call("done", summary="finished")


def make_agent(disp, client, workers=2, **kw):
    return Agent(disp, client=client, sandbox_factory=LocalSandbox, sleep=lambda s: None, workers=workers,
                 summary_path=None, **kw)


def read(d, rel):
    p = os.path.join(d, rel)
    return open(p, encoding="utf-8").read() if os.path.exists(p) else None


# -- instructions -------------------------------------------------------------------------------
def test_fake_template_is_run_all_s():
    tree = ast.parse(open(os.path.join(ROOT, "evaluation_scripts", "run_all.py"), encoding="utf-8").read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "A4_INSTRUCTION":
            assert ast.literal_eval(node.value) == A4_INSTRUCTION
            return
    pytest.fail("run_all.py has no A4_INSTRUCTION")


def test_parse_recovers_every_assignment4_task_s_fields():
    tasks = json.load(open(os.path.join(ROOT, "evaluation_scripts", "agent_task_input.json"), encoding="utf-8"))
    assert len(tasks) == 25
    for entry in tasks.values():
        text = a4_instruction("/app", entry.get("problem_statement", ""), entry.get("requirements", ""),
                              entry.get("interface", ""))
        spec = task_prompts.parse_instruction(text)
        assert spec.kind == "swe"
        assert spec.problem == entry["problem_statement"].strip()
        assert spec.requirements == entry.get("requirements", "").strip()
        assert spec.interface == entry.get("interface", "").strip()
        assert spec.constraints.startswith("Constraints:")
        if spec.interface and "No new interfaces" not in spec.interface:
            assert checks.interface_entries(spec.interface), entry["instance_id"]


def test_free_text_is_a_terminal_task():
    spec = task_prompts.parse_instruction("Install nginx and serve /srv/www on port 8080.\n")
    assert spec.kind == "terminal" and spec.problem.startswith("Install nginx") and not spec.interface


# -- Terminal-Bench tasks -----------------------------------------------------------------------
def test_terminal_task_needs_no_git_change_and_gets_one_verification():
    task = FakeTask("terminal", {"input.txt": "3 4\n"}, lambda d: read(d, "out.txt") == "7\n",
                    text="Write the sum of the numbers in input.txt to out.txt.")
    disp = FakeDispatcher([task])
    client = ScriptedClient({"TASK-0": [call("bash", command="awk '{print $1+$2}' input.txt > out.txt"), DONE,
                                        call("bash", command="cat out.txt"), DONE]})
    agent = make_agent(disp, client)
    agent.run()
    assert disp.results == {0: True}
    rec = agent.results[0]
    assert rec["kind"] == "terminal" and rec["reason"] == "done" and rec["turns"] == 4
    system = client.requests[0]["messages"][0]["content"]
    assert "Linux container" in system and "nohup" in system
    user = client.requests[0]["messages"][1]["content"]
    assert "<task>" in user and "minutes for this task" in user
    texts = [m.get("content", "") for m in client.requests[2]["messages"] if m["role"] == "tool"]
    assert any("verify the final state" in t for t in texts)
    tools = {t["function"]["name"]: t["function"]["description"] for t in client.requests[0].get("tools") or []} \
        if client.requests[0].get("tools") else {}
    del tools


def test_terminal_task_keeps_files_it_created_even_in_a_git_repository():
    files = {"README": "x\n"}

    def hidden(d):
        return os.path.getsize(os.path.join(d, "model.bin")) == 2048 and read(d, "notes.tmp") == "keep\n"

    task = FakeTask("terminal", files, hidden, text="Produce model.bin and notes.tmp in the working directory.")
    disp = FakeDispatcher([task])
    client = ScriptedClient({"TASK-0": [
        call("bash", command="git init -q . && head -c 2048 /dev/urandom > model.bin && echo keep > notes.tmp"),
        DONE, DONE]})
    agent = make_agent(disp, client)
    agent.run()
    assert disp.results == {0: True}
    assert agent.results[0]["removed"] == []


def test_terminal_registered_check_blocks_done_until_it_passes():
    task = FakeTask("terminal", {}, lambda d: read(d, "ready") == "yes\n", text="Create a file `ready` saying yes.")
    disp = FakeDispatcher([task])
    client = ScriptedClient({"TASK-0": [
        call("repro_check", name="ready", command="grep -qx yes ready"),
        DONE,                                                   # rejected: the check fails
        call("bash", command="echo yes > ready"), DONE, DONE]})  # verification once, then accepted
    agent = make_agent(disp, client)
    agent.run()
    assert disp.results == {0: True}
    assert agent.results[0]["reason"] == "done"


def test_task_time_limit_ends_the_loop_and_done_is_still_called():
    now = {"t": 0.0}
    clock = lambda: now["t"]  # noqa: E731

    def slow(messages):
        now["t"] += 100
        return call("bash", command="echo working")

    task = FakeTask("terminal", {}, lambda d: False, text="A long task.", time_limit_s=120)
    disp = FakeDispatcher([task], clock=clock)
    client = ScriptedClient({"TASK-0": [slow] * 10})
    agent = make_agent(disp, client, clock=clock)
    agent.run()
    rec = agent.results[0]
    assert rec["reason"] == "time_limit" and rec["turns"] == 1
    assert ("done", 0, "time_limit", 1) in disp.calls


def test_task_cap_shortens_a_long_task_limit(monkeypatch):
    monkeypatch.setattr(config, "TASK_CAP_S", 600)
    agent = make_agent(FakeDispatcher([]), ScriptedClient({}))
    assert agent.task_deadline({"time_limit_s": 12000}, 0.0) == 600 - config.END_MARGIN_S
    assert agent.task_deadline({"time_limit_s": 300}, 10.0) == 10 + 300 - config.END_MARGIN_S
    assert agent.task_deadline({"time_limit_s": None}, 0.0) == 600 - config.END_MARGIN_S
    assert agent.task_deadline({"time_limit_s": 20}, 0.0) == 30


# -- Assignment 4 tasks -------------------------------------------------------------------------
CALC = {"calc.py": "def add(a, b):\n    return a - b\n"}
FIX_ADD = call("edit_file", path="calc.py", old_string="return a - b", new_string="return a + b")


def calc_ok(d):
    return "return a + b" in (read(d, "calc.py") or "")


def test_swe_task_is_rejected_without_a_change_then_verified_once():
    task = FakeTask("swe", CALC, calc_ok, text="add() subtracts.")
    disp = FakeDispatcher([task])
    client = ScriptedClient({"TASK-0": [DONE, FIX_ADD, DONE, DONE]})
    agent = make_agent(disp, client)
    agent.run()
    assert disp.results == {0: True}
    rec = agent.results[0]
    assert rec["kind"] == "swe" and rec["reason"] == "done" and rec["turns"] == 4
    user = client.requests[0]["messages"][1]["content"]
    assert "<issue>" in user and "shallow clone" in user and "git rm" in user and "own independent work" in user
    texts = [m.get("content", "") for m in client.requests[1]["messages"] if m["role"] == "tool"]
    assert any("no changes" in t for t in texts)


def test_swe_task_interface_gap_is_reported_and_scratch_files_removed():
    iface = "Type: Function\nName: mul\nPath: calc.py\nInput: a, b\nOutput: product"
    task = FakeTask("swe", CALC, lambda d: "def mul" in (read(d, "calc.py") or "") and read(d, "scratch.py") is None,
                    text="Add mul().", interface=iface)
    disp = FakeDispatcher([task])
    add_mul = call("edit_file", path="calc.py", old_string="    return a + b\n",
                   new_string="    return a + b\n\n\ndef mul(a, b):\n    return a * b\n")
    client = ScriptedClient({"TASK-0": [
        call("write_file", path="scratch.py", content="print(1)\n"), FIX_ADD, DONE, DONE,   # verify, then gap
        add_mul, DONE]})
    agent = make_agent(disp, client)
    agent.run()
    assert disp.results == {0: True}
    assert agent.results[0]["removed"] == ["scratch.py"]
    texts = [m.get("content", "") for r in client.requests for m in r["messages"] if m["role"] == "tool"]
    assert any("interface lists names" in t and "mul" in t for t in texts)


# -- the run ------------------------------------------------------------------------------------
def test_max_live_refusals_are_retried_and_every_task_ends():
    tasks = [FakeTask("terminal", {}, lambda d: read(d, "x") is not None, text="Create x.") for _ in range(7)]
    disp = FakeDispatcher(tasks, max_live=2)
    client = ScriptedClient({f"TASK-{k}": [call("bash", command="touch x"), DONE, DONE] for k in range(7)})
    agent = make_agent(disp, client, workers=4)
    agent.run()
    assert disp.results == {k: True for k in range(7)}
    assert disp.max_live_seen <= 2 and disp.refusals > 0


def test_mixed_task_kinds_in_one_run():
    tasks = [FakeTask("swe", CALC, calc_ok, text="add() subtracts."),
             FakeTask("terminal", {}, lambda d: read(d, "x") is not None, text="Create x.")]
    disp = FakeDispatcher(tasks)
    client = ScriptedClient({"TASK-0": [FIX_ADD, DONE, DONE], "TASK-1": [call("bash", command="touch x"), DONE, DONE]})
    agent = make_agent(disp, client)
    agent.run()
    assert disp.results == {0: True, 1: True}
    assert {r["kind"] for r in agent.results.values()} == {"swe", "terminal"}


def test_shutdown_ends_the_run_without_hanging():
    tasks = [FakeTask("terminal", {}, lambda d: True, text="t") for _ in range(5)]
    disp = FakeDispatcher(tasks, shutdown_after=3)
    client = ScriptedClient({f"TASK-{k}": [DONE, DONE] for k in range(5)})
    agent = make_agent(disp, client, workers=2)
    agent.run()
    assert len(disp.calls) <= 6


def test_sandbox_failure_still_calls_done():
    class Broken(LocalSandbox):
        def exec(self, command, timeout_s, cwd=None):
            raise ConnectionError("sandbox gone")

    task = FakeTask("swe", CALC, calc_ok, text="add() subtracts.")
    disp = FakeDispatcher([task])
    agent = Agent(disp, client=ScriptedClient({}), sandbox_factory=Broken, sleep=lambda s: None, workers=1,
                  summary_path=None)
    agent.run()
    assert [c for c in disp.calls if c[0] == "done"] == [("done", 0, "error", 0)]


def test_model_id_and_terminal_tools(monkeypatch):
    from src.harness.tools import build_tools
    monkeypatch.setenv("CS2680_MODEL_STANDARD", "qwen-a5")
    assert config.model_id(config.TIER) == "qwen-a5"
    term = {t["function"]["name"]: t["function"]["description"] for t in build_tools("terminal", "/tmp")}
    swe = {t["function"]["name"]: t["function"]["description"] for t in build_tools("swe", "/work")}
    assert set(term) == set(swe)
    assert "working directory" in term["bash"] and "graded" in term["done"]
    assert "/work/" in swe["write_file"] and "/work" not in term["write_file"]


def test_make_dir_is_not_a_repository():
    d = make_dir({"a.txt": "1"})
    assert not os.path.exists(os.path.join(d, ".git"))
