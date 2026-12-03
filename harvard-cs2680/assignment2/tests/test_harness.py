import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

import madsLoop  # noqa: E402
from fakes import APIConnectionError, FakeClient, ListLogger, call, raw_call  # noqa: E402
from src.agentic_loop import AgentLoop  # noqa: E402
from src.context import Conversation  # noqa: E402
from src.llm import LLM, salvage_tool_calls  # noqa: E402
from src.tools import ToolBox, clip  # noqa: E402
from src.trace import RunLogger  # noqa: E402
from src.workspace import LocalWorkspace  # noqa: E402

PY = sys.executable.replace("\\", "/")


@pytest.fixture()
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    (r / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    g = ["git", "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run(["git", "init", "-q"], cwd=r, check=True)
    subprocess.run(g + ["add", "-A"], cwd=r, check=True)
    subprocess.run(g + ["commit", "-qm", "base"], cwd=r, check=True)
    (tmp_path / "scratch").mkdir()
    return r


def make(repo, steps, logger=None, **kw):
    ws = LocalWorkspace(str(repo), scratch_roots=(str(repo.parent / "scratch"),))
    logger = logger or ListLogger()
    llm = LLM(FakeClient(steps), "fake-model", logger, sleep=lambda s: None)
    return AgentLoop(llm, ToolBox(ws, syntax_check=False), logger, workdir=str(repo), **kw), logger, llm


def check_cmd(repo):
    return f'"{PY}" -c "import sys; sys.path.insert(0, \'.\'); import calc; sys.exit(0 if calc.add(2, 3) == 5 else 1)"'


def test_happy_path_registers_check_edits_and_finishes(repo):
    steps = [
        call("search", pattern="def add"),
        call("read_file", path="calc.py"),
        call("repro_check", name="add", command=check_cmd(repo)),
        call("edit_file", path="calc.py", old_string="return a - b", new_string="return a + b"),
        call("done", summary="fixed add"),
    ]
    loop, log, _ = make(repo, steps)
    reason, it = loop.run("add() subtracts")
    assert (reason, it) == ("done", 5)
    assert "return a + b" in (repo / "calc.py").read_text()
    results = [a for n, a in log.events if n == "tool_result"]
    assert "fails now, as expected" in results[2][2]
    assert results[-1][2] == "done accepted."


def test_done_without_changes_is_rejected_then_accepted(repo):
    steps = [call("done", summary="nothing"),
             call("edit_file", path="calc.py", old_string="a - b", new_string="a + b"),
             call("done", summary="now")]
    loop, log, _ = make(repo, steps)
    assert loop.run("x")[0] == "done"
    res = [a[2] for n, a in log.events if n == "tool_result"]
    assert "no changes" in res[0] and res[-1] == "done accepted."


def test_done_with_failing_check_is_sent_back(repo):
    steps = [call("repro_check", name="add", command=check_cmd(repo)),
             call("edit_file", path="calc.py", old_string="a - b", new_string="a * b"),
             call("done", summary="wrong fix"),
             call("edit_file", path="calc.py", old_string="a * b", new_string="a + b"),
             call("done", summary="right fix")]
    loop, log, _ = make(repo, steps)
    assert loop.run("x") == ("done", 5)
    res = [a[2] for n, a in log.events if n == "tool_result"]
    assert "still fail" in res[2]


def test_done_rejections_are_bounded(repo):
    loop, log, _ = make(repo, [call("done")] * 5, max_done_rejects=2)
    assert loop.run("x") == ("done", 3)


def test_no_tool_calls_is_nudged_then_ends(repo):
    loop, log, llm = make(repo, ["thinking...", "still thinking", "bye"])
    assert loop.run("x") == ("no_tool_calls", 3)
    second = llm.client.chat.completions.requests[1]
    assert second[-1]["role"] == "user" and "without calling a tool" in second[-1]["content"]


def test_every_tool_call_gets_exactly_one_result(repo):
    steps = [[call("bash", command="echo hi"), raw_call("read_file", "{not json"), call("nope")],
             [call("done", summary="s"), call("bash", command="echo after")]]
    steps.insert(1, call("edit_file", path="calc.py", old_string="a - b", new_string="a + b"))
    loop, log, llm = make(repo, steps)
    loop.run("x")
    msgs = loop.conv.messages
    ids = [tc["id"] for m in msgs if m["role"] == "assistant" for tc in m.get("tool_calls", [])]
    answered = [m["tool_call_id"] for m in msgs if m["role"] == "tool"]
    assert ids == answered
    tool_msgs = {m["tool_call_id"]: m["content"] for m in msgs if m["role"] == "tool"}
    assert "not valid JSON" in tool_msgs["call_2"] and "unknown tool" in tool_msgs["call_3"]
    assert "already finished" in tool_msgs["call_6"]


def test_retry_is_logged_with_backoff(repo):
    steps = [APIConnectionError("reset"), call("edit_file", path="calc.py", old_string="a - b", new_string="a + b"),
             call("done")]
    loop, log, _ = make(repo, steps)
    assert loop.run("x")[0] == "done"
    retries = [a for n, a in log.events if n == "api_retry"]
    assert len(retries) == 1 and retries[0][0] == 1 and "APIConnectionError" in retries[0][1]


def test_repeated_identical_calls_get_a_hint(repo):
    loop, log, llm = make(repo, [call("bash", command="echo same")] * 4 + [call("done")] * 3)
    loop.run("x")
    sent = [m["content"] for req in llm.client.chat.completions.requests for m in req if m["role"] == "user"]
    assert any("same tool call" in s for s in sent)


def test_max_iterations_and_budget_warning(repo):
    loop, log, llm = make(repo, [call("bash", command=f"echo {i}") for i in range(30)], max_iterations=12)
    assert loop.run("x") == ("max_iterations", 12)
    last = llm.client.chat.completions.requests[-1]
    assert any("turns remain" in (m.get("content") or "") for m in last if m["role"] == "user")


def test_edit_tool_messages(repo):
    ws = LocalWorkspace(str(repo), scratch_roots=())
    tb = ToolBox(ws, syntax_check=False)
    (repo / "dup.py").write_text("x = 1\nx = 1\n")
    text, err = tb.run("edit_file", {"path": "dup.py", "old_string": "x = 1", "new_string": "x = 2"})
    assert err and "occurs 2 times" in text and "[1, 2]" in text
    text, err = tb.run("edit_file", {"path": "calc.py", "old_string": "     2\t    return a - b", "new_string": "    return a + b"})
    assert not err, text  # the read_file line-number prefix is tolerated
    text, err = tb.run("edit_file", {"path": "calc.py", "old_string": "return  a + b", "new_string": "y"})
    assert err and "not found" in text
    text, err = tb.run("read_file", {"path": "../outside.txt"})
    assert err and "outside" in text


def test_read_file_pages_long_files(repo):
    (repo / "long.txt").write_text("\n".join(f"line {i}" for i in range(1, 1001)))
    tb = ToolBox(LocalWorkspace(str(repo), scratch_roots=()), syntax_check=False)
    text, _ = tb.run("read_file", {"path": "long.txt"})
    assert "lines 1-400 of 1000" in text and "start_line=401" in text
    text, _ = tb.run("read_file", {"path": "long.txt", "start_line": 990})
    assert text.splitlines()[-1].endswith("line 1000")


def test_bash_reports_exit_code_and_timeout(repo):
    tb = ToolBox(LocalWorkspace(str(repo), scratch_roots=()), syntax_check=False)
    text, err = tb.run("bash", {"command": "echo out; exit 3"})
    assert err and "[exit code 3]" in text
    text, err = tb.run("bash", {"command": "sleep 5", "timeout": 1})
    assert err and "timed out" in text


def test_clip_keeps_head_and_tail():
    s = "A" * 5000 + "MIDDLE" + "Z" * 5000
    c = clip(s, 1000)
    assert c.startswith("A") and c.endswith("Z") and "elided" in c and "MIDDLE" not in c


def test_salvage_qwen_xml_tool_call():
    content = ("Let me look.\n<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n"
               "<parameter=timeout>\n30\n</parameter>\n</function>\n</tool_call>")
    rest, calls = salvage_tool_calls(content)
    assert rest == "Let me look." and calls[0].name == "bash"
    assert json.loads(calls[0].arguments) == {"command": "ls -la", "timeout": 30}


def test_compaction_elides_old_outputs_but_keeps_pairs():
    conv = Conversation("sys", "user", compact_at=1000, keep_recent=2)
    from src.llm import ToolCall
    for i in range(6):
        conv.add_assistant("", [ToolCall(f"c{i}", "bash", "{}")])
        conv.add_tool(f"c{i}", "bash", "x" * 5000)
    assert conv.needs_compaction()
    saved = conv.compact()
    tools = [m for m in conv.messages if m["role"] == "tool"]
    assert saved > 15000 and len(tools) == 6
    assert all("elided" in m["content"] for m in tools[:4]) and tools[-1]["content"] == "x" * 5000


def test_trace_schema_is_exact(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    lg = RunLogger(True)
    lg.run_start("m", "/app")
    lg.api_request(1, 10, 2, 12, "m")
    lg.api_retry(1, "e", 2.0)
    lg.tool_call(1, "bash", {"command": "ls"})
    lg.tool_result(1, "bash", "out", False)
    lg.run_end("done", 1)
    lg.close()
    lines = [json.loads(l) for f in (tmp_path / "madsLoop_logs").iterdir() for l in f.read_text().splitlines()]
    want = {"run_start": {"model_id", "workdir"},
            "api_request": {"iteration", "prompt_tokens", "completion_tokens", "total_tokens"},
            "api_retry": {"iteration", "error", "backoff_s"},
            "tool_call": {"iteration", "tool_name", "arguments"},
            "tool_result": {"iteration", "tool_name", "result", "is_error"},
            "run_end": {"reason", "num_iterations"}}
    for line in lines:
        assert set(line) - {"timestamp", "event"} == want[line["event"]]


def test_parse_task_decodes_json_encoded_fields():
    spec = json.dumps({"problem_statement": json.dumps("# Title\nBug"), "requirements": json.dumps("- do x"),
                       "interface": "No new interfaces are introduced"})
    p, r, i = madsLoop.parse_task(spec)
    assert p == "# Title\nBug" and r == "- do x" and i.startswith("No new")
    assert madsLoop.parse_task('"plain\\nstatement"') == ("plain\nstatement", "", "")
    assert madsLoop.parse_task("just text") == ("just text", "", "")
