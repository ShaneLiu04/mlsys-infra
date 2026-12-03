import json
import sys
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import server  # noqa: E402
from lens.mock_agent import MockAgent  # noqa: E402
from reset_demo import reset  # noqa: E402


@pytest.fixture()
def workdir(tmp_path):
    return reset(tmp_path / "minicsv")


def serve(backend, cwd, **kw):
    lens = server.Lens(backend, kw.get("replay", [str(HERE / "fixtures" / "basic.jsonl")]), 50.0,
                       "claude-does-not-exist", [], str(cwd))
    lens.mock_pace = kw.get("pace", 0.02)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(lens, kw.get("token")))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return lens, srv, f"http://127.0.0.1:{srv.server_address[1]}"


def post(url, body, headers=None):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.load(r)


def events(base, run_id, timeout=60):
    out = []
    with urllib.request.urlopen(f"{base}/api/runs/{run_id}/events", timeout=timeout) as r:
        for raw in r:
            line = raw.decode().rstrip("\n")
            if line.startswith("data: "):
                ev = json.loads(line[6:])
                if ev:
                    out.append(ev)
            if line.startswith("event: eof"):
                break
    return out


def test_mock_fix_flow_streams_paired_tool_calls(workdir):
    lens, srv, base = serve("mock", workdir)
    run_id = post(f"{base}/api/runs", {"prompt": "fix the failing test", "cwd": str(workdir)})["run_id"]
    evs = events(base, run_id)
    srv.shutdown()
    kinds = [e["type"] for e in evs]
    assert kinds[0] == "system" and kinds[-2] == "result" and evs[-1]["subtype"] == "run_end"
    uses = [b["id"] for e in evs if e["type"] == "assistant" for b in e["message"]["content"] if b["type"] == "tool_use"]
    results = [b["tool_use_id"] for e in evs if e["type"] == "user" for b in e["message"]["content"]]
    assert uses and sorted(uses) == sorted(results)
    assert evs[-1]["status"] == "finished"
    first_test, last_test = [b for e in evs if e["type"] == "user" for b in e["message"]["content"]][0], \
        [b for e in evs if e["type"] == "user" for b in e["message"]["content"]][-1]
    assert first_test["is_error"] and not last_test["is_error"]  # the scripted fix turns the suite green
    assert 'buf.append(\'"\')' in (workdir / "minicsv" / "parser.py").read_text()


def test_resume_keeps_session_and_context(workdir):
    lens, srv, base = serve("mock", workdir)
    r1 = post(f"{base}/api/runs", {"prompt": "list the files", "cwd": str(workdir)})["run_id"]
    e1 = events(base, r1)
    sid = e1[0]["session_id"]
    r2 = post(f"{base}/api/runs", {"prompt": "what did I ask in the previous turn?", "cwd": str(workdir), "session_id": sid})["run_id"]
    e2 = events(base, r2)
    srv.shutdown()
    assert e2[0]["session_id"] == sid
    assert "list the files" in e2[-2]["result"]


def test_subagent_events_carry_parent_id(workdir):
    lens, srv, base = serve("mock", workdir)
    rid = post(f"{base}/api/runs", {"prompt": "use a subagent to survey this directory", "cwd": str(workdir)})["run_id"]
    evs = events(base, rid)
    srv.shutdown()
    task = next(b for e in evs if e["type"] == "assistant" for b in e["message"]["content"]
                if b["type"] == "tool_use" and b["name"] == "Task")
    children = [e for e in evs if e.get("parent_tool_use_id") == task["id"]]
    assert len(children) >= 4
    assert all(e.get("parent_tool_use_id") is None for e in evs if e["type"] == "result")


def test_bad_directory_fails_visibly(workdir):
    lens, srv, base = serve("mock", workdir)
    rid = post(f"{base}/api/runs", {"prompt": "hello", "cwd": str(workdir / "nope")})["run_id"]
    evs = events(base, rid)
    srv.shutdown()
    assert evs[-1]["status"] == "failed" and "does not exist" in evs[-1]["error"]


def test_missing_claude_binary_fails_visibly(workdir):
    lens, srv, base = serve("claude", workdir)
    rid = post(f"{base}/api/runs", {"prompt": "hello", "cwd": str(workdir)})["run_id"]
    evs = events(base, rid)
    srv.shutdown()
    assert evs[-1]["status"] == "failed" and "cannot find" in evs[-1]["error"]


def test_agent_error_result_marks_run_failed(workdir):
    lens, srv, base = serve("mock", workdir)
    rid = post(f"{base}/api/runs", {"prompt": "explain the crash error", "cwd": str(workdir)})["run_id"]
    evs = events(base, rid)
    srv.shutdown()
    assert any(b.get("is_error") for e in evs if e["type"] == "user" for b in e["message"]["content"])
    assert evs[-1]["status"] == "failed"


def test_stop_ends_the_run(workdir):
    lens, srv, base = serve("mock", workdir)
    lens.mock_pace = 0.3
    rid = post(f"{base}/api/runs", {"prompt": "use a subagent to survey and fix the bug", "cwd": str(workdir)})["run_id"]
    time.sleep(1.0)
    post(f"{base}/api/runs/{rid}/stop", {})
    evs = events(base, rid)
    srv.shutdown()
    assert evs[-1]["status"] == "stopped"


def test_replay_backend_and_resumable_stream(workdir):
    lens, srv, base = serve("replay", workdir)
    rid = post(f"{base}/api/runs", {"prompt": "basic", "cwd": str(workdir)})["run_id"]
    full = events(base, rid)
    with urllib.request.urlopen(f"{base}/api/runs/{rid}/events?from=3", timeout=10) as r:
        tail = [json.loads(l.decode()[6:]) for l in r if l.startswith(b"data: ") and l.strip() != b"data: {}"]
    srv.shutdown()
    assert full[-1]["status"] == "finished"
    assert tail == full[3:]


def test_token_is_required_when_set(workdir):
    lens, srv, base = serve("mock", workdir, token="s3cret")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(f"{base}/api/runs", timeout=5)
    assert e.value.code == 401
    with urllib.request.urlopen(urllib.request.Request(f"{base}/api/runs", headers={"X-Lens-Token": "s3cret"}), timeout=5) as r:
        assert json.load(r) == []
    srv.shutdown()


def test_static_files_do_not_escape_the_folder(workdir):
    lens, srv, base = serve("mock", workdir)
    with urllib.request.urlopen(f"{base}/", timeout=5) as r:
        assert b"Mads-Lens" in r.read()
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(f"{base}/..%2fserver.py", timeout=5)
    srv.shutdown()
