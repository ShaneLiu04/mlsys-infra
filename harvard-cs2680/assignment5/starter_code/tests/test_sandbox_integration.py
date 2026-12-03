"""The harness's tools over the real HTTP sandbox (src/sandbox_server.py + src/sandbox.py), as in a run.

POSIX only: the server kills process groups. Assignment 5's server allows any path, so a Terminal-Bench task can
write where its instruction says.
"""

import os
import socket
import subprocess
import sys
import tempfile
import time

import pytest

from src.harness.tools import ToolBox
from src.sandbox import Sandbox

pytestmark = pytest.mark.skipif(os.name != "posix", reason="the sandbox server needs POSIX process groups")


@pytest.fixture
def sandbox():
    root = tempfile.mkdtemp()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = os.path.join(os.path.dirname(__file__), "..", "src", "sandbox_server.py")
    proc = subprocess.Popen([sys.executable, server, "--root", root, "--port", str(port)], stderr=subprocess.DEVNULL)
    sb = Sandbox(f"http://127.0.0.1:{port}", root)
    for _ in range(50):
        try:
            sb.health()
            break
        except OSError:
            time.sleep(0.1)
    yield sb
    proc.kill()


def test_any_path_and_bash(sandbox):
    tb = ToolBox(sandbox)
    outside = os.path.join(tempfile.mkdtemp(), "out.txt")
    text, err = tb.run("write_file", {"path": outside, "content": "ok\n"})
    assert not err and open(outside).read() == "ok\n"
    text, err = tb.run("bash", {"command": "arr=(1 2 3); echo ${#arr[@]}"})
    assert text.startswith("3") and not err


def test_redirected_background_job_returns_at_once(sandbox):
    t0 = time.monotonic()
    r = sandbox.exec("nohup sleep 20 > /tmp/a5_bg.log 2>&1 < /dev/null & echo started", timeout_s=30)
    assert "started" in r["output"] and time.monotonic() - t0 < 5


def test_exec_timeout_kills_the_group(sandbox):
    t0 = time.monotonic()
    r = sandbox.exec("sleep 30 & sleep 30; echo never", timeout_s=2)
    assert r["timed_out"] and time.monotonic() - t0 < 15
