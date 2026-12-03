"""The harness's tools over the real HTTP sandbox (src/sandbox_server.py + src/sandbox.py), as in a run.

POSIX only (the server kills process groups) and it needs a writable /work, as inside a task container.
"""

import os
import socket
import subprocess
import sys
import tempfile
import time

import pytest

from src.harness import checks
from src.harness.tools import ToolBox
from src.sandbox import Sandbox, SandboxPathError

pytestmark = pytest.mark.skipif(os.name != "posix" or not os.access("/", os.W_OK) and not os.path.isdir("/work"),
                                reason="needs POSIX and a writable /work (run inside a container or as root)")


@pytest.fixture
def sandbox():
    root = tempfile.mkdtemp()
    subprocess.run("git init -q && printf 'x = 1\\n' > a.py && git add -A && "
                   "git -c user.email=t@t -c user.name=t commit -qm base", shell=True, cwd=root, check=True)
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


def test_tools_over_http(sandbox):
    tb = ToolBox(sandbox)
    text, err = tb.run("edit_file", {"path": "a.py", "old_string": "x = 1", "new_string": "x = 2"})
    assert not err and "x = 2" in text
    text, err = tb.run("bash", {"command": "arr=(1 2 3); echo ${#arr[@]}; set -o pipefail; false | true"})
    assert text.startswith("3") and err  # bash, not sh: arrays work and pipefail is honoured
    text, err = tb.run("read_file", {"path": "/etc/passwd"})
    assert err and "outside" in text
    with pytest.raises(SandboxPathError):
        sandbox.read_text("../../etc/passwd")
    tb.run("write_file", {"path": "/work/repro_x.py", "content": "print(1)\n"})
    assert checks.changed_files(tb.sh) == ["a.py"]


def test_exec_timeout_kills_the_group(sandbox):
    t0 = time.monotonic()
    r = sandbox.exec("sleep 30 & sleep 30; echo never", timeout_s=2)
    assert r["timed_out"] and time.monotonic() - t0 < 15
