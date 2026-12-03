# WSL2 — the Linux VM for the POSIX sandbox tests

The Windows run skips seven tests in `test_sandbox_integration.py` (A3 2, A4 2, A5 3): the real
`sandbox_server.py` over HTTP and the POSIX process-group kill. A WSL2 Ubuntu VM is enough to run them;
this is not a replacement for the Docker host or the GPU box in [`../README.md`](../README.md).

## Setup

From Windows:

```powershell
wsl -d Ubuntu
```

Inside WSL:

```bash
# A3/A4 write /work/repro_x.py in the sandbox test.
sudo mkdir -p /work && sudo chmod 777 /work

python3 -m venv /tmp/cs2680-venv
/tmp/cs2680-venv/bin/pip install -i https://pypi.tuna.tsinghua.edu.cn/simple pytest openai matplotlib

# A3/A4's repository-memory test invokes `python`; minimal Ubuntu images only ship `python3`.
mkdir -p /tmp/cs2680-bin
ln -sf /usr/bin/python3 /tmp/cs2680-bin/python
export PATH="/tmp/cs2680-bin:$PATH"
```

## Run

```bash
cd /path/to/harvard-cs2680          # the checkout root, in either repository
ROOT=$PWD
PY=/tmp/cs2680-venv/bin/python

(cd "$ROOT/assignment1" && "$PY" -m pytest -q tests)
(cd "$ROOT/assignment2" && "$PY" -m pytest -q tests)
(cd "$ROOT/assignment3/starter_code" && "$PY" -m pytest -q tests)
(cd "$ROOT/assignment4/starter_code" && "$PY" -m pytest -q tests)
(cd "$ROOT/assignment4/measure" && "$PY" -m pytest -q tests)
(cd "$ROOT/assignment5/starter_code" && "$PY" -m pytest -q tests)
```

Result on 2026-12-03 (Ubuntu on WSL2, Python 3.14.4, pytest 9.2.0):

| suite | result |
|---|---:|
| A1 lens | 10 passed |
| A2 loop | 17 passed |
| A3 opt + POSIX sandbox | 18 passed |
| A4 serve + POSIX sandbox | 18 passed |
| A4 measure | 4 passed |
| A5 stack + POSIX sandbox | 19 passed |
| **total** | **86 passed, 0 skipped** |

The seven POSIX cases are included in the A3/A4/A5 totals. Docker task containers, real model runs and GPU
serving are still pending; see [`../README.md`](../README.md) and [`../../VERIFICATION.md`](../../VERIFICATION.md).
