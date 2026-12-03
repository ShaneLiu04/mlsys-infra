"""Keep the agent harness identical across Assignments 3, 4 and 5.

assignment3/starter_code/src/harness is the canonical copy; each assignment's leaderboard zips its own src/, so
the package is copied, not imported across folders. Per-assignment behaviour lives in each src/config.py and
src/agentic_loop.py, never in harness/.

    python tools/sync_harness.py           # copy A3's harness into A4 and A5
    python tools/sync_harness.py --check   # exit 1 if any copy differs (run before committing)
"""

from __future__ import annotations

import filecmp
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "assignment3", "starter_code", "src", "harness")
DESTS = [os.path.join(ROOT, f"assignment{n}", "starter_code", "src", "harness") for n in (4, 5)]


def modules(d: str) -> list[str]:
    return sorted(f for f in os.listdir(d) if f.endswith(".py")) if os.path.isdir(d) else []


def main() -> int:
    check = "--check" in sys.argv[1:]
    stale = []
    for dest in DESTS:
        for name in sorted(set(modules(SRC)) | set(modules(dest))):
            a, b = os.path.join(SRC, name), os.path.join(dest, name)
            if os.path.exists(a) and os.path.exists(b) and filecmp.cmp(a, b, shallow=False):
                continue
            stale.append(os.path.relpath(b, ROOT))
            if check:
                continue
            os.makedirs(dest, exist_ok=True)
            if os.path.exists(a):
                shutil.copyfile(a, b)
            else:
                os.remove(b)
    for path in stale:
        print(("differs: " if check else "synced: ") + path)
    return 1 if check and stale else 0


if __name__ == "__main__":
    sys.exit(main())
