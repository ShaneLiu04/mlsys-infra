"""Grade one mytest/ run: pytest -rA output + the task's fail_to_pass / pass_to_pass -> RESOLVED or not.

    python mytest/grade.py <instance_id> <pytest output file> [--json results.jsonl]

Same rule as SWE-bench Pro: resolved iff every fail_to_pass and every pass_to_pass test PASSED.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_LINE = re.compile(r"^(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS) (\S+::\S+)")


def outcomes(pytest_output: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in pytest_output.splitlines():
        m = _LINE.match(line.strip())
        if m:
            out.setdefault(m.group(2), m.group(1))
    return out


def grade(entry: dict, pytest_output: str) -> dict:
    got = outcomes(pytest_output)
    f2p, p2p = json.loads(entry["fail_to_pass"]), json.loads(entry["pass_to_pass"])
    f2p_bad = [t for t in f2p if got.get(t) != "PASSED"]
    p2p_bad = [t for t in p2p if got.get(t) != "PASSED"]
    return {"resolved": not f2p_bad and not p2p_bad,
            "fail_to_pass": [len(f2p) - len(f2p_bad), len(f2p)],
            "pass_to_pass": [len(p2p) - len(p2p_bad), len(p2p)],
            "still_failing": f2p_bad, "broken": p2p_bad}


def main(argv: list[str]) -> int:
    iid, output = argv[0], Path(argv[1]).read_text(encoding="utf-8", errors="replace")
    entry = json.loads((HERE / "task_test.json").read_text(encoding="utf-8"))[iid]
    r = {"instance_id": iid, **grade(entry, output)}
    if "--json" in argv:
        with open(argv[argv.index("--json") + 1], "a", encoding="utf-8") as fh:
            fh.write(json.dumps(r) + "\n")
    print(f"{iid}: {'RESOLVED' if r['resolved'] else 'unresolved'}  "
          f"fail_to_pass {r['fail_to_pass'][0]}/{r['fail_to_pass'][1]}  "
          f"pass_to_pass {r['pass_to_pass'][0]}/{r['pass_to_pass'][1]}")
    for t in r["still_failing"][:10]:
        print(f"  still failing: {t}")
    for t in r["broken"][:10]:
        print(f"  broken:        {t}")
    return 0 if r["resolved"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
