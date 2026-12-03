"""Build one mytest/ task from a real bug fix in a local git repository.

    python mytest/build_task.py <task name> [<task name> ...]    (names from TASKS below; default: all)

For each task it writes, under mytest/tasks/<instance_id>/:
  src.tar.gz   the repository at the fix's parent commit (git archive; no history, no fix)
  Dockerfile   python image + dependencies + that checkout at /app, committed as one base commit
  gold.diff    the real fix, source files only
  test.diff    the fix's test changes; verify.sh applies it at grading time, it never enters the image
and records the task in mytest/task_test.json (fail_to_pass / pass_to_pass measured by running the
tests here at the base commit + test.diff, and at the fix commit) and in mytest/all_tasks.json.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = Path(os.environ.get("MYTEST_SOURCES", r"D:\STUDY"))

TASKS = {
    "arbiter-replay-cap": dict(
        repo="arbiter", commit="92db12742b926b4394bf34c10c421bbcc6e94668",
        deps="numpy pydantic pyyaml jsonschema fastapi httpx pytest", pythonpath="",
        tests=["tests/test_replay.py"],
        problem=(
            "Embodied-intelligence (EI) replays produced by `build_ei_replay` in `arbiter/sim/replay_ei.py` must "
            "never exceed the replay byte cap `replay_budget.MAX_BYTES` (256 KiB, measured with "
            "`replay_budget.canonical_size`), but today the only reaction to an oversized replay is to replace the "
            "frames with `{\"omitted\": true}`: a task whose IR has very many entities, or entity names and a "
            "`robot_profile` label that are thousands of characters long, still yields a replay well over the cap "
            "after the frames are gone. Make the builder keep shrinking such a replay until it fits: after omitting "
            "frames, drop entities from the end of the list (keeping an IR-order prefix and recording how many were "
            "dropped in `entities_dropped`), and if it is still too large, clip `summary.robot_profile` to a short "
            "prefix (64 characters); replays that already fit must be returned unchanged, and `truncated`/`omitted` "
            "must be true whenever anything was cut."),
    ),
    "arbiter-mobile-reach": dict(
        repo="arbiter", commit="819157c59828a878bae2fddbc6785d7e1462bb49",
        deps="numpy pydantic pyyaml jsonschema fastapi httpx pytest", pythonpath="",
        tests=["tests/test_mobile_base.py"],
        problem=(
            "The mobile-manipulator walker in `arbiter/sim/ei_mobile.py` only runs the arm's DH inverse-kinematics "
            "reach check for `pick`, `place` and `stack` steps, so other arm steps are never checked against where "
            "the base is parked: a plan that parks the base and then `close`s (or `open`s) a drawer 6 m behind it "
            "validates as passing. Every arm step that has explicit `waypoints` or a target entity must go through "
            "the same IK/velocity/torque checks as the fixed-base path and be rejected with "
            "`EI.physics.ik_unreachable` at that step's json path (`/plan/<i>`) when out of reach; an `approach` step "
            "without waypoints only cues the base (its target is the entity centroid) and must not be reach-checked "
            "itself, while an `approach` with waypoints must be."),
    ),
    "arbiter-safe-subdir": dict(
        repo="arbiter", commit="a511936d60680f471da78d42211e98cd8e48d4be",
        deps="numpy pydantic pyyaml jsonschema fastapi httpx pytest", pythonpath="",
        tests=["tests/test_training_execute.py"],
        problem=(
            "`run_training_execute` in `arbiter/training/dpo_sft_runner.py` accepts any `--out-dir` that resolves "
            "inside the allowed root, including the root itself or a directory that contains the dataset, the "
            "repository root or the AD/EI benchmark files, so staging and backup directories created next to the "
            "output can land outside the root and an overwrite can clobber protected inputs; also the "
            "`dataset_sha256` in the training summary re-reads the dataset file after training instead of hashing the "
            "bytes that were validated. Add `resolve_safe_subdir(path, allowed_root, protected=())` to "
            "`arbiter/utils/safe_io.py`, which behaves like `resolve_safe_path` but raises `ValueError` (message "
            "containing \"strict subdirectory\") when the path equals the root and `ValueError` (message containing "
            "\"protected\") when the path equals or contains any protected path; use it for the output directory with "
            "the dataset, the repository root and both benchmark paths protected, and compute `dataset_sha256` from "
            "the bytes read while scanning the dataset."),
    ),
    "arbiter-protocol-structure": dict(
        repo="arbiter", commit="99457a1ead0391a0841b164067987696b748e95d",
        deps="numpy pydantic pyyaml jsonschema fastapi httpx pytest", pythonpath="",
        tests=["tests/test_protocol_structure.py", "tests/test_protocol_registry.py", "tests/test_protocol_sync.py",
               "tests/test_ad_validators.py", "tests/test_protocol_alignment.py"],
        problem=(
            "`validate_against_protocol` in `arbiter/corpus/ad_protocols.py` only checks the scalar constraints of a "
            "protocol entry (speeds, gaps, friction, ...), so a scenario's protocol id is never checked against the "
            "scenario type the protocol defines: a plain straight car-following scenario (no junction, no paths, a "
            "cruising vehicle target) passes as Euro NCAP CCFtap, CCCscp, UN R157 lane change or C-NCAP CCRc, and the "
            "full `ADAdjudicationStack().validate` accepts it. Every protocol registry entry must also declare "
            "structure rules over the raw scenario, and `validate_against_protocol` must reject a scenario whose "
            "structure contradicts them."),
        requirements=(
            "- Each entry in `arbiter/corpus/protocols/*.json` (cncap, euroncap, unr157) gets a non-empty `structure` "
            "list; `registry.schema.json` must accept it and the built registry entry (`get_ad_protocol`, "
            "`list_ad_protocols`) must expose it as `entry[\"structure\"]` (a legacy alias returns the structure of the "
            "entry it pins). A rule is either `{\"field\", \"present\": bool, \"clause\"}` or "
            "`{\"field\", \"one_of\": [str, ...], \"clause\"}`; `clause` is a non-empty citation string. Structure "
            "rules are not graded and must not change any entry's verification level.\n"
            "- Fields and where they live in the scenario: `road.junction` -> `/road/junction`, `ego.path` -> "
            "`/ego/path`, `ego.path.kind` -> `/ego/path/kind`, `ego.lane_change` -> `/ego/lane_change`, `target.kind` "
            "-> `/actors/0/kind`, `target.maneuver` -> `/actors/0/maneuver`, `target.path` -> `/actors/0/path`, "
            "`target.path.kind` -> `/actors/0/path/kind`. When the target actor exists but has no `kind` / `maneuver` "
            "key, the IR defaults apply: kind `vehicle`, maneuver `cruise`.\n"
            "- Rejections are `Rejection(severity=\"error\", source=\"ad_protocol\")` with `json_path` set to the "
            "pointer above. A missing or null value that a rule requires (`present: true`, or any `one_of`) is "
            "`AD.protocol.missing_field` (limit `\"present\"` or the allowed value(s)). A value that is present but "
            "must be absent is `AD.protocol.out_of_range` (measured `\"present\"`, limit `\"absent\"`). A value outside "
            "`one_of`, or a non-string value, is `AD.protocol.out_of_range` with `measured` = the value (or its type "
            "name if not a string) and `limit` = the single allowed value, or `\"{a, b}\"` when several are allowed.\n"
            "- Rules per protocol (aliases inherit): every CCRs / CCRm entry (Euro NCAP C2C v4.3.1, Euro NCAP Frontal "
            "v1.2 2026, C-NCAP 2024 CCRs): target kind `vehicle`, maneuver `cruise`, no ego path, no target path, no "
            "ego lane change. Every CCRb: same but maneuver `brake`. Every CCFtap: junction present, ego path kind "
            "`turn`, target kind `vehicle`, target path kind `oncoming`. Every CCCscp: junction present, no ego path, "
            "target kind `vehicle`, target path kind `straight_crossing`. Every CPNA: target kind `pedestrian`, "
            "maneuver `cross`, no ego path, no target path. UN R157 cut-in: target kind `vehicle`, maneuver `cut_in`, "
            "no ego path, no ego lane change. UN R157 lane change: ego lane change present. C-NCAP 2027 CCRc: target "
            "kind `vehicle`, maneuver `cut_in`, no ego path, no ego lane change. C-NCAP car-to-car reference "
            "(`cncap-aeb-c2c-ref`): target kind `vehicle`, no ego path.\n"
            "- `validate_against_protocol` returns the scalar rejections followed by the structure rejections. All "
            "gold scenarios in `data/benchmarks/ad_scenarios.jsonl` must still produce no rejection for their "
            "protocol."),
        interface=(
            "New module `arbiter/corpus/ad_protocol_structure.py` with "
            "`structure_rejections(scenario: Any, entry: dict[str, Any]) -> list[Rejection]` (checks "
            "`entry.get(\"structure\", ())` against the scenario; `entry[\"clause_ref\"]` is cited in messages) and "
            "`STRUCTURE_PATHS: dict[str, tuple[str | int, ...]]` mapping each structure field to its key path."),
    ),
}

DOCKERFILE = """FROM python:3.11-slim
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends git ca-certificates \\
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir -q {deps}
ENV PYTHONDONTWRITEBYTECODE=1{pythonpath_env}
COPY src.tar.gz /tmp/src.tar.gz
RUN mkdir -p /app && tar -xzf /tmp/src.tar.gz -C /app && rm /tmp/src.tar.gz && cd /app \\
    && git init -q && git add -A && git -c user.email=task@local -c user.name=task commit -qm "base {base_short}"
WORKDIR /app
"""


def git(repo: Path, *args: str, **kw) -> str:
    # autocrlf off: the archive must carry the repository's LF bytes, or the Linux image gets CRLF files
    # that neither gold.diff nor test.diff applies to.
    return subprocess.run(["git", "-c", "core.autocrlf=false", "-C", str(repo), *args], check=True, capture_output=True, text=True,
                          encoding="utf-8", **kw).stdout


def run_tests(tree: Path, tests: list[str], pythonpath: str, allow_empty: bool = False) -> dict[str, str]:
    """{node id: outcome}. At the base commit a collection error (the tests import what the fix adds) is
    allowed: every test then counts as failing there."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    if pythonpath:
        env["PYTHONPATH"] = str(tree / "src")
    # A module that does not import at the base commit (it uses a name the fix adds) is skipped here, so the
    # rest still runs; its tests then count as failing at base.
    p = subprocess.run([sys.executable, "-m", "pytest", "-rA", "-q", "-p", "no:cacheprovider",
                        "--continue-on-collection-errors", *tests], cwd=tree,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    out = {}
    for line in p.stdout.splitlines():
        m = re.match(r"^(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS) (\S+::\S+)", line)
        if m:
            out[m.group(2)] = m.group(1)
    if not out and not allow_empty:
        raise RuntimeError(f"no test results in {tree}:\n{p.stdout[-3000:]}\n{p.stderr[-2000:]}")
    return out


def build(name: str) -> dict:
    t = TASKS[name]
    repo = STUDY / t["repo"]
    fix = t["commit"]
    base = git(repo, "rev-parse", f"{fix}^").strip()
    iid = f"mytest__{name}-{fix[:8]}"
    out = HERE / "tasks" / iid
    out.mkdir(parents=True, exist_ok=True)
    git(repo, "archive", "--format=tar.gz", "-o", str(out / "src.tar.gz"), base)
    changed = git(repo, "diff", "--name-only", base, fix).split()
    tests = [f for f in changed if f.startswith("tests/")]
    src = [f for f in changed if not f.startswith("tests/") and not f.startswith("docs/") and not f.endswith(".md")]
    (out / "gold.diff").write_text(git(repo, "diff", "--binary", base, fix, "--", *src), encoding="utf-8", newline="\n")
    (out / "test.diff").write_text(git(repo, "diff", "--binary", base, fix, "--", *tests), encoding="utf-8", newline="\n")
    env_line = f"\nENV PYTHONPATH={t['pythonpath']}" if t["pythonpath"] else ""
    (out / "Dockerfile").write_text(DOCKERFILE.format(deps=t["deps"], pythonpath_env=env_line, base_short=base[:8]),
                                    encoding="utf-8", newline="\n")

    with tempfile.TemporaryDirectory() as tmp:
        b, f = Path(tmp) / "base", Path(tmp) / "fix"
        git(repo, "worktree", "add", "--detach", "-f", str(b), base)
        git(repo, "worktree", "add", "--detach", "-f", str(f), fix)
        try:
            subprocess.run(["git", "-C", str(b), "apply", str(out / "test.diff")], check=True)
            before = run_tests(b, t["tests"], t["pythonpath"])
            after = run_tests(f, t["tests"], t["pythonpath"])
            subprocess.run(["git", "-C", str(b), "apply", str(out / "gold.diff")], check=True)
            with_gold = run_tests(b, t["tests"], t["pythonpath"])
            if with_gold != after:
                raise RuntimeError(f"{name}: gold.diff alone does not reproduce the fix commit's test results")
        finally:
            git(repo, "worktree", "remove", "--force", str(b))
            git(repo, "worktree", "remove", "--force", str(f))
    f2p = sorted(k for k, v in after.items() if v == "PASSED" and before.get(k) in ("FAILED", "ERROR", None))
    p2p = sorted(k for k, v in after.items() if v == "PASSED" and before.get(k) == "PASSED")
    if not f2p:
        raise RuntimeError(f"{name}: no fail_to_pass test")
    entry_agent = {"instance_id": iid, "repo": t["repo"], "base_commit": base,
                   "docker_image": f"cs2680-mytest:{name}", "problem_statement": t["problem"],
                   "requirements": t.get("requirements", ""), "interface": t.get("interface", "")}
    entry_test = {"before_repo_set_cmd": "git reset --hard HEAD\ngit clean -fd\ngit apply /mytest_task/test.diff",
                  "selected_test_files_to_run": json.dumps(t["tests"]),
                  "fail_to_pass": json.dumps(f2p), "pass_to_pass": json.dumps(p2p),
                  "test_env": json.dumps({"PYTHONPATH": t["pythonpath"]} if t["pythonpath"] else {})}
    print(f"{iid}: {len(f2p)} fail_to_pass, {len(p2p)} pass_to_pass, gold touches {src}")
    return {"agent": entry_agent, "test": entry_test}


def main(names: list[str]) -> None:
    all_path, test_path = HERE / "all_tasks.json", HERE / "task_test.json"
    agent = json.loads(all_path.read_text(encoding="utf-8")) if all_path.exists() else {}
    tests = json.loads(test_path.read_text(encoding="utf-8")) if test_path.exists() else {}
    for name in names or list(TASKS):
        e = build(name)
        agent[e["agent"]["instance_id"]] = e["agent"]
        tests[e["agent"]["instance_id"]] = e["test"]
    all_path.write_text(json.dumps(agent, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    test_path.write_text(json.dumps(tests, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
