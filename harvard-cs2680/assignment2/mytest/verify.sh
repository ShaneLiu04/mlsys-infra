#!/bin/bash
# Grade a model patch on one mytest/ task, or check the task itself with its gold fix.
#
#   bash mytest/build_images.sh                          # once: docker build every task image
#   bash mytest/verify.sh <instance_id> <patch.diff>     # grade a madsLoop patch
#   bash mytest/verify.sh <instance_id> --gold           # sanity: the real fix must be RESOLVED
#   bash mytest/verify.sh <instance_id> --empty          # sanity: no change must be unresolved
#
# Mirrors the SWE-bench Pro grader: fresh container from the task image, apply the patch with test files
# dropped (the agent may not edit the graded tests), run before_repo_set_cmd (reset + apply test.diff),
# run selected_test_files_to_run, compare with fail_to_pass / pass_to_pass. Appends to mytest/results.jsonl.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IID="${1:?usage: verify.sh <instance_id> <patch.diff|--gold|--empty>}"
PATCH_ARG="${2:?usage: verify.sh <instance_id> <patch.diff|--gold|--empty>}"
TASK_DIR="$HERE/tasks/$IID"
[[ -d "$TASK_DIR" ]] || { echo "error: no task $IID under $HERE/tasks" >&2; exit 2; }

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
case "$PATCH_ARG" in
  --gold)  cp "$TASK_DIR/gold.diff" "$WORK/model.diff" ;;
  --empty) : > "$WORK/model.diff" ;;
  *)       cp "$PATCH_ARG" "$WORK/model.diff" ;;
esac

read -r IMAGE < <(python3 -c "import json; print(json.load(open('$HERE/all_tasks.json'))['$IID']['docker_image'])")
python3 - "$HERE/task_test.json" "$IID" "$WORK" <<'EOF'
import json, sys
entry = json.load(open(sys.argv[1]))[sys.argv[2]]
open(f"{sys.argv[3]}/before.sh", "w").write(entry["before_repo_set_cmd"] + "\n")
open(f"{sys.argv[3]}/tests.txt", "w").write(" ".join(json.loads(entry["selected_test_files_to_run"])))
EOF

docker run --rm --network none \
  -v "$TASK_DIR:/mytest_task:ro" -v "$WORK:/grade" \
  "$IMAGE" bash -c '
    set -e
    cd /app
    # Test-file edits in the model patch are dropped: the graded tests come from test.diff only.
    if [ -s /grade/model.diff ]; then
      git apply --exclude="tests/*" --exclude="*/tests/*" --whitespace=nowarn /grade/model.diff \
        || { echo "PATCH_APPLY_FAILED" > /grade/pytest.txt; exit 0; }
      git -c user.email=g@l -c user.name=g add -A && git -c user.email=g@l -c user.name=g commit -qm model
    fi
    bash /grade/before.sh
    python -m pytest -rA -q -p no:cacheprovider --continue-on-collection-errors $(cat /grade/tests.txt) \
      > /grade/pytest.txt 2>&1 || true'

if grep -q PATCH_APPLY_FAILED "$WORK/pytest.txt"; then
  echo "$IID: unresolved (patch does not apply)"
  echo "{\"instance_id\": \"$IID\", \"resolved\": false, \"error\": \"patch_apply_failed\"}" >> "$HERE/results.jsonl"
  exit 1
fi
python3 "$HERE/grade.py" "$IID" "$WORK/pytest.txt" --json "$HERE/results.jsonl"
