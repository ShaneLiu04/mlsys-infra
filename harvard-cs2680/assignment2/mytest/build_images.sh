#!/bin/bash
# docker build every mytest/ task image under the tag recorded in all_tasks.json (cs2680-mytest:<name>).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python3 -c "
import json
for iid, t in json.load(open('$HERE/all_tasks.json')).items():
    print(iid, t['docker_image'])
" | while read -r IID IMAGE; do
  echo "== $IMAGE" >&2
  docker build -q -t "$IMAGE" "$HERE/tasks/$IID" >&2
done
