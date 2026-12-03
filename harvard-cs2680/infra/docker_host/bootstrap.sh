#!/usr/bin/env bash
# Prepare a Linux machine with Docker to run the course harness (run_all.py) for Assignments 2-5.
# Ubuntu 22.04/24.04; run as a user with sudo. Idempotent.
#
#   bash infra/docker_host/bootstrap.sh            # packages + checks
#   bash infra/docker_host/bootstrap.sh --images   # also pull/build every assignment's task images (large: ~100 GB)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

need() { command -v "$1" > /dev/null; }

if ! need docker; then
  echo "== installing docker"
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER" || true
  echo "   (log out and in again for the docker group, or the harness uses sudo -n -E docker)"
fi
for p in python3 git curl jq; do need "$p" || sudo apt-get install -y "$p"; done
python3 -m pip install -q --user openai pytest tomli 2>/dev/null || true

echo "== checks"
docker info --format '{{.ServerVersion}} {{.Driver}} cpus={{.NCPU}} mem={{.MemTotal}}' 2>/dev/null ||
  sudo -n docker info --format '{{.ServerVersion}} {{.Driver}} cpus={{.NCPU}} mem={{.MemTotal}}'
df -h /var/lib/docker 2>/dev/null | tail -1 || df -h / | tail -1
ip -4 addr show docker0 | awk '/inet /{print "docker0", $2}'

if [ "${1:-}" = "--images" ]; then
  for a in assignment2 assignment3/starter_code assignment4/starter_code assignment5/starter_code; do
    s="$REPO/$a/evaluation_scripts/prepare_images.sh"
    [ -f "$s" ] && { echo "== $a: prepare_images.sh"; (cd "$REPO/$a" && bash "$s"); }
  done
  [ -f "$REPO/assignment2/mytest/build_images.sh" ] && (cd "$REPO/assignment2" && bash mytest/build_images.sh)
fi

echo "== offline test suites"
for a in assignment3 assignment4 assignment5; do
  (cd "$REPO/$a/starter_code" && python3 -m pytest -q -p no:cacheprovider tests 2>&1 | tail -1 | sed "s/^/$a: /")
done
(cd "$REPO/assignment2" && python3 -m pytest -q -p no:cacheprovider tests 2>&1 | tail -1 | sed 's/^/assignment2: /')
(cd "$REPO/assignment4/measure" && python3 -m pytest -q -p no:cacheprovider tests 2>&1 | tail -1 | sed 's/^/a4 measure: /')
echo "== next: infra/docker_host/tunnel.sh, then the per-assignment run commands in infra/README.md"
