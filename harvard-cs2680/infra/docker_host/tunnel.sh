#!/usr/bin/env bash
# Forward the GPU box's model server to this Docker host, on an address the course's egress-proxy container can
# reach (docker0), so that A3_API_UPSTREAM=http://172.17.0.1:${LOCAL_PORT}.
#
#   AUTODL_HOST=connect.xxx.seetacloud.com AUTODL_PORT=12345 bash infra/docker_host/tunnel.sh
#
# The SSH password is typed when ssh asks for it (or use a key in ~/.ssh): never put it in a file, a variable
# that is logged, or this repository. The tunnel reconnects if the connection drops.
set -euo pipefail

: "${AUTODL_HOST:?set AUTODL_HOST (the SSH host AutoDL shows)}"
: "${AUTODL_PORT:?set AUTODL_PORT (the SSH port AutoDL shows)}"
REMOTE_PORT="${REMOTE_PORT:-30000}"
LOCAL_PORT="${LOCAL_PORT:-30000}"
BIND="${BIND:-$(ip -4 addr show docker0 2>/dev/null | awk '/inet /{sub(/\/.*/, "", $2); print $2; exit}')}"
BIND="${BIND:-172.17.0.1}"

echo "== forwarding $BIND:$LOCAL_PORT -> $AUTODL_HOST (127.0.0.1:$REMOTE_PORT on the GPU box)"
echo "== then: export A3_API_UPSTREAM=http://$BIND:$LOCAL_PORT"
while true; do
  ssh -N -o ServerAliveInterval=30 -o ServerAliveCountMax=4 -o ExitOnForwardFailure=yes \
      -o StrictHostKeyChecking=accept-new \
      -L "$BIND:$LOCAL_PORT:127.0.0.1:$REMOTE_PORT" -p "$AUTODL_PORT" "root@$AUTODL_HOST" || true
  echo "== tunnel dropped at $(date -u +%T); reconnecting in 5 s"
  sleep 5
done
