#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# One-shot deploy: start the server, wait for /health, print the served model.
# Suitable for a desktop launcher or a terminal.
#
#   ./deploy-qwen.sh
#   MAX_NUM_SEQS=1 MAX_LEN=524288 ./deploy-qwen.sh
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8000}"
TIMEOUT="${TIMEOUT:-180}"   # seconds

echo "Deploying Qwen4-35B-A3B (mixed checkpoint) ..."
"$REPO_DIR/serve-qwen4-mixed-032.sh"

echo
echo "Waiting for the server to become healthy (up to ~$((TIMEOUT / 60)) min) ..."
for _ in $(seq 1 $((TIMEOUT / 2))); do
  if curl -sf -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "Qwen4 healthy on http://127.0.0.1:${PORT}"
    if curl -sf -m 5 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
      curl -s -m 5 "http://127.0.0.1:${PORT}/v1/models" | python3 -c \
        "import sys,json; d=json.load(sys.stdin); [print('   model:', m.get('id'), '| max_model_len:', m.get('max_model_len')) for m in d.get('data',[])]" 2>/dev/null
    fi
    exit 0
  fi
  sleep 2
done

echo "Server did not become healthy in ${TIMEOUT}s. Recent logs:"
docker logs --tail 20 "${NAME:-qwen4-mixed}" 2>&1 | sed 's/^/   /'
exit 1
