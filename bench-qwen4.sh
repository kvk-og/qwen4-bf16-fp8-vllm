#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Benchmark a running Qwen4 mixed-model server with `vllm bench serve`.
#
# This is steady-state throughput. Real-session decode, TTFT, and KV numbers are
# in docs/FIELD-SESSIONS.md; compare the two before quoting a figure.
#
#   ./bench-qwen4.sh
#   NUM_PROMPTS=64 MAX_CONCURRENCY=2 MODEL_DIR=$HOME/Qwen4-35B-A3B-BF16-FP8ngram ./bench-qwen4.sh
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODEL="${MODEL:-/app/qwen4-mixed}"          # served model id (or the alias Qwen4-BF16-FP8)
BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
NUM_PROMPTS="${NUM_PROMPTS:-32}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-2}"
# Any image with a matching `vllm bench` is fine; keep it in the 0.32.x line.
IMAGE="${IMAGE:-rocm/vllm:latest}"
# Tokenizer source (the merged checkpoint directory on the host).
MODEL_DIR="${MODEL_DIR:-$HOME/Qwen4-35B-A3B-BF16-FP8ngram}"
GROUP_A="${GROUP_A:-44}"
GROUP_B="${GROUP_B:-990}"

[[ -d "$MODEL_DIR" ]] || { echo "error: model dir not found: $MODEL_DIR" >&2; exit 1; }

echo ">>> bench model=$MODEL prompts=$NUM_PROMPTS concurrency=$MAX_CONCURRENCY"
echo ">>> steady-state; real-session numbers: docs/FIELD-SESSIONS.md"

exec docker run --rm --network=host \
  --device /dev/kfd --device /dev/dri --group-add "$GROUP_A" --group-add "$GROUP_B" \
  --security-opt seccomp=unconfined \
  -v "$MODEL_DIR":/app/m:ro \
  --entrypoint vllm \
  "$IMAGE" \
  bench serve \
    --backend openai \
    --base-url "$BASE_URL" \
    --model "$MODEL" \
    --tokenizer /app/m \
    --trust-remote-code \
    --num-prompts "$NUM_PROMPTS" \
    --max-concurrency "$MAX_CONCURRENCY"
