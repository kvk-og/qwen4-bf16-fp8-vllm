#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Serve the Qwen4-35B-A3B mixed checkpoint (BF16 core + FP8 N-gram) on
# vLLM 0.32.1 / ROCm. Best-known working configuration for gfx1151 (Strix Halo).
#
#   ./serve-qwen4-mixed-032.sh                 # detached
#   DETACH=0 ./serve-qwen4-mixed-032.sh        # foreground
#   MAX_LEN=131072 MAX_NUM_SEQS=1 ./serve-qwen4-mixed-032.sh
#   REASONING_EFFORT=low ./serve-qwen4-mixed-032.sh
#
# Everything below is overridable from the environment; see README.md.
# Real-session decode, TTFT, and KV numbers: docs/FIELD-SESSIONS.md.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODEL_DIR="${MODEL_DIR:-$HOME/Qwen4-35B-A3B-BF16-FP8ngram}"
CFG_DIR="${CFG_DIR:-$REPO_DIR/config/qwen4cfg}"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-$REPO_DIR/config/chat_template.jinja}"
TRITON_CACHE="${TRITON_CACHE:-$HOME/triton-cache}"
IMAGE="${IMAGE:-rocm/vllm:latest}"
NAME="${NAME:-qwen4-mixed}"
PORT="${PORT:-8000}"
LOG_LEVEL="${LOG_LEVEL:-DEBUG}"
# false = N-gram in the GTT pool (recommended on unified memory); true = pinned host.
ENGRAM_CONFIG="${ENGRAM_CONFIG:-{\"cpu_offload\": false}}"
# Model card: 1M native context; reasoning <=262144, final <=131072. All bounded by
# --max-model-len, and by hardware KV-cache memory.
MAX_LEN="${MAX_LEN:-262144}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-2}"
KV_BYTES="${KV_BYTES:-12000000000}"
# auto (bf16) or fp8. Qwen4's QSA path requires a BF16 main KV cache, so fp8 is refused.
KV_DTYPE="${KV_DTYPE:-auto}"
# EAGER=1 -> --enforce-eager (no CUDA graphs); EAGER=0 -> allow CUDA graphs.
EAGER="${EAGER:-1}"
# MTP speculative decoding; tested slower on gfx1151, default disabled.
SPEC_CONFIG="${SPEC_CONFIG:-}"
# No dedicated qwen4 parser in vLLM 0.32.1; qwen3_xml matches Qwen4's XML tool-call format.
TOOL_PARSER="${TOOL_PARSER:-qwen3_xml}"
AUTO_TOOL_CHOICE="${AUTO_TOOL_CHOICE:-1}"
# qwen3 handles <think>...</think>, the convention Qwen4 uses.
REASONING_PARSER="${REASONING_PARSER:-qwen3}"
# Server-side default reasoning effort: off | low | high | xhigh. Empty = template default (high).
REASONING_EFFORT="${REASONING_EFFORT:-}"
# /dev/kfd and /dev/dri group ids. 44/render, 990/video on typical Ubuntu hosts;
# check with: stat -c '%g %n' /dev/kfd /dev/dri/renderD*
GROUP_A="${GROUP_A:-44}"
GROUP_B="${GROUP_B:-990}"

die() { echo "error: $*" >&2; exit 1; }

[[ -d "$MODEL_DIR" ]] || die "model dir not found: $MODEL_DIR
  Build the mixed checkpoint (scripts/merge-bf16-fp8ngram.py) or set MODEL_DIR=..."
[[ -f "$CFG_DIR/config.json" ]] || die "config not found: $CFG_DIR/config.json"
[[ -f "$CHAT_TEMPLATE" ]] || die "chat template not found: $CHAT_TEMPLATE"

mkdir -p "$TRITON_CACHE" 2>/dev/null || true

docker rm -f "$NAME" >/dev/null 2>&1 || true
[[ "${DETACH:-1}" == "1" ]] && MODE=(-d) || MODE=(-it --rm)

EAGER_ARG=()
[[ "$EAGER" == "1" ]] && EAGER_ARG=(--enforce-eager)
SPEC_ARG=()
[[ -n "$SPEC_CONFIG" ]] && SPEC_ARG=(--speculative-config "$SPEC_CONFIG")
TOOL_ARGS=()
[[ -n "$TOOL_PARSER" ]] && TOOL_ARGS+=(--tool-call-parser "$TOOL_PARSER")
[[ "$AUTO_TOOL_CHOICE" == "1" ]] && TOOL_ARGS+=(--enable-auto-tool-choice)
REASONING_ARGS=()
[[ -n "$REASONING_PARSER" ]] && REASONING_ARGS+=(--reasoning-parser "$REASONING_PARSER")
DEFAULT_KWARGS_ARGS=()
if [[ -n "$REASONING_EFFORT" ]]; then
  DEFAULT_KWARGS_ARGS=(--default-chat-template-kwargs "{\"reasoning_effort\":\"${REASONING_EFFORT}\"}")
fi

# KV per-token estimate (measured ~22 KB/token at BF16) for a human-readable bound.
KV_GI="$(( KV_BYTES / 1024 / 1024 / 1024 ))"
CTX_TOKENS_PER_SEQ="$(( KV_BYTES / 22000 ))"

echo "======================================================================"
echo "  Qwen4-35B-A3B (BF16 core + FP8 N-gram)  ·  vLLM 0.32.1"
echo "======================================================================"
printf "  %-18s %s\n" "image" "$IMAGE"
printf "  %-18s %s\n" "model" "$MODEL_DIR"
printf "  %-18s %s\n" "api" "http://127.0.0.1:${PORT}/v1"
printf "  %-18s %s\n" "max context" "${MAX_LEN} tokens"
printf "  %-18s %s\n" "max seqs" "${MAX_NUM_SEQS}  (concurrency cap; extra requests queue)"
printf "  %-18s %s bytes (${KV_GI} GiB, dtype=${KV_DTYPE})" "kv cache" "${KV_BYTES}"
printf "  %-18s %s tokens total (measured ~22 KB/token)\n" "kv capacity" "~${CTX_TOKENS_PER_SEQ}"
printf "  %-18s %s\n" "N-gram" "${ENGRAM_CONFIG}"
printf "  %-18s %s (auto-tool-choice ${AUTO_TOOL_CHOICE})\n" "tool parser" "${TOOL_PARSER}"
printf "  %-18s %s\n" "reasoning parser" "${REASONING_PARSER}"
printf "  %-18s %s\n" "reasoning default" "${REASONING_EFFORT:-<chat-template: high>}"
printf "  %-18s %s\n" "cudagraphs" "$([ "${EAGER}" == "0" ] && echo on || echo off)"
printf "  %-18s %s\n" "speculative" "${SPEC_CONFIG:-off}"
echo "======================================================================"

exec docker run "${MODE[@]}" --name "$NAME" \
  --device /dev/kfd --device /dev/dri --group-add "$GROUP_A" --group-add "$GROUP_B" \
  --security-opt seccomp=unconfined --ipc=host --network=host \
  -e VLLM_LOGGING_LEVEL="$LOG_LEVEL" \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v "$MODEL_DIR":/app/qwen4-mixed:ro \
  -v "$CFG_DIR":/app/qwen4cfg:ro \
  -v "$CHAT_TEMPLATE":/app/qwen4-chat.jinja:ro \
  -v "$TRITON_CACHE":/root/.triton \
  "$IMAGE" \
  vllm serve /app/qwen4-mixed \
    --served-model-name Qwen4-BF16-FP8 /app/qwen4-mixed \
    --hf-config-path /app/qwen4cfg \
    --trust-remote-code \
    --chat-template /app/qwen4-chat.jinja \
    --engram-config "$ENGRAM_CONFIG" \
    "${EAGER_ARG[@]}" \
    "${SPEC_ARG[@]}" \
    "${TOOL_ARGS[@]}" \
    "${REASONING_ARGS[@]}" \
    "${DEFAULT_KWARGS_ARGS[@]}" \
    --kv-cache-dtype "$KV_DTYPE" \
    --max-model-len "$MAX_LEN" --kv-cache-memory "$KV_BYTES" --max-num-seqs "$MAX_NUM_SEQS" \
    --port "$PORT"
