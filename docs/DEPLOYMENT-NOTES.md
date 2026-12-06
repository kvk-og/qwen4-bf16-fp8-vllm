# Deployment notes

How the Qwen4-35B-A3B deployment on gfx1151 got to a working state, including the
attempts that failed. Useful if something here needs re-litigating later.

## Target

Run Qwen4-35B-A3B on an AMD Strix Halo (Ryzen AI MAX+ 395, gfx1151, 128 GB
unified LPDDR5X) at full BF16 quality — no quantization of the core — with tool
calling and thinking working.

## Hardware and host

| Item | Value |
|---|---|
| SoC / GPU | Ryzen AI MAX+ 395 / Radeon 8060S, gfx1151 (RDNA3.5) |
| Memory | 128 GB LPDDR5X unified; GTT ≈ 122.7 GiB after tuning |
| UMA carveout | 0.5 GiB (minimum) — weights live in GTT |
| Kernel params | `amd_iommu=off amdgpu.gttsize=126976 ttm.pages_limit=32505856` |
| FP8 hardware | none — `platform.supports_fp8() == False` |

## Checkpoints

| Path | Size | Role |
|---|---|---|
| BF16 release | ~113.7 GB | core weights source |
| FP8 release | 57 GB | N-gram table + tokenizer source |
| mixed `Qwen4-35B-A3B-BF16-FP8ngram` | 86.77 GiB | served checkpoint |

The merged checkpoint is built by `scripts/merge-bf16-fp8ngram.py`: BF16 tensors
for everything except the N-gram embedding, whose 128 shards and `weight_scale`
are taken verbatim from the FP8 release; `config.json` marks only the N-gram as
FP8 (the MoE expert blocks are added to `modules_to_not_convert`).

At serve time `--hf-config-path` points at `config/qwen4cfg`, a `qwen4_exp` rewrite
with ~850 `modules_to_not_convert` entries, and `--trust-remote-code` handles the
tokenizer.

## Attempt timeline

### FP8 deployment — failed

1. The FP8 download had stalled at 32/33 shards; resumed with `hf download`.
2. vLLM 0.32.1: `NotImplementedError: No FP8 MoE backend supports the deployment
   configuration`.
3. vLLM 0.35: selected `TritonExperts [fp8]`, loaded the model, then
   `torch.AcceleratorError: CUDA error: device kernel image is invalid`
   (`hipErrorInvalidImage`) when the FP8 MoE kernel ran.
4. Root cause: gfx1151 has no FP8 tensor cores. Every FP8 path (dense ScaledMM and
   fused MoE, including Triton) is gated behind `supports_fp8()`.

### "Would newer ROCm/vLLM help?" — no

vLLM 0.35 (ROCm 10.0, Triton 3.8) broadens `supports_fp8()` to `True` on gfx1151,
but the FP8 MoE kernel still dies with `hipErrorInvalidImage`. Hardware wall, not a
software-version problem: FP8 needs CDNA3/CDNA4 or RDNA4.

### Mixed BF16 + FP8 N-gram — works

Key insight: the N-gram table is an embedding lookup (gather + dequant), so an FP8
copy runs on any hardware; only matmuls need FP8 cores. The mixed checkpoint loads
and serves on 0.32.1 (`TritonExperts` MoE, `Qwen4ExpPLEFp8EmbeddingMethod` N-gram).

### 0.35 retest after fixing memory — still broken

With `cpu_offload=false` + `expandable_segments` the "hang" disappeared, but 0.35
then failed in `unquantized_fused_moe_method.forward_native` with
`hipErrorInvalidImage`: the 0.35 BF16 fused-MoE kernel has no gfx1151 build, and
`--moe-backend triton` does not reroute the unquantized MoE.

### Memory and performance tuning

| Try | Outcome |
|---|---|
| `--cpu_offload=false` (N-gram in GTT) | kept — pinned-host `Shmem` 30 GiB → 319 MB, available RAM 16 → ~28 GiB |
| `--cpu_offload=true` (pinned host) | swap thrashing |
| CUDA graphs (`EAGER=0`) | OOM during capture |
| MTP speculative decode | slower (full MoE layer) |
| FP8 KV cache | refused (`QSA requires a BF16 main KV cache`) |
| 240K → 256K context, 4 → 2 seqs, 22 → 12 GB KV | fits, ~25 GiB free |

### Tool calling and reasoning

- Tool calls first failed with `400: "auto" tool choice requires
  --enable-auto-tool-choice and --tool-call-parser`. Qwen4 emits
  `<tool_call><function=…><parameter=…>`; `--tool-call-parser qwen3_xml
  --enable-auto-tool-choice` works (verified with a live `get_weather` call).
- Reasoning leaked: `</think>` visible in `content`. `--reasoning-parser qwen3` fixes
  it (same `<think>` convention).
- There is no `qwen4` parser in 0.32.1 (0.35 has one); Qwen4 descends from the
  Qwen3.8/3.5 line, so `qwen3*` is the correct family.

### Model alias and client

- `--served-model-name Qwen4-BF16-FP8 /app/qwen4-mixed` serves both names, so
  clients can migrate without a break.
- DSH (DeepSeek Harness) needed `contextWindow: 262144` / `maxTokens: 131072` and
  `compat.thinkingFormat: chat-template` to route effort into
  `chat_template_kwargs` — see [DSH.md](DSH.md).

## Memory budget (final, `cpu_offload=false`)

| Pool | Used |
|---|---|
| GTT (weights + KV) | 85.7 GiB + 12 GB ≈ 97 GiB |
| Host `Shmem` | ~319 MB |
| Host available | ~25–28 GiB |

KV cost is ~22 KB/token at BF16, so 12 GB ≈ 545K tokens total — 256K × 2
sequences fits with room to spare. The field sessions confirm it: two 65K-token
sequences peaked at 23.5% of the pool (~2.8 GB).

## Measured performance

Two recorded DSH sessions that completed real work are the end-to-end reference
([FIELD-SESSIONS.md](FIELD-SESSIONS.md)):

| Metric | Field sessions |
|---|---|
| Decode | 13.9 / 12.1 tok/s per stream; 16.8 / 13.3 per median step |
| TPOT | 59–83 ms between streamed tokens |
| TTFT | median 2.5 s, p90 8.9 s (82% prefix-cache hit); cold prefills to ~80 s |
| Peak KV | 23.5% of 12 GB with both sessions live (~2.8 GB) |

Steady-state `bench-qwen4.sh` reports ~25 tok/s single-stream (peak ~49). vLLM's
own 10 s windows during the sessions read 16.9 tok/s per sequence and 26.4 tok/s
with two; the sessions' median step rates sum to ~30 tok/s and their best steps
reach ~34 — the ~32 tok/s two-stream figure this deployment is quoted at. TTFT is
prefill-bound (linear + sparse attention), not N-gram-bound, and the prefix cache
is why a warm step starts in ~2.5 s while a cold 65K prefill takes tens of
seconds.

## Lessons

1. gfx1151 has no FP8 cores — FP8 is impossible for weights, MoE, and KV cache.
2. vLLM 0.35's BF16 fused-MoE has no gfx1151 build; use 0.32.1.
3. `cpu_offload=false` (N-gram in GTT) is the right choice on unified memory.
4. Context is memory-bound, not model-bound.
5. `--max-num-seqs` is a concurrency cap, not a batch limit.
6. Persist the Triton cache; the first compile is ~9 minutes.
7. Never restart the server mid-request — the transport errors look like model
   failures.
