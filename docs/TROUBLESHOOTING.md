# Troubleshooting

Symptom → cause → fix, in the order the failures actually show up.

## Startup

| Symptom | Cause | Fix |
|---|---|---|
| `model dir not found` at launch | merged checkpoint not built | run `scripts/merge-bf16-fp8ngram.py`, or set `MODEL_DIR` |
| container exits immediately | bad mount paths / group ids / missing `--trust-remote-code` files | `docker logs qwen4-mixed`; check `GROUP_A`/`GROUP_B` against `stat -c '%g %n' /dev/kfd /dev/dri/renderD*` |
| `Permission denied` on `/dev/kfd` | user not in render/video group | add user to the groups (re-login), or fix `GROUP_A`/`GROUP_B` |
| `CUDA out of memory` during graph capture | CUDA graphs + inductor at 256K context | `EAGER=1` (the default) |
| OOM at load, model does not fit | model + KV + host oversubscribed | lower `MAX_LEN`, `MAX_NUM_SEQS` or `KV_BYTES`; keep the UMA carveout minimal |
| ~9 min before the API comes up | Triton JIT recompiled (cold cache) | persist `TRITON_CACHE` (mount `/root/.triton`); warm starts are ~2 min |

## Quantization / kernels

| Symptom | Cause | Fix |
|---|---|---|
| `NotImplementedError: No FP8 MoE backend supports the deployment configuration` | official FP8 checkpoint on gfx1151 | no FP8 cores on this GPU; use the mixed BF16-core + FP8-N-gram checkpoint |
| `torch.AcceleratorError: CUDA error: device kernel image is invalid` (`hipErrorInvalidImage`) at the FP8 MoE kernel | 0.35 claims `supports_fp8()` but has no gfx1151 FP8 MoE build | same as above — FP8 matmul is impossible on gfx1151 |
| `hipErrorInvalidImage` in `unquantized_fused_moe_method.forward_native` | vLLM 0.35 BF16 fused-MoE has no gfx1151 build | stay on vLLM 0.32.1 (`IMAGE=rocm/vllm:latest`, 0.32.x) |
| `NotImplementedError: Qwen4Exp QSA requires a BF16 main KV cache` | `KV_DTYPE=fp8` | `KV_DTYPE=auto` (BF16 KV) |
| "hang" at `MoEPrepareAndFinalize`, swap full, host RAM exhausted | N-gram pinned in host memory (`cpu_offload=true`) + swapping | `ENGRAM_CONFIG='{"cpu_offload": false}'` plus `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| MTP speculative decoding is slower | Qwen4's MTP is a full MoE layer | leave `SPEC_CONFIG` empty |

## API / parsers

| Symptom | Cause | Fix |
|---|---|---|
| `400: "auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser` | no tool parser configured | `TOOL_PARSER=qwen3_xml AUTO_TOOL_CHOICE=1` |
| tool calls come back as plain text | wrong parser family | `qwen3_xml` (Qwen4 emits `<tool_call><function=…><parameter=…>`) |
| `400: "tools" must not be an empty array` | client sends `"tools": []` | omit `tools` entirely when there are none; 0.32.1 rejects an empty array |
| `</think>` or reasoning text inside `content` | no reasoning parser | `REASONING_PARSER=qwen3` |
| `reasoning_effort` ignored | Qwen4 reads it from `chat_template_kwargs`, not a top-level field | send it there, or set `--default-chat-template-kwargs` / `REASONING_EFFORT=low` |
| transport / connection errors that look like model failures | server restarted while a client was mid-request | do not restart during requests; retry after `/health` is green |

## Client (DSH)

| Symptom | Cause | Fix |
|---|---|---|
| DSH shows a 1M context window | model entry has no `contextWindow` | `contextWindow: 262144`, `maxTokens: 131072` |
| thinking effort has no effect | DSH sends OpenAI-shaped `reasoning_effort` | `compat: {thinkingFormat: chat-template, chatTemplateKwargs: {reasoning_effort: "$thinking.effort"}}` |

More detail in [DEPLOYMENT-NOTES.md](DEPLOYMENT-NOTES.md) and [DSH.md](DSH.md).
What this stack actually delivers under agent load — decode, TTFT, KV — is in
[FIELD-SESSIONS.md](FIELD-SESSIONS.md).
