# qwen4-bf16-fp8-vllm

**Qwen4-35B-A3B at full BF16 quality on a single AMD Strix Halo (gfx1151), served with vLLM.**
262,144-token context, tool calling, and separated reasoning on a 128 GB unified-memory box.

The trick: keep every matmul in BF16 and take only the 20.5B-parameter **N-gram
embedding table in FP8** from the official FP8 release. The N-gram table is a lookup
(gather + dequant), not a matmul, so it does not need FP8 tensor cores — the core
(MoE, attention, MTP) stays BF16. Result: an 86.8 GiB checkpoint instead of 113.7 GB,
with every matmul still in BF16.

> Not affiliated with Alibaba/Qwen, vLLM, or AMD. Use at your own risk; see LICENSE.

## Status

| | |
|---|---|
| Model | Qwen4-35B-A3B (35B total / 3B active, 256-expert MoE, 20.5B-param N-gram table) |
| Checkpoint | `Qwen4-35B-A3B-BF16-FP8ngram` (~86.8 GiB): BF16 core + FP8 N-gram |
| Engine | vLLM 0.32.1 (ROCm 10.2), `rocm/vllm:latest` |
| Hardware | Ryzen AI MAX+ 395 / Radeon 8060S (gfx1151), 128 GB LPDDR5X |
| Context | 262,144 × 2 sequences, ~12 GB BF16 KV |
| Decode | ~25 tok/s single-stream bench (peak ~49); 12–17 tok/s per stream in field sessions |
| Verified | 2026-12-06 — tools, thinking, long context |

## Why the obvious setups fail on this box

- `platform.supports_fp8() == False`: gfx1151 has no FP8 matrix cores. The official
  FP8 checkpoint is refused ("No FP8 MoE backend supports the deployment
  configuration") or dies in the FP8 MoE kernel (`hipErrorInvalidImage`).
- All-BF16 is 113.7 GB. It fits on paper into the ~122.7 GiB GTT pool, but leaves
  nothing for the KV cache, the host, and a desktop — and swap-thrashes under load.
- FP8 KV cache is rejected by the model: `Qwen4Exp QSA requires a BF16 main KV cache`.
- vLLM 0.35 is broken for this model on gfx1151: the BF16 fused-MoE kernel has no
  gfx1151 build.

The full failure trail is in [docs/DEPLOYMENT-NOTES.md](docs/DEPLOYMENT-NOTES.md).

## Repo layout

```
serve-qwen4-mixed-032.sh          # the server (docker run, vLLM 0.32.1)
bench-qwen4.sh                    # vllm bench serve wrapper (concurrency 2)
deploy-qwen.sh                    # start + wait for /health
config/qwen4cfg/config.json       # qwen4_exp config override (--hf-config-path)
config/chat_template.jinja        # reasoning control (reasoning_effort)
scripts/merge-bf16-fp8ngram.py    # builds the mixed checkpoint
scripts/smoke-test.py             # verifies tool + reasoning parsers
scripts/session-stats.py          # size + throughput of recorded DSH sessions
docs/DEPLOYMENT-NOTES.md          # memory wall, parser traps, what was tried
docs/TROUBLESHOOTING.md           # symptom -> cause -> fix
docs/DSH.md                       # DSH client configuration
docs/FIELD-SESSIONS.md            # two real sessions as the end-to-end benchmark
```

## Host preparation

Kernel args (GRUB `GRUB_CMDLINE_LINUX_DEFAULT`, then `sudo update-grub` and reboot):

```
amd_iommu=off amdgpu.gttsize=126976 ttm.pages_limit=32505856
```

Keep the UMA carveout at its minimum (0.5 GiB) in BIOS: the model lives in GTT, not
the carveout. Docker needs `/dev/kfd` and `/dev/dri`; add your user to the matching
groups (`stat -c '%g %n' /dev/kfd /dev/dri/renderD*`). Defaults `44`/`990` match
a typical Ubuntu host; override `GROUP_A`/`GROUP_B` if yours differ.

## Quickstart

1. Download the checkpoints:

   ```bash
   hf download Qwen/Qwen4-35B-A3B     --local-dir ~/qwen4-bf16
   hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir ~/Qwen4-35B-A3B-FP8
   ```

2. Build the mixed checkpoint (output ~87 GiB; keep ~100 GB free):

   ```bash
   # needs: pip install torch safetensors
   python3 scripts/merge-bf16-fp8ngram.py \
     --bf16 ~/qwen4-bf16 \
     --fp8  ~/Qwen4-35B-A3B-FP8 \
     --out  ~/Qwen4-35B-A3B-BF16-FP8ngram
   ```

3. Serve:

   ```bash
   ./serve-qwen4-mixed-032.sh
   ```

   The first start after clearing the Triton cache runs ~9 minutes of JIT; the
   persisted cache makes restarts ~2 minutes.

4. Verify:

   ```bash
   curl -sf http://127.0.0.1:8000/health
   curl -s  http://127.0.0.1:8000/v1/models | python3 -m json.tool
   python3 scripts/smoke-test.py
   ./bench-qwen4.sh                       # 32 prompts, concurrency 2
   ```

   Compare the bench with the field-session numbers in
   [docs/FIELD-SESSIONS.md](docs/FIELD-SESSIONS.md): the bench is steady state,
   the sessions are what a long agent run sees.

## Knobs

All are environment variables on `serve-qwen4-mixed-032.sh`.

| Env | Default | Meaning |
|---|---|---|
| `MODEL_DIR` | `~/Qwen4-35B-A3B-BF16-FP8ngram` | merged checkpoint dir |
| `MAX_LEN` | `262144` | `--max-model-len` |
| `MAX_NUM_SEQS` | `2` | concurrency cap; extra requests queue |
| `KV_BYTES` | `12000000000` | KV pool (~22 KB/token at BF16) |
| `KV_DTYPE` | `auto` | BF16; `fp8` is refused by Qwen4 QSA |
| `ENGRAM_CONFIG` | `{"cpu_offload": false}` | N-gram in GTT |
| `EAGER` | `1` | disable CUDA graphs (they OOM here) |
| `SPEC_CONFIG` | empty | MTP is slower on this box |
| `TOOL_PARSER` | `qwen3_xml` | Qwen4 XML tool calls |
| `REASONING_PARSER` | `qwen3` | `<think>` split |
| `REASONING_EFFORT` | empty (= high) | `off` / `low` / `high` / `xhigh` default |
| `IMAGE` | `rocm/vllm:latest` | must stay on 0.32.x |
| `GROUP_A` / `GROUP_B` | `44` / `990` | render / video gids |

Smaller footprint: `MAX_LEN=131072 MAX_NUM_SEQS=1 KV_BYTES=6000000000 ./serve-qwen4-mixed-032.sh`

## Memory budget (measured)

| Pool | Used |
|---|---|
| GTT (weights + KV) | 85.7 GiB + 12 GB |
| Host `Shmem` | 319 MB |
| Host RAM free | ~25–28 GiB |

Under load the field sessions used 23.5% of the 12 GB KV pool at peak, with two
65K-token sequences live (~2.8 GB at ~22 KB/token); see
[docs/FIELD-SESSIONS.md](docs/FIELD-SESSIONS.md).

`cpu_offload=false` matters: pinned-host N-gram pushes ~30 GiB into `Shmem`,
exhausts RAM, and swap-thrashes. Decode speed is identical either way.

## Parsers

- **Tools** — Qwen4 emits `<tool_call><function=…><parameter=…>`, an XML family
  format. `--tool-call-parser qwen3_xml --enable-auto-tool-choice` is the working
  pair in 0.32.1; without it every request fails with
  `400 "auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser`.
  There is no `qwen4` parser in 0.32.1 (0.35 has one); `qwen3_xml` is the correct
  family for Qwen4's XML output.
- **Reasoning** — `--reasoning-parser qwen3` splits `<think>…</think>` into
  `reasoning_content`. Without it, think tags leak into `content` with no error.
- **Server-side default** — `REASONING_EFFORT=low ./serve-qwen4-mixed-032.sh`
  passes `--default-chat-template-kwargs '{"reasoning_effort":"low"}'`, so clients
  that omit the knob still get a predictable effort.

`scripts/smoke-test.py` checks both against a running server.

## Client integration

Any OpenAI-compatible client works (`--served-model-name` exposes both
`Qwen4-BF16-FP8` and `/app/qwen4-mixed`). DSH (DeepSeek Harness) additionally needs
the real context window and `thinkingFormat: chat-template` so `reasoning_effort`
lands in `chat_template_kwargs`; see [docs/DSH.md](docs/DSH.md).

## Measured performance

| Metric | Value |
|---|---|
| Decode | ~25 tok/s single-stream bench (peak ~49); 13.9 / 12.1 tok/s per stream in field sessions |
| TPOT | 59–83 ms between streamed tokens (field sessions) |
| TTFT | median 2.5 s, p90 8.9 s in field sessions (82% prefix-cache hit; cold prefills to ~80 s) |
| Context math | ~22 KB/token; field sessions peaked at 64,948 tokens, 23.5% of the 12 GB KV with both live |

The 25 tok/s bench figure is short-prompt steady state for one stream. Two recorded
DSH sessions that met their objectives (SolidCraft toolchain install; Bambu Studio +
OrcaSlicer with one shared config library) show what a user gets end to end: 13.9 and
12.1 tok/s per stream, 16.8 and 13.3 on a median step, ~30–34 tok/s when both
sequences decode at once. Sizes, TTFT, KV, method, and the script that reproduces the
numbers: [docs/FIELD-SESSIONS.md](docs/FIELD-SESSIONS.md).

This is a single-user quality box. Concurrency does not scale well on unified
LPDDR5X; `--max-num-seqs` is a queue cap, not a throughput multiplier.

## Limitations

- 1M native context is memory-bound here: 256K × 2 uses the 12 GB KV pool; going
  wider means `MAX_NUM_SEQS=1`.
- vLLM 0.35 regression (`hipErrorInvalidImage` in BF16 fused MoE). Pin 0.32.x.
- Restarting the server mid-request produces transport errors that look like model
  failures.
- Keep the Triton cache: clearing it costs ~9 minutes of JIT on the next start.
- FP8 KV cache is unsupported by the model.

## Credits & license

Qwen4-35B-A3B is Apache-2.0 by the Qwen Team (Alibaba); the chat template and config
here derive from that release. vLLM is Apache-2.0. Everything in this repository is
Apache-2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
