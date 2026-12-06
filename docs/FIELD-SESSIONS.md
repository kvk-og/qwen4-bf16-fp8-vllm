# Field sessions

Steady-state `vllm bench serve` numbers are a ceiling. A real agent session spends
hours in tool loops, re-sends a growing prompt on every step, and still has to
finish the job. The benchmark that matters is a recorded session that met its
objective.

Two DSH (DeepSeek Harness) sessions on this box did, on 2026-12-06, against the
served mixed checkpoint with reasoning effort routed through the chat template.
Their logs are the reference for every performance figure quoted in this
repository: [README.md](../README.md), [DEPLOYMENT-NOTES.md](DEPLOYMENT-NOTES.md),
[DSH.md](DSH.md), and the [bench](../bench-qwen4.sh) and
[serve](../serve-qwen4-mixed-032.sh) scripts.

## Method

A DSH v4 Session log stores, for every assistant message, the provider-reported
usage and the timestamped stream deltas. That gives the same figures the Harness
shows in its composer stats pill:

- **Decode tok/s** — output tokens divided by the time from the step's first
  streamed token to the event that finalized the message. This excludes prefill
  and tool execution, so it is comparable to a server-side decode rate. vLLM's
  `Avg generation throughput` log lines give the same reading from the other side,
  per 10 s window.
- **Prompt tokens** — summed over steps. A step re-sends the whole prompt, so this
  measures the context the session actually walked, not unique text.
- **TTFT** — step start to the first streamed token; the session's prefill cost.
- **Peak request context** — the largest prompt the session sent, i.e. the KV
  footprint that mattered.
- **Wall clock** — first to last event, including tool runs and idle time.

`scripts/session-stats.py` reads the logs and prints every row below (Python 3 plus
`zstd` on PATH; an uncompressed `.jsonl` needs no extra tool):

```sh
./scripts/session-stats.py ~/.dsh/sessions/*/session-*/session.v4.jsonl.zstd
```

Logs stay on this machine; they are not part of this repository.

## Results

Both sessions ran in a 3D-modelling workspace (`~/3DModelling`) and both completed.

| | Total | SolidCraft toolchain | Slicer library |
|---|---|---|---|
| Session | 2 | `e8ec4f27` | `372518e4` |
| Task | 2 objectives | Investigate the plugin path, install SolidCraft, wire its MCP server into DSH | Install Bambu Studio + OrcaSlicer and share one config library between them |
| Outcome | 2 / 2 completed | SolidCraft 0.56.0 (GUI + headless CLI) installed, plugin template build/test/install loop green, DSH MCP plugin written | Both apps installed rootless under `~/.local/opt`, six preset folders symlinked into one library, both launch-tested |
| Wall clock | 3h00m (2h10m elapsed) | 2h04m | 57m |
| Turns / steps / tool calls | 13 / 120 / 152 | 9 / 66 / 93 | 4 / 54 / 59 |
| Prompt tokens | 4,973,341 | 2,952,276 | 2,021,065 |
| Output tokens | 78,004 | 47,470 | 30,534 |
| Decode wall time | 5,946 s | 3,418 s | 2,528 s |
| Session decode | 13.1 tok/s | 13.9 tok/s | 12.1 tok/s |
| Median step decode | 13.4 tok/s | 16.8 tok/s | 13.3 tok/s |
| TTFT median | 2.5 s | 2.6 s | 2.3 s |
| TTFT p90 | 8.9 s | 9.0 s | 5.3 s |
| Stored log | 1.05 MB (3.26 MB raw) | 679 KB (2.08 MB raw) | 398 KB (1.18 MB raw) |

Totals: 13 turns, 120 steps, 152 tool calls, 4,973,341 prompt tokens and 78,004
output tokens — 5,051,345 tokens in all, peaking at 64,948 tokens of request
context — over 5,946 s of decode. The sessions overlapped for about 47
minutes, so the server ran two sequences — its configured maximum — with both
streams decoding at the same time for ~1,900 seconds of it.

## What the numbers say

**Decode rate.** A single session sustains 12–14 tok/s overall and 13–17 tok/s on
a median step; the best steps reach ~17.2 tok/s. vLLM's own 10 s windows during the
same sessions read 16.9 tok/s per decoding sequence and 26.4 tok/s with two (p50,
27.0 max), which averages over prefill gaps. The two streams at their median step
rates sum to ~30 tok/s, and at peak ~34 — the ~32 tok/s aggregate this deployment is
quoted at. The ~25 tok/s in the headline table is short-prompt steady state for one
stream; long, tool-heavy turns land lower, and that lower number is what a user
feels.

**TTFT and prefix cache.** Median time to first token is 2.5 s across 112 steps
(p90 8.9 s), because vLLM reported an 82% prefix-cache hit rate: DSH re-sends the
same prompt prefix, so most steps prefill only the new tail. A cold prefill of the
full ~65K context is a different job — the slowest step in each session took 77 s
and 80 s.

**Session size.** 5.0M prompt tokens produced only 78K output tokens: a 64:1
ratio. The workload is context-heavy (prefill and TTFT), not decode-heavy — every
step re-sends up to ~65K tokens, and the wall clock is dominated by that plus tool
runs, not by token generation. vLLM reported 23.5% of the 12 GB KV pool at peak
with both sessions live (~2.8 GB, ~22 KB/token), so the 262K window and the
two-sequence cap both hold up under real use.

**Log size.** 1.1 MB of stored Session logs for 13 turns and 120 steps is a useful
sizing fact of its own: long agent sessions are compact on disk but expensive in
prompt tokens.

**Objective completion.** Both sessions ended with the requested state on disk and
a written summary, so these are end-to-end numbers from successful work, not a
truncated run. That is the credibility the synthetic benchmark cannot give.

## Caveats

- Decode tok/s here is per stream; a session is mostly waiting on prefill, tools,
  and the user, so it is not a wall-clock throughput figure.
- Output tokens include reasoning and tool-call arguments, because that is what the
  provider bills and what the harness shows.
- The two sessions share one server with `--max-num-seqs 2`; a third concurrent
  request would queue, as the deployment notes say.
