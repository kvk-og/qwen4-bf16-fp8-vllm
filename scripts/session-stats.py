#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Report size and decode throughput of recorded DSH Sessions.

Reads DSH v4 Session logs (``session*.jsonl`` or ``session*.jsonl.zstd``) and
prints, per Session: wall clock, turns, steps, tool calls, prompt/output
tokens, peak request context, decode wall time, and tokens per second.

The decode clock matches the one DSH shows in its composer stats pill: an
assistant message's output tokens divided by the time from its first streamed
token to the event that finalized the message. Prompt tokens are counted the
way the provider bills them, so a Session that grows to ~65K context and keeps
going reports every re-sent prompt.

    ./scripts/session-stats.py ~/.dsh/sessions/*/session-*/session.v4.jsonl.zstd

``zstd`` must be on PATH; a plain ``.jsonl`` log needs nothing extra.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

CHUNK_DELTA_TYPES = ("reasoning-chunks", "text-chunks")


def read_log(path: Path) -> bytes:
    """Return the decompressed bytes of a DSH Session log."""
    if path.suffix == ".zstd":
        try:
            return subprocess.run(
                ["zstd", "-dc", "-q", str(path)],
                check=True,
                capture_output=True,
            ).stdout
        except FileNotFoundError:
            sys.exit("error: zstd not found; install it or pass an uncompressed .jsonl")
        except subprocess.CalledProcessError as exc:
            sys.exit(f"error: cannot decompress {path}: {exc.stderr.decode().strip()}")
    return path.read_bytes()


def first_token_time(stream: list[dict]) -> int | None:
    """Earliest streamed token timestamp in an assistant message stream."""
    first = None
    for entry in stream:
        if entry.get("type") in CHUNK_DELTA_TYPES:
            when = entry.get("time0")
        elif entry.get("type") == "chunk":
            when = entry.get("time")
        else:
            continue
        if when is not None and (first is None or when < first):
            first = when
    return first


@dataclass
class SessionStats:
    """Aggregates for one Session log."""

    session_id: str
    cwd: str
    first_time: int | None = None
    last_time: int | None = None
    turns: int = 0
    steps: int = 0
    tool_calls: int = 0
    events: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    peak_context: int = 0
    decode_ms: int = 0
    step_tps: list[float] = field(default_factory=list)
    ttft_ms: list[int] = field(default_factory=list)
    step_starts: dict[tuple[int, int], int] = field(default_factory=dict)
    raw_bytes: int = 0
    stored_bytes: int = 0

    def add(self, event: dict, completed_time: int) -> None:
        """Fold one event into the aggregate."""
        when = event.get("time")
        if isinstance(when, int):
            self.first_time = when if self.first_time is None else min(self.first_time, when)
            self.last_time = when if self.last_time is None else max(self.last_time, when)
        data = event.get("data") or {}
        if event["type"] == "turn/start":
            self.turns += 1
        elif event["type"] == "step/start":
            self.steps += 1
            self.step_starts[(data.get("turn"), data.get("step"))] = completed_time
        elif event["type"] == "tool/call":
            self.tool_calls += 1
        elif event["type"] == "assistant/message":
            usage = data.get("usage") or {}
            prompt = usage.get("inputTokens") or 0
            output = usage.get("outputTokens") or 0
            self.input_tokens += prompt
            self.output_tokens += output
            self.peak_context = max(self.peak_context, prompt)
            first = first_token_time(data.get("stream") or [])
            started = self.step_starts.get((data.get("turn"), data.get("step")))
            if first is not None and started is not None:
                self.ttft_ms.append(max(0, first - started))
            if first is not None and output:
                span = max(0, completed_time - first)
                self.decode_ms += span
                if span >= 200:
                    self.step_tps.append(output / (span / 1000))

    @property
    def wall_s(self) -> float:
        if self.first_time is None or self.last_time is None:
            return 0.0
        return (self.last_time - self.first_time) / 1000

    @property
    def tps(self) -> float:
        return self.output_tokens / (self.decode_ms / 1000) if self.decode_ms else 0.0

    @property
    def median_step_tps(self) -> float:
        return statistics.median(self.step_tps) if self.step_tps else 0.0

    @property
    def median_ttft_s(self) -> float:
        return statistics.median(self.ttft_ms) / 1000 if self.ttft_ms else 0.0

    @property
    def p90_ttft_s(self) -> float:
        if not self.ttft_ms:
            return 0.0
        ordered = sorted(self.ttft_ms)
        return ordered[min(len(ordered) - 1, int(len(ordered) * 0.9) - 1)] / 1000


def parse_session(path: Path) -> SessionStats:
    """Parse one DSH Session log into aggregates."""
    stats = SessionStats(session_id=path.parent.name, cwd="")
    raw = read_log(path)
    stats.raw_bytes = len(raw)
    stats.stored_bytes = path.stat().st_size
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "session":
            stats.session_id = event.get("id") or stats.session_id
            stats.cwd = event.get("cwd") or ""
            continue
        stats.events += 1
        stats.add(event, event.get("time") or 0)
    return stats


def human_bytes(size: int) -> str:
    """Compact byte count for the summary column."""
    if size >= 1024 * 1024:
        return f"{size / 1024 / 1024:.2f} MB"
    if size >= 1024:
        return f"{size / 1024:.0f} KB"
    return f"{size} B"


def clock(seconds: float) -> str:
    """Hours and minutes of wall clock."""
    minutes = round(seconds / 60)
    return f"{minutes // 60}h{minutes % 60:02d}m"


def print_table(rows: list[SessionStats]) -> None:
    """Print the per-Session summary table."""
    print(
        f"{'session':<38} {'turns':>5} {'steps':>5} {'tools':>5} "
        f"{'prompt tok':>11} {'out tok':>8} {'peak ctx':>8} "
        f"{'decode s':>9} {'tok/s':>6} {'med step':>8} {'ttft50':>7} {'ttft90':>7} "
        f"{'wall':>6} {'log':>9}"
    )
    print("-" * 151)
    for row in rows:
        print(
            f"{row.session_id[:38]:<38} {row.turns:>5} {row.steps:>5} {row.tool_calls:>5} "
            f"{row.input_tokens:>11,} {row.output_tokens:>8,} {row.peak_context:>8,} "
            f"{row.decode_ms / 1000:>9.1f} {row.tps:>6.2f} {row.median_step_tps:>8.1f} "
            f"{row.median_ttft_s:>7.1f} {row.p90_ttft_s:>7.1f} "
            f"{clock(row.wall_s):>6} {human_bytes(row.stored_bytes):>9}"
        )
    if len(rows) > 1:
        prompt = sum(r.input_tokens for r in rows)
        output = sum(r.output_tokens for r in rows)
        decode = sum(r.decode_ms for r in rows) / 1000
        median_step = statistics.median([t for r in rows for t in r.step_tps])
        ttft = sorted(t for r in rows for t in r.ttft_ms)
        print("-" * 151)
        print(
            f"{'total':<38} {sum(r.turns for r in rows):>5} {sum(r.steps for r in rows):>5} "
            f"{sum(r.tool_calls for r in rows):>5} {prompt:>11,} {output:>8,} "
            f"{max(r.peak_context for r in rows):>8,} {decode:>9.1f} "
            f"{output / decode:>6.2f} {median_step:>8.1f} "
            f"{statistics.median(ttft) / 1000:>7.1f} "
            f"{ttft[min(len(ttft) - 1, int(len(ttft) * 0.9) - 1)] / 1000:>7.1f} "
            f"{clock(sum(r.wall_s for r in rows)):>6} {human_bytes(sum(r.stored_bytes for r in rows)):>9}"
        )
        print(
            f"\n{len(rows)} sessions, {prompt + output:,} tokens in all ({prompt:,} prompt + "
            f"{output:,} output), peak context {max(r.peak_context for r in rows):,}; "
            f"{decode:,.0f} s of decode ({output / decode:.2f} tok/s per stream; two streams "
            f"live roughly double it)."
        )


def main(argv: list[str]) -> int:
    """Parse arguments, read logs, print the table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path, help="DSH session logs (.jsonl/.jsonl.zstd)")
    parser.add_argument("--json", action="store_true", help="print machine-readable output")
    args = parser.parse_args(argv)
    paths: list[Path] = []
    for path in args.logs:
        if path.is_dir():
            paths.extend(sorted(path.glob("session*.jsonl*")))
        else:
            paths.append(path)
    if not paths:
        sys.exit("error: no session logs found")
    rows = []
    for path in sorted(paths):
        try:
            rows.append(parse_session(path))
        except OSError as exc:
            sys.exit(f"error: cannot read {path}: {exc}")
    if args.json:
        payload = [
            {
                "session_id": row.session_id,
                "cwd": row.cwd,
                "turns": row.turns,
                "steps": row.steps,
                "tool_calls": row.tool_calls,
                "events": row.events,
                "input_tokens": row.input_tokens,
                "output_tokens": row.output_tokens,
                "peak_context": row.peak_context,
                "decode_ms": row.decode_ms,
                "tps": row.tps,
                "median_step_tps": row.median_step_tps,
                "ttft_median_s": row.median_ttft_s,
                "ttft_p90_s": row.p90_ttft_s,
                "wall_s": row.wall_s,
                "stored_bytes": row.stored_bytes,
                "raw_bytes": row.raw_bytes,
            }
            for row in rows
        ]
        print(json.dumps(payload, indent=1))
        return 0
    print_table(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
