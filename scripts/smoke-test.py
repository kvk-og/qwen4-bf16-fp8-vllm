#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Smoke-test the tool parser and reasoning parser of a running Qwen4 server.

No third-party dependencies (urllib only).

    python3 scripts/smoke-test.py                       # http://127.0.0.1:8000/v1
    python3 scripts/smoke-test.py --base-url http://box:8000/v1 --model Qwen4-BF16-FP8

Checks:
  1. tool call: a get_weather request must come back with a structured tool_calls entry
     (catches a missing --tool-call-parser / --enable-auto-tool-choice, or a parser mismatch).
  2. reasoning: a short prompt must not leak "<think>" / "</think>" into message.content
     (catches a missing --reasoning-parser; reasoning_content is optional).
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
import urllib.error


def chat(base_url: str, payload: dict, api_key: str | None) -> dict:
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.load(resp)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Qwen4-BF16-FP8")
    ap.add_argument("--api-key", default=None)
    args = ap.parse_args()

    failures = []

    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }]

    print("[1/2] tool call ...")
    try:
        r = chat(args.base_url, {
            "model": args.model,
            "messages": [{"role": "user", "content": "Use the get_weather tool for Paris."}],
            "tools": tools,
            "tool_choice": "auto",
            "max_tokens": 256,
            "temperature": 0.2,
        }, args.api_key)
        msg = r["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        if calls:
            fn = calls[0]["function"]
            print(f"  PASS: {fn.get('name')}({fn.get('arguments')})")
        else:
            failures.append("tool call: no tool_calls in response")
            print(f"  FAIL: no tool_calls; content={msg.get('content', '')[:200]!r}")
    except urllib.error.HTTPError as e:
        failures.append(f"tool call: HTTP {e.code}")
        print(f"  FAIL: HTTP {e.code}: {e.read()[:300]!r}")

    print("[2/2] reasoning separation ...")
    try:
        r = chat(args.base_url, {
            "model": args.model,
            "messages": [{"role": "user", "content": "Reply with exactly: ok"}],
            "max_tokens": 64,
            "temperature": 0,
            "chat_template_kwargs": {"reasoning_effort": "low"},
        }, args.api_key)
        msg = r["choices"][0]["message"]
        content = msg.get("content") or ""
        leaked = "<think>" in content or "</think>" in content
        if leaked:
            failures.append("reasoning: think tags leaked into content")
            print(f"  FAIL: think tags in content: {content[:200]!r}")
        else:
            has_rc = "reasoning_content" in msg and bool(msg.get("reasoning_content"))
            print(f"  PASS: content={content.strip()[:120]!r} reasoning_content={'present' if has_rc else 'absent'}")
    except urllib.error.HTTPError as e:
        failures.append(f"reasoning: HTTP {e.code}")
        print(f"  FAIL: HTTP {e.code}: {e.read()[:300]!r}")

    if failures:
        print("\nFAILED: " + "; ".join(failures))
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
