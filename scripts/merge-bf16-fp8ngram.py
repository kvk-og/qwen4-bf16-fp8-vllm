#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build the mixed Qwen4-35B-A3B checkpoint: BF16 core + FP8 N-gram table.

The N-gram table is a 20.5B-parameter embedding lookup (gather + dequant), not a
matmul, so an FP8 copy of it runs on any GPU. Taking it from the official FP8
release shrinks the checkpoint from ~113.7 GB to ~86.8 GiB while every matmul
(MoE, attention, MTP) stays BF16.

Usage:
    python3 merge-bf16-fp8ngram.py \
        --bf16 ~/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/<rev> \
        --fp8  ~/Qwen4-35B-A3B-FP8 \
        --out  ~/Qwen4-35B-A3B-BF16-FP8ngram

The output directory receives the merged weights, a rewritten config.json, the
index, and the tokenizer/processor files copied from the FP8 release.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

NGRAM = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
WEIGHT_SCALE = f"{NGRAM}.weight_scale"
DEFAULT_SHARD_BYTES = 4 * 1024**3  # ~4 GiB per output shard


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bf16", required=True, type=Path, help="BF16 snapshot dir (contains config.json + index)")
    p.add_argument("--fp8", required=True, type=Path, help="official FP8 checkpoint dir")
    p.add_argument("--out", required=True, type=Path, help="output dir for the mixed checkpoint")
    p.add_argument("--shard-bytes", type=int, default=DEFAULT_SHARD_BYTES,
                   help=f"max bytes per output shard (default {DEFAULT_SHARD_BYTES})")
    p.add_argument("--force", action="store_true", help="write into a non-empty output dir")
    return p.parse_args()


def load_tensor(name: str, src_dir: Path, weight_map: dict) -> torch.Tensor:
    with safe_open(str(src_dir / weight_map[name]), framework="pt") as f:
        return f.get_tensor(name)


def main() -> None:
    args = parse_args()
    for d in (args.bf16, args.fp8):
        if not (d / "config.json").is_file():
            raise SystemExit(f"not a model dir (missing config.json): {d}")
        if not (d / "model.safetensors.index.json").is_file():
            raise SystemExit(f"not a sharded model dir (missing model.safetensors.index.json): {d}")

    if args.out.exists() and any(args.out.iterdir()) and not args.force:
        raise SystemExit(f"output dir is not empty: {args.out} (use --force to write anyway)")
    args.out.mkdir(parents=True, exist_ok=True)

    bf16_idx = json.loads((args.bf16 / "model.safetensors.index.json").read_text())
    fp8_idx = json.loads((args.fp8 / "model.safetensors.index.json").read_text())
    bf16_wm = bf16_idx["weight_map"]
    fp8_wm = fp8_idx["weight_map"]

    ngram_shards = sorted(
        (k for k in bf16_wm if k.startswith(NGRAM + ".shard_")),
        key=lambda k: int(k.split("shard_")[1].split(".")[0]),
    )
    if not ngram_shards:
        raise SystemExit(f"no N-gram shards found under {NGRAM!r}; is this the right BF16 checkpoint?")
    ngram_set = set(ngram_shards)
    fp8_shards = {k for k in fp8_wm if k.startswith(NGRAM + ".shard_")}
    if fp8_shards != ngram_set:
        raise SystemExit(f"shard mismatch: bf16={len(ngram_set)} fp8={len(fp8_shards)}")
    if WEIGHT_SCALE not in fp8_wm:
        raise SystemExit("FP8 checkpoint is missing the N-gram weight_scale tensor")
    print(f"ngram shards: {len(ngram_set)} (names match, weight_scale present)", flush=True)

    out_wm: dict[str, str] = {}
    shard_files: list[str] = []
    cur: dict[str, torch.Tensor] = {}
    cur_bytes = 0

    def flush() -> None:
        nonlocal cur, cur_bytes
        if not cur:
            return
        fn = f"part-{len(shard_files) + 1:03d}.safetensors"
        save_file(cur, str(args.out / fn))
        for name in cur:
            out_wm[name] = fn
        shard_files.append(fn)
        cur = {}
        cur_bytes = 0

    total_elems = 0
    for i, name in enumerate(bf16_wm.keys(), 1):
        if name in ngram_set:
            t = load_tensor(name, args.fp8, fp8_wm)  # FP8 N-gram shard
        else:
            t = load_tensor(name, args.bf16, bf16_wm)  # BF16 core
        cur[name] = t
        cur_bytes += t.numel() * t.element_size()
        total_elems += t.numel()
        if cur_bytes >= args.shard_bytes:
            flush()
        if i % 100 == 0:
            print(f"  processed {i}/{len(bf16_wm)} tensors", flush=True)

    # The FP8 N-gram shards need their per-tensor scale appended.
    ws = load_tensor(WEIGHT_SCALE, args.fp8, fp8_wm)
    cur[WEIGHT_SCALE] = ws
    total_elems += ws.numel()
    flush()

    n = len(shard_files)
    renames = {}
    for i, old in enumerate(shard_files, 1):
        new = f"model-{i:05d}-of-{n:05d}.safetensors"
        os.rename(args.out / old, args.out / new)
        renames[old] = new
    for name, fn in out_wm.items():
        out_wm[name] = renames[fn]

    index = {"metadata": {"total_size": total_elems}, "weight_map": out_wm}
    (args.out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))

    # Start from the FP8 config (its quantization_config names the N-gram), then keep
    # every fused MoE expert block in BF16.
    cfg = json.loads((args.fp8 / "config.json").read_text())
    q = cfg.setdefault("quantization_config", {})
    mnc = list(q.get("modules_to_not_convert", []))
    mnc += [f"model.language_model.layers.{L}.mlp.experts" for L in range(40)]
    mnc.append("mtp.layers.0.mlp.experts")
    seen = set()
    q["modules_to_not_convert"] = [m for m in mnc if not (m in seen or seen.add(m))]
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2))

    # Tokenizer, processor, generation config, etc. (everything but the weights).
    for fn in os.listdir(args.fp8):
        if fn.endswith(".safetensors") or fn in ("config.json", "model.safetensors.index.json", ".cache"):
            continue
        src, dst = args.fp8 / fn, args.out / fn
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)

    print(f"done: {n} shards, {total_elems} elements -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
