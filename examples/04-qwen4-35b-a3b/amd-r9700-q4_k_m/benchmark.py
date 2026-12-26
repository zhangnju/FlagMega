#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Batch-one host-visible greedy decode over shared prompt token IDs."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

PROMPT_LENGTHS = (32, 128, 1024, 2048)
OUTPUT_TOKENS = 64


def read_prompts(path):
    document = json.loads(Path(path).read_text())
    if not isinstance(document, dict) or set(document) != {str(length) for length in PROMPT_LENGTHS}:
        raise ValueError("Prompts must map the keys 32, 128, 1024 and 2048 to token ID arrays.")
    prompts = {length: document[str(length)] for length in PROMPT_LENGTHS}
    for length, tokens in prompts.items():
        if not isinstance(tokens, list) or len(tokens) != length or any(type(t) is not int or t < 0 for t in tokens):
            raise ValueError(f"Prompt {length} requires exactly {length} nonnegative integer token IDs.")
    return prompts


def generate(runtime, torch, prompt, *, device, count):
    state = runtime.create_state()
    logits, output = runtime.create_outputs()
    destination = torch.empty_like(output) if count > 1 else None
    tokens = torch.tensor(prompt, dtype=torch.int32, device=device)
    input_token = torch.empty_like(tokens[:1])
    input_token.copy_(tokens[:1])
    runtime.prepare(input_token, state, logits=logits, next_token=output)
    for i in range(len(prompt)):
        input_token.copy_(tokens[i:i + 1])
        runtime.run_into(logits, output, input_token, state)
    # Reading the ID synchronizes the generating work and is the host-visible
    # token boundary. The prompt cost ends before the first measured interval.
    ids = [int(output.item())]
    timestamps = [perf_counter_ns()]
    if destination is not None:
        for _ in range(count - 1):
            runtime.run_into(logits, destination, output.reshape(1), state)
            ids.append(int(destination.item()))
            timestamps.append(perf_counter_ns())
            output, destination = destination, output
    return ids, timestamps


def warm_up(runtime, torch, device, token):
    generate(runtime, torch, [token], device=device, count=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must be at least 2.")
    prompts = read_prompts(args.prompts)

    import torch
    from flagmega.runtime import load

    runtime = load(args.artifact, device=args.device)
    try:
        warm_up(runtime, torch, args.device, prompts[PROMPT_LENGTHS[0]][0])
        results = {}
        for length, prompt in prompts.items():
            runs = []
            for _ in range(args.runs):
                ids, times = generate(runtime, torch, prompt, device=args.device, count=OUTPUT_TOKENS)
                runs.append({
                    "token_ids": ids,
                    "first_token_ns": times[0],
                    "last_token_ns": times[-1],
                    "decode_interval_ms": (times[-1] - times[0]) / (OUTPUT_TOKENS - 1) / 1_000_000,
                })
            interval = median(run["decode_interval_ms"] for run in runs)
            results[length] = {
                "runs": runs,
                "median_decode_interval_ms": interval,
                "tokens_per_second": 1_000 / interval,
            }
    finally:
        runtime.close()
    document = {
        "artifact": str(args.artifact.resolve()),
        "device": args.device,
        "gpu": torch.cuda.get_device_name(args.device),
        "batch_size": 1,
        "sampling": "greedy",
        "output_tokens": OUTPUT_TOKENS,
        "decode_intervals": OUTPUT_TOKENS - 1,
        "measurement_boundary": "host-visible first to last generated token",
        "prompts": results,
    }
    text = json.dumps(document, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
