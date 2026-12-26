#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check first-token agreement or teacher-forced perplexity for Qwen4 decode."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from urllib.request import Request, urlopen

from benchmark import OUTPUT_TOKENS, generate, read_prompts

PPL_LENGTHS = (32, 128, 1024)
MAX_PROMPT_REL_PPL_INCREASE = 0.02


def reference_ids(server, prompts):
    references = {}
    for length, prompt in prompts.items():
        payload = {"prompt": prompt, "temperature": 0, "n_predict": 1, "return_tokens": True, "cache_prompt": False}
        request = Request(server.rstrip("/") + "/completion", json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=180) as response:
            result = json.load(response)
        tokens = result["tokens"]
        if len(tokens) != 1 or type(tokens[0]) is not int or tokens[0] < 0:
            raise ValueError(f"llama.cpp must return one generated token ID for prompt length {length}.")
        references[str(length)] = tokens[0]
    return references


def loss_summary(losses):
    mean_nll = math.fsum(losses) / len(losses) if all(math.isfinite(loss) for loss in losses) else None
    try:
        ppl = math.exp(mean_nll) if mean_nll is not None else None
    except OverflowError:
        ppl = None
    return {"target_tokens": len(losses), "mean_nll": mean_nll, "ppl": ppl}


def logits_summary(logits, output, finite):
    return {
        "shape": list(logits.shape),
        "dtype": str(logits.dtype),
        "finite": finite,
        "min": float(logits.min().item()) if finite else None,
        "max": float(logits.max().item()) if finite else None,
        "mean": float(logits.double().mean().item()) if finite else None,
        "next_token": int(output.item()),
    }


def evaluate_perplexity(artifact, prompts, device):
    import torch
    from flagmega.runtime import load

    summaries = {}
    all_losses = []
    runtime = load(artifact, device=device)
    try:
        with torch.inference_mode():
            for length, prompt in prompts.items():
                state = runtime.create_state()
                logits, output = runtime.create_outputs()
                tokens = torch.tensor(prompt, dtype=torch.long, device=device)
                input_token = tokens[:1].to(torch.int32)
                runtime.prepare(input_token, state, logits=logits, next_token=output)
                finite_steps = 0
                losses = []
                for i in range(length):
                    input_token.copy_(tokens[i:i + 1])
                    runtime.run_into(logits, output, input_token, state)
                    finite = bool(torch.isfinite(logits).all().item())
                    finite_steps += finite
                    if length in PPL_LENGTHS and i + 1 < length:
                        loss = torch.nn.functional.cross_entropy(logits.double(), tokens[i + 1:i + 2], reduction="sum")
                        losses.append(float(loss.item()))
                summary = {
                    "finite": finite_steps == length,
                    "finite_steps": finite_steps,
                    "steps": length,
                    "final_logits": logits_summary(logits, output, finite),
                }
                if losses:
                    summary.update(loss_summary(losses))
                    all_losses.extend(losses)
                summaries[str(length)] = summary
                print(f"{artifact.name}: checked {length} teacher-forced steps", file=sys.stderr, flush=True)

                if length == 128:
                    # The last prompt step produced the first greedy token.
                    generated = [int(output.item())]
                    greedy_finite_steps = int(finite)
                    for _ in range(OUTPUT_TOKENS - 1):
                        input_token.copy_(output.reshape_as(input_token))
                        runtime.run_into(logits, output, input_token, state)
                        greedy_finite_steps += bool(torch.isfinite(logits).all().item())
                        generated.append(int(output.item()))
                    rollout = {
                        "prompt_length": length,
                        "token_ids": generated,
                        "finite_steps": greedy_finite_steps,
                        "finite": greedy_finite_steps == OUTPUT_TOKENS,
                    }
                    print(f"{artifact.name}: checked {OUTPUT_TOKENS} greedy tokens", file=sys.stderr, flush=True)
    finally:
        runtime.close()
    return {
        "artifact": str(artifact.resolve()),
        "finite": rollout["finite"] and all(summary["finite"] for summary in summaries.values()),
        "aggregate": loss_summary(all_losses),
        "prompts": summaries,
        "greedy_rollout": rollout,
    }


def write_json(path, payload):
    document = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if path is not None:
        path.write_text(document)
    return document


def baseline_perplexity(artifact, prompts, device, cache):
    if cache is None:
        return evaluate_perplexity(artifact, prompts, device)
    identity = {
        "schema": "flagmega.qwen4-perplexity/v1",
        "artifact_sha256": hashlib.sha256((artifact / "artifact.json").read_bytes()).hexdigest(),
        "prompts_sha256": hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest(),
    }
    if cache.exists():
        cached = json.loads(cache.read_text())
        if any(cached.get(key) != value for key, value in identity.items()):
            raise ValueError(f"Baseline cache {cache} does not match the artifact, prompts, and perplexity protocol.")
        return cached
    baseline = evaluate_perplexity(artifact, prompts, device)
    if baseline["finite"] and baseline["aggregate"]["ppl"] is not None:
        write_json(cache, {**identity, **baseline})
    return baseline


def compare_perplexity(candidate, baseline, max_rel_ppl_increase):
    def compare(actual, expected, limit):
        candidate_ppl, baseline_ppl = actual["ppl"], expected["ppl"]
        delta = relative = None
        if candidate_ppl is not None and baseline_ppl is not None:
            delta = candidate_ppl - baseline_ppl
            relative = delta / baseline_ppl
        return {
            "target_tokens": actual["target_tokens"],
            "baseline_mean_nll": expected["mean_nll"],
            "candidate_mean_nll": actual["mean_nll"],
            "baseline_ppl": baseline_ppl,
            "candidate_ppl": candidate_ppl,
            "delta_ppl": delta,
            "rel_delta_ppl_pct": relative * 100 if relative is not None else None,
            "max_rel_ppl_increase": limit,
            "pass": relative is not None and relative <= limit,
        }

    aggregate = compare(candidate["aggregate"], baseline["aggregate"], max_rel_ppl_increase)
    per_prompt = {
        str(length): compare(candidate["prompts"][str(length)], baseline["prompts"][str(length)],
                             MAX_PROMPT_REL_PPL_INCREASE)
        for length in PPL_LENGTHS
    }
    finite = candidate["finite"] and baseline["finite"]
    passed = finite and aggregate["pass"] and all(row["pass"] for row in per_prompt.values())
    return {
        "numerics": "pass" if passed else "fail",
        "finite": finite,
        **aggregate,
        "pass": passed,
        "per_prompt": per_prompt,
        "baseline": baseline,
        "candidate": candidate,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    reference = modes.add_parser("reference")
    reference.add_argument("--server", required=True, help="llama-server URL for the same GGUF and PLE shard")
    reference.add_argument("--prompts", type=Path, required=True)
    reference.add_argument("--output", type=Path, required=True)
    check = modes.add_parser("check")
    check.add_argument("artifact", type=Path)
    check.add_argument("--prompts", type=Path, required=True)
    check.add_argument("--reference", type=Path, required=True)
    check.add_argument("--device", default="cuda:0")
    perplexity = modes.add_parser("perplexity")
    perplexity.add_argument("artifact", type=Path)
    perplexity.add_argument("--prompts", type=Path, required=True)
    perplexity.add_argument("--baseline-artifact", type=Path, required=True)
    perplexity.add_argument("--baseline-cache", type=Path)
    perplexity.add_argument("--max-rel-ppl-increase", type=float, default=0.01)
    perplexity.add_argument("--device", default="cuda:0")
    perplexity.add_argument("--output", type=Path)
    args = parser.parse_args()
    prompts = read_prompts(args.prompts)
    if args.mode == "reference":
        args.output.write_text(json.dumps(reference_ids(args.server, prompts), indent=2) + "\n")
        return 0
    if args.mode == "perplexity":
        if not math.isfinite(args.max_rel_ppl_increase) or args.max_rel_ppl_increase < 0:
            parser.error("--max-rel-ppl-increase must be finite and nonnegative.")
        baseline = baseline_perplexity(args.baseline_artifact, prompts, args.device, args.baseline_cache)
        candidate = evaluate_perplexity(args.artifact, prompts, args.device)
        result = compare_perplexity(candidate, baseline, args.max_rel_ppl_increase)
        print(write_json(args.output, result), end="")
        return 0 if result["numerics"] == "pass" else 1

    references = json.loads(args.reference.read_text())
    if (not isinstance(references, dict) or set(references) != {str(length) for length in prompts}
            or any(type(token) is not int or token < 0 for token in references.values())):
        parser.error("--reference must contain one first-token ID for each prompt length.")

    import torch
    from flagmega.runtime import load

    runtime = load(args.artifact, device=args.device)
    try:
        comparisons = {}
        for length, prompt in prompts.items():
            ids, _ = generate(runtime, torch, prompt, device=args.device, count=1)
            expected = references[str(length)]
            comparisons[length] = {"reference": expected, "actual": ids[0], "match": ids[0] == expected}
    finally:
        runtime.close()
    passed = all(result["match"] for result in comparisons.values())
    print(json.dumps({"numerics": "pass" if passed else "fail", "prompts": comparisons}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
