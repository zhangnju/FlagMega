# Qwen4-35B-A3B Q4_K_M on AMD Radeon AI PRO R9700 32GB (`decode-1`, Triton-TLE RDNA4)

Batch-1 autoregressive decode of sparse hybrid **Qwen4-35B-A3B (`qwen4exp`, 41 layers = 30 Gated
DeltaNet + 10 QSA/DSA Paged Attention layers + 1 MTP layer, 4-stream Hyper-Connections, `256`
routed experts with Top-8 active + 1 shared expert + embedded Per-Layer Embeddings, Q4_K_M /
Q5_K / Q6_K)** on a single **AMD Radeon AI PRO R9700 32GB (`amd-gfx1201`, RDNA4, ECC enabled)**
using FlagMega's staged Triton-TLE compiler.

## Status

**This example is a source-only skeleton: it has not yet been compiled or measured.** No
performance numbers are published here (see [`AGENTS.md`](../../../AGENTS.md) rule 6 — this
repository does not report estimated, copied, or rounded-up numbers). `model.json`'s
`performance` field is `null` and `flagrelease.status` is `source_only` until a real compile and
benchmark run on this hardware produces one.

What is already confirmed, and what is still open, as of this skeleton's authoring:

| Question | Answer |
| --- | --- |
| Is `amd-gfx1201` + Triton-TLE + a GGUF checkpoint a working combination in this repository? | Yes for a *dense* model: [`examples/03-qwen3.8-27b/amd-rdna-iq4`](../../03-qwen3.8-27b/amd-rdna-iq4) compiles and measures Qwen3.8-27B IQ4_XS on the same `R9700 (gfx1201)` card, `38.25 tok/s` vs `llama.cpp` HIP `34.03 tok/s` (`1.12x`). That is a different architecture (dense, no MoE/GDN/QSA hybrid), so it only establishes that the target and backend are reachable, not that Qwen4-35B-A3B's ops are tuned for RDNA4. |
| Is the AMD target full or a placeholder? | [`src/flagmega/targets/amd/machine.py`](../../../src/flagmega/targets/amd/machine.py) documents RDNA (`gfx1100`/`gfx1151`/`gfx1201`) as **T0**: the physical capability and mesh are real, but the planner services (bufferization, package plan, verifier, launch) are placeholders reused from the NVIDIA SM90 machine until RDNA-native policies land. A compile may therefore produce a working but unoptimized artifact, or may surface a gap that needs a FlagMega change — either outcome is expected and should be recorded here, not hidden. |
| Does this checkpoint need a separate PLE sidecar, like the H800 IQ4_XS example does? | No. Reading this GGUF's header (`general.architecture = qwen4exp`) shows the `qwen4exp.ple.*` fields (layer, n-gram, head offsets/vocab sizes) are embedded directly in the 3-shard GGUF; no `ple-*.gguf` sidecar is required. |
| Where does the checkpoint come from? | `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` was **not** downloaded from a public repository's `Q4_K_M` build — it was produced locally (no `quantize.imatrix.*` metadata, no `general.quantized_by`/`general.repo_url`, 3-way split vs. upstream's 2-way). Record the quantization command and source checkpoint revision here once known, so this example's provenance is reproducible. |

## 1. Hardware & Environment

| Item | Value |
| --- | --- |
| **GPU** | AMD Radeon AI PRO R9700 32GB (`amd-gfx1201`, RDNA4), ECC enabled (lower effective HBM bandwidth than an ECC-off R9700) |
| **Host** | ROCm PyTorch build (`torch 2.10.0+rocm7.2.4`), Python 3.12 |
| **FlagTree** | Built from [`ci/flagtree-ref.txt`](../../../ci/flagtree-ref.txt)'s pinned revision with `FLAGTREE_BACKEND=amd` |
| **Checkpoint** | `Qwen4-35B-A3B-Q4_K_M` (3 GGUF shards, ~32.9 GiB total; 41 layers = 30 GDN + 10 QSA + 1 MTP, `d_model=2048`, 4-stream `8192`-wide Hyper-Connections, 256 routed experts / Top-8 active + 1 shared, embedded PLE, `vocab=248,320`) |
| **Target** | `--target amd-gfx1201 --codegen-backend triton` |

## 2. Build FlagTree, then FlagMega

```sh
git clone https://github.com/flagos-ai/FlagTree.git
git -C FlagTree checkout "$(cat ci/flagtree-ref.txt)"
python -m pip install -r FlagTree/python/requirements.txt
export FLAGTREE_BACKEND=amd
python -m pip install ./FlagTree
python -m pip install -e '.[gguf]'
flagmega --help
```

See [`docs/start/installation.md`](../../../docs/start/installation.md) for the full matrix and
common install failures (e.g. `GLIBCXX_3.4.30 not found`).

## 3. Compile (baseline, no tuning)

```sh
CHECKPOINT=/path/to/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
WORK_DIR=examples/04-qwen4-35b-a3b/amd-r9700-q4_k_m

python "$WORK_DIR/compile.py" \
  --checkpoint "$CHECKPOINT" \
  --decisions none \
  --output "$WORK_DIR/.local/artifact"
```

`compile.py --decisions none` runs the plain `flagmega compile --model ... --full-model --bucket
decode --target amd-gfx1201 --codegen-backend triton --emit-executable` path and then `flagmega
artifact verify`. There is no tuned `tir_decisions.py` for this target yet — once an
`flagmega opt` run on this hardware selects one, point `compile.py --decisions
<path/to/tir_decisions.py>` (or its default) at it and this README's Section 4 stops being empty.

## 4. Numerical gate and benchmark (not yet run)

```sh
python "$WORK_DIR/numerics.py" perplexity "$WORK_DIR/.local/artifact" \
  --prompts "$WORK_DIR/prompts.json" \
  --baseline-artifact "$WORK_DIR/.local/artifact" \
  --device cuda:0 \
  --output "$WORK_DIR/.local/perplexity.json"

python "$WORK_DIR/benchmark.py" "$WORK_DIR/.local/artifact" \
  --prompts "$WORK_DIR/prompts.json" \
  --device cuda:0 \
  --runs 3 \
  --output "$WORK_DIR/.local/benchmark.json"
```

`benchmark.py` and `numerics.py` are copied verbatim from
[`nvidia-h800-iq4`](../nvidia-h800-iq4) — both are vendor-neutral (they only call
`flagmega.runtime.load(artifact, device=...)` and PyTorch's `cuda:0` device alias, which ROCm
PyTorch also exposes), so the same host-visible batch-1 greedy decode boundary and
teacher-forced-perplexity gate apply unchanged. Per [`AGENTS.md`](../../../AGENTS.md), when these
are actually run: report every measured run (including ties/regressions), state hardware,
FlagTree revision, and the measurement boundary, and never substitute a number from a different
target or checkpoint.

## 5. DFlash2 (planned, not yet implemented here)

`RadixArk/Qwen4-35B-A3B-Dflash2` (the MTP/speculative drafter companion to this checkpoint
family) is staged locally for a follow-up `dflash2/` subdirectory, modeled on
[`nvidia-rtx5060ti-nvfp4/dflash2`](../nvidia-rtx5060ti-nvfp4/dflash2). That work is deferred
until the plain decode path in Sections 3–4 compiles, passes `flagmega artifact verify`, and
passes the numerical gate on this card — speculative decode correctness is only meaningful
relative to a working non-speculative baseline on the same hardware.

## 6. Next steps

1. Run Section 2–3 on the R9700 and record whether `flagmega compile` / `artifact verify`
   succeed as-is, or what gap (T0 placeholder policy, missing RDNA kernel, etc.) they surface.
2. If it compiles, run Section 4's numerical gate before any timing.
3. If the gate passes, run `flagmega opt` to produce a tuned decision plan and real, reproducible
   throughput numbers — only then fill in this README's Status table and `model.json`'s
   `performance` field.
4. Add `dflash2/` once 1–3 are done.
