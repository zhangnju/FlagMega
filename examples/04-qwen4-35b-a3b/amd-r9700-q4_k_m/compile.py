#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile and verify Qwen4-35B-A3B Q4_K_M batch-one decode for AMD RDNA4 (gfx1201 / R9700)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
# No tuned decision plan has been published for this target yet (see README,
# Section "Status"). Once an `flagmega opt` run selects one, point
# PUBLISHED_IR at its `artifacts/ir/.../final.py` the same way the other
# qwen4-35b-a3b examples do.
PUBLISHED_IR = HERE / "artifacts" / "ir" / "unused_functions_removed" / "final.py"
DEFAULT_DECISIONS = HERE / "tir_decisions.py"


def _run(cmd: list[str]) -> int:
    return subprocess.run(cmd, check=False).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Path to shard 1 of the Qwen4-35B-A3B Q4_K_M GGUF")
    parser.add_argument("--output", required=True, help="Output executable artifact directory")
    parser.add_argument(
        "--decisions",
        default=str(DEFAULT_DECISIONS) if DEFAULT_DECISIONS.is_file() else "none",
        help="TIR/launch SelectionPlan override file (pass 'none' for default policy)",
    )
    parser.add_argument(
        "--ir", type=Path, default=PUBLISHED_IR,
        help="Trusted unused_functions_removed Python IR for the TIR decision plan",
    )
    parser.add_argument("--placement", help="Override the target's placement mesh")
    args = parser.parse_args()

    # The qwen4_moe importer only attaches a `shape-bucket/v2` declaration (which
    # `--bucket decode` requires, even for a decode-only build) when prefill
    # support is requested. See README "Status" for why this differs from the
    # nvidia-h800-iq4 template this script was derived from.
    os.environ.setdefault("FLAGMEGA_QWEN4_ENABLE_PREFILL", "1")

    flagmega = [sys.executable, "-m", "flagmega"]
    placement = ["--placement", args.placement] if args.placement else []
    if str(args.decisions).lower() == "none":
        rc = _run([
            *flagmega, "compile",
            "--model", args.checkpoint,
            "--full-model",
            "--bucket", "decode",
            "--target", "amd-gfx1201",
            "--codegen-backend", "triton",
            *placement,
            "--emit-executable",
            "--dump-stages", "none",
            "--output", args.output,
        ])
        if rc:
            return rc
        return _run([*flagmega, "artifact", "verify", args.output])

    source_ir = args.ir.expanduser()
    if not source_ir.is_file():
        parser.error(f"missing decision input {source_ir}; supply its trusted checkpoint with --ir, "
                     "or use --decisions none for a baseline build")

    with tempfile.TemporaryDirectory(prefix="flagmega-qwen4-gfx1201-") as tmp_text:
        tmp = Path(tmp_text)
        proposal = tmp / "proposal"
        rc = _run([
            *flagmega, "compile",
            "--input", str(source_ir),
            "--target", "amd-gfx1201",
            "--codegen-backend", "triton",
            *placement,
            "--stop-after", "propose-tir",
            "--dump-stages", "none",
            "--output", str(proposal),
        ])
        if rc:
            return rc
        proposal_ir = proposal / "ir" / "final.py"
        rc = _run([
            *flagmega, "verify", str(proposal_ir),
            "--expect-stage", "selected_tir_variants",
            "--expect-dialect", "high_level",
        ])
        if rc:
            return rc
        selected_ir = tmp / "selected.py"
        rc = _run([
            *flagmega, "stage", "lower-tir",
            "--input", str(proposal_ir),
            "--target", "amd-gfx1201",
            *placement,
            "--decisions", str(Path(args.decisions).expanduser()),
            "--output", str(selected_ir),
        ])
        if rc:
            return rc
        rc = _run([
            *flagmega, "verify", str(selected_ir),
            "--expect-stage", "selected_tir",
            "--expect-dialect", "semantic_tir",
        ])
        if rc:
            return rc
        rc = _run([
            *flagmega, "resume",
            "--input", str(selected_ir),
            "--checkpoint", args.checkpoint,
            "--target", "amd-gfx1201",
            "--codegen-backend", "triton",
            *placement,
            "--emit-executable",
            "--dump-stages", "none",
            "--output", args.output,
        ])
        if rc:
            return rc
    return _run([*flagmega, "artifact", "verify", args.output])


if __name__ == "__main__":
    raise SystemExit(main())
