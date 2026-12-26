# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""AMD gfx1201 (RDNA4 / Radeon AI PRO R9700) TIR implementation catalog.

T0: this starts from the portable catalog and adds only the vendor-neutral RDNA
entries gfx1151 already carries (plain scalar dense-matmul GEMV/split-K variants
and the chip-local Hyper-Connection pre-processing fallbacks) -- nothing here is
tied to gfx1151's Q4_0X8 packing. Quantized (``block_fp8`` / MoE routed-bank)
native-GGUF coverage for gfx1201 is tracked separately; see
``docs/design/03-targets-and-codegen.md``.
"""

from dataclasses import replace

from flagmega.codegen.triton.catalogs.core import portable_triton_implementation_model
from flagmega.codegen.triton.implementation import TritonImplementation


def gfx1201_catalog():
    """Return the portable catalog extended with gfx1201's vendor-neutral RDNA kernels."""
    model = portable_triton_implementation_model()
    extra = (
        # Plain dense GEMV and its K-split partial-reduction variants. The RDNA
        # on-chip cooperative megakernel tiles a single device's launch grid
        # across a non-degenerate block mesh (see
        # ``_AmdRdnaMachine.default_ftt_options``); a weight sharded across that
        # mesh on its K axis needs a chip-visible partial-owner reduction, which
        # the portable catalog alone does not provide.
        TritonImplementation(
            "tir.dense_matmul.scalar_gemv_tn16",
            "dense_matmul",
            "gemv",
            {"block_k": 64, "tile_n": 16},
            contract={
                "supports_local_row_loop": True,
                "input_kind": "logical",
                "epilogue": "none",
                "vectorization_kind": "scalar",
                "distribution_kind": "canonical",
            },
            facts={"portable_triton": True},
        ),
        TritonImplementation(
            "tir.dense_matmul.scalar_split_k_gemv",
            "dense_matmul",
            "split_k_gemv",
            {"block_k": 64, "split_k_block_k": 64, "tile_n": 16},
            contract={
                "supports_local_row_loop": True,
                "input_kind": "logical",
                "epilogue": "none",
                "vectorization_kind": "scalar",
                "distribution_kind": "reduction_split",
            },
            facts={"chip_visible_partial_owners": True, "portable_triton": True},
        ),
        TritonImplementation(
            "tir.dense_matmul.scalar_split_k_n_gemv",
            "dense_matmul",
            "split_k_gemv",
            {"block_k": 64, "split_k_block_k": 64, "tile_n": 16},
            contract={
                "supports_local_row_loop": True,
                "input_kind": "logical",
                "epilogue": "none",
                "vectorization_kind": "scalar",
                "distribution_kind": "output_reduction_split",
            },
            facts={"chip_visible_partial_owners": True, "portable_triton": True},
        ),
        TritonImplementation(
            "tir.greedy_sample.local_argmax",
            "greedy_sample",
            "distributed_argmax",
            {"vocab_tile": 1024, "single_owner": True},
            {"tie_break": "lowest_index", "single_owner": True},
            facts={"portable_triton": True, "internal_grid_barriers": 0},
        ),
        # Hyper-Connection pre-processing (norm / down-gate / collapse) chip-local
        # fallbacks -- portable Triton, scoped to on-chip memory only.
        *(
            TritonImplementation(
                f"tir.{family}.amd_chip_local",
                family,
                "local",
                {"elements_per_program": 256 if family == "hc_pre_collapse" else 512},
                facts={
                    "portable_triton": True,
                    "source_memory_scope": "chip",
                    "result_memory_scope": "chip",
                    "internal_grid_barriers": 0,
                },
            )
            for family in ("hc_pre_norm", "hc_pre_down_gate", "hc_pre_collapse")
        ),
    )
    preferences = {
        **model.preferences,
        "hc_pre_norm": ("tir.hc_pre_norm.amd_chip_local", *model.preferences.get("hc_pre_norm", ())),
        "hc_pre_down_gate": ("tir.hc_pre_down_gate.amd_chip_local", *model.preferences.get("hc_pre_down_gate", ())),
        "hc_pre_collapse": ("tir.hc_pre_collapse.amd_chip_local", *model.preferences.get("hc_pre_collapse", ())),
        "greedy_sample": ("tir.greedy_sample.local_argmax", *model.preferences.get("greedy_sample", ())),
        "dense_matmul": (
            *model.preferences.get("dense_matmul", ()),
            "tir.dense_matmul.scalar_split_k_gemv",
        ),
    }
    return replace(model, implementations=(*model.implementations, *extra), preferences=preferences)
