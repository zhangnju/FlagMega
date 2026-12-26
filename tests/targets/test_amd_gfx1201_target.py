# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-constructible tests for the AMD RDNA4 (amd-gfx1201) target's vendor-neutral catalog.

gfx1201 previously had no AMD-specific catalog at all and silently fell back to the
plain portable model, which has no ``distribution_kind: reduction_split`` dense-matmul
candidate that admits a ragged (non-tile-aligned) K split -- only a tile-aligned one
(``tir.dense_matmul.split_k_gemv``, contract ``requires_full_reduction_tiles``). A
Hyper-Connection down-projection sharded across the RDNA on-chip block mesh on its K
axis (see ``_AmdRdnaMachine.default_ftt_options``) needs the ragged variant, which this
module registers (ported from ``amd-gfx1151``, which carries the same vendor-neutral
entries alongside its gfx1151-only Q4_0X8 ones).
"""

from __future__ import annotations

from flagmega.targets import get_target, target_names
from flagmega.targets.amd.gfx1201 import AmdGfx1201Target


def test_amd_gfx1201_target_registration():
    assert "amd-gfx1201" in target_names()
    target = get_target("amd-gfx1201")
    assert isinstance(target, AmdGfx1201Target)
    assert target.codegen_platform == "amd"
    assert target.codegen_architecture == "gfx1201"


def test_amd_gfx1201_implementation_model_registers_vendor_neutral_rdna_kernels():
    target = get_target("amd-gfx1201")
    model = target.triton_implementation_model
    ids = {impl.id for impl in model.implementations}
    expected = {
        "tir.dense_matmul.scalar_gemv_tn16",
        "tir.dense_matmul.scalar_split_k_gemv",
        "tir.dense_matmul.scalar_split_k_n_gemv",
        "tir.greedy_sample.local_argmax",
        "tir.hc_pre_norm.amd_chip_local",
        "tir.hc_pre_down_gate.amd_chip_local",
        "tir.hc_pre_collapse.amd_chip_local",
    }
    assert expected <= ids
    for impl in model.implementations:
        warps = impl.parameters.get("compute_num_warps")
        if warps is not None:
            cpp_only = "_wmma" in impl.id or impl.facts.get("portable_triton") is False
            assert warps <= (8 if cpp_only else 4), impl.id


def test_amd_gfx1201_registers_the_ragged_reduction_split_dense_matmul():
    """The specific gap this module fixes: a scalar (non-tile-aligned) K-split
    GEMV candidate, distinct from the portable catalog's tile-aligned one."""
    target = get_target("amd-gfx1201")
    model = target.triton_implementation_model
    ragged = next(impl for impl in model.implementations if impl.id == "tir.dense_matmul.scalar_split_k_gemv")
    assert ragged.contract["distribution_kind"] == "reduction_split"
    assert "requires_full_reduction_tiles" not in ragged.contract
    assert ragged.facts.get("chip_visible_partial_owners") is True

    tile_aligned = next(impl for impl in model.implementations if impl.id == "tir.dense_matmul.split_k_gemv")
    assert tile_aligned.contract.get("requires_full_reduction_tiles") is True


def test_amd_gfx1201_dense_matmul_preference_prefers_the_ragged_split():
    model = get_target("amd-gfx1201").triton_implementation_model
    assert model.preferences["dense_matmul"][-1] == "tir.dense_matmul.scalar_split_k_gemv"
