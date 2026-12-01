"""Checks unit and reference metadata for the kernel scope."""

import sympy as sp

from gpu_stack import Registry
from gpu_stack.core.units import FLOP, FLOPS, SECOND, byte


DIMENSIONLESS = sp.Integer(1)

UNCHECKED_KERNEL_EQUATIONS = {
    "kernel.eq.blocks_limit_threads",
    "kernel.eq.blocks_limit_regs",
    "kernel.eq.blocks_limit_smem",
    "kernel.eq.matmul_n_tiles_m",
    "kernel.eq.matmul_n_tiles_n",
    "kernel.eq.matmul_n_tiles_k",
}


def test_kernel_variables_have_units_and_references():
    vars_list = Registry.systems["kernel"].variables
    assert len(vars_list) >= 66
    assert [v.name for v in vars_list if v.sp_units is None] == []
    assert [v.name for v in vars_list if not v.references] == []


def test_kernel_equations_have_references_and_curated_unit_checks():
    eqs_list = Registry.systems["kernel"].equations
    checked = {
        eq.name
        for eq in eqs_list
        if getattr(eq, "_check_units_flag", False)
    }
    unchecked = {eq.name for eq in eqs_list} - checked

    assert len(eqs_list) >= 42
    assert [eq.name for eq in eqs_list if not eq.references] == []
    assert len(checked) >= 34
    assert unchecked == UNCHECKED_KERNEL_EQUATIONS


def test_kernel_representative_units_cover_roofline_occupancy_gemm_and_attention():
    v = Registry.variables
    assert v["kernel.flops"].sp_units == FLOP
    assert v["kernel.bytes"].sp_units == byte
    assert v["kernel.arith_intensity"].sp_units == FLOP / byte
    assert v["kernel.compute_ceiling"].sp_units == FLOPS
    assert v["kernel.roofline_flops"].sp_units == FLOPS
    assert v["kernel.time"].sp_units == SECOND
    assert v["kernel.global_load_count"].sp_units == DIMENSIONLESS

    assert v["kernel.cta.threads_per_block"].sp_units == DIMENSIONLESS
    assert v["kernel.cta.reg_bytes_per_block"].sp_units == byte
    assert v["kernel.occupancy"].sp_units == DIMENSIONLESS
    assert v["kernel.latency_hiding_factor"].sp_units == DIMENSIONLESS
    assert v["kernel.achieved_flops"].sp_units == FLOPS

    assert v["kernel.matmul.M"].sp_units == DIMENSIONLESS
    assert v["kernel.matmul.bytes_per_val"].sp_units == byte
    assert v["kernel.matmul.flops"].sp_units == FLOP
    assert v["kernel.matmul.bytes_tiled"].sp_units == byte
    assert v["kernel.matmul.arith_intensity_tiled"].sp_units == FLOP / byte

    assert v["kernel.attn.batch_heads"].sp_units == DIMENSIONLESS
    assert v["kernel.attn.bytes_per_val"].sp_units == byte
    assert v["kernel.attn.flops"].sp_units == FLOP
    assert v["kernel.attn.bytes_flash"].sp_units == byte
    assert v["kernel.attn.arith_intensity_flash"].sp_units == FLOP / byte
