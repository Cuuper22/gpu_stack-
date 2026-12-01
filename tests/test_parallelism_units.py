"""Metadata coverage for the parallelism scope."""

import sympy as sp

from gpu_stack import Registry
from gpu_stack.core.units import BPS, SECOND, byte


DIMENSIONLESS = sp.Integer(1)


def test_parallelism_variables_have_units_and_references():
    vars_list = Registry.systems["parallelism"].variables
    assert [v.name for v in vars_list if v.sp_units is None] == []
    assert [v.name for v in vars_list if not v.references] == []


def test_parallelism_equations_have_references_and_unit_checks():
    eqs_list = Registry.systems["parallelism"].equations
    assert [eq.name for eq in eqs_list if not eq.references] == []
    assert [
        eq.name
        for eq in eqs_list
        if not getattr(eq, "_check_units_flag", False)
    ] == []


def test_parallelism_representative_units_cover_axes_memory_and_comm():
    v = Registry.variables
    assert v["par.dp"].sp_units == DIMENSIONLESS
    assert v["par.tp"].sp_units == DIMENSIONLESS
    assert v["par.pp"].sp_units == DIMENSIONLESS
    assert v["par.batch.global"].sp_units == DIMENSIONLESS
    assert v["par.batch.tokens_per_step"].sp_units == DIMENSIONLESS
    assert v["par.mem.params"].sp_units == byte
    assert v["par.mem.total_per_gpu"].sp_units == byte
    assert v["par.zero3.mem_per_gpu"].sp_units == byte
    assert v["par.fsdp.allgather_buffer"].sp_units == byte
    assert v["par.offload.cpu.bw"].sp_units == BPS
    assert v["par.offload.cpu.time"].sp_units == SECOND
    assert v["par.pp.bubble_1f1b"].sp_units == DIMENSIONLESS
    assert v["par.pp.t_fwd"].sp_units == SECOND
    assert v["par.tp.comm_per_block"].sp_units == byte
    assert v["par.tp.exposed_time"].sp_units == SECOND
    assert v["par.moe.payload_per_layer"].sp_units == byte
    assert v["par.moe.group_bw"].sp_units == BPS
    assert v["par.cp.comm_per_layer"].sp_units == byte
