"""Checks unit and reference metadata for the collective-communication scope."""

import sympy as sp

from gpu_stack import Registry
from gpu_stack.core.units import BPS, SECOND, byte


DIMENSIONLESS = sp.Integer(1)

UNCHECKED_COLLECTIVE_EQUATIONS = {
    "col.eq.tree_depth",
    "col.eq.exposed_async_tp",
}


def test_collective_variables_have_units_and_references():
    vars_list = Registry.systems["collective"].variables
    assert [v.name for v in vars_list if v.sp_units is None] == []
    assert [v.name for v in vars_list if not v.references] == []


def test_collective_equations_have_references_and_curated_unit_checks():
    eqs_list = Registry.systems["collective"].equations
    checked = {
        eq.name
        for eq in eqs_list
        if getattr(eq, "_check_units_flag", False)
    }
    unchecked = {eq.name for eq in eqs_list} - checked

    assert [eq.name for eq in eqs_list if not eq.references] == []
    assert unchecked == UNCHECKED_COLLECTIVE_EQUATIONS


def test_collective_representative_units_cover_payload_times_and_bandwidths():
    v = Registry.variables
    assert v["col.n_ranks"].sp_units == DIMENSIONLESS
    assert v["col.payload"].sp_units == byte
    assert v["col.payload_per_rank"].sp_units == byte
    assert v["col.latency_crossover_bytes"].sp_units == byte
    assert v["col.allreduce.time_ring"].sp_units == SECOND
    assert v["col.allreduce.time_hier"].sp_units == SECOND
    assert v["col.allreduce.bw_effective"].sp_units == BPS
    assert v["col.moe.alltoall_time"].sp_units == SECOND
    assert v["col.alltoall.bw_effective"].sp_units == BPS
    assert v["col.moe.imbalance"].sp_units == DIMENSIONLESS
    assert v["col.allreduce.ring_alpha_coeff"].sp_units == DIMENSIONLESS
    assert v["col.allreduce.ring_beta_coeff"].sp_units == DIMENSIONLESS
