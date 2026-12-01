"""Checks unit and reference metadata for the interconnect scope."""

import sympy as sp

from gpu_stack import Registry
from gpu_stack.core.units import BPS, SECOND, byte


DIMENSIONLESS = sp.Integer(1)

UNCHECKED_INTERCONNECT_EQUATIONS = {
    "link.eq.msg_packets",
}


def test_interconnect_variables_have_units_and_references():
    vars_list = Registry.systems["interconnect"].variables
    assert [v.name for v in vars_list if v.sp_units is None] == []
    assert [v.name for v in vars_list if not v.references] == []


def test_interconnect_equations_have_references_and_curated_unit_checks():
    eqs_list = Registry.systems["interconnect"].equations
    checked = {
        eq.name
        for eq in eqs_list
        if getattr(eq, "_check_units_flag", False)
    }
    unchecked = {eq.name for eq in eqs_list} - checked

    assert [eq.name for eq in eqs_list if not eq.references] == []
    assert unchecked == UNCHECKED_INTERCONNECT_EQUATIONS


def test_interconnect_representative_units_cover_fabric_latency_and_bandwidth():
    v = Registry.variables
    assert v["link.raw_line_rate"].sp_units == BPS
    assert v["link.packet.payload_bytes"].sp_units == byte
    assert v["link.packet.efficiency"].sp_units == DIMENSIONLESS
    assert v["link.effective_bw"].sp_units == BPS
    assert v["link.latency"].sp_units == SECOND
    assert v["link.alpha"].sp_units == SECOND
    assert v["link.beta"].sp_units == SECOND / byte
    assert v["link.bandwidth_delay_product"].sp_units == byte
    assert v["link.nvlink.bw_effective"].sp_units == BPS
    assert v["link.nvlink.hop_latency"].sp_units == SECOND
    assert v["link.scaleout.bw_effective"].sp_units == BPS
    assert v["link.switch.radix"].sp_units == DIMENSIONLESS
    assert v["link.ratio.intra_over_scale_out"].sp_units == DIMENSIONLESS
