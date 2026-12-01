"""Checks unit and reference metadata for the cluster scope."""

import sympy as sp

from gpu_stack import Registry
from gpu_stack.core.units import BPS, FLOPS, SECOND, WATT, byte


DIMENSIONLESS = sp.Integer(1)
UNCHECKED_CLUSTER_EQUATIONS = set()


def test_cluster_variables_have_units_and_references():
    vars_list = Registry.systems["cluster"].variables
    assert [v.name for v in vars_list if v.sp_units is None] == []
    assert [v.name for v in vars_list if not v.references] == []


def test_cluster_equations_have_references_and_curated_unit_checks():
    eqs_list = Registry.systems["cluster"].equations
    checked = {
        eq.name
        for eq in eqs_list
        if getattr(eq, "_check_units_flag", False)
    }
    unchecked = {eq.name for eq in eqs_list} - checked

    assert [eq.name for eq in eqs_list if not eq.references] == []
    assert unchecked == UNCHECKED_CLUSTER_EQUATIONS


def test_cluster_representative_units_cover_power_bandwidth_storage_and_reliability():
    v = Registry.variables
    assert v["cluster.node.power"].sp_units == WATT
    assert v["cluster.rack.power"].sp_units == WATT
    assert v["cluster.site.power_it"].sp_units == WATT
    assert v["cluster.site.power_total_est"].sp_units == WATT
    assert v["cluster.rack.scaleout_bisection_bw"].sp_units == BPS
    assert v["cluster.site.nic_bw"].sp_units == BPS
    assert v["cluster.hs.scale_across_bw"].sp_units == BPS
    assert v["cluster.data.bytes_per_sample"].sp_units == byte
    assert v["cluster.data.max_sample_rate_from_storage"].sp_units == 1 / SECOND
    assert v["cluster.rel.checkpoint_size"].sp_units == byte
    assert v["cluster.rel.checkpoint_bw"].sp_units == BPS
    assert v["cluster.rel.site_failure_rate"].sp_units == 1 / SECOND
    assert v["cluster.rel.availability_est"].sp_units == DIMENSIONLESS
    assert v["cluster.site.flops_per_scaleout_byte"].sp_units == FLOPS / BPS
