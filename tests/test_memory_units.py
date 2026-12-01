"""Checks unit and provenance metadata across memory_subsystem and memory_cell scopes."""

from gpu_stack import Registry
from gpu_stack.core.units import BIT, BPS, JOULE, SECOND, VOLT, check_dimensional_consistency


BYTE = BPS * SECOND


def _assert_units(var_name, expected_units):
    check_dimensional_consistency(
        expected_units,
        Registry.variables[var_name].sp_units,
        var_name,
    )


def test_owned_memory_variable_groups_have_sympy_units():
    memory_vars = (
        list(Registry.systems["memory_subsystem"].variables)
        + list(Registry.systems["memory_cell"].variables)
    )
    assert memory_vars
    missing = [v.name for v in memory_vars if v.sp_units is None]
    assert missing == []


def test_representative_memory_units_are_dimensionally_consistent():
    _assert_units("mem.reg.bw_peak", BPS)
    _assert_units("mem.smem.bank_width", BYTE)
    _assert_units("mem.l2.latency", SECOND)
    _assert_units("mem.hbm.capacity_effective", BYTE)
    _assert_units("mem.hbm.pin_rate", BIT / SECOND)
    _assert_units("mem.energy.per_byte_hbm", JOULE / BYTE)
    _assert_units("memcell.sram.snm_read", VOLT)
    _assert_units("memcell.dram.stored_charge", JOULE / VOLT)


def test_owned_memory_equations_have_provenance_refs():
    memory_eqs = (
        list(Registry.systems["memory_subsystem"].equations)
        + list(Registry.systems["memory_cell"].equations)
    )
    assert memory_eqs
    missing = [eq.name for eq in memory_eqs if not eq.references]
    assert missing == []


def test_curated_memory_equations_have_unit_checks_enabled():
    memory_eqs = (
        list(Registry.systems["memory_subsystem"].equations)
        + list(Registry.systems["memory_cell"].equations)
    )
    checked = {eq.name for eq in memory_eqs if getattr(eq, "_check_units_flag", False)}

    assert {
        "mem.eq.reg_bw_peak",
        "mem.eq.smem_bw_peak",
        "mem.eq.hbm_bw_per_channel",
        "mem.eq.hbm_capacity_effective",
        "memcell.eq.sram6t_area",
    } <= checked
