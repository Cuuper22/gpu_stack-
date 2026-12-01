"""Checks unit and reference metadata for the economics scope (IR-driven)."""

from gpu_stack import Registry
from gpu_stack.core.units import (
    ENERGY_PRICE,
    ENERGY_PRICE_KWH,
    GIGABYTE,
    KILOGRAM,
    KILOWATT,
    KWH,
    LITER,
    MONTH,
    SECOND,
    TONNE,
    USD,
    USD_RATE,
    WATT,
    YEAR,
    byte,
)


OPEX_CHECKED_EQUATIONS = {
    "econ.eq.job_dc_power",
    "econ.eq.price_kwh",
    "econ.eq.ws_from_kwh",
    "econ.eq.peak_demand_kw",
    "econ.eq.capacity_charge_rate",
    "econ.eq.maintenance_cost_rate",
    "econ.eq.network_transit_cost_rate",
    "econ.eq.carbon_emission_rate",
    "econ.eq.carbon_cost_rate",
    "econ.eq.run_power_cost",
    "econ.eq.water_cost_rate",
}

FINANCE_CHECKED_EQUATIONS = {
    "econ.eq.allocated_fixed_cost_factor",
    "econ.eq.job_capex_rate",
}


def test_economics_variables_and_equations_have_metadata():
    econ_sys = Registry.systems["economics"]
    assert econ_sys.variables
    assert all(v.sp_units is not None for v in econ_sys.variables)
    assert all(v.references for v in econ_sys.variables)
    assert all(eq.references for eq in econ_sys.equations)


def test_opex_and_finance_unit_checked_relations_are_enabled():
    checked = {
        eq.name
        for eq in Registry.systems["economics"].equations
        if getattr(eq, "_check_units_flag", False)
    }
    assert OPEX_CHECKED_EQUATIONS <= checked
    assert FINANCE_CHECKED_EQUATIONS <= checked


def test_opex_units_cover_power_network_water_and_carbon_paths():
    v = Registry.variables
    assert v["econ.job.dc_power"].sp_units == WATT
    assert v["econ.power.price_kwh"].sp_units == ENERGY_PRICE_KWH
    assert v["econ.power.peak_demand_kw"].sp_units == KILOWATT
    assert v["econ.power.capacity_charge_kw_month"].sp_units == USD / (KILOWATT * MONTH)
    assert v["econ.water.price_per_liter"].sp_units == USD / LITER
    assert v["econ.maintenance.fraction_per_year"].sp_units == 1 / YEAR
    assert v["econ.power.price_ws"].sp_units == ENERGY_PRICE
    assert v["econ.power.capacity_charge_rate"].sp_units == USD_RATE
    assert v["econ.water.cost_rate"].sp_units == USD_RATE
    assert v["econ.network.transit_price_per_gb"].sp_units == USD / GIGABYTE
    assert v["econ.network.egress_bytes_per_s"].sp_units == byte / SECOND
    assert v["econ.carbon.intensity_kg_per_kwh"].sp_units == KILOGRAM / KWH
    assert v["econ.carbon.emission_rate"].sp_units == KILOGRAM / SECOND
    assert v["econ.carbon.price_per_tonne"].sp_units == USD / TONNE


def test_finance_units_cover_allocation_discount_and_capex_rate_paths():
    v = Registry.variables
    assert v["econ.cluster.utilization"].sp_units == 1
    assert v["econ.job.allocated_fixed_cost_factor"].sp_units == 1
    assert v["econ.job.capex_rate"].sp_units == USD / SECOND
    assert v["econ.finance.wacc_annual"].sp_units == 1
    assert v["econ.finance.discount_factor_run"].sp_units == 1
    assert v["econ.finance.npv_run_cost"].sp_units == USD
