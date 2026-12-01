"""Automated contract smoke tests pinning every symbol, attribute, array key,
and zero-SymPy import guarantee consumed by Cuuper22/heatwave."""

from __future__ import annotations

from dataclasses import replace
from importlib import resources
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

EXPECTED_ARRAY_KEYS = {
    "rack_power_w",
    "rack_temp_c_1min",
    "rack_max_gpu_temp_c_1min",
    "site_power_w",
    "site_mean_power_w_1h",
    "cov_rack_1min_planned_gpus_running",
    "cov_rack_1min_scheduled_checkpoint_gpus",
    "cov_rack_1min_step_phase_compute_fraction",
    "cov_rack_1min_outdoor_forecast_c",
    "cov_rack_1min_price_usd_per_kwh",
    "cov_rack_1min_carbon_g_per_kwh",
}
EXPECTED_META_KEYS = {"rack_ids", "site_ids", "rack_site_ids", "rack_gpu_counts"}
EXPECTED_COVARIATE_KEYS = {
    "planned_gpus_running",
    "scheduled_checkpoint_gpus",
    "step_phase_compute_fraction",
}
EXPECTED_E002_META_KEYS = {
    "data_kind",
    "source_file",
    "source_sha256",
    "median_power_w_laptop",
    "ratio_to_compute",
    "sample_counts",
    "compute_relative_std",
    "median_window_duration_s",
    "telemetry_update_period_s",
}


def test_heatwave_imports_without_sympy_and_within_budget():
    """Simulates Cuuper22/heatwave Colab `--no-deps` install: SymPy & core blocked, fast cold import."""
    code = """
import sys, time
class BlockSympyAndCore:
    def find_spec(self, name, path=None, target=None):
        if (
            name == "sympy"
            or name.startswith("sympy.")
            or name == "gpu_stack.core"
            or name.startswith("gpu_stack.core.")
        ):
            raise ModuleNotFoundError(f"{name!r} intentionally blocked in Heatwave contract test")
sys.meta_path.insert(0, BlockSympyAndCore())

t_total_0 = time.perf_counter()
t_pkg_0 = time.perf_counter()
import gpu_stack
pkg_ms = (time.perf_counter() - t_pkg_0) * 1000.0

import numpy  # noqa: F401  -- separate NumPy startup from Heatwave module overhead
t_hw_0 = time.perf_counter()
from gpu_stack.research import heatwave_sim as hs
from gpu_stack.research import heatwave_thermal as ht
hw_ms = (time.perf_counter() - t_hw_0) * 1000.0
total_ms = (time.perf_counter() - t_total_0) * 1000.0

assert "sympy" not in sys.modules
assert "gpu_stack.core" not in sys.modules
assert "gpu_stack.research.e001" not in sys.modules
assert hasattr(gpu_stack, "__file__")
assert hasattr(hs, "run_scenario") and hasattr(ht, "fit")
print(f"{pkg_ms:.2f} {hw_ms:.2f} {total_ms:.2f}")
"""
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    pkg_ms, hw_ms, total_ms = map(float, res.stdout.strip().splitlines()[-1].split())
    assert pkg_ms < 50.0, f"Cold `import gpu_stack` regressed to {pkg_ms:.1f} ms"
    assert hw_ms < 150.0, f"Incremental Heatwave import overhead after numpy regressed to {hw_ms:.1f} ms"
    assert total_ms < 500.0, f"Total cold Heatwave import regressed to {total_ms:.1f} ms"


def test_heatwave_sim_contract_without_raw_docs_e002_file(monkeypatch, tmp_path):
    """Proves build_config/run_scenario/plan_schedule/planned_covariates work even when
    docs/data/e002-checkpoint-power-raw-v1.json is absent (wheel install / pruned docs)."""
    import gpu_stack
    from gpu_stack.research import heatwave_sim as hs

    monkeypatch.setattr(hs, "_REPO_ROOT", tmp_path)

    # Verify default measure_e002_levels() and Windows-backslash legacy path fallback work from packaged summary
    measured = hs.measure_e002_levels()
    assert "schema" not in measured
    assert EXPECTED_E002_META_KEYS.issubset(measured.keys())
    assert measured["compute_relative_std"] == 0.07304028454693502
    measured_win = hs.measure_e002_levels(r"C:\repo\docs\data\e002-checkpoint-power-raw-v1.json")
    assert measured_win == measured

    e003_dir = Path(gpu_stack.__file__).resolve().parents[1] / "experiments" / "e003-heatwave"
    for scenario_file in ("sim-scenario-v2.json", "sim-scenario-v3.json"):
        sc = hs.load_scenario(e003_dir / scenario_file)
        cfg = hs.build_config(sc, seed=0)
        assert hasattr(cfg, "known_future_horizon_s") and hasattr(cfg, "horizon_s")
        assert cfg.layouts[0].site.site_id and cfg.layouts[0].racks[0].rack_id
        j0 = cfg.jobs[0]
        _ = (j0.submit_s, j0.start_s, j0.duration_s, j0.n_gpus, j0.to_dict())
        cfg2 = replace(cfg, jobs=cfg.jobs[:1])

        plans = hs.plan_schedule(cfg2)
        cov = hs.planned_covariates(cfg2, plans, 3600.0, "site")
        assert EXPECTED_COVARIATE_KEYS.issubset(cov.keys())

        # Use a short 6-hour slice for fast full-simulation array/meta contract verification
        sc_short = dict(sc)
        sc_short["horizon_s"] = 6 * 3600
        sc_short["outputs"] = {"gpu_windows": []}
        res = hs.run_scenario(sc_short, seed=0)
        arrs = res.to_arrays()
        assert EXPECTED_ARRAY_KEYS.issubset(arrs.keys())
        assert EXPECTED_META_KEYS.issubset(arrs["meta"].keys())
        assert EXPECTED_E002_META_KEYS.issubset(res.meta["measured_e002"].keys())


def test_measure_e002_levels_returns_isolated_deep_copy(monkeypatch, tmp_path):
    """Bug A regression: mutating nested dicts from measure_e002_levels() must not poison LRU cache."""
    from gpu_stack.research import heatwave_sim as hs

    monkeypatch.setattr(hs, "_REPO_ROOT", tmp_path)

    m1 = hs.measure_e002_levels()
    orig_ratio = m1["ratio_to_compute"]["idle-outside-active-window"]
    m1["ratio_to_compute"]["idle-outside-active-window"] = -999.0
    m1["median_power_w_laptop"]["canonical-healthy-compute"] = -1.0

    m2 = hs.measure_e002_levels()
    assert m2["ratio_to_compute"]["idle-outside-active-window"] == orig_ratio
    assert m2["median_power_w_laptop"]["canonical-healthy-compute"] > 0.0

    m3 = hs.measure_e002_levels("docs/data/e002-checkpoint-power-raw-v1.json")
    m3["ratio_to_compute"]["idle-outside-active-window"] = -777.0
    m4 = hs.measure_e002_levels("docs/data/e002-checkpoint-power-raw-v1.json")
    assert m4["ratio_to_compute"]["idle-outside-active-window"] == orig_ratio


def test_measure_e002_levels_rejects_suffix_boundary_collisions(monkeypatch, tmp_path):
    """Bug B regression: legacy fallback must enforce path-segment boundaries."""
    import pytest
    from gpu_stack.research import heatwave_sim as hs

    monkeypatch.setattr(hs, "_REPO_ROOT", tmp_path)

    for bogus in (
        "notdocs/data/e002-checkpoint-power-raw-v1.json",
        "evil_docs/data/e002-checkpoint-power-raw-v1.json",
        r"C:\notdocs\data\e002-checkpoint-power-raw-v1.json",
        "e002-checkpoint-power-raw-v1.json",
    ):
        with pytest.raises(FileNotFoundError):
            hs.measure_e002_levels(bogus)

    expected = hs.measure_e002_levels()
    for valid in (
        "docs/data/e002-checkpoint-power-raw-v1.json",
        "/nonexistent/prefix/docs/data/e002-checkpoint-power-raw-v1.json",
        r"docs\data\e002-checkpoint-power-raw-v1.json",
        r"C:\repo\docs\data\e002-checkpoint-power-raw-v1.json",
    ):
        assert hs.measure_e002_levels(valid) == expected


def test_build_config_accepts_explicit_null_e002_raw_path(monkeypatch, tmp_path):
    """Bug F regression: explicit `e002_raw_path: null` in scenario JSON must fall back cleanly."""
    import copy
    import gpu_stack
    from gpu_stack.research import heatwave_sim as hs

    monkeypatch.setattr(hs, "_REPO_ROOT", tmp_path)
    e003_dir = Path(gpu_stack.__file__).resolve().parents[1] / "experiments" / "e003-heatwave"
    sc = copy.deepcopy(hs.load_scenario(e003_dir / "sim-scenario-v3.json"))
    cfg_default = hs.build_config(sc, seed=0)

    sc["power_levels"]["e002_raw_path"] = None
    cfg_null = hs.build_config(sc, seed=0)
    assert cfg_null.levels == cfg_default.levels
    assert cfg_null.measured_levels == cfg_default.measured_levels


def test_registry_lazy_init_and_setter_edge_cases():
    """Bugs C, D, E1, E2 regressions in isolated fresh subprocesses."""
    cases = [
        # Bug C: stale _symbol_cache after Registry.variables setter
        (
            "from gpu_stack.core import var, Registry; "
            "orig = dict(Registry.variables); "
            "v = var('probe.stale', 'ps_sym', '1', 'd'); "
            "Registry.variables = orig; "
            "assert Registry.lookup_by_symbol(v.symbol) is None; "
            "assert Registry.lookup_by_symbol(orig['gpu.tdp'].symbol) is orig['gpu.tdp']"
        ),
        # Bug D: pre-load setters must not be overwritten on next read
        (
            "from gpu_stack.core.registry import Registry; "
            "d = {}; Registry.variables = d; "
            "assert Registry.variables is d and len(Registry.variables) == 0"
        ),
        (
            "from gpu_stack.core.registry import Registry; "
            "d = {}; Registry.equations = d; "
            "assert Registry.equations is d and len(Registry.equations) == 0"
        ),
        (
            "from gpu_stack.core.registry import Registry; "
            "d = {}; Registry.systems = d; "
            "assert Registry.systems is d and len(Registry.systems) == 0"
        ),
        # Bug E1: var() created before first Registry read survives alongside full graph
        (
            "from gpu_stack.core import var, Registry; "
            "v = var('custom.bl', 'x_bl', '1', 'd'); "
            "assert 'custom.bl' in Registry.variables; "
            "assert len(Registry.variables) == 1324; "
            "assert Registry.lookup_by_symbol(v.symbol) is v"
        ),
        # Bug E2: constants import before load wires into graph & survives reset+bootstrap
        (
            "from gpu_stack.constants import BOLTZMANN; "
            "from gpu_stack.core.registry import Registry; "
            "import gpu_stack; "
            "assert Registry.variables[BOLTZMANN.name] is BOLTZMANN; "
            "assert len(BOLTZMANN.dependents()) == 113; "
            "assert len(Registry.variables) == 1323; "
            "Registry.reset(); "
            "stats = gpu_stack.bootstrap(); "
            "assert stats['variables'] == 1323 and stats['equations'] == 768; "
            "from gpu_stack.constants import BOLTZMANN as B2; "
            "assert Registry.variables[B2.name] is B2 and len(B2.dependents()) == 113"
        ),
    ]
    for snippet in cases:
        subprocess.run([sys.executable, "-c", snippet], check=True)


def test_heatwave_thermal_calibration_contract():
    """Pins fit(), simulate(), all 5 required RCThermalParams fields, and report keys."""
    from gpu_stack.research import heatwave_thermal as ht

    P = np.where(np.arange(120) < 40, 3000.0, 7000.0)
    amb = np.full(120, 22.0)
    true_rc = ht.RCThermalParams(
        heat_capacity_j_per_k=2.0e5,
        resistance_k_per_w=2.0e-3,
        cooling_lag_s=0.0,
        cooling_capacity_w=math.inf,
        supply_setpoint_c=20.0,
    )
    T = ht.simulate(true_rc, P, amb, 1.0, 25.0)
    fitted, report = ht.fit(
        P,
        amb,
        T,
        1.0,
        initial={
            "heat_capacity_j_per_k": 1.5e5,
            "resistance_k_per_w": 1.5e-3,
            "supply_setpoint_c": 21.0,
        },
    )
    assert hasattr(fitted, "heat_capacity_j_per_k")
    assert hasattr(fitted, "resistance_k_per_w")
    assert hasattr(fitted, "cooling_lag_s")
    assert hasattr(fitted, "cooling_capacity_w")
    assert hasattr(fitted, "supply_setpoint_c")
    assert hasattr(fitted, "time_constant_s")
    assert isinstance(fitted.to_dict(), dict)
    assert "rmse_c" in report and "r2" in report and report["r2"] > 0.99


def test_hardware_specs_tdp_matches_h100_preset():
    """Verify packaged hardware_specs.json H100 TDP matches presets.hardware (700.0 W)."""
    raw = (
        resources.files("gpu_stack")
        .joinpath("data")
        .joinpath("hardware_specs.json")
        .read_text(encoding="utf-8")
    )
    specs = json.loads(raw)
    tdp_from_json = float(specs["gpus"]["h100_sxm_80gb_gpu"]["tdp_w"])
    assert tdp_from_json == 700.0

    from gpu_stack.presets.hardware import h100_sxm_80gb_gpu

    assert tdp_from_json == float(h100_sxm_80gb_gpu.assignments["gpu.tdp"])
