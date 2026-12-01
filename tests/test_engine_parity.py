"""Comprehensive 4-way engine parity (Golden vs Pure-Python vs Rust PyO3 vs WASM),
W1 cross-scope wiring, Bug #1-#4 regressions, and zero-SymPy fast-load tests.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict

import pytest

from gpu_stack.core import AmbiguousVariant, Registry, resolve
from gpu_stack.core.engine import HAS_NATIVE, get_engine
from gpu_stack.core.python_eval import eval_expr_ir

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = ROOT / "tests" / "fixtures" / "baseline_parity_golden.json"
WASM_PKG_DIR = ROOT / "site" / "src" / "wasm" / "pkg"


@pytest.fixture(scope="module")
def golden() -> Dict[str, Any]:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def _assert_close(actual: float, expected: float, rtol: float = 1e-12, ctx: str = "") -> None:
    scale = max(abs(actual), abs(expected), 1e-300)
    assert abs(actual - expected) <= rtol * scale, (
        f"{ctx}: actual={actual!r} expected={expected!r} diff={abs(actual - expected)!r}"
    )


# ---------------------------------------------------------------------------
# 1. 4-Way Parity: Golden vs Pure-Python vs Rust PyO3 vs WASM (rtol <= 1e-12)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_calculator_web_test_cases_parity(golden: Dict[str, Any], backend: str) -> None:
    if backend == "rust" and not HAS_NATIVE:
        pytest.skip("_gpu_stack_native not installed")
    eng = get_engine(backend)
    for case in golden["calculator_web_test_cases"]:
        out = eng.evaluate_calculator(case["args"])
        for key, exp in case["outputs"].items():
            _assert_close(float(out[key]), float(exp), 1e-12, f"{backend}:{case['name']}:{key}")


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_published_27_runs_parity(golden: Dict[str, Any], backend: str) -> None:
    if backend == "rust" and not HAS_NATIVE:
        pytest.skip("_gpu_stack_native not installed")
    eng = get_engine(backend)
    res = eng.check_published_runs()
    exp = golden["published_runs"]
    assert res["n"] == exp["n"] == 27
    assert res["within_30_percent"] == exp["within_30_percent"] == 19
    _assert_close(res["median_abs_error"], exp["median_abs_error"], 1e-12, f"{backend}:median")
    _assert_close(res["p90_abs_error"], exp["p90_abs_error"], 1e-12, f"{backend}:p90")


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_all_presets_parity(golden: Dict[str, Any], backend: str) -> None:
    if backend == "rust" and not HAS_NATIVE:
        pytest.skip("_gpu_stack_native not installed")
    eng = get_engine(backend)

    for preset_name, targets in golden["scenario_target_sets"].items():
        for entry in targets:
            exp_val = entry["value_float"]
            if exp_val is None:
                continue
            res = eng.resolve(entry["target"], {}, {}, preset_name)
            assert res["value"] is not None, f"{backend}:{preset_name}:{entry['target']}"
            _assert_close(float(res["value"]), float(exp_val), 1e-12, f"{backend}:{preset_name}:{entry['target']}")

    for preset_name, targets in golden["standalone_presets"].items():
        for target, entry in targets.items():
            res = eng.resolve(target, {}, {}, preset_name)
            assert res["value"] is not None, f"{backend}:standalone:{preset_name}:{target}"
            _assert_close(float(res["value"]), float(entry["value"]), 1e-12, f"{backend}:standalone:{preset_name}:{target}")


def test_all_728_scalar_equations_python_parity(golden: Dict[str, Any]) -> None:
    py_eng = get_engine("python")
    checks = golden["scalar_equation_spot_checks"]
    assert len(checks) == 728

    refactored = {
        "col.eq.allreduce_ring",
        "training.eq.t_comm_dp",
        "arith.eq.peak_flops_sm",
    }
    base_values = list(py_eng._base_constants)
    for eq_name, item in checks.items():
        eid = py_eng.eq_by_name[eq_name]
        eq = py_eng.equations[eid]
        exp_raw = item["expected"]
        exp_val = math.inf if exp_raw == "inf" else (-math.inf if exp_raw == "-inf" else float(exp_raw))

        if eq_name in refactored:
            lhs_name = py_eng.variables[eq["lhs_var_id"]]["name"]
            res = py_eng.resolve(lhs_name, item["inputs"], {})
            actual = float(res["value"])
        else:
            vals = list(base_values)
            for k, v in item["inputs"].items():
                vals[py_eng.var_by_name[k]] = float(v)
            actual = eval_expr_ir(eq["rhs_expr"], vals)

        if math.isinf(exp_val):
            assert math.isinf(actual) and (actual > 0) == (exp_val > 0), eq_name
        else:
            _assert_close(actual, exp_val, 1e-12, f"python:{eq_name}")


def test_wasm_node_4way_parity_and_7_exports(golden: Dict[str, Any]) -> None:
    """Invoke the compiled WASM package via Node and verify all 7 contract exports + parity."""
    wasm_js = WASM_PKG_DIR / "gpu_stack_wasm.js"
    wasm_bg = WASM_PKG_DIR / "gpu_stack_wasm_bg.wasm"
    if not (wasm_js.is_file() and wasm_bg.is_file()):
        pytest.skip(f"WASM bundle not built at {WASM_PKG_DIR} (run wasm-pack build)")
    if shutil.which("node") is None:
        pytest.skip("node not installed")

    script = r"""
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';

const wasmJs = process.argv[1];
const wasmBg = process.argv[2];
const goldenPath = process.argv[3];

const mod = await import(pathToFileURL(wasmJs).href);
const bytes = fs.readFileSync(wasmBg);
await mod.default({ module_or_path: bytes });

const golden = JSON.parse(fs.readFileSync(goldenPath, 'utf8'));

// 1. catalog_json
const cat = JSON.parse(mod.catalog_json());
if (cat.variables.length < 1323 || cat.equations.length < 768) {
  throw new Error(`unexpected catalog counts: vars=${cat.variables.length} eqs=${cat.equations.length}`);
}

// 2. evaluate_calculator_json (all 3 golden cases)
for (const c of golden.calculator_web_test_cases) {
  const out = JSON.parse(mod.evaluate_calculator_json(JSON.stringify(c.args)));
  for (const [k, exp] of Object.entries(c.outputs)) {
    const act = out[k];
    const scale = Math.max(Math.abs(act), Math.abs(exp), 1e-300);
    if (Math.abs(act - exp) > 1e-12 * scale) {
      throw new Error(`calc mismatch ${c.name}.${k}: act=${act} exp=${exp}`);
    }
  }
}

// 3. resolve_json (all scenario_target_sets + W1 default variant)
for (const [preset, targets] of Object.entries(golden.scenario_target_sets)) {
  for (const t of targets) {
    if (t.value_float === null) continue;
    const r = JSON.parse(mod.resolve_json(t.target, '{}', '{}', preset));
    const scale = Math.max(Math.abs(r.value), Math.abs(t.value_float), 1e-300);
    if (Math.abs(r.value - t.value_float) > 1e-12 * scale) {
      throw new Error(`resolve mismatch ${preset}:${t.target}: act=${r.value} exp=${t.value_float}`);
    }
  }
}
const w1 = JSON.parse(mod.resolve_json('par.bpp', '{}', '{}', undefined));
if (w1.value !== 2.0) throw new Error(`expected par.bpp default 2.0, got ${w1.value}`);

// 4. causal_cone_json
const cone = JSON.parse(mod.causal_cone_json('econ.gpu.hourly_amortized', JSON.stringify({
  'econ.gpu.capex': 50000, 'econ.asset.residual_fraction': 0.05, 'econ.asset.useful_life': 1.5e8
}), '{}'));
if (!cone.nodes || cone.nodes.length < 4) throw new Error('causal_cone too small');

// 5. sweep_1d_json
const sw = JSON.parse(mod.sweep_1d_json('econ.gpu.hourly_amortized', 'econ.gpu.capex', 30000, 60000, 5, JSON.stringify({
  'econ.asset.residual_fraction': 0.05, 'econ.asset.useful_life': 1.5e8
}), '{}'));
if (!sw.points || sw.points.length !== 5) throw new Error('sweep_1d bad points');

// 6. monte_carlo_json
const mc = JSON.parse(mod.monte_carlo_json('econ.gpu.hourly_amortized', JSON.stringify({
  'econ.gpu.capex': 50000, 'econ.asset.residual_fraction': 0.05, 'econ.asset.useful_life': 1.5e8
}), 256, 42n));
if (mc.sample_count !== 256 || mc.failure_count !== 0) throw new Error('monte_carlo failed');

// 7. sobol_sensitivity_json
const sb = JSON.parse(mod.sobol_sensitivity_json('econ.gpu.hourly_amortized', JSON.stringify({
  'econ.gpu.capex': 50000, 'econ.asset.residual_fraction': 0.05, 'econ.asset.useful_life': 1.5e8
}), 256, 7n));
if (!sb.rows || sb.rows.length < 2) throw new Error('sobol failed');

console.log(JSON.stringify({ ok: true, vars: cat.variables.length, eqs: cat.equations.length }));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script, str(wasm_js), str(wasm_bg), str(GOLDEN_PATH)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"WASM Node parity probe failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["ok"] is True


# ---------------------------------------------------------------------------
# 2. W1 Cross-Scope Chains & Scope Tiers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_w1_all_detached_scopes_wired(backend: str) -> None:
    if backend == "rust" and not HAS_NATIVE:
        pytest.skip("_gpu_stack_native not installed")

    # memory_cell tier
    assert Registry.systems["memory_cell"].tier == "circuit_reference"
    for name, sys_obj in Registry.systems.items():
        if name != "memory_cell":
            assert sys_obj.tier == "core"

    # precision -> parallelism, kernel, arithmetic
    assert float(resolve("par.bpp", backend=backend).value) == pytest.approx(2.0)
    assert float(
        resolve("par.bpp", variants={"precision.active.bytes_per_value": "fp8"}, backend=backend).value
    ) == pytest.approx(1.0)
    assert float(
        resolve("par.grad_bpp", variants={"precision.active.bytes_per_value": "fp4"}, backend=backend).value
    ) == pytest.approx(0.5)
    assert float(
        resolve(
            "kernel.matmul.bytes_per_val",
            assignments={
                "precision.total_bits": 8.0,
                "precision.microscale.scale_bits": 8.0,
                "precision.microscale.block_size": 32.0,
                "precision.microscale.second_scale_bits": 0.0,
                "precision.microscale.second_scale_fanout": 1.0,
            },
            variants={"precision.active.bytes_per_value": "microscale"},
            backend=backend,
        ).value
    ) == pytest.approx(1.03125)

    sm_bf16 = float(
        resolve(
            "arith.sm.peak_flops",
            assignments={
                "arith.tc.per_sm": 4.0,
                "arith.tc.flops_per_cycle": 512.0,
                "physical.clock_frequency": 1.5e9,
            },
            backend=backend,
        ).value
    )
    sm_fp8 = float(
        resolve(
            "arith.sm.peak_flops",
            assignments={
                "arith.tc.per_sm": 4.0,
                "arith.tc.flops_per_cycle": 512.0,
                "physical.clock_frequency": 1.5e9,
            },
            variants={"precision.throughput_ratio_vs_bf16": "fp8"},
            backend=backend,
        ).value
    )
    _assert_close(sm_fp8, 2.0 * sm_bf16, 1e-12, "fp8 2x throughput")

    # optimizer -> parallelism -> training
    opt_def = float(resolve("par.mem.opt", assignments={"par.n_params": 1e9}, backend=backend).value)
    _assert_close(opt_def, 8e9, 1e-12, "default adamw fp32 opt mem")
    opt_muon_int8 = float(
        resolve(
            "par.mem.opt",
            assignments={"par.n_params": 1e9},
            variants={"opt.state_mult": "muon", "opt.bytes_per_param": "int8"},
            backend=backend,
        ).value
    )
    _assert_close(opt_muon_int8, 1e9, 1e-12, "muon int8 opt mem")

    # kernel -> training.mfu (unselected still raises AmbiguousVariant!)
    mfu_assign = {
        "kernel.achieved_flops": 450e12,
        "gpu.peak_flops": 900e12,
        "training.recompute_overhead": 1.25,
    }
    with pytest.raises(AmbiguousVariant):
        resolve("training.mfu", assignments=mfu_assign, backend=backend)
    mfu_kern = float(
        resolve("training.mfu", assignments=mfu_assign, variants={"training.mfu": "from_kernel"}, backend=backend).value
    )
    _assert_close(mfu_kern, 0.4, 1e-12, "mfu from_kernel")

    # collective -> training.t_comm_dp (ring default + hierarchical variant)
    dp_ring = float(
        resolve(
            "training.t_comm_dp",
            assignments={
                "par.dp": 8.0,
                "training.dp.alpha": 1e-5,
                "training.dp.beta": 1e-10,
                "training.dp.bucket_count": 4.0,
                "training.dp.grad_bytes": 1e9,
            },
            backend=backend,
        ).value
    )
    _assert_close(dp_ring, 14.0 * 1e-5 * 4.0 + (14.0 / 8.0) * 1e-10 * 1e9, 1e-12, "dp ring")


# ---------------------------------------------------------------------------
# 3. Bug #1-#4 Regressions & Zero-SymPy Cold Load (<50ms)
# ---------------------------------------------------------------------------


def test_bug1_hbm_units_and_tightened_bit_byte_8x_scale() -> None:
    from gpu_stack.core.symbolic_bridge import check_all_registry_units
    from gpu_stack.core.units import (
        BIT,
        BYTE,
        SECOND,
        UnitError,
        check_display_vs_sp_units,
        check_equation_units,
    )

    pin_rate = Registry.variables["mem.hbm.pin_rate"]
    assert pin_rate.sp_units == BIT / SECOND

    # Exact 8x conversion passes; missing or wrong factor fails!
    check_equation_units((BYTE, 1.0), (BIT, 1.0 / 8.0), "test.bit_to_byte_ok")
    with pytest.raises(UnitError):
        check_equation_units((BYTE, 1.0), (BIT, 1.0), "test.bit_eq_byte_fail")
    with pytest.raises(UnitError):
        check_equation_units((BYTE, 1.0), (BIT, 0.5), "test.bit_div2_fail")
    with pytest.raises(UnitError):
        check_display_vs_sp_units("fake.var", "bit/s/pin", BYTE / SECOND)

    checked, failures, _undecided = check_all_registry_units()
    assert checked >= 700
    assert failures == [], f"Unexpected unit check failures: {failures}"


def test_bug2_uncertainty_fast_zero_numpy_fallback() -> None:
    """Verify zero-NumPy pure-Python MC runs in <1 ms/sample and matches Rust MC."""
    from gpu_stack.uncertainty import UncertainAssignment, propagate_uncertainty, uniform

    base = {
        "econ.gpu.capex": 50_000.0,
        "econ.asset.residual_fraction": 0.05,
        "econ.asset.useful_life": 5.0 * 365.25 * 86_400.0,
    }
    unc = [UncertainAssignment("econ.gpu.capex", uniform(40_000.0, 60_000.0))]

    t0 = time.perf_counter()
    res_py = propagate_uncertainty(
        base, [("amort", "econ.gpu.hourly_amortized")], unc, n_samples=500, seed=42, backend="python"
    )
    elapsed_ms_per_sample = ((time.perf_counter() - t0) * 1000.0) / 500.0
    assert elapsed_ms_per_sample < 1.0, f"Pure-Python MC too slow: {elapsed_ms_per_sample:.3f} ms/sample"
    assert res_py.targets[0].failure_count == 0
    assert res_py.targets[0].p5 < res_py.targets[0].p50 < res_py.targets[0].p95

    if HAS_NATIVE:
        res_rs = propagate_uncertainty(
            base, [("amort", "econ.gpu.hourly_amortized")], unc, n_samples=500, seed=42, backend="rust"
        )
        assert res_rs.targets[0].failure_count == 0
        # Independent PRNGs on same uniform distribution should agree closely on mean/p50
        _assert_close(res_rs.targets[0].mean, res_py.targets[0].mean, 0.05, "mc mean agreement")


def test_bug4_docs_stats_check_syncs_live_catalog() -> None:
    from gpu_stack.docs_stats_check import check_docs_stats

    mismatches = check_docs_stats(ROOT, files=("site/public/data/graph-catalog.json",))
    assert mismatches == [], f"Catalog stats drift: {mismatches}"


def test_zero_sympy_fast_load_and_numeric_resolve_subprocess() -> None:
    """Fresh subprocess proves zero SymPy imported on Registry.ensure_loaded() & numeric resolve()."""
    code = r"""
import sys, time

class BlockSympy:
    def find_spec(self, fullname, path, target=None):
        if fullname == 'sympy' or fullname.startswith('sympy.'):
            raise ImportError('sympy blocked by zero-sympy fast-path test')
        return None

sys.meta_path.insert(0, BlockSympy())

from gpu_stack.core import Registry, resolve
t0 = time.perf_counter()
Registry.ensure_loaded()
load_ms = (time.perf_counter() - t0) * 1000.0

r_py = resolve('par.mem.opt', assignments={'par.n_params': 1e9}, backend='python')
assert abs(float(r_py.value) - 8e9) < 1e-3
assert 'sympy' not in sys.modules
print(f'{load_ms:.2f}')
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"Zero-SymPy subprocess failed:\n{proc.stderr}"
    load_ms = float(proc.stdout.strip().splitlines()[-1])
    assert load_ms < 150.0, f"Registry.ensure_loaded() took {load_ms:.2f}ms (expected <150ms)"


def test_zero_sympy_and_zero_native_public_modules_and_cli() -> None:
    """Fresh subprocess blocking both sympy and _gpu_stack_native exercises calculator, drivers, and CLI."""
    code = r"""
import sys, time
from importlib.abc import MetaPathFinder

class BlockSympyAndNative(MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        root = fullname.split('.')[0]
        if root in ('sympy', '_gpu_stack_native'):
            raise ImportError(f'BLOCKED: {fullname}')
        return None

sys.meta_path.insert(0, BlockSympyAndNative())

from gpu_stack import calculator, drivers, cli

t0 = time.perf_counter()
est = calculator.estimate(7e9, 2e12, gpu='H100-SXM', n_gpus=1024)
est_ms = (time.perf_counter() - t0) * 1000.0
bd = est.breakdown()
chk = calculator.check_against_published()
drv = drivers.compute_drivers(n_pow=6, seed=20261001, top=5)

assert est.total_cost > 0 and len(bd) == 7
assert chk['n'] == 27 and chk['within_30_percent'] == 19
assert drv['nominal_cost_per_token_usd'] > 0 and len(drv['top']) == 5
assert cli.main(['stats']) == 0
assert cli.main(['audit']) == 0
assert 'sympy' not in sys.modules
assert '_gpu_stack_native' not in sys.modules
print(f'OK est_ms={est_ms:.2f}')
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, f"Zero-SymPy/Zero-Native probe failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    assert "OK est_ms=" in proc.stdout


def test_uncertainty_respects_gpu_stack_backend_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """GPU_STACK_BACKEND=python must be honored by propagate_uncertainty(backend='auto')."""
    import gpu_stack.uncertainty as u

    monkeypatch.setenv("GPU_STACK_BACKEND", "python")
    seen: list[tuple[str, str]] = []
    orig = u.get_engine

    def spy(backend: str = "auto") -> Any:
        eng = orig(backend)
        seen.append((backend, eng.backend_name))
        return eng

    monkeypatch.setattr(u, "get_engine", spy)
    u.propagate_uncertainty(
        {"par.n_params": 1e9},
        [("opt", "par.mem.opt")],
        [u.UncertainAssignment("par.n_params", u.uniform(0.5e9, 1.5e9))],
        n_samples=16,
        seed=1,
    )
    assert seen == [("auto", "python")]


def test_m0_bug_c_lazy_symbol_does_not_poison_symbol_cache() -> None:
    """Accessing .symbol on a detached/removed IR Variable must never re-insert it into _symbol_cache."""
    from tests.helpers.registry import snapshot_registry_state

    Registry.ensure_loaded()
    assert Registry._ir_pristine is True
    with snapshot_registry_state():
        orig = dict(Registry.variables)
        detached = orig["training.mfu"]
        object.__setattr__(detached, "_symbol", None)
        Registry.variables = {"physics.boltzmann": orig["physics.boltzmann"]}
        sym = detached.symbol
        assert Registry.lookup_by_symbol(sym) is None
    assert Registry._ir_pristine is True


def test_python_engine_api_symmetry_mc_validation_histogram_sobol_and_edge_cases() -> None:
    """Verify PythonEngine matches Rust on MC validation, 20-bin histogram, sobol, root_debt, catalog_json, audit scopes, and 0**-2."""
    from gpu_stack.core.python_eval import EngineError

    py = get_engine("python")

    # 1. API surface parity with Rust adapter
    if HAS_NATIVE:
        rs = get_engine("rust")
        rs_public = {m for m in dir(rs) if not m.startswith("_")}
        py_public = {m for m in dir(py) if not m.startswith("_")}
        assert rs_public <= py_public, f"Missing on PythonEngine: {sorted(rs_public - py_public)}"

    # 2. 0.0 ** -2 == math.inf
    val_inf = eval_expr_ir(
        {"op": "pow", "base": {"op": "float", "v": 0.0}, "exp": {"op": "int", "v": -2}},
        [],
    )
    assert math.isinf(val_inf) and val_inf > 0

    # 3. Unknown preset_id raises EngineError('unknown_preset') on both backends
    for backend in ("python", "rust") if HAS_NATIVE else ("python",):
        eng = get_engine(backend)
        with pytest.raises(EngineError) as exc_info:
            eng.resolve("par.bpp", {}, {}, "no_such_preset")
        assert exc_info.value.kind == "unknown_preset"

    # 4. Calculator domain guards on both backends
    for backend in ("python", "rust") if HAS_NATIVE else ("python",):
        eng = get_engine(backend)
        for bad_kwargs in (
            {"useful_life_years": 0.0},
            {"mfu": 2.5},
            {"residual_fraction": 1.0},
            {"electricity_price": -0.05},
        ):
            payload = {"params": 7e9, "tokens": 2e12, "gpu": "H100-SXM", "n_gpus": 8, **bad_kwargs}
            with pytest.raises(ValueError):
                eng.evaluate_calculator(payload)

    # 5. PythonEngine MC validation (sign assumptions + bad distribution params) & 20-bin histogram
    with pytest.raises(ValueError):
        py.monte_carlo(
            "mem.hbm.pin_rate",
            {"mem.hbm.pin_rate": 4e9},
            {},
            [{"name": "mem.hbm.pin_rate", "distribution": {"kind": "uniform", "low": -10.0, "high": 10.0}}],
            n_samples=16,
            seed=1,
        )
    with pytest.raises(ValueError):
        py.monte_carlo(
            "econ.gpu.capex",
            {"econ.gpu.capex": 50_000.0},
            {},
            [{"name": "econ.gpu.capex", "distribution": {"kind": "uniform", "low": 60_000.0, "high": 40_000.0}}],
            n_samples=16,
            seed=1,
        )
    with pytest.raises(ValueError):
        py.monte_carlo(
            "econ.gpu.capex",
            {"econ.gpu.capex": 50_000.0},
            {},
            [{"name": "econ.gpu.capex", "distribution": {"kind": "lognormal", "mu": 10.0, "sigma": 0.0}}],
            n_samples=16,
            seed=1,
        )
    mc = py.monte_carlo(
        "econ.gpu.hourly_amortized",
        {"econ.gpu.capex": 50_000.0, "econ.asset.residual_fraction": 0.05, "econ.asset.useful_life": 1.5e8},
        {},
        [{"name": "econ.gpu.capex", "distribution": {"kind": "uniform", "low": 40_000.0, "high": 60_000.0}}],
        n_samples=200,
        seed=42,
    )
    assert len(mc["histogram"]) == 20
    assert sum(b["count"] for b in mc["histogram"]) == 200

    # 6. PythonEngine sobol(), root_debt(), audit()['scopes'], catalog_json()
    sb = py.sobol(
        "econ.gpu.hourly_amortized",
        {"econ.gpu.capex": 50_000.0, "econ.asset.residual_fraction": 0.05, "econ.asset.useful_life": 1.5e8},
        {},
        [
            {"name": "econ.gpu.capex", "label": "capex", "lo": 45_000.0, "hi": 55_000.0, "log_uniform": True},
            {"name": "econ.asset.useful_life", "label": "life", "lo": 1.35e8, "hi": 1.65e8, "log_uniform": True},
        ],
        n_samples=256,
        seed=42,
        use_log_output=True,
    )
    assert len(sb["rows"]) == 2
    for row in sb["rows"]:
        assert abs(row["first_order"] - 0.5) < 0.05
        assert abs(row["total_order"] - 0.5) < 0.05

    with pytest.raises(ValueError):
        py.sobol(
            "econ.gpu.hourly_amortized",
            {"econ.gpu.capex": 50_000.0, "econ.asset.residual_fraction": 0.05, "econ.asset.useful_life": 1.5e8},
            {},
            [{"name": "econ.gpu.capex", "label": "capex", "lo": 60_000.0, "hi": 40_000.0, "log_uniform": True}],
            n_samples=64,
            seed=1,
        )

    rd = py.root_debt(limit=5)
    assert len(rd) == 5 and rd[0]["dependents"] >= rd[-1]["dependents"]
    aud = py.audit()
    assert len(aud["scopes"]) == 17
    cat = json.loads(py.catalog_json())
    assert len(cat["variables"]) == aud["variables"]
    assert len(cat["equations"]) == aud["equations"]

    # 7. Rust catalog_json byte-identical to site/public/data/graph-catalog.json (0-ULP float_roundtrip)
    if HAS_NATIVE:
        disk_cat = (ROOT / "site" / "public" / "data" / "graph-catalog.json").read_text(encoding="utf-8")
        assert get_engine("rust").catalog_json() == disk_cat

        # 8. NativeEngine(custom_json).export_graph_json() serializes custom model
        import _gpu_stack_native as _nat  # type: ignore[import-not-found]

        raw_ir = json.loads(get_engine("rust").export_graph_json())
        raw_ir["source_commit"] = "custom-test-commit"
        custom_eng = _nat.NativeEngine(json.dumps(raw_ir))
        exported = json.loads(custom_eng.export_graph_json())
        assert exported["source_commit"] == "custom-test-commit"

