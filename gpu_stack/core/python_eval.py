"""Pure-Python Colab-safe equation-graph engine over `gpu_stack/data/graph_ir.json`.

Uses ONLY the Python standard library (`json`, `math`, `random`, `collections`,
`importlib.resources`) — ZERO `sympy`, ZERO `numpy`, ZERO `rustc`.

Matches `crates/gpu_stack_core` (Rust / PyO3 / WASM) and baseline SymPy to
`rtol <= 1e-12` across all 38 presets, all calculator cases, all 27 published
runs, and all scalar equations.
"""

from __future__ import annotations

import functools
import json
import math
import random
from collections import deque
from dataclasses import dataclass
from importlib import resources as _resources
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

MAX_HELPER_NODES = 64

SECONDS_PER_YEAR = 365.25 * 86_400.0
TOKENS_PER_STEP = 4_194_304.0

H100_PEAK_FLOPS = 989.4e12
H100_TDP_W = 700.0
H100_PRICE_USD = 37_500.0

A100_PEAK_FLOPS = 312.0e12
A100_TDP_W = 400.0
A100_PRICE_USD = 12_500.0

DEFAULT_MFU = 0.40
DEFAULT_PUE = 1.2
DEFAULT_ELECTRICITY_PRICE = 0.0851
DEFAULT_USEFUL_LIFE_YEARS = 5.5
DEFAULT_RESIDUAL_FRACTION = 0.05
DEFAULT_OTHER_HARDWARE_FRACTION = 0.49
DEFAULT_GPU_POWER_FRACTION = 0.80
DEFAULT_SERVER_POWER_FRACTION = 0.71
FACILITY_USD_PER_W = 11.3
FACILITY_USEFUL_LIFE_YEARS = 13.0


class EngineError(ValueError):
    """Structured error raised by the numeric IR engine."""

    def __init__(
        self,
        kind: str,
        message: str,
        *,
        variable: Optional[str] = None,
        missing: Optional[List[str]] = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.variable = variable
        self.missing = list(missing) if missing else []


@functools.lru_cache(maxsize=1)
def load_raw_graph_ir_text() -> str:
    from pathlib import Path
    local_path = Path(__file__).resolve().parents[1] / "data" / "graph_ir.json"
    if local_path.is_file():
        return local_path.read_text(encoding="utf-8")
    return (
        _resources.files("gpu_stack")
        .joinpath("data")
        .joinpath("graph_ir.json")
        .read_text(encoding="utf-8")
    )


@functools.lru_cache(maxsize=1)
def load_raw_graph_ir() -> Dict[str, Any]:
    return json.loads(load_raw_graph_ir_text())


@functools.lru_cache(maxsize=1)
def _load_published_runs_raw() -> Dict[str, Any]:
    raw = (
        _resources.files("gpu_stack")
        .joinpath("data")
        .joinpath("published_runs.json")
        .read_text(encoding="utf-8")
    )
    return json.loads(raw)


def _collect_expr_var_ids(node: Mapping[str, Any], out: List[int]) -> None:
    op = node["op"]
    if op == "var":
        out.append(int(node["id"]))
    elif op in ("add", "mul", "min", "max", "opaque"):
        for a in node["args"]:
            _collect_expr_var_ids(a, out)
    elif op == "pow":
        _collect_expr_var_ids(node["base"], out)
        _collect_expr_var_ids(node["exp"], out)
    elif op == "unary":
        _collect_expr_var_ids(node["arg"], out)
    elif op == "piecewise":
        for be, bc in node["branches"]:
            _collect_expr_var_ids(be, out)
            _collect_cond_var_ids(bc, out)


def _collect_cond_var_ids(node: Mapping[str, Any], out: List[int]) -> None:
    op = node["op"]
    if op == "cmp":
        _collect_expr_var_ids(node["lhs"], out)
        _collect_expr_var_ids(node["rhs"], out)
    elif op in ("and", "or"):
        for a in node["args"]:
            _collect_cond_var_ids(a, out)
    elif op == "not":
        _collect_cond_var_ids(node["arg"], out)


def _cond_is_opaque(node: Mapping[str, Any]) -> bool:
    op = node["op"]
    if op == "cmp":
        return _expr_is_opaque(node["lhs"]) or _expr_is_opaque(node["rhs"])
    if op in ("and", "or"):
        return any(_cond_is_opaque(a) for a in node["args"])
    if op == "not":
        return _cond_is_opaque(node["arg"])
    return False


def _expr_is_opaque(node: Mapping[str, Any]) -> bool:
    op = node["op"]
    if op == "opaque":
        return True
    if op in ("add", "mul", "min", "max"):
        return any(_expr_is_opaque(a) for a in node["args"])
    if op == "pow":
        return _expr_is_opaque(node["base"]) or _expr_is_opaque(node["exp"])
    if op == "unary":
        return _expr_is_opaque(node["arg"])
    if op == "piecewise":
        return any(_expr_is_opaque(be) or _cond_is_opaque(bc) for be, bc in node["branches"])
    return False


def eval_expr_ir(node: Mapping[str, Any], values: Sequence[float]) -> float:
    """Exact float64 scalar evaluator over the 14-variant ExprIR schema."""
    op = node["op"]
    if op == "int":
        return float(node["v"])
    if op == "rat":
        return float(node["p"]) / float(node["q"])
    if op == "float":
        return float(node["v"])
    if op == "pi":
        return math.pi
    if op == "inf":
        return math.inf
    if op == "var":
        return float(values[node["id"]])
    if op == "add":
        acc = 0.0
        for a in node["args"]:
            acc += eval_expr_ir(a, values)
        return acc
    if op == "mul":
        acc = 1.0
        for a in node["args"]:
            acc *= eval_expr_ir(a, values)
        return acc
    if op == "pow":
        b = eval_expr_ir(node["base"], values)
        exp_node = node["exp"]
        eop = exp_node["op"]
        if eop == "rat" and exp_node["p"] == 1 and exp_node["q"] == 2:
            if b < 0.0:
                return math.nan
            return math.sqrt(b)
        if eop == "int":
            ev = exp_node["v"]
            if ev == -1:
                if b == 0.0:
                    return math.inf
                return 1.0 / b
            if ev == 2:
                return b * b
            if b == 0.0 and ev < 0:
                return math.inf
            try:
                return float(b ** ev)
            except (ZeroDivisionError, OverflowError, ValueError):
                return math.inf if (b == 0.0 and ev < 0) else math.nan
        exp_val = eval_expr_ir(exp_node, values)
        if b == 0.0 and exp_val < 0.0:
            return math.inf
        try:
            res = b ** exp_val
            if isinstance(res, complex):
                return math.nan
            return float(res)
        except (ZeroDivisionError, OverflowError, ValueError):
            return math.inf if (b == 0.0 and exp_val < 0.0) else math.nan
    if op == "unary":
        x = eval_expr_ir(node["arg"], values)
        fn = node["fn_name"]
        try:
            if fn == "exp":
                return math.exp(x)
            if fn == "ln":
                return math.log(x) if x > 0.0 else (math.nan if x < 0.0 else -math.inf)
            if fn == "sqrt":
                return math.sqrt(x) if x >= 0.0 else math.nan
            if fn == "floor":
                return float(math.floor(x)) if math.isfinite(x) else x
            if fn == "ceil":
                return float(math.ceil(x)) if math.isfinite(x) else x
            if fn == "abs":
                return abs(x)
            if fn == "erf":
                return math.erf(x)
            if fn == "sign":
                if math.isnan(x):
                    return math.nan
                return 1.0 if x > 0.0 else (-1.0 if x < 0.0 else 0.0)
            if fn == "cos":
                return math.cos(x)
            if fn == "sin":
                return math.sin(x)
            if fn == "neg":
                return -x
        except (ValueError, OverflowError):
            return math.nan
        return math.nan
    if op == "min":
        best = math.inf
        for a in node["args"]:
            v = eval_expr_ir(a, values)
            if math.isnan(v):
                return math.nan
            if v < best:
                best = v
        return best
    if op == "max":
        best = -math.inf
        for a in node["args"]:
            v = eval_expr_ir(a, values)
            if math.isnan(v):
                return math.nan
            if v > best:
                best = v
        return best
    if op == "piecewise":
        for branch_expr, branch_cond in node["branches"]:
            if eval_cond_ir(branch_cond, values):
                return eval_expr_ir(branch_expr, values)
        return math.nan
    return math.nan


def eval_cond_ir(node: Mapping[str, Any], values: Sequence[float]) -> bool:
    """Exact boolean evaluator over the 6-variant CondIR schema."""
    op = node["op"]
    if op == "true":
        return True
    if op == "false":
        return False
    if op == "and":
        return all(eval_cond_ir(a, values) for a in node["args"])
    if op == "or":
        return any(eval_cond_ir(a, values) for a in node["args"])
    if op == "not":
        return not eval_cond_ir(node["arg"], values)
    if op == "cmp":
        lv = eval_expr_ir(node["lhs"], values)
        rv = eval_expr_ir(node["rhs"], values)
        c = node["cmp"]
        if c == "lt":
            return lv < rv
        if c == "le":
            return lv <= rv
        if c == "gt":
            return lv > rv
        if c == "ge":
            return lv >= rv
        if c == "eq":
            return lv == rv
        if c == "ne":
            return lv != rv
    return False


@dataclass
class CompiledCone:
    """Pre-planned flat topological evaluator for repeated numeric evaluation."""

    target_id: int
    base_values: List[float]
    steps: List[Tuple[int, Dict[str, Any]]]

    def eval_with(self, overrides: Sequence[Tuple[int, float]]) -> float:
        buf = list(self.base_values)
        for vid, val in overrides:
            buf[vid] = val
        for vid, rhs_expr in self.steps:
            buf[vid] = eval_expr_ir(rhs_expr, buf)
        return buf[self.target_id]

    def eval_into(self, overrides: Sequence[Tuple[int, float]], buf: List[float]) -> float:
        buf[:] = self.base_values
        for vid, val in overrides:
            buf[vid] = val
        for vid, rhs_expr in self.steps:
            buf[vid] = eval_expr_ir(rhs_expr, buf)
        return buf[self.target_id]


class PythonEngine:
    """Pure-Python engine matching `crates/gpu_stack_core` and `NativeEngine`."""

    def __init__(self, raw: Optional[Dict[str, Any]] = None) -> None:
        if raw is None:
            raw = load_raw_graph_ir()
        self.raw = raw
        self.systems: List[Dict[str, Any]] = raw["systems"]
        self.variables: List[Dict[str, Any]] = raw["variables"]
        self.equations: List[Dict[str, Any]] = raw["equations"]
        self.presets: List[Dict[str, Any]] = raw["presets"]
        self.scenario_targets: Dict[str, List[List[str]]] = raw.get("scenario_targets", {})

        n_vars = len(self.variables)
        self.var_by_name: Dict[str, int] = {v["name"]: int(v["id"]) for v in self.variables}
        self.var_by_symbol: Dict[str, int] = {v["symbol"]: int(v["id"]) for v in self.variables}
        self.eq_by_name: Dict[str, int] = {e["name"]: int(e["id"]) for e in self.equations}
        self.preset_by_name: Dict[str, Dict[str, Any]] = {p["name"]: p for p in self.presets}
        self.sys_by_scope: Dict[str, Dict[str, Any]] = {s["scope"]: s for s in self.systems}

        self.defining_eqs: List[List[int]] = [[] for _ in range(n_vars)]
        self.constraint_eqs: List[List[int]] = [[] for _ in range(n_vars)]
        self.used_in_eqs: List[List[int]] = [[] for _ in range(n_vars)]
        self.eq_value_deps: List[List[int]] = []

        for eq in self.equations:
            eid = int(eq["id"])
            lhs_id = eq.get("lhs_var_id")
            if eq["role"] == "CONSTRAINT":
                for vid in eq["all_var_ids"]:
                    if eid not in self.constraint_eqs[vid]:
                        self.constraint_eqs[vid].append(eid)
            elif lhs_id is not None:
                self.defining_eqs[lhs_id].append(eid)

            for vid in eq["rhs_var_ids"]:
                if lhs_id == vid and eq["role"] != "CONSTRAINT":
                    continue
                if eid not in self.used_in_eqs[vid]:
                    self.used_in_eqs[vid].append(eid)

            vdeps: List[int] = []
            _collect_expr_var_ids(eq["rhs_expr"], vdeps)
            vdeps_clean = sorted({d for d in vdeps if d != lhs_id})
            self.eq_value_deps.append(vdeps_clean)

        self._base_constants: List[float] = [
            float(v["constant_value"]) if v.get("is_constant") and v.get("constant_value") is not None else math.nan
            for v in self.variables
        ]
        self._constant_ids: Set[int] = {
            int(v["id"]) for v in self.variables if v.get("is_constant")
        }

    def variant_keys(self, var_id: int) -> List[str]:
        keys = {
            self.equations[eid]["variant"]
            for eid in self.defining_eqs[var_id]
            if self.equations[eid]["role"] == "VARIANT" and self.equations[eid].get("variant") is not None
        }
        return sorted(keys)

    def validate_variant_selectors(self, variants: Mapping[str, str]) -> None:
        for name, key in variants.items():
            vid = self.var_by_name.get(name)
            if vid is None:
                raise EngineError("invalid_variant_selector", f"unknown variant selector variable: {name!r}")
            keys = self.variant_keys(vid)
            if not keys:
                raise EngineError("invalid_variant_selector", f"{name!r} has no VARIANT relations; cannot select {key!r}")
            if key not in keys:
                raise EngineError("invalid_variant_selector", f"{name!r}: variant key {key!r} does not match any of {keys!r}")

    def select_equation(self, var_id: int, variants: Mapping[str, str]) -> Optional[Dict[str, Any]]:
        var = self.variables[var_id]
        defs = [self.equations[eid] for eid in self.defining_eqs[var_id]]

        identities = [e for e in defs if e["role"] == "IDENTITY"]
        if len(identities) == 1:
            return identities[0]
        if len(identities) > 1:
            raise EngineError(
                "ambiguous_variant",
                f"{var['name']} has {len(identities)} identity relations.",
                variable=var["name"],
            )

        variant_eqs = [e for e in defs if e["role"] == "VARIANT"]
        if variant_eqs:
            key = variants.get(var["name"], var.get("default_variant"))
            if key is None:
                keys = self.variant_keys(var_id)
                raise EngineError(
                    "ambiguous_variant",
                    f"{var['name']} has variant relations {keys!r}. Pass variants={{'{var['name']}': <one-of>}} to select one.",
                    variable=var["name"],
                )
            matching = [e for e in variant_eqs if e.get("variant") == key]
            if not matching:
                keys = self.variant_keys(var_id)
                raise EngineError(
                    "ambiguous_variant",
                    f"{var['name']}: variant key {key!r} does not match any of {keys!r}.",
                    variable=var["name"],
                )
            if len(matching) > 1:
                raise EngineError(
                    "ambiguous_variant",
                    f"{var['name']}: variant key {key!r} matches {len(matching)} relations.",
                    variable=var["name"],
                )
            return matching[0]

        approxs = [e for e in defs if e["role"] == "APPROXIMATION"]
        if len(approxs) == 1:
            return approxs[0]
        if len(approxs) > 1:
            raise EngineError(
                "ambiguous_variant",
                f"{var['name']} has {len(approxs)} approximation relations.",
                variable=var["name"],
            )
        return None

    def _is_unselected_variant_family(self, var_id: int, variants: Mapping[str, str]) -> bool:
        var = self.variables[var_id]
        if var["name"] in variants or var.get("default_variant") is not None:
            return False
        defs = [self.equations[eid] for eid in self.defining_eqs[var_id]]
        return any(e["role"] == "VARIANT" for e in defs) and not any(e["role"] == "IDENTITY" for e in defs)

    def resolution_cone(
        self,
        target_id: int,
        assigned: Set[int],
        variants: Mapping[str, str],
    ) -> List[int]:
        out: Set[int] = set()
        visiting: Set[int] = set()
        potential_cache: Dict[int, Tuple[bool, bool]] = {}

        def potential(vid: int) -> Tuple[bool, bool]:
            if vid in assigned:
                return True, True
            if vid in potential_cache:
                return potential_cache[vid]
            if vid in self._constant_ids:
                potential_cache[vid] = (False, True)
                return False, True
            if vid in visiting:
                return False, False
            if self._is_unselected_variant_family(vid, variants):
                potential_cache[vid] = (False, False)
                return False, False
            visiting.add(vid)
            eq = self.select_equation(vid, variants)
            if eq is None or eq["eval_mode"] != "scalar":
                res = (False, False)
            else:
                deps = self.eq_value_deps[eq["id"]]
                if not deps:
                    res = (False, True)
                else:
                    pots = [potential(d) for d in deps]
                    res = (any(p[0] for p in pots), all(p[1] for p in pots))
            visiting.remove(vid)
            potential_cache[vid] = res
            return res

        def visit(vid: int) -> None:
            if vid in visiting:
                return
            out.add(vid)
            if vid in assigned or vid in self._constant_ids:
                return
            visiting.add(vid)
            if self._is_unselected_variant_family(vid, variants):
                visiting.remove(vid)
                return
            eq = self.select_equation(vid, variants)
            if eq is not None and eq["eval_mode"] == "scalar":
                for d in self.eq_value_deps[eq["id"]]:
                    ha, fr = potential(d)
                    if ha or fr:
                        visit(d)
            visiting.remove(vid)

        visit(target_id)
        return sorted(out, key=lambda vid: self.variables[vid]["name"])

    def topo_order_restricted(
        self,
        cone: Sequence[int],
        variants: Mapping[str, str],
        boundaries: Set[int],
    ) -> List[int]:
        cone_set = set(cone)
        in_deg: Dict[int, int] = {}
        dependents: Dict[int, List[int]] = {vid: [] for vid in cone}

        for vid in cone:
            if vid in boundaries or vid in self._constant_ids:
                deps: List[int] = []
            else:
                try:
                    eq = self.select_equation(vid, variants)
                except EngineError as exc:
                    if exc.kind == "ambiguous_variant":
                        eq = None
                    else:
                        raise
                if eq is not None and eq["eval_mode"] == "scalar":
                    deps = [d for d in self.eq_value_deps[eq["id"]] if d in cone_set]
                else:
                    deps = []
            in_deg[vid] = len(deps)
            for d in deps:
                dependents[d].append(vid)

        ready = [vid for vid in cone if in_deg[vid] == 0]
        order: List[int] = []
        while ready:
            v = ready.pop()
            order.append(v)
            for dep in dependents[v]:
                in_deg[dep] -= 1
                if in_deg[dep] == 0:
                    ready.append(dep)
        if len(order) != len(cone):
            rem = sorted(self.variables[vid]["name"] for vid in cone if in_deg[vid] > 0)
            raise EngineError("cycle_detected", f"selected resolver dependency graph is cyclic: {rem}")
        return order

    def compile_cone(
        self,
        target: str,
        overrides: Mapping[str, float],
        variants: Mapping[str, str] = (),  # type: ignore[assignment]
    ) -> CompiledCone:
        variants_map = dict(variants) if variants else {}
        target_id = self.var_by_name.get(target)
        if target_id is None:
            raise EngineError("unknown_variable", f"unknown variable name: {target!r}")
        self.validate_variant_selectors(variants_map)

        assigned: Set[int] = set()
        base_values = list(self._base_constants)
        for k, v in overrides.items():
            vid = self.var_by_name.get(k)
            if vid is None:
                raise EngineError("unknown_variable", f"unknown variable name: {k!r}")
            assigned.add(vid)
            base_values[vid] = float(v)

        cone = self.resolution_cone(target_id, assigned, variants_map)
        order = self.topo_order_restricted(cone, variants_map, assigned)
        known: Set[int] = set(assigned) | self._constant_ids

        steps: List[Tuple[int, Dict[str, Any]]] = []
        missing: Set[str] = set()
        for vid in order:
            if vid in known:
                continue
            eq = self.select_equation(vid, variants_map)
            if eq is None:
                missing.add(self.variables[vid]["name"])
                continue
            if eq["eval_mode"] != "scalar":
                raise EngineError(
                    "non_scalar_equation",
                    f"equation {eq['name']!r} is non-scalar",
                    variable=self.variables[vid]["name"],
                )
            deps = self.eq_value_deps[eq["id"]]
            step_missing = False
            for d in deps:
                if d not in known:
                    missing.add(self.variables[d]["name"])
                    step_missing = True
            if step_missing:
                continue
            known.add(vid)
            steps.append((vid, eq["rhs_expr"]))

        if target_id not in known or missing:
            m_sorted = sorted(missing)
            raise EngineError(
                "underdetermined",
                f"Cannot resolve {target!r}: missing {m_sorted}",
                missing=m_sorted,
            )
        return CompiledCone(target_id=target_id, base_values=base_values, steps=steps)

    def _extend_values_for_vars(
        self,
        needed_ids: Sequence[int],
        values: List[float],
        known: Set[int],
        variants: Mapping[str, str],
    ) -> None:
        remaining = MAX_HELPER_NODES
        attempted: Set[int] = set()
        for vid in needed_ids:
            if remaining <= 0:
                break
            if vid in known or vid in attempted:
                continue
            attempted.add(vid)
            try:
                cone = self.resolution_cone(vid, known, variants)
            except EngineError:
                continue
            new_nodes = [n for n in cone if n not in known]
            if len(new_nodes) > remaining:
                continue
            try:
                order = self.topo_order_restricted(cone, variants, known)
            except EngineError:
                continue
            local_vals: Dict[int, float] = {}
            local_known = set(known)
            ok = True
            computed = 0
            scratch = list(values)
            for node_id in order:
                if node_id in local_known:
                    continue
                if node_id in self._constant_ids:
                    cv = self._base_constants[node_id]
                    local_vals[node_id] = cv
                    scratch[node_id] = cv
                    local_known.add(node_id)
                    computed += 1
                    continue
                try:
                    eq = self.select_equation(node_id, variants)
                except EngineError:
                    ok = False
                    break
                if eq is None or eq["eval_mode"] != "scalar":
                    ok = False
                    break
                deps = self.eq_value_deps[eq["id"]]
                if any(d not in local_known for d in deps):
                    ok = False
                    break
                val = eval_expr_ir(eq["rhs_expr"], scratch)
                if math.isnan(val):
                    ok = False
                    break
                local_vals[node_id] = val
                scratch[node_id] = val
                local_known.add(node_id)
                computed += 1
            if ok and vid in local_known:
                for k_id, v_val in local_vals.items():
                    values[k_id] = v_val
                    known.add(k_id)
                remaining -= computed

    def _evaluate_domain_constraints(
        self,
        scope_ids: Sequence[int],
        values: Sequence[float],
        known: Set[int],
    ) -> List[Dict[str, Any]]:
        checks: List[Dict[str, Any]] = []
        for vid in scope_ids:
            if vid not in known:
                continue
            var = self.variables[vid]
            x = values[vid]
            if not math.isfinite(x):
                continue
            name = var["name"]
            if var.get("positive"):
                checks.append({"equation": f"domain.{name}.positive", "variable": name, "satisfied": x > 0.0, "missing": []})
            elif var.get("negative"):
                checks.append({"equation": f"domain.{name}.negative", "variable": name, "satisfied": x < 0.0, "missing": []})
            elif var.get("nonnegative"):
                checks.append({"equation": f"domain.{name}.nonnegative", "variable": name, "satisfied": x >= 0.0, "missing": []})
            elif var.get("nonpositive"):
                checks.append({"equation": f"domain.{name}.nonpositive", "variable": name, "satisfied": x <= 0.0, "missing": []})
            vr = var.get("value_range")
            if vr is not None:
                lo, hi = float(vr[0]), float(vr[1])
                if math.isfinite(lo):
                    checks.append({"equation": f"domain.{name}.min", "variable": name, "satisfied": x >= lo, "missing": []})
                if math.isfinite(hi):
                    checks.append({"equation": f"domain.{name}.max", "variable": name, "satisfied": x <= hi, "missing": []})
            if var.get("integer"):
                is_int = abs(x - round(x)) <= 1e-12 * max(abs(x), 1.0)
                checks.append({"equation": f"domain.{name}.integer", "variable": name, "satisfied": is_int, "missing": []})
            elif var.get("noninteger"):
                is_int = abs(x - round(x)) <= 1e-12 * max(abs(x), 1.0)
                checks.append({"equation": f"domain.{name}.noninteger", "variable": name, "satisfied": not is_int, "missing": []})
        return checks

    def resolve(
        self,
        target: str,
        overrides: Optional[Mapping[str, float]] = None,
        variants: Optional[Mapping[str, str]] = None,
        preset_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        target_id = self.var_by_name.get(target)
        if target_id is None:
            raise EngineError("unknown_variable", f"unknown variable name: {target!r}")

        merged_assign: Dict[str, float] = {}
        merged_variants: Dict[str, str] = {}
        if preset_id is not None:
            p = self.preset_by_name.get(preset_id)
            if p is None:
                raise EngineError("unknown_preset", f"unknown preset name: {preset_id!r}")
            merged_assign.update({k: float(v) for k, v in p.get("assignments", {}).items()})
            merged_variants.update(p.get("variants", {}))
        if overrides:
            for k, v in overrides.items():
                merged_assign[k] = float(v)
        if variants:
            merged_variants.update(variants)

        self.validate_variant_selectors(merged_variants)

        assigned: Set[int] = set()
        values = list(self._base_constants)
        known: Set[int] = set(self._constant_ids)

        for k, val in merged_assign.items():
            vid = self.var_by_name.get(k)
            if vid is None:
                raise EngineError("unknown_variable", f"unknown variable name: {k!r}")
            assigned.add(vid)
            values[vid] = val
            known.add(vid)

        cone = self.resolution_cone(target_id, assigned, merged_variants)
        order = self.topo_order_restricted(cone, merged_variants, assigned)

        trace: List[Dict[str, Any]] = []
        trace_eq_ids: List[int] = []
        missing_ids: Set[int] = set()

        for vid in order:
            if vid in known:
                continue
            eq = self.select_equation(vid, merged_variants)
            if eq is None or eq["eval_mode"] != "scalar":
                missing_ids.add(vid)
                continue
            deps = self.eq_value_deps[eq["id"]]
            has_missing = False
            for d in deps:
                if d not in known:
                    missing_ids.add(d)
                    has_missing = True
            if has_missing:
                continue
            val = eval_expr_ir(eq["rhs_expr"], values)
            values[vid] = val
            known.add(vid)
            trace_eq_ids.append(int(eq["id"]))
            trace.append({
                "variable": self.variables[vid]["name"],
                "equation": eq["name"],
                "role": eq["role"],
                "variant": eq.get("variant"),
                "value": val,
            })

        missing = sorted(self.variables[vid]["name"] for vid in missing_ids)
        scope_ids = [vid for vid in cone if vid not in missing_ids]

        # Inequality constraints
        seen_c: Set[int] = set()
        constraints: List[Dict[str, Any]] = []
        for vid in scope_ids:
            for eid in self.constraint_eqs[vid]:
                if eid in seen_c:
                    continue
                seen_c.add(eid)
                eq = self.equations[eid]
                ext_vals = list(values)
                ext_known = set(known)
                self._extend_values_for_vars(eq["all_var_ids"], ext_vals, ext_known, merged_variants)
                m_rel = [self.variables[i]["name"] for i in eq["all_var_ids"] if i not in ext_known]
                satisfied: Optional[bool]
                if m_rel or eq["eval_mode"] != "scalar":
                    satisfied = None
                else:
                    lv = eval_expr_ir(eq["lhs_expr"], ext_vals)
                    rv = eval_expr_ir(eq["rhs_expr"], ext_vals)
                    if math.isnan(lv) or math.isnan(rv):
                        satisfied = False
                    else:
                        op = eq.get("op")
                        if op == "<=":
                            satisfied = lv <= rv
                        elif op == "<":
                            satisfied = lv < rv
                        elif op == ">=":
                            satisfied = lv >= rv
                        elif op == ">":
                            satisfied = lv > rv
                        elif op == "!=":
                            satisfied = lv != rv
                        else:
                            satisfied = abs(lv - rv) <= 1e-9 * max(abs(lv), abs(rv), 1.0)
                lhs_id = eq.get("lhs_var_id")
                vname = self.variables[lhs_id]["name"] if lhs_id is not None else self.variables[vid]["name"]
                constraints.append({
                    "equation": eq["name"],
                    "variable": vname,
                    "satisfied": satisfied,
                    "missing": m_rel,
                })

        constraints.extend(self._evaluate_domain_constraints(scope_ids, values, known))

        # Approximation validity checks
        seen_a: Set[int] = set()
        approx_validity: List[Dict[str, Any]] = []
        for eid in trace_eq_ids:
            if eid in seen_a:
                continue
            eq = self.equations[eid]
            vcond = eq.get("validity_cond")
            if vcond is None:
                continue
            seen_a.add(eid)
            needed: List[int] = []
            _collect_cond_var_ids(vcond, needed)
            needed = sorted(set(needed))
            ext_vals = list(values)
            ext_known = set(known)
            self._extend_values_for_vars(needed, ext_vals, ext_known, merged_variants)
            m_rel = [self.variables[i]["name"] for i in needed if i not in ext_known]
            if m_rel or _cond_is_opaque(vcond):
                sat: Optional[bool] = None
            else:
                sat = eval_cond_ir(vcond, ext_vals)
            lhs_id = eq.get("lhs_var_id")
            approx_validity.append({
                "equation": eq["name"],
                "variable": self.variables[lhs_id]["name"] if lhs_id is not None else "",
                "satisfied": sat,
                "missing": m_rel,
            })

        violated_c = sorted(c["equation"] for c in constraints if c["satisfied"] is False)
        violated_a = sorted(a["equation"] for a in approx_validity if a["satisfied"] is False)

        out_values: Dict[str, float] = {}
        for vid in cone:
            if vid in known:
                out_values[self.variables[vid]["name"]] = values[vid]
        out_values.update(merged_assign)

        return {
            "target": target,
            "unit": self.variables[target_id]["units"],
            "value": values[target_id] if target_id in known else None,
            "trace": trace,
            "values": out_values,
            "missing": missing,
            "constraints": constraints,
            "approximation_validity": approx_validity,
            "violated_constraints": violated_c,
            "violated_approximation_validity": violated_a,
        }

    def resolve_batch(
        self,
        target: str,
        base_overrides: Mapping[str, float],
        variants: Mapping[str, str],
        var_names: Sequence[str],
        sample_columns: Sequence[Sequence[float]],
    ) -> List[float]:
        n_samples = len(sample_columns[0]) if sample_columns else 0
        base = dict(base_overrides)
        vids: List[int] = []
        for name in var_names:
            vid = self.var_by_name.get(name)
            if vid is None:
                raise EngineError("unknown_variable", f"unknown variable {name!r}")
            vids.append(vid)
            base.setdefault(name, 1.0)
        cone = self.compile_cone(target, base, variants)
        buf = list(cone.base_values)
        out: List[float] = []
        n_vars = len(vids)
        for i in range(n_samples):
            ov = [(vids[j], float(sample_columns[j][i])) for j in range(n_vars)]
            out.append(cone.eval_into(ov, buf))
        return out

    @staticmethod
    def _build_histogram(sorted_vals: Sequence[float], n_bins: int = 20) -> List[Dict[str, Any]]:
        if not sorted_vals or n_bins <= 0:
            return []
        min_v = sorted_vals[0]
        max_v = sorted_vals[-1]
        if abs(max_v - min_v) <= 1e-300:
            return [{"lo": min_v, "hi": max_v, "count": len(sorted_vals)}]
        width = (max_v - min_v) / float(n_bins)
        counts = [0] * n_bins
        for v in sorted_vals:
            idx = min(int(math.floor((v - min_v) / width)), n_bins - 1)
            if idx < 0:
                idx = 0
            counts[idx] += 1
        return [
            {
                "lo": min_v + i * width,
                "hi": max_v if i + 1 == n_bins else min_v + (i + 1) * width,
                "count": counts[i],
            }
            for i in range(n_bins)
        ]

    def monte_carlo(
        self,
        target: str,
        overrides: Mapping[str, float],
        variants: Mapping[str, str],
        uncertain: Sequence[Mapping[str, Any]],
        n_samples: int = 1000,
        seed: int = 0,
    ) -> Dict[str, Any]:
        if n_samples < 1:
            raise ValueError("n_samples must be >= 1")
        target_id = self.var_by_name.get(target)
        if target_id is None:
            raise EngineError("unknown_variable", f"unknown target {target!r}")

        # Validate distribution parameters and variable sign assumptions matching Rust monte_carlo.rs
        validated: List[Tuple[str, str, float, float]] = []
        for spec in uncertain:
            name = str(spec["name"])
            vid = self.var_by_name.get(name)
            if vid is None:
                raise EngineError("unknown_variable", f"unknown uncertain variable {name!r}")
            var_meta = self.variables[vid]
            dist = spec["distribution"]
            kind = str(dist["kind"])
            has_nonpos = False
            has_neg = False
            if kind == "uniform":
                p1, p2 = float(dist["low"]), float(dist["high"])
                if p1 > p2:
                    raise ValueError(f"uniform: low ({p1}) must be <= high ({p2})")
                has_nonpos = p1 <= 0.0
                has_neg = p1 < 0.0
            elif kind == "normal":
                p1, p2 = float(dist["mean"]), float(dist["std"])
                if p2 <= 0.0:
                    raise ValueError(f"normal: std ({p2}) must be > 0")
                has_nonpos = True
                has_neg = True
            elif kind == "lognormal":
                p1, p2 = float(dist["mu"]), float(dist["sigma"])
                if p2 <= 0.0:
                    raise ValueError(f"lognormal: sigma ({p2}) must be > 0")
            else:
                raise ValueError(f"unknown distribution kind {kind!r}")

            if var_meta.get("positive") and has_nonpos:
                raise ValueError(
                    f"variable {name!r} has positive=True but distribution has mass at non-positive values"
                )
            if var_meta.get("nonnegative") and has_neg:
                raise ValueError(
                    f"variable {name!r} has nonnegative=True but distribution has mass at negative values"
                )
            validated.append((name, kind, p1, p2))

        rng = random.Random(seed)
        var_names: List[str] = []
        columns: List[List[float]] = []
        for name, kind, p1, p2 in validated:
            var_names.append(name)
            if kind == "uniform":
                columns.append([rng.uniform(p1, p2) for _ in range(n_samples)])
            elif kind == "normal":
                columns.append([rng.gauss(p1, p2) for _ in range(n_samples)])
            else:
                columns.append([math.exp(rng.gauss(p1, p2)) for _ in range(n_samples)])

        raw = self.resolve_batch(target, overrides, variants, var_names, columns)
        finite = sorted(v for v in raw if math.isfinite(v))
        fail_count = n_samples - len(finite)
        if not finite:
            return {
                "target": target,
                "unit": self.variables[target_id]["units"],
                "sample_count": n_samples,
                "failure_count": fail_count,
                "mean": None,
                "std": None,
                "p05": None,
                "p50": None,
                "p95": None,
                "histogram": [],
            }
        n_f = len(finite)
        mean = sum(finite) / n_f
        std = math.sqrt(sum((v - mean) ** 2 for v in finite) / (n_f - 1)) if n_f > 1 else 0.0

        def pct(p: float) -> float:
            if n_f == 1:
                return finite[0]
            idx = (p / 100.0) * (n_f - 1)
            lo_i = math.floor(idx)
            hi_i = min(lo_i + 1, n_f - 1)
            return finite[lo_i] + (idx - lo_i) * (finite[hi_i] - finite[lo_i])

        return {
            "target": target,
            "unit": self.variables[target_id]["units"],
            "sample_count": n_samples,
            "failure_count": fail_count,
            "mean": mean,
            "std": std,
            "p05": pct(5.0),
            "p50": pct(50.0),
            "p95": pct(95.0),
            "histogram": self._build_histogram(finite, 20),
        }

    def sobol(
        self,
        target: str,
        overrides: Mapping[str, float],
        variants: Mapping[str, str],
        params: Sequence[Mapping[str, Any]],
        n_samples: int = 1024,
        seed: int = 0,
        use_log_output: bool = True,
    ) -> Dict[str, Any]:
        target_id = self.var_by_name.get(target)
        if target_id is None:
            raise EngineError("unknown_variable", f"unknown target variable {target!r}")
        k = len(params)
        if k == 0:
            return {
                "target": target,
                "unit": self.variables[target_id]["units"],
                "n_samples": 0,
                "rows": [],
            }
        n = max(int(n_samples), 64)

        param_ids: List[int] = []
        norm_params: List[Tuple[str, str, float, float, bool]] = []
        cone_base = dict(overrides)
        for p in params:
            pname = str(p["name"])
            plabel = str(p.get("label") or pname)
            lo = float(p["lo"])
            hi = float(p["hi"])
            log_u = bool(p.get("log_uniform", True))
            if not math.isfinite(lo) or not math.isfinite(hi):
                raise ValueError(f"sobol param {pname!r}: lo and hi must be finite")
            if lo >= hi:
                raise ValueError(f"sobol param {pname!r}: lo ({lo}) must be < hi ({hi})")
            if log_u and lo <= 0.0:
                raise ValueError(f"sobol param {pname!r}: log_uniform requires lo > 0, got {lo}")
            vid = self.var_by_name.get(pname)
            if vid is None:
                raise EngineError("unknown_variable", f"unknown Sobol input variable {pname!r}")
            param_ids.append(vid)
            norm_params.append((pname, plabel, lo, hi, log_u))
            cone_base.setdefault(pname, (lo + hi) * 0.5)

        cone = self.compile_cone(target, cone_base, variants)
        pts = sobol_points(n, 2 * k, int(seed))
        buf = list(cone.base_values)

        def map_unit(u: float, lo: float, hi: float, log_u: bool) -> float:
            if log_u and lo > 0.0 and hi > 0.0:
                return math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
            return lo + u * (hi - lo)

        def eval_row(vals: Sequence[float]) -> float:
            y = cone.eval_into([(param_ids[j], vals[j]) for j in range(k)], buf)
            if use_log_output:
                return math.log(y) if (y > 0.0 and math.isfinite(y)) else math.nan
            return y

        a_mat: List[List[float]] = []
        b_mat: List[List[float]] = []
        ya: List[float] = []
        yb: List[float] = []
        for row in pts:
            a_row = [map_unit(row[j], norm_params[j][2], norm_params[j][3], norm_params[j][4]) for j in range(k)]
            b_row = [map_unit(row[k + j], norm_params[j][2], norm_params[j][3], norm_params[j][4]) for j in range(k)]
            ya.append(eval_row(a_row))
            yb.append(eval_row(b_row))
            a_mat.append(a_row)
            b_mat.append(b_row)

        all_y = [v for v in ya if math.isfinite(v)] + [v for v in yb if math.isfinite(v)]
        if len(all_y) < 4:
            return {
                "target": target,
                "unit": self.variables[target_id]["units"],
                "n_samples": n,
                "rows": [],
            }
        mean_all = sum(all_y) / len(all_y)
        var_total = sum((v - mean_all) ** 2 for v in all_y) / len(all_y)
        if var_total <= 1e-30:
            return {
                "target": target,
                "unit": self.variables[target_id]["units"],
                "n_samples": n,
                "rows": [
                    {"var": p[0], "label": p[1], "first_order": 0.0, "total_order": 0.0, "share": 0.0}
                    for p in norm_params
                ],
            }

        raw_rows: List[Tuple[str, str, float, float]] = []
        for j in range(k):
            sum_st = 0.0
            sum_s1 = 0.0
            count = 0
            for i in range(n):
                if not math.isfinite(ya[i]) or not math.isfinite(yb[i]):
                    continue
                ab_row = list(a_mat[i])
                ab_row[j] = b_mat[i][j]
                yab = eval_row(ab_row)
                if not math.isfinite(yab):
                    continue
                diff_t = ya[i] - yab
                sum_st += diff_t * diff_t
                sum_s1 += (yb[i] - mean_all) * (yab - ya[i])
                count += 1
            st = max(0.0, (0.5 * sum_st / count) / var_total) if count > 0 else 0.0
            s1 = min(1.0, max(0.0, (sum_s1 / count) / var_total)) if count > 0 else 0.0
            raw_rows.append((norm_params[j][0], norm_params[j][1], s1, st))

        total_st = sum(r[3] for r in raw_rows)
        rows: List[Dict[str, Any]] = [
            {
                "var": var,
                "label": label,
                "first_order": s1,
                "total_order": st,
                "share": (st / total_st) if total_st > 0.0 else 0.0,
            }
            for var, label, s1, st in raw_rows
        ]
        rows.sort(key=lambda r: float(r["total_order"]), reverse=True)
        return {
            "target": target,
            "unit": self.variables[target_id]["units"],
            "n_samples": n,
            "rows": rows,
        }

    def evaluate_calculator(self, inputs: Mapping[str, Any]) -> Dict[str, Any]:
        gpu_raw = str(inputs.get("gpu", "H100-SXM"))
        norm = gpu_raw.strip().lower().replace(" ", "-").replace("_", "-")
        if norm in ("h100", "h100-sxm", "h100-sxm-80gb"):
            gpu_key, d_peak, d_tdp, d_price = "H100-SXM", H100_PEAK_FLOPS, H100_TDP_W, H100_PRICE_USD
        elif norm in ("a100", "a100-sxm", "a100-80gb", "a100-80gb-sxm", "a100-sxm-80gb"):
            gpu_key, d_peak, d_tdp, d_price = "A100-80GB-SXM", A100_PEAK_FLOPS, A100_TDP_W, A100_PRICE_USD
        else:
            raise ValueError(f"unknown GPU {gpu_raw!r}")

        def getf(key: str, default: float) -> float:
            val = inputs.get(key)
            return default if val is None else float(val)

        params = float(inputs["params"])
        tokens = float(inputs["tokens"])
        n_gpus = getf("n_gpus", 1024.0)
        peak_flops = getf("peak_flops", d_peak)
        tdp_w = getf("tdp_w", d_tdp)
        mfu = getf("mfu", DEFAULT_MFU)
        pue = getf("pue", DEFAULT_PUE)
        elec_price = getf("electricity_price", DEFAULT_ELECTRICITY_PRICE)
        gpu_price = getf("gpu_price", d_price)
        life_years = getf("useful_life_years", DEFAULT_USEFUL_LIFE_YEARS)
        resid = getf("residual_fraction", DEFAULT_RESIDUAL_FRACTION)
        other_hw = getf("other_hardware_fraction", DEFAULT_OTHER_HARDWARE_FRACTION)
        gpu_pwr_f = getf("gpu_power_fraction", DEFAULT_GPU_POWER_FRACTION)
        srv_pwr_f = getf("server_power_fraction", DEFAULT_SERVER_POWER_FRACTION)
        fac_usd_per_w = getf("facility_usd_per_w", FACILITY_USD_PER_W)
        fac_life_years = getf("facility_useful_life_years", FACILITY_USEFUL_LIFE_YEARS)

        resolved_inputs = {
            "params": params,
            "tokens": tokens,
            "n_gpus": n_gpus,
            "peak_flops": peak_flops,
            "tdp_w": tdp_w,
            "mfu": mfu,
            "pue": pue,
            "electricity_price": elec_price,
            "gpu_price": gpu_price,
            "useful_life_years": life_years,
            "residual_fraction": resid,
            "other_hardware_fraction": other_hw,
            "gpu_power_fraction": gpu_pwr_f,
            "server_power_fraction": srv_pwr_f,
        }
        for fname, fval in resolved_inputs.items():
            if not math.isfinite(fval):
                raise ValueError(f"{fname} must be a finite number")
        if not math.isfinite(fac_usd_per_w) or fac_usd_per_w < 0.0:
            raise ValueError("facility_usd_per_w must be finite and non-negative")
        if not math.isfinite(fac_life_years) or fac_life_years <= 0.0:
            raise ValueError("facility_useful_life_years must be positive")
        if params <= 0.0 or tokens <= 0.0 or n_gpus <= 0.0:
            raise ValueError("params, tokens, and n_gpus must be positive")
        if peak_flops <= 0.0:
            raise ValueError("peak_flops must be positive")
        if tdp_w < 0.0:
            raise ValueError("tdp_w cannot be negative")
        if not (0.0 < mfu <= 1.0):
            raise ValueError("mfu must be between 0 and 1 (for example 0.40)")
        if pue < 1.0:
            raise ValueError("pue cannot be below 1")
        if life_years <= 0.0:
            raise ValueError("useful_life_years must be positive")
        if not (0.0 <= resid < 1.0):
            raise ValueError("residual_fraction must be in [0, 1)")
        for fname in (
            "electricity_price",
            "gpu_price",
            "other_hardware_fraction",
            "gpu_power_fraction",
            "server_power_fraction",
        ):
            if resolved_inputs[fname] < 0.0:
                raise ValueError(f"{fname} cannot be negative")

        amort = self.resolve(
            "econ.gpu.hourly_amortized",
            {
                "econ.gpu.capex": gpu_price * (1.0 + other_hw),
                "econ.asset.residual_fraction": resid,
                "econ.asset.useful_life": life_years * SECONDS_PER_YEAR,
            },
        )
        fac = self.resolve(
            "econ.cluster.facility_capex_rate",
            {
                "econ.cluster.facility_capex": fac_usd_per_w * tdp_w * (1.0 + srv_pwr_f),
                "econ.facility.useful_life": fac_life_years * SECONDS_PER_YEAR,
            },
        )
        dc_power_w = pue * n_gpus * tdp_w * gpu_pwr_f * (1.0 + srv_pwr_f)
        assign = {
            "arch.params_total_dense": params,
            "training.total_tokens": tokens,
            "par.n_gpus": n_gpus,
            "arch.tokens_per_step": TOKENS_PER_STEP,
            "training.recompute_overhead": 1.0,
            "training.optimizer_flop_multiplier": 1.0,
            "training.t_exposed_comm": 0.0,
            "training.t_mem_bound": 0.0,
            "training.overhead_fraction": 0.0,
            "training.cluster_availability": 1.0,
            "econ.job.share_of_cluster": 1.0,
            "econ.run.opex_misc_cost": 0.0,
            "econ.power.price_kwh_peak": elec_price,
            "econ.power.price_kwh_offpeak": elec_price,
            "econ.power.peak_energy_fraction": 0.0,
            "gpu.peak_flops_power_limited": peak_flops * mfu,
            "thermal.dc.total_power": dc_power_w,
            "econ.job.capex_rate": n_gpus * (float(amort["value"]) + float(fac["value"])),
        }
        gvars = {"training.flops_per_step": "dense", "training.scaling_params": "dense"}
        wall_res = self.resolve("training.wallclock", assign, gvars)
        power_res = self.resolve("econ.run.power_cost", assign, gvars)
        hw_res = self.resolve("econ.run.hw_cost", assign, gvars)
        total_res = self.resolve("econ.run.total_cost", assign, gvars)
        per_tok_res = self.resolve("econ.cost.per_token", assign, gvars)

        wall_s = float(wall_res["value"])
        power_cost = float(power_res["value"])
        hw_cost = float(hw_res["value"])
        total_cost = float(total_res["value"])
        per_tok = float(per_tok_res["value"])

        training_days = wall_s / 86_400.0
        gpu_hours = n_gpus * wall_s / 3_600.0
        energy_mwh = (
            power_cost / elec_price / 1000.0
            if elec_price > 0.0
            else (dc_power_w * wall_s) / 3.6e9
        )
        cost_per_million_tokens = per_tok * 1e6

        def trace_to_steps(res: Mapping[str, Any]) -> List[Dict[str, Any]]:
            steps = []
            for t in res["trace"]:
                vid = self.var_by_name.get(t["variable"])
                unit = self.variables[vid]["units"] if vid is not None else ""
                steps.append({
                    "var": t["variable"],
                    "equation": t["equation"],
                    "value": float(t["value"]),
                    "unit": unit,
                    "kind": "graph equation",
                })
            return steps

        wall_steps = trace_to_steps(wall_res)
        pw_steps = trace_to_steps(power_res)
        energy_steps = [
            s for s in pw_steps
            if s["var"] not in ("econ.power.price_kwh", "econ.power.price_ws", "econ.run.power_cost")
        ] + [{"var": "energy_mwh", "equation": None, "value": energy_mwh, "unit": "MWh", "kind": "unit conversion"}]
        chains = {
            "training_days": wall_steps + [{
                "var": "training_days", "equation": None, "value": training_days,
                "unit": "days", "kind": "unit conversion",
            }],
            "gpu_hours": wall_steps + [{
                "var": "gpu_hours", "equation": None, "value": gpu_hours,
                "unit": "GPU-hours", "kind": "unit conversion",
            }],
            "energy_mwh": energy_steps,
            "electricity_cost": pw_steps,
            "hardware_cost": trace_to_steps(hw_res),
            "total_cost": trace_to_steps(total_res),
            "cost_per_million_tokens": trace_to_steps(per_tok_res) + [{
                "var": "cost_per_million_tokens", "equation": None, "value": cost_per_million_tokens,
                "unit": "USD", "kind": "unit conversion",
            }],
        }
        return {
            "gpu": gpu_key,
            "inputs": resolved_inputs,
            "training_days": training_days,
            "gpu_hours": gpu_hours,
            "energy_mwh": energy_mwh,
            "electricity_cost": power_cost,
            "hardware_cost": hw_cost,
            "total_cost": total_cost,
            "cost_per_million_tokens": cost_per_million_tokens,
            "chains": chains,
        }

    def check_published_runs(self) -> Dict[str, Any]:
        doc = _load_published_runs_raw()
        hardware = doc["hardware"]
        rows = []
        for r in doc["runs"]:
            hw = hardware[r["accelerator"]]
            out = self.evaluate_calculator({
                "params": r["params"],
                "tokens": r["tokens"],
                "gpu": "H100-SXM",
                "n_gpus": r.get("n_gpus") or 1024.0,
                "peak_flops": hw["peak_flops_dense_16bit"],
                "tdp_w": hw.get("tdp_w") or 0.0,
                "gpu_price": 0.0,
            })
            abs_err = abs(out["gpu_hours"] / float(r["gpu_hours"]) - 1.0)
            rows.append({
                "id": r["id"],
                "name": r["name"],
                "accelerator": r["accelerator"],
                "reported_gpu_hours": float(r["gpu_hours"]),
                "predicted_gpu_hours": out["gpu_hours"],
                "abs_error": abs_err,
            })
        abs_errs = sorted(row["abs_error"] for row in rows)
        n = len(abs_errs)
        med = abs_errs[n // 2] if n % 2 == 1 else 0.5 * (abs_errs[n // 2 - 1] + abs_errs[n // 2])
        p90 = abs_errs[min(n - 1, int(math.ceil(0.9 * n)) - 1)] if n else 0.0
        within = sum(1 for e in abs_errs if e <= 0.30)
        return {
            "n": n,
            "median_abs_error": med,
            "p90_abs_error": p90,
            "within_30_percent": within,
            "runs": rows,
        }

    def causal_cone(
        self,
        target: str,
        overrides: Optional[Mapping[str, float]] = None,
        variants: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, Any]:
        target_id = self.var_by_name.get(target)
        if target_id is None:
            raise EngineError("unknown_variable", f"unknown variable name: {target!r}")
        overrides_map = dict(overrides or {})
        variants_map = dict(variants or {})
        assigned = {self.var_by_name[k] for k in overrides_map if k in self.var_by_name}
        try:
            res = self.resolve(target, overrides_map, variants_map)
            res_vals = res["values"]
            missing = res["missing"]
        except EngineError:
            res_vals = {}
            missing = []

        depth_map: Dict[int, int] = {target_id: 0}
        q: deque[int] = deque([target_id])
        eq_for_node: Dict[int, str] = {}
        edges: List[Dict[str, str]] = []
        edge_seen: Set[Tuple[int, int]] = set()

        while q:
            vid = q.popleft()
            d = depth_map[vid]
            if vid in assigned or vid in self._constant_ids:
                continue
            try:
                eq = self.select_equation(vid, variants_map)
            except EngineError:
                continue
            if eq is None:
                continue
            eq_for_node[vid] = eq["name"]
            for dep_id in self.eq_value_deps[eq["id"]]:
                if (dep_id, vid) not in edge_seen:
                    edge_seen.add((dep_id, vid))
                    edges.append({
                        "from": self.variables[dep_id]["name"],
                        "to": self.variables[vid]["name"],
                        "equation": eq["name"],
                    })
                if dep_id not in depth_map:
                    depth_map[dep_id] = d + 1
                    q.append(dep_id)

        nodes = []
        for vid, depth in sorted(depth_map.items(), key=lambda kv: (kv[1], self.variables[kv[0]]["name"])):
            v = self.variables[vid]
            nodes.append({
                "id": vid,
                "name": v["name"],
                "symbol": v["symbol"],
                "scope": v["scope"],
                "units": v["units"],
                "kind": v["kind"],
                "assigned": vid in assigned,
                "value": res_vals.get(v["name"], v.get("constant_value") if v.get("is_constant") else None),
                "equation": eq_for_node.get(vid),
                "depth": depth,
            })
        return {"target": target, "nodes": nodes, "edges": edges, "missing": missing}

    def sweep_1d(
        self,
        target: str,
        sweep_var: str,
        min_val: float,
        max_val: float,
        steps: int = 50,
        overrides: Optional[Mapping[str, float]] = None,
        variants: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, Any]:
        target_id = self.var_by_name.get(target)
        sweep_id = self.var_by_name.get(sweep_var)
        if target_id is None:
            raise EngineError("unknown_variable", f"unknown variable name: {target!r}")
        if sweep_id is None:
            raise EngineError("unknown_variable", f"unknown variable name: {sweep_var!r}")
        n_steps = max(int(steps), 2)
        base = dict(overrides or {})
        base.setdefault(sweep_var, float(min_val))
        cone = self.compile_cone(target, base, variants or {})
        buf = list(cone.base_values)
        pts = []
        for i in range(n_steps):
            x = min_val + (i / (n_steps - 1)) * (max_val - min_val)
            y = cone.eval_into([(sweep_id, x)], buf)
            pts.append({"x": x, "y": y if math.isfinite(y) else None})
        return {
            "target": target,
            "target_unit": self.variables[target_id]["units"],
            "sweep_var": sweep_var,
            "sweep_unit": self.variables[sweep_id]["units"],
            "points": pts,
        }

    def root_debt(
        self,
        limit: Optional[int] = None,
        scope: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        n = len(self.variables)
        direct_dependents: List[Set[int]] = [set() for _ in range(n)]
        for eq in self.equations:
            if eq["role"] == "CONSTRAINT":
                continue
            lhs = eq.get("lhs_var_id")
            if lhs is None:
                continue
            for rhs in eq["rhs_var_ids"]:
                if rhs != lhs:
                    direct_dependents[rhs].add(lhs)

        entries: List[Dict[str, Any]] = []
        for v in self.variables:
            vid = int(v["id"])
            if v.get("is_constant") or self.defining_eqs[vid]:
                continue
            if scope is not None and v["scope"] != scope:
                continue
            seen: Set[int] = {vid}
            q: deque[int] = deque([vid])
            while q:
                cur = q.popleft()
                for nxt in direct_dependents[cur]:
                    if nxt not in seen:
                        seen.add(nxt)
                        q.append(nxt)
            entries.append({
                "name": v["name"],
                "symbol": v["symbol"],
                "units": v["units"],
                "scope": v["scope"],
                "dependents": max(0, len(seen) - 1),
            })
        entries.sort(key=lambda r: (-int(r["dependents"]), str(r["name"])))
        if limit is not None:
            entries = entries[: int(limit)]
        return entries

    def audit(self) -> Dict[str, Any]:
        n = len(self.variables)
        deps: List[Set[int]] = [set() for _ in range(n)]
        rev: List[List[int]] = [[] for _ in range(n)]
        for eq in self.equations:
            if eq["role"] == "CONSTRAINT":
                continue
            lhs = eq.get("lhs_var_id")
            if lhs is None:
                continue
            for rhs in eq["rhs_var_ids"]:
                if rhs != lhs and rhs not in deps[lhs]:
                    deps[lhs].add(rhs)
                    rev[rhs].append(lhs)

        in_deg = [len(d) for d in deps]
        ready: deque[int] = deque(i for i in range(n) if in_deg[i] == 0)
        topo_len = 0
        while ready:
            v = ready.popleft()
            topo_len += 1
            for nxt in rev[v]:
                in_deg[nxt] -= 1
                if in_deg[nxt] == 0:
                    ready.append(nxt)

        orphans = [
            e["name"] for e in self.equations
            if e["role"] != "CONSTRAINT" and e.get("lhs_var_id") is None
        ]
        roots = sum(
            1 for v in self.variables
            if not v.get("is_constant") and not self.defining_eqs[v["id"]]
        )
        leaves = sum(1 for v in self.variables if not self.used_in_eqs[v["id"]])
        constants = sum(1 for v in self.variables if v.get("is_constant"))

        incoming: Dict[str, Set[str]] = {s["scope"]: set() for s in self.systems}
        outgoing: Dict[str, Set[str]] = {s["scope"]: set() for s in self.systems}
        for eq in self.equations:
            if eq["role"] == "CONSTRAINT":
                continue
            lhs = eq.get("lhs_var_id")
            if lhs is None:
                continue
            to_scope = self.variables[lhs]["scope"]
            for rhs in eq["rhs_var_ids"]:
                if rhs == lhs:
                    continue
                from_scope = self.variables[rhs]["scope"]
                if from_scope != to_scope and from_scope != "physics":
                    if to_scope in incoming:
                        incoming[to_scope].add(from_scope)
                    if from_scope in outgoing:
                        outgoing[from_scope].add(to_scope)

        scopes = [
            {
                "scope": s["scope"],
                "tier": s.get("tier", "core"),
                "description": s.get("description", ""),
                "var_count": len(s.get("var_ids", [])),
                "eq_count": len(s.get("eq_ids", [])),
                "incoming_scopes": sorted(incoming.get(s["scope"], ())),
                "outgoing_scopes": sorted(outgoing.get(s["scope"], ())),
            }
            for s in self.systems
        ]

        hard = len(orphans) + (1 if topo_len != n else 0)
        return {
            "systems": len(self.systems),
            "variables": n,
            "constants": constants,
            "equations": len(self.equations),
            "root_inputs": roots,
            "leaves": leaves,
            "cycles": [] if topo_len == n else [["cycle"]],
            "topological_order_length": topo_len,
            "orphan_value_equations": orphans,
            "hard_failures": hard,
            "scopes": scopes,
        }

    def catalog_json(self) -> str:
        report = self.audit()
        variables = [
            {
                "id": v["id"],
                "name": v["name"],
                "symbol": v["symbol"],
                "units": v["units"],
                "scope": v["scope"],
                "kind": v["kind"],
                "description": v.get("description", ""),
                "is_constant": bool(v.get("is_constant", False)),
                "constant_value": v.get("constant_value"),
                "default_variant": v.get("default_variant"),
                "value_range": v.get("value_range"),
                "defined_by": [self.equations[eid]["name"] for eid in self.defining_eqs[v["id"]]],
                "used_in": [self.equations[eid]["name"] for eid in self.used_in_eqs[v["id"]]],
                "references": v.get("references", []),
            }
            for v in self.variables
        ]
        equations = [
            {
                "id": e["id"],
                "name": e["name"],
                "scope": e["scope"],
                "kind": e["kind"],
                "role": e["role"],
                "variant": e.get("variant"),
                "eval_mode": e["eval_mode"],
                "lhs": e.get("lhs_str", ""),
                "rhs": e.get("rhs_str", ""),
                "latex": e.get("latex", ""),
                "description": e.get("description", ""),
                "lhs_var": (
                    self.variables[e["lhs_var_id"]]["name"]
                    if e.get("lhs_var_id") is not None
                    else None
                ),
                "rhs_vars": [self.variables[i]["name"] for i in e.get("rhs_var_ids", [])],
                "references": e.get("references", []),
            }
            for e in self.equations
        ]
        edges: List[Dict[str, str]] = []
        for eq in self.equations:
            if eq["role"] == "CONSTRAINT":
                continue
            lhs_id = eq.get("lhs_var_id")
            if lhs_id is None:
                continue
            to_name = self.variables[lhs_id]["name"]
            for rhs_id in eq.get("rhs_var_ids", []):
                if rhs_id != lhs_id:
                    edges.append({
                        "from": self.variables[rhs_id]["name"],
                        "to": to_name,
                        "equation": eq["name"],
                        "role": eq["role"],
                    })
        payload = {
            "schema": "gpu-stack.graph-catalog.v1",
            "counts": self.raw.get("counts", {}),
            "scopes": report["scopes"],
            "variables": variables,
            "equations": equations,
            "presets": self.presets,
            "edges": edges,
        }
        return json.dumps(payload)


# ---------------------------------------------------------------------------
# Pure-Python Joe & Kuo (2008/2010) scrambled Sobol sequence (matching sobol.rs)
# ---------------------------------------------------------------------------

_SOBOL_POLY: Tuple[Tuple[int, int, Tuple[int, ...]], ...] = (
    (1, 0, (1,)),
    (2, 1, (1, 3)),
    (3, 1, (1, 3, 1)),
    (3, 2, (1, 1, 1)),
    (4, 1, (1, 1, 3, 3)),
    (4, 4, (1, 3, 5, 13)),
    (5, 2, (1, 1, 5, 5, 17)),
    (5, 4, (1, 1, 5, 5, 5)),
    (5, 7, (1, 1, 7, 11, 19)),
    (5, 11, (1, 1, 5, 1, 1)),
    (5, 13, (1, 1, 1, 3, 11)),
    (5, 14, (1, 3, 5, 5, 31)),
    (6, 1, (1, 3, 3, 9, 7, 49)),
    (6, 13, (1, 1, 1, 15, 21, 21)),
    (6, 16, (1, 3, 1, 13, 27, 49)),
    (6, 19, (1, 1, 1, 15, 7, 5)),
    (6, 22, (1, 3, 1, 15, 13, 25)),
    (6, 25, (1, 1, 5, 5, 19, 61)),
    (7, 1, (1, 3, 7, 11, 23, 15, 103)),
    (7, 4, (1, 3, 7, 13, 13, 15, 69)),
    (7, 7, (1, 1, 3, 13, 7, 35, 63)),
    (7, 8, (1, 3, 5, 9, 1, 25, 53)),
    (7, 14, (1, 3, 1, 13, 9, 35, 107)),
    (7, 19, (1, 3, 5, 15, 17, 61, 47)),
    (7, 21, (1, 1, 5, 11, 27, 53, 69)),
    (7, 28, (1, 3, 7, 7, 21, 61, 55)),
    (7, 31, (1, 1, 1, 9, 23, 37, 97)),
    (7, 32, (1, 3, 3, 5, 19, 33, 3)),
    (7, 37, (1, 1, 3, 13, 11, 7, 37)),
    (7, 41, (1, 1, 7, 13, 25, 5, 83)),
    (7, 42, (1, 3, 5, 11, 7, 11, 103)),
)


def _build_sobol_direction_numbers(dim: int) -> List[List[int]]:
    dirs: List[List[int]] = [[1 << (31 - i) for i in range(32)]]
    for d in range(1, dim):
        v = [0] * 32
        if d - 1 < len(_SOBOL_POLY):
            s, a, m = _SOBOL_POLY[d - 1]
            for i in range(s):
                v[i] = (m[i] << (31 - i)) & 0xFFFFFFFF
            for i in range(s, 32):
                val = v[i - s] ^ (v[i - s] >> s)
                for k_i in range(1, s):
                    if (a >> (s - 1 - k_i)) & 1:
                        val ^= v[i - k_i]
                v[i] = val & 0xFFFFFFFF
        else:
            drng = random.Random((d * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
            for i in range(32):
                mask = 0xFFFFFFFF >> (31 - i)
                odd = (drng.getrandbits(32) & mask) | 1
                v[i] = (odd << (31 - i)) & 0xFFFFFFFF
        dirs.append(v)
    return dirs


def sobol_points(n: int, dim: int, seed: int = 0) -> List[List[float]]:
    """Generate `n` scrambled Sobol points in `[0, 1)^dim` using stdlib only."""
    if dim <= 0 or n <= 0:
        return []
    dirs = _build_sobol_direction_numbers(dim)
    rng = random.Random(seed)
    shifts = [rng.getrandbits(32) for _ in range(dim)]
    state = [0] * dim
    inv_2_32 = 1.0 / 4294967296.0
    pts: List[List[float]] = []
    for i in range(n):
        if i > 0:
            c = (i & -i).bit_length() - 1
            if c < 32:
                for d in range(dim):
                    state[d] ^= dirs[d][c]
        pts.append([((state[d] ^ shifts[d]) + 0.5) * inv_2_32 for d in range(dim)])
    return pts
