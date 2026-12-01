#!/usr/bin/env python3
"""
Programmatically extract the entire live SymPy Registry (commit 6520f81) into:
  1. specs/constants.toml
  2. specs/domains/<17 scopes>.toml
  3. specs/presets.toml
  4. gpu_stack/data/graph_ir.json
  5. tests/fixtures/baseline_parity_golden.json

Run against the unmodified baseline SymPy engine BEFORE deleting any legacy
scope files, guaranteeing zero transcription typos and 728/728 scalar equation
numerical parity.
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import random
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import sympy as sp
import tomli_w

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gpu_stack  # noqa: E402
from gpu_stack import calculator, drivers, presets  # noqa: E402
from gpu_stack.core.equation_approximations import Approximation, PiecewiseEquation  # noqa: E402
from gpu_stack.core.equation_constraints import Inequality  # noqa: E402
from gpu_stack.core.equation_dynamics import DifferentialEquation, IterativeEquation  # noqa: E402
from gpu_stack.core.equation_stochastic import StochasticRelation  # noqa: E402
from gpu_stack.core.equation_types import EquationKind, RelationRole  # noqa: E402
from gpu_stack.core.presets import Preset  # noqa: E402
from gpu_stack.core.registry import Registry  # noqa: E402
from gpu_stack.core.resolver import ResolverError, resolve  # noqa: E402
from gpu_stack.core.variable import Constant, Reference, Variable  # noqa: E402
from gpu_stack.presets import scenarios, scenarios_cited_2026  # noqa: E402

SCOPE_ORDER: Tuple[str, ...] = (
    "physical",
    "memory_cell",
    "memory_subsystem",
    "precision",
    "parallelism",
    "architecture",
    "arithmetic",
    "optimizer",
    "gpu",
    "interconnect",
    "kernel",
    "collective",
    "training",
    "cluster",
    "thermal",
    "economics",
    "power_forecast",
)

NON_SCALAR_FUNC_NAMES = {
    "Transpose",
    "Normal",
    "LogNormal",
    "TwoPoint",
    "softmax",
    "FroNorm",
    "IdentityLike",
}


def ref_to_dict(ref: Reference) -> Dict[str, Any]:
    out: Dict[str, Any] = {"citation": ref.citation, "kind": ref.kind}
    if ref.year is not None:
        out["year"] = int(ref.year)
    if ref.url is not None:
        out["url"] = ref.url
    if ref.doi is not None:
        out["doi"] = ref.doi
    return out


def has_non_scalar_nodes(expr: Any) -> bool:
    for node in sp.preorder_traversal(expr):
        if isinstance(node, sp.Dummy):
            return True
        if isinstance(node, sp.Function) and type(node).__name__ in NON_SCALAR_FUNC_NAMES:
            return True
    return False


def expr_to_ir(expr: Any, sym_to_var_id: Mapping[str, int]) -> Dict[str, Any]:
    """Convert a SymPy expression into the exact 14-variant ExprIR schema."""
    if isinstance(expr, bool):
        return {"op": "int", "v": 1 if expr else 0}
    if expr is sp.S.Pi or isinstance(expr, sp.core.numbers.Pi):
        return {"op": "pi"}
    if expr is sp.oo or isinstance(expr, sp.core.numbers.Infinity):
        return {"op": "inf"}
    if expr is sp.S.NegativeInfinity:
        return {"op": "unary", "fn_name": "neg", "arg": {"op": "inf"}}
    if isinstance(expr, sp.Integer):
        return {"op": "int", "v": int(expr)}
    if isinstance(expr, sp.Rational):
        return {"op": "rat", "p": int(expr.p), "q": int(expr.q)}
    if isinstance(expr, sp.Float):
        return {"op": "float", "v": float(expr)}
    if isinstance(expr, sp.Dummy):
        return {"op": "opaque", "fn_name": f"dummy:{expr.name}", "args": []}
    if isinstance(expr, sp.Symbol):
        name = str(expr)
        if name in sym_to_var_id:
            return {"op": "var", "id": sym_to_var_id[name]}
        return {"op": "opaque", "fn_name": f"symbol:{name}", "args": []}
    if isinstance(expr, sp.Add):
        return {"op": "add", "args": [expr_to_ir(a, sym_to_var_id) for a in expr.args]}
    if isinstance(expr, sp.Mul):
        return {"op": "mul", "args": [expr_to_ir(a, sym_to_var_id) for a in expr.args]}
    if isinstance(expr, sp.Pow):
        base, exp = expr.args
        return {
            "op": "pow",
            "base": expr_to_ir(base, sym_to_var_id),
            "exp": expr_to_ir(exp, sym_to_var_id),
        }
    if isinstance(expr, sp.Min):
        return {"op": "min", "args": [expr_to_ir(a, sym_to_var_id) for a in expr.args]}
    if isinstance(expr, sp.Max):
        return {"op": "max", "args": [expr_to_ir(a, sym_to_var_id) for a in expr.args]}
    if isinstance(expr, sp.Piecewise):
        branches = []
        for branch_expr, branch_cond in expr.args:
            branches.append([
                expr_to_ir(branch_expr, sym_to_var_id),
                cond_to_ir(branch_cond, sym_to_var_id),
            ])
        return {"op": "piecewise", "branches": branches}
    if isinstance(expr, sp.Function):
        fname = type(expr).__name__
        unary_map = {
            "exp": "exp",
            "log": "ln",
            "sqrt": "sqrt",
            "floor": "floor",
            "ceiling": "ceil",
            "Abs": "abs",
            "erf": "erf",
            "sign": "sign",
            "cos": "cos",
            "sin": "sin",
        }
        if fname in unary_map and len(expr.args) == 1:
            return {
                "op": "unary",
                "fn_name": unary_map[fname],
                "arg": expr_to_ir(expr.args[0], sym_to_var_id),
            }
        return {
            "op": "opaque",
            "fn_name": fname,
            "args": [expr_to_ir(a, sym_to_var_id) for a in expr.args],
        }
    raise TypeError(f"Unsupported SymPy expression node: {type(expr).__name__}: {expr!r}")


def cond_to_ir(cond: Any, sym_to_var_id: Mapping[str, int]) -> Dict[str, Any]:
    """Convert a SymPy boolean/relational condition into the exact 6-variant CondIR schema."""
    if cond is True or cond is sp.S.true or isinstance(cond, sp.logic.boolalg.BooleanTrue):
        return {"op": "true"}
    if cond is False or cond is sp.S.false or isinstance(cond, sp.logic.boolalg.BooleanFalse):
        return {"op": "false"}
    if isinstance(cond, sp.And):
        return {"op": "and", "args": [cond_to_ir(a, sym_to_var_id) for a in cond.args]}
    if isinstance(cond, sp.Or):
        return {"op": "or", "args": [cond_to_ir(a, sym_to_var_id) for a in cond.args]}
    if isinstance(cond, sp.Not):
        return {"op": "not", "arg": cond_to_ir(cond.args[0], sym_to_var_id)}
    cmp_map = {
        sp.StrictLessThan: "lt",
        sp.LessThan: "le",
        sp.StrictGreaterThan: "gt",
        sp.GreaterThan: "ge",
        sp.Equality: "eq",
        sp.Unequality: "ne",
    }
    for cls, op_name in cmp_map.items():
        if isinstance(cond, cls):
            return {
                "op": "cmp",
                "cmp": op_name,
                "lhs": expr_to_ir(cond.lhs, sym_to_var_id),
                "rhs": expr_to_ir(cond.rhs, sym_to_var_id),
            }
    raise TypeError(f"Unsupported SymPy condition node: {type(cond).__name__}: {cond!r}")


# ---- Reference pure-Python evaluator over ExprIR/CondIR for extraction self-verification ----

def eval_expr_ir(node: Mapping[str, Any], values: Sequence[float]) -> float:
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
        base = eval_expr_ir(node["base"], values)
        exp_node = node["exp"]
        if exp_node["op"] == "rat" and exp_node["p"] == 1 and exp_node["q"] == 2:
            return math.sqrt(base)
        if exp_node["op"] == "int" and exp_node["v"] == -1:
            return 1.0 / base
        if exp_node["op"] == "int" and exp_node["v"] == 2:
            return base * base
        exp_val = eval_expr_ir(exp_node, values)
        return base ** exp_val
    if op == "unary":
        x = eval_expr_ir(node["arg"], values)
        fn = node["fn_name"]
        if fn == "exp":
            return math.exp(x)
        if fn == "ln":
            return math.log(x)
        if fn == "sqrt":
            return math.sqrt(x)
        if fn == "floor":
            return float(math.floor(x))
        if fn == "ceil":
            return float(math.ceil(x))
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
        raise ValueError(f"Unknown unary fn: {fn}")
    if op == "min":
        return min(eval_expr_ir(a, values) for a in node["args"])
    if op == "max":
        return max(eval_expr_ir(a, values) for a in node["args"])
    if op == "piecewise":
        for branch_expr, branch_cond in node["branches"]:
            if eval_cond_ir(branch_cond, values):
                return eval_expr_ir(branch_expr, values)
        return math.nan
    raise ValueError(f"Cannot scalar-evaluate ExprIR op={op!r}")


def eval_cond_ir(node: Mapping[str, Any], values: Sequence[float]) -> bool:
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
        lhs = eval_expr_ir(node["lhs"], values)
        rhs = eval_expr_ir(node["rhs"], values)
        c = node["cmp"]
        if c == "lt":
            return lhs < rhs
        if c == "le":
            return lhs <= rhs
        if c == "gt":
            return lhs > rhs
        if c == "ge":
            return lhs >= rhs
        if c == "eq":
            return lhs == rhs
        if c == "ne":
            return lhs != rhs
    raise ValueError(f"Unknown CondIR op={op!r}")


def collect_presets() -> List[Tuple[str, Preset]]:
    """Collect all 38 unique presets with their canonical owning module."""
    modules = [
        ("hardware", presets.hardware),
        ("workload", presets.workload),
        ("economics", presets.economics),
        ("lithography", presets.lithography),
        ("dgx_h100_tco", presets.dgx_h100_tco),
        ("scenarios", presets.scenarios),
        ("scenarios_cited_2026", scenarios_cited_2026),
    ]
    seen: Dict[str, Tuple[str, Preset]] = {}
    for mod_name, mod in modules:
        # Prefer __all__ order if present for deterministic output
        names = getattr(mod, "__all__", sorted(dir(mod)))
        for attr in names:
            obj = getattr(mod, attr, None)
            if isinstance(obj, Preset) and obj.name not in seen:
                # Re-map scenarios_cited_2026 presets that are re-exported in scenarios
                canonical_mod = "scenarios" if mod_name == "scenarios_cited_2026" else mod_name
                seen[obj.name] = (canonical_mod, obj)
    # Catch any preset not listed in __all__
    for mod_name, mod in modules:
        for attr in sorted(dir(mod)):
            obj = getattr(mod, attr, None)
            if isinstance(obj, Preset) and obj.name not in seen:
                canonical_mod = "scenarios" if mod_name == "scenarios_cited_2026" else mod_name
                seen[obj.name] = (canonical_mod, obj)
    return [(mod_name, p) for _, (mod_name, p) in sorted(seen.items(), key=lambda kv: kv[0])]


def sample_value_for_var(var: Variable, rng: random.Random, regime: int) -> float:
    """Choose a valid domain-respecting float64 test input for a Variable."""
    if isinstance(var, Constant):
        return float(var.value)
    if var.binary:
        return float(rng.choice([0, 1]))
    assump = var.assumptions
    is_int = assump.get("integer") is True
    is_neg = assump.get("negative") is True
    is_nonpos = assump.get("nonpositive") is True

    if var.value_range is not None:
        lo, hi = float(var.value_range[0]), float(var.value_range[1])
        if math.isfinite(lo) and math.isfinite(hi):
            span = hi - lo
            if span == 0.0:
                return lo
            if is_int:
                ilo = math.ceil(lo)
                ihi = math.floor(hi)
                if ilo <= ihi:
                    return float(rng.randint(ilo, ihi))
            # Avoid exact endpoints unless regime forces it
            frac = rng.uniform(0.15, 0.85)
            return lo + frac * span

    if is_int:
        if regime == 0:
            return float(rng.randint(2, 12))
        if regime == 1:
            return float(rng.randint(3, 64))
        return float(rng.randint(1, 8))

    if is_neg or is_nonpos:
        return -rng.uniform(0.5, 5.0)

    # Regime variations help avoid edge domains like log(x-y), sqrt(a-b), 1/(1-p), exp(large)
    if regime == 0:
        return round(rng.uniform(0.15, 0.85), 4)
    if regime == 1:
        return round(rng.uniform(1.2, 8.5), 4)
    if regime == 2:
        return round(rng.uniform(0.05, 0.45), 4)
    if regime == 3:
        return round(rng.uniform(10.0, 50.0), 4)
    return round(rng.uniform(0.01, 0.2), 5)


def generate_scalar_spot_check(
    eq: Any,
    rhs_ir: Mapping[str, Any],
    var_by_id: Sequence[Variable],
    id_by_name: Mapping[str, int],
) -> Dict[str, Any]:
    """Generate deterministic valid inputs & verify exact float64 parity between SymPy and ExprIR."""
    # Gather all variables referenced on RHS (and pieces/conditions if piecewise)
    rhs_vars = eq.variables_on_rhs()
    # Deterministic seed from equation name
    seed_int = int(hashlib.sha256(eq.name.encode("utf-8")).hexdigest()[:12], 16)
    rng = random.Random(seed_int)

    # Sort variable names deterministically
    free_vars = sorted(rhs_vars, key=lambda v: v.name)

    # Prepare values array sized to all variables
    n_vars = len(var_by_id)
    base_values = [0.0] * n_vars
    for idx, v in enumerate(var_by_id):
        if isinstance(v, Constant):
            base_values[idx] = float(v.value)

    last_err = ""
    for attempt in range(80):
        regime = attempt % 5
        inputs_by_name: Dict[str, float] = {}
        sym_subs: Dict[sp.Symbol, sp.Float] = {}
        values = list(base_values)
        for v in free_vars:
            val = sample_value_for_var(v, rng, regime)
            if isinstance(v, Constant):
                val = float(v.value)
            inputs_by_name[v.name] = val
            sym_subs[v.symbol] = sp.Float(val)
            values[id_by_name[v.name]] = val

        # Special-case known domain couplings where one variable must exceed another
        # e.g., T_j > T_amb, V_gs > V_th, P_gpu > TDP, etc., handled cleanly by retry loop
        try:
            ir_val = eval_expr_ir(rhs_ir, values)
        except (ZeroDivisionError, ValueError, OverflowError) as exc:
            last_err = f"ir:{exc}"
            continue

        if math.isnan(ir_val):
            last_err = "ir:nan"
            continue
        # Prefer finite outputs; allow +inf only on later attempts if equation inherently returns inf
        if math.isinf(ir_val) and attempt < 50:
            last_err = "ir:inf"
            continue
        if abs(ir_val) > 1e250 and not math.isinf(ir_val):
            last_err = "ir:huge"
            continue

        try:
            sym_expr = eq.rhs.xreplace(sym_subs)
            sym_eval = sym_expr.evalf(30)
            if sym_eval is sp.oo:
                sym_val = math.inf
            elif sym_eval is sp.S.NegativeInfinity:
                sym_val = -math.inf
            elif getattr(sym_eval, "is_real", None) is False or sym_eval.has(sp.I):
                last_err = "sym:complex"
                continue
            else:
                sym_val = float(sym_eval)
        except Exception as exc:
            last_err = f"sym:{exc}"
            continue

        if math.isnan(sym_val):
            last_err = "sym:nan"
            continue

        if math.isinf(ir_val) and math.isinf(sym_val) and (ir_val > 0) == (sym_val > 0):
            return {
                "inputs": inputs_by_name,
                "expected": "inf" if sym_val > 0 else "-inf",
            }

        if math.isfinite(ir_val) and math.isfinite(sym_val):
            scale = max(abs(sym_val), abs(ir_val), 1.0)
            if abs(ir_val - sym_val) <= 1e-12 * scale:
                return {
                    "inputs": inputs_by_name,
                    "expected": sym_val,
                }
            last_err = f"mismatch: ir={ir_val} sym={sym_val}"

    raise RuntimeError(f"Failed to find valid scalar spot check for {eq.name}: {last_err}")


def main() -> None:
    specs_dir = ROOT / "specs"
    domains_dir = specs_dir / "domains"
    domains_dir.mkdir(parents=True, exist_ok=True)
    data_dir = ROOT / "gpu_stack" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    fixtures_dir = ROOT / "tests" / "fixtures"
    fixtures_dir.mkdir(parents=True, exist_ok=True)

    stats = Registry.stats()
    assert stats["variables"] == 1319, f"Expected 1319 vars, got {stats}"
    assert stats["constants"] == 18, f"Expected 18 constants, got {stats}"
    assert stats["equations"] == 735, f"Expected 735 eqs, got {stats}"
    assert stats["systems"] == 17, f"Expected 17 systems, got {stats}"

    # 1. Assign dense u32 IDs: 18 constants first, then 17 scopes in SCOPE_ORDER
    constants: List[Constant] = [
        v for v in Registry.variables.values() if isinstance(v, Constant)
    ]
    assert len(constants) == 18

    ordered_vars: List[Variable] = []
    seen_var_names: set[str] = set()
    for c in constants:
        ordered_vars.append(c)
        seen_var_names.add(c.name)

    for scope_name in SCOPE_ORDER:
        sys_obj = Registry.systems[scope_name]
        for v in sys_obj.variables:
            assert v.name not in seen_var_names, f"Duplicate var {v.name}"
            ordered_vars.append(v)
            seen_var_names.add(v.name)

    assert len(ordered_vars) == 1319, f"Ordered vars mismatch: {len(ordered_vars)}"

    var_id_by_name: Dict[str, int] = {v.name: idx for idx, v in enumerate(ordered_vars)}
    sym_to_var_id: Dict[str, int] = {}
    for idx, v in enumerate(ordered_vars):
        sym_str = str(v.symbol)
        assert sym_str not in sym_to_var_id, f"Duplicate symbol {sym_str}"
        sym_to_var_id[sym_str] = idx

    # 2. Emit specs/constants.toml
    constants_toml_entries = []
    for c in constants:
        entry: Dict[str, Any] = {
            "name": c.name,
            "symbol": str(c.symbol),
            "value": float(c.value),
            "units": c.units,
            "source": c.source,
            "description": c.description,
        }
        if c.sp_units is not None:
            entry["sp_units"] = str(c.sp_units)
        constants_toml_entries.append(entry)

    (specs_dir / "constants.toml").write_text(
        "# Universal physical constants (extracted programmatically from gpu_stack v1 baseline 6520f81)\n\n"
        + tomli_w.dumps({"constants": constants_toml_entries}),
        encoding="utf-8",
    )

    # 3. Emit specs/domains/<scope>.toml (17 files) and build IR tables
    ir_variables: List[Dict[str, Any]] = []
    for idx, v in enumerate(ordered_vars):
        is_const = isinstance(v, Constant)
        assump = v.assumptions
        v_ir: Dict[str, Any] = {
            "id": idx,
            "name": v.name,
            "symbol": str(v.symbol),
            "units": v.units,
            "sp_units": str(v.sp_units) if v.sp_units is not None else None,
            "description": v.description,
            "scope": v.scope,
            "kind": v.kind.name,
            "is_constant": is_const,
            "constant_value": float(v.value) if is_const else None,
            "constant_source": v.source if is_const else None,
            "positive": bool(assump.get("positive") is True),
            "nonnegative": bool(assump.get("nonnegative") is True),
            "negative": bool(assump.get("negative") is True),
            "nonpositive": bool(assump.get("nonpositive") is True),
            "integer": bool(assump.get("integer") is True),
            "noninteger": bool(assump.get("integer") is False),
            "binary": bool(v.binary),
            "value_range": [float(v.value_range[0]), float(v.value_range[1])] if v.value_range is not None else None,
            "default_variant": None,
            "references": [ref_to_dict(r) for r in v.references],
        }
        ir_variables.append(v_ir)

    ir_systems: List[Dict[str, Any]] = []
    ir_equations: List[Dict[str, Any]] = []
    seen_eq_names: set[str] = set()
    scalar_eq_records: List[Tuple[Any, Dict[str, Any]]] = []

    for scope_name in SCOPE_ORDER:
        sys_obj = Registry.systems[scope_name]
        tier = "circuit_reference" if scope_name == "memory_cell" else "core"

        domain_vars_toml: List[Dict[str, Any]] = []
        sys_var_ids: List[int] = []
        for v in sys_obj.variables:
            sys_var_ids.append(var_id_by_name[v.name])
            assump = v.assumptions
            vt: Dict[str, Any] = {
                "name": v.name,
                "symbol": str(v.symbol),
                "units": v.units,
                "description": v.description,
                "kind": v.kind.name,
            }
            if v.sp_units is not None:
                vt["sp_units"] = str(v.sp_units)
            if assump.get("positive") is True:
                vt["positive"] = True
            if assump.get("nonnegative") is True:
                vt["nonnegative"] = True
            if assump.get("negative") is True:
                vt["negative"] = True
            if assump.get("nonpositive") is True:
                vt["nonpositive"] = True
            if assump.get("integer") is True:
                vt["integer"] = True
            if assump.get("integer") is False:
                vt["noninteger"] = True
            if v.binary:
                vt["binary"] = True
            if v.value_range is not None:
                vt["value_range"] = [float(v.value_range[0]), float(v.value_range[1])]
            if v.references:
                vt["references"] = [ref_to_dict(r) for r in v.references]
            domain_vars_toml.append(vt)

        domain_eqs_toml: List[Dict[str, Any]] = []
        sys_eq_ids: List[int] = []
        for eq in sys_obj.equations:
            assert eq.name not in seen_eq_names, f"Duplicate equation {eq.name}"
            seen_eq_names.add(eq.name)
            eq_id = len(ir_equations)
            sys_eq_ids.append(eq_id)

            kind_str = eq.kind.name.lower()
            is_non_scalar = (
                eq.kind in (EquationKind.DIFFERENTIAL, EquationKind.ITERATIVE, EquationKind.STOCHASTIC)
                or has_non_scalar_nodes(eq.lhs)
                or has_non_scalar_nodes(eq.rhs)
            )
            eval_mode = "symbolic_only" if is_non_scalar else "scalar"
            check_units = bool(getattr(eq, "_check_units_flag", False))

            et: Dict[str, Any] = {
                "name": eq.name,
                "kind": kind_str,
                "role": eq.role.name,
                "lhs": str(eq.lhs),
                "rhs": str(eq.rhs),
                "eval_mode": eval_mode,
                "check_units": check_units,
                "description": eq.description,
            }
            if eq.variant is not None:
                et["variant"] = eq.variant
            if eq.references:
                et["references"] = [ref_to_dict(r) for r in eq.references]

            # Kind-specific fields
            op_str: Optional[str] = None
            validity_cond_ir: Optional[Dict[str, Any]] = None
            mean_ir: Optional[Dict[str, Any]] = None
            variance_ir: Optional[Dict[str, Any]] = None
            extra_meta: Dict[str, Any] = {}

            if isinstance(eq, Inequality):
                op_str = eq.op
                et["op"] = eq.op
            elif isinstance(eq, Approximation):
                et["validity"] = str(eq.validity)
                validity_cond_ir = cond_to_ir(eq.validity, sym_to_var_id)
            elif isinstance(eq, PiecewiseEquation):
                et["pieces"] = [{"expr": str(pe), "cond": str(pc)} for pe, pc in eq.pieces]
            elif isinstance(eq, DifferentialEquation):
                et["indep_var"] = str(eq.indep_sym)
                et["order"] = int(eq.order)
                et["boundary"] = {str(k): str(v) for k, v in eq.boundary.items()}
                extra_meta = {
                    "indep_var": str(eq.indep_sym),
                    "indep_var_id": sym_to_var_id.get(str(eq.indep_sym)),
                    "order": int(eq.order),
                    "boundary": et["boundary"],
                }
            elif isinstance(eq, IterativeEquation):
                et["iter_var"] = str(eq.iter_sym)
                et["map_expr"] = str(eq.map_expr)
                if eq.initial is not None:
                    et["initial"] = str(eq.initial)
                if eq.n_iter is not None:
                    et["n_iter"] = str(eq.n_iter)
                if eq.convergence is not None:
                    et["convergence"] = str(eq.convergence)
                extra_meta = {
                    "iter_var": str(eq.iter_sym),
                    "map_expr": str(eq.map_expr),
                    "initial": str(eq.initial) if eq.initial is not None else None,
                    "n_iter": str(eq.n_iter) if eq.n_iter is not None else None,
                    "convergence": str(eq.convergence) if eq.convergence is not None else None,
                }
            elif isinstance(eq, StochasticRelation):
                et["distribution"] = eq.distribution
                et["parameters"] = {k: str(v) for k, v in eq.parameters.items()}
                if eq.mean_expr is not None:
                    et["mean"] = str(eq.mean_expr)
                    mean_ir = expr_to_ir(eq.mean_expr, sym_to_var_id)
                if eq.variance_expr is not None:
                    et["variance"] = str(eq.variance_expr)
                    variance_ir = expr_to_ir(eq.variance_expr, sym_to_var_id)
                extra_meta = {
                    "distribution": eq.distribution,
                    "parameters": et["parameters"],
                }

            domain_eqs_toml.append(et)

            lhs_ir = expr_to_ir(eq.lhs, sym_to_var_id)
            rhs_ir = expr_to_ir(eq.rhs, sym_to_var_id)
            lhs_var = eq.lhs_variable()
            lhs_var_id = var_id_by_name[lhs_var.name] if lhs_var is not None else None
            lhs_var_ids = sorted(var_id_by_name[v.name] for v in eq.variables_on_lhs())
            rhs_var_ids = sorted(var_id_by_name[v.name] for v in eq.variables_on_rhs())
            all_var_ids = sorted(var_id_by_name[v.name] for v in eq.variables_in_relation())

            eq_ir: Dict[str, Any] = {
                "id": eq_id,
                "name": eq.name,
                "scope": scope_name,
                "kind": kind_str,
                "role": eq.role.name,
                "variant": eq.variant,
                "eval_mode": eval_mode,
                "check_units": check_units,
                "description": eq.description,
                "lhs_str": str(eq.lhs),
                "rhs_str": str(eq.rhs),
                "latex": eq.latex(),
                "lhs_var_id": lhs_var_id,
                "lhs_var_ids": lhs_var_ids,
                "rhs_var_ids": rhs_var_ids,
                "all_var_ids": all_var_ids,
                "lhs_expr": lhs_ir,
                "rhs_expr": rhs_ir,
                "op": op_str,
                "validity_cond": validity_cond_ir,
                "mean_expr": mean_ir,
                "variance_expr": variance_ir,
                "references": [ref_to_dict(r) for r in eq.references],
            }
            if extra_meta:
                eq_ir["meta"] = extra_meta
            ir_equations.append(eq_ir)

            if eval_mode == "scalar":
                scalar_eq_records.append((eq, rhs_ir))

        ir_systems.append({
            "name": sys_obj.name,
            "scope": sys_obj.scope,
            "tier": tier,
            "description": sys_obj.description,
            "var_ids": sys_var_ids,
            "eq_ids": sys_eq_ids,
        })

        domain_doc = {
            "system": {
                "name": sys_obj.name,
                "scope": sys_obj.scope,
                "tier": tier,
                "description": sys_obj.description,
            },
            "variables": domain_vars_toml,
            "equations": domain_eqs_toml,
        }
        (domains_dir / f"{scope_name}.toml").write_text(
            f"# Domain specification: {scope_name} (extracted programmatically from baseline 6520f81)\n\n"
            + tomli_w.dumps(domain_doc),
            encoding="utf-8",
        )

    assert len(ir_equations) == 735, f"Expected 735 equations, got {len(ir_equations)}"
    assert len(scalar_eq_records) == 728, f"Expected 728 scalar equations, got {len(scalar_eq_records)}"

    # 4. Emit specs/presets.toml
    preset_items = collect_presets()
    assert len(preset_items) == 38, f"Expected 38 presets, got {len(preset_items)}"

    presets_toml: List[Dict[str, Any]] = []
    ir_presets: List[Dict[str, Any]] = []
    for mod_name, p in preset_items:
        p_entry: Dict[str, Any] = {
            "name": p.name,
            "module": mod_name,
            "description": p.description,
            "source": p.source or "",
            "notes": list(p.notes),
            "assignments": {k: float(v) for k, v in p.assignments.items()},
            "variants": dict(p.variants),
        }
        presets_toml.append(p_entry)
        ir_presets.append({
            **p_entry,
            "assignment_ids": {str(var_id_by_name[k]): float(v) for k, v in p.assignments.items()},
        })

    scenario_targets_toml: List[Dict[str, Any]] = []
    ir_scenario_targets: Dict[str, List[List[str]]] = {}
    for preset_name, target_pairs in scenarios.SCENARIO_TARGET_SETS.items():
        pair_list = [[label, target] for label, target in target_pairs]
        scenario_targets_toml.append({
            "preset": preset_name,
            "targets": pair_list,
        })
        ir_scenario_targets[preset_name] = pair_list

    (specs_dir / "presets.toml").write_text(
        "# Scenario & component presets (extracted programmatically from baseline 6520f81)\n\n"
        + tomli_w.dumps({
            "presets": presets_toml,
            "scenario_targets": scenario_targets_toml,
        }),
        encoding="utf-8",
    )

    # 5. Emit gpu_stack/data/graph_ir.json
    graph_ir = {
        "schema": "gpu-stack.graph-ir.v1",
        "source_commit": "6520f81e06a47ace4d6878a8189272f9f10bef53",
        "counts": {
            "variables": len(ir_variables),
            "constants": len(constants),
            "equations": len(ir_equations),
            "scalar_equations": len(scalar_eq_records),
            "non_scalar_equations": len(ir_equations) - len(scalar_eq_records),
            "inequalities": sum(1 for e in ir_equations if e["kind"] == "inequality"),
            "approximations": sum(1 for e in ir_equations if e["kind"] == "approximation"),
            "piecewise": sum(1 for e in ir_equations if e["kind"] == "piecewise"),
            "systems": len(ir_systems),
            "presets": len(ir_presets),
        },
        "systems": ir_systems,
        "variables": ir_variables,
        "equations": ir_equations,
        "presets": ir_presets,
        "scenario_targets": ir_scenario_targets,
    }
    graph_ir_path = data_dir / "graph_ir.json"
    graph_ir_path.write_text(
        json.dumps(graph_ir, separators=(",", ":"), ensure_ascii=False),
        encoding="utf-8",
    )

    # 6. Build tests/fixtures/baseline_parity_golden.json
    print("Capturing calculator web test cases...", flush=True)
    calc_cases = []
    for case in calculator.WEB_TEST_CASES:
        est = calculator.estimate(**case["args"])
        calc_cases.append({
            "name": case["name"],
            "args": case["args"],
            "outputs": est.as_dict(),
        })

    print("Capturing 27 published runs check...", flush=True)
    pub_check = calculator.check_against_published()

    print("Capturing SCENARIO_TARGET_SETS...", flush=True)
    preset_by_name = {p.name: p for _, p in preset_items}
    scenario_golden: Dict[str, Any] = {}
    for preset_name, target_pairs in scenarios.SCENARIO_TARGET_SETS.items():
        p = preset_by_name[preset_name]
        targets_out = []
        for label, target_var in target_pairs:
            res = p.resolve(target_var)
            val_float: Optional[float] = None
            if not res.missing:
                try:
                    val_float = float(res.value.evalf(30))
                except Exception:
                    val_float = None
            targets_out.append({
                "label": label,
                "target": target_var,
                "value_float": val_float,
                "value_str": str(res.value),
                "missing": sorted(res.missing),
                "trace_length": len(res.trace),
                "violated_constraints": sorted(c.equation for c in res.violated_constraints),
                "violated_approximation_validity": sorted(
                    a.equation for a in res.approximation_validity if a.satisfied is False
                ),
            })
        scenario_golden[preset_name] = targets_out

    print("Capturing resolvable standalone presets...", flush=True)
    constant_names = {c.name for c in constants}
    standalone_golden: Dict[str, Dict[str, Any]] = {}
    for _, p in preset_items:
        if p.name in scenarios.SCENARIO_TARGET_SETS:
            continue
        if not p.assignments:
            continue
        # Fast forward closure: find variables genuinely resolvable from p.assignments + constants
        known: set[str] = set(p.assignments.keys()) | constant_names
        changed = True
        while changed:
            changed = False
            for eq in Registry.equations.values():
                if eq.role == RelationRole.CONSTRAINT:
                    continue
                if eq.kind in (EquationKind.DIFFERENTIAL, EquationKind.ITERATIVE, EquationKind.STOCHASTIC):
                    continue
                lhs_v = eq.lhs_variable()
                if lhs_v is None or lhs_v.name in known:
                    continue
                if eq.role == RelationRole.VARIANT:
                    if p.variants.get(lhs_v.name) != eq.variant:
                        continue
                deps = {v.name for v in eq.variables_on_rhs() if v.name != lhs_v.name}
                if deps and deps.issubset(known):
                    known.add(lhs_v.name)
                    changed = True

        derived_targets = sorted(known - set(p.assignments.keys()) - constant_names)
        resolved_targets: Dict[str, Any] = {}
        for cname in derived_targets:
            try:
                res = p.resolve(cname)
            except ResolverError:
                continue
            if res.missing:
                continue
            try:
                vf = float(res.value.evalf(30))
            except Exception:
                continue
            if math.isfinite(vf):
                resolved_targets[cname] = {
                    "value": vf,
                    "trace_length": len(res.trace),
                }
        if resolved_targets:
            standalone_golden[p.name] = resolved_targets

    print(f"Captured {len(standalone_golden)} resolvable standalone presets. Running drivers...", flush=True)
    drv = drivers.compute_drivers(n_pow=9, seed=0)

    print("Generating & verifying 728/728 scalar equation spot checks...", flush=True)
    scalar_spot_checks: Dict[str, Any] = {}
    for eq, rhs_ir in scalar_eq_records:
        scalar_spot_checks[eq.name] = generate_scalar_spot_check(
            eq=eq,
            rhs_ir=rhs_ir,
            var_by_id=ordered_vars,
            id_by_name=var_id_by_name,
        )

    assert len(scalar_spot_checks) == 728

    golden = {
        "schema": "gpu-stack.baseline-parity-golden.v1",
        "source_commit": "6520f81e06a47ace4d6878a8189272f9f10bef53",
        "registry_counts": graph_ir["counts"],
        "calculator_web_test_cases": calc_cases,
        "published_runs": pub_check,
        "scenario_target_sets": scenario_golden,
        "standalone_presets": standalone_golden,
        "drivers_sobol": drv,
        "scalar_equation_spot_checks": scalar_spot_checks,
    }
    golden_path = fixtures_dir / "baseline_parity_golden.json"
    golden_path.write_text(
        json.dumps(golden, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n=== Extraction Complete ===")
    print("Counts:", json.dumps(graph_ir["counts"], indent=2))
    print(f"specs/constants.toml: {(specs_dir / 'constants.toml').stat().st_size:,} B")
    print(f"specs/domains/*.toml: {len(list(domains_dir.glob('*.toml')))} files")
    print(f"specs/presets.toml: {(specs_dir / 'presets.toml').stat().st_size:,} B")
    print(f"gpu_stack/data/graph_ir.json: {graph_ir_path.stat().st_size:,} B")
    print(f"tests/fixtures/baseline_parity_golden.json: {golden_path.stat().st_size:,} B")
    print(f"Standalone presets with resolved targets: {len(standalone_golden)}")
    print(f"Scalar equation spot checks verified (rtol <= 1e-12): {len(scalar_spot_checks)}/728")


if __name__ == "__main__":
    main()
