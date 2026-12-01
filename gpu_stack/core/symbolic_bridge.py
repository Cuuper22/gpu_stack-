"""Lazy on-demand SymPy bridge.

This module is NEVER imported during lightweight `import gpu_stack`,
`Registry.ensure_loaded()`, or fast numeric `resolve()`. SymPy is imported
strictly on demand when a caller requests:
  - SymPy `sp.Symbol` / `sp.Expr` materialization (`var.symbol`, `eq.lhs`, `eq.rhs`)
  - Symbolic partial-input resolution (`resolve()` with symbolic/missing inputs)
  - `eq.latex()`, `eq.pretty()`, `eq.solve_for()`
  - Dimensional & scale unit verification (`gpu-stack audit --check-units`)
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple


def expr_ir_to_sympy(node: Mapping[str, Any], id_to_symbol: Sequence[Any]) -> Any:
    """Convert a compiled 14-variant ExprIR dict into an exact SymPy expression."""
    import sympy as sp

    op = node["op"]
    if op == "int":
        return sp.Integer(int(node["v"]))
    if op == "rat":
        return sp.Rational(int(node["p"]), int(node["q"]))
    if op == "float":
        return sp.Float(float(node["v"]))
    if op == "pi":
        return sp.pi
    if op == "inf":
        return sp.oo
    if op == "var":
        return id_to_symbol[int(node["id"])]
    if op == "add":
        args = [expr_ir_to_sympy(a, id_to_symbol) for a in node["args"]]
        return sp.Add(*args)
    if op == "mul":
        args = [expr_ir_to_sympy(a, id_to_symbol) for a in node["args"]]
        return sp.Mul(*args)
    if op == "pow":
        base = expr_ir_to_sympy(node["base"], id_to_symbol)
        exp = expr_ir_to_sympy(node["exp"], id_to_symbol)
        return sp.Pow(base, exp)
    if op == "min":
        return sp.Min(*(expr_ir_to_sympy(a, id_to_symbol) for a in node["args"]))
    if op == "max":
        return sp.Max(*(expr_ir_to_sympy(a, id_to_symbol) for a in node["args"]))
    if op == "piecewise":
        pairs = [
            (
                expr_ir_to_sympy(be, id_to_symbol),
                cond_ir_to_sympy(bc, id_to_symbol),
            )
            for be, bc in node["branches"]
        ]
        return sp.Piecewise(*pairs)
    if op == "unary":
        arg = expr_ir_to_sympy(node["arg"], id_to_symbol)
        fn = node["fn_name"]
        if fn == "exp":
            return sp.exp(arg)
        if fn == "ln":
            return sp.log(arg)
        if fn == "sqrt":
            return sp.sqrt(arg)
        if fn == "floor":
            return sp.floor(arg)
        if fn == "ceil":
            return sp.ceiling(arg)
        if fn == "abs":
            return sp.Abs(arg)
        if fn == "erf":
            return sp.erf(arg)
        if fn == "sign":
            return sp.sign(arg)
        if fn == "cos":
            return sp.cos(arg)
        if fn == "sin":
            return sp.sin(arg)
        if fn == "neg":
            return -arg
        raise ValueError(f"Unknown unary fn {fn!r}")
    if op == "opaque":
        fname = str(node["fn_name"])
        args = [expr_ir_to_sympy(a, id_to_symbol) for a in node.get("args", [])]
        if fname.startswith("dummy:") and not args:
            return sp.Dummy(fname[len("dummy:"):])
        if fname.startswith("symbol:") and not args:
            return sp.Symbol(fname[len("symbol:"):])
        return sp.Function(fname)(*args)
    raise ValueError(f"Unknown ExprIR op {op!r}")


def cond_ir_to_sympy(node: Mapping[str, Any], id_to_symbol: Sequence[Any]) -> Any:
    """Convert a compiled 6-variant CondIR dict into an exact SymPy boolean/relational."""
    import sympy as sp

    op = node["op"]
    if op == "true":
        return sp.S.true
    if op == "false":
        return sp.S.false
    if op == "and":
        return sp.And(*(cond_ir_to_sympy(a, id_to_symbol) for a in node["args"]), evaluate=False)
    if op == "or":
        return sp.Or(*(cond_ir_to_sympy(a, id_to_symbol) for a in node["args"]), evaluate=False)
    if op == "not":
        return sp.Not(cond_ir_to_sympy(node["arg"], id_to_symbol), evaluate=False)
    if op == "cmp":
        lhs = expr_ir_to_sympy(node["lhs"], id_to_symbol)
        rhs = expr_ir_to_sympy(node["rhs"], id_to_symbol)
        c = node["cmp"]
        if c == "lt":
            return sp.StrictLessThan(lhs, rhs, evaluate=False)
        if c == "le":
            return sp.LessThan(lhs, rhs, evaluate=False)
        if c == "gt":
            return sp.StrictGreaterThan(lhs, rhs, evaluate=False)
        if c == "ge":
            return sp.GreaterThan(lhs, rhs, evaluate=False)
        if c == "eq":
            return sp.Eq(lhs, rhs, evaluate=False)
        if c == "ne":
            return sp.Ne(lhs, rhs, evaluate=False)
    raise ValueError(f"Unknown CondIR op {op!r}")


def check_all_registry_units() -> Tuple[int, List[str], Dict[str, str]]:
    """Run full dimensional + 8x bit/byte scale verification across the live Registry.

    Returns ``(checked_count, failures, undecided)``.
    """
    from .registry import Registry
    from .units import (
        UNDECIDED_UNIT_CHECKS,
        UnitError,
        check_display_vs_sp_units,
        check_equation_units,
        infer_expr_units_with_coefficient,
    )

    Registry.ensure_loaded()
    UNDECIDED_UNIT_CHECKS.clear()
    failures: List[str] = []

    # 1. Check display units vs sp_units (catches Bug #1 class contradictions)
    for var in Registry.variables.values():
        try:
            check_display_vs_sp_units(var.name, var.units, var.sp_units)
        except UnitError as exc:
            failures.append(str(exc))

    # 2. Check every equation with check_units=True
    checked = 0
    for eq in Registry.equations.values():
        if not getattr(eq, "_check_units_flag", False):
            continue
        checked += 1
        try:
            lhs_v = eq.lhs_variable()
            if lhs_v is not None and lhs_v.sp_units is None:
                continue
            unit_lookup = eq._unit_lookup_for_exprs([eq.lhs, eq.rhs])
            lhs_u = (
                (lhs_v.sp_units, 1.0)
                if lhs_v is not None
                else infer_expr_units_with_coefficient(eq.lhs, unit_lookup, eq.name)
            )
            rhs_u = infer_expr_units_with_coefficient(eq.rhs, unit_lookup, eq.name)
            check_equation_units(lhs_u, rhs_u, eq.name)
        except UnitError as exc:
            failures.append(str(exc))

    return checked, failures, dict(UNDECIDED_UNIT_CHECKS)


__all__ = [
    "check_all_registry_units",
    "cond_ir_to_sympy",
    "expr_ir_to_sympy",
]
