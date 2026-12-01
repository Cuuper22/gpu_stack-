"""
Builders for relations that must stay structural (lazy SymPy).
"""

from __future__ import annotations

from typing import Any, List, Set, Tuple

from .registry import Registry
from .symbolic import ExprLike, to_expr
from .variable import Variable


def gt(lhs: ExprLike, rhs: ExprLike) -> Any:
    import sympy as sp
    return sp.StrictGreaterThan(to_expr(lhs), to_expr(rhs), evaluate=False)


def ge(lhs: ExprLike, rhs: ExprLike) -> Any:
    import sympy as sp
    return sp.GreaterThan(to_expr(lhs), to_expr(rhs), evaluate=False)


def lt(lhs: ExprLike, rhs: ExprLike) -> Any:
    import sympy as sp
    return sp.StrictLessThan(to_expr(lhs), to_expr(rhs), evaluate=False)


def le(lhs: ExprLike, rhs: ExprLike) -> Any:
    import sympy as sp
    return sp.LessThan(to_expr(lhs), to_expr(rhs), evaluate=False)


def ne(lhs: ExprLike, rhs: ExprLike) -> Any:
    import sympy as sp
    return sp.Ne(to_expr(lhs), to_expr(rhs), evaluate=False)


def valid_all(*conditions: object) -> Any:
    import sympy as sp
    if not conditions:
        return sp.Eq(sp.Integer(0), sp.Integer(0), evaluate=False)
    return sp.And(*(sp.sympify(condition) for condition in conditions), evaluate=False)


def domain_relations_for_variable(var: Variable) -> List[Tuple[str, Any]]:
    import sympy as sp
    relations: List[Tuple[str, Any]] = []
    sym = var.symbol
    assumptions = getattr(var, "assumptions", {})
    if assumptions.get("positive") is True:
        relations.append(("positive", gt(sym, 0)))
    elif assumptions.get("negative") is True:
        relations.append(("negative", lt(sym, 0)))
    elif assumptions.get("nonnegative") is True:
        relations.append(("nonnegative", ge(sym, 0)))
    elif assumptions.get("nonpositive") is True:
        relations.append(("nonpositive", le(sym, 0)))

    if var.value_range is not None:
        lo, hi = var.value_range
        relations.append(("min", ge(sym, sp.sympify(lo))))
        relations.append(("max", le(sym, sp.sympify(hi))))

    if assumptions.get("integer") is True:
        relations.append(
            (
                "integer",
                sp.Eq(
                    sp.Mod(sym, sp.Integer(1), evaluate=False),
                    sp.Integer(0),
                    evaluate=False,
                ),
            )
        )
    elif assumptions.get("integer") is False:
        relations.append(
            (
                "noninteger",
                sp.Ne(
                    sp.Mod(sym, sp.Integer(1), evaluate=False),
                    sp.Integer(0),
                    evaluate=False,
                ),
            )
        )
    return relations


def domain_validity_for_exprs(exprs: List[object]) -> List[Any]:
    import sympy as sp
    relations: List[Any] = []
    seen: Set[Tuple[str, str]] = set()
    for expr in exprs:
        for sym in getattr(sp.sympify(expr), "free_symbols", set()):
            var = Registry.lookup_by_symbol(sym)
            if var is None:
                continue
            for suffix, relation in domain_relations_for_variable(var):
                key = (var.name, suffix)
                if key in seen:
                    continue
                seen.add(key)
                relations.append(relation)
    return relations


__all__ = [
    "gt",
    "ge",
    "lt",
    "le",
    "ne",
    "valid_all",
    "domain_relations_for_variable",
    "domain_validity_for_exprs",
]
