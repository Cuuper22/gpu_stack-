"""
core/symbolic.py
================

Lazy SymPy helpers shared by the relation layer (imports `sympy` strictly on call).
"""

from __future__ import annotations

from typing import Any, List, Optional, Set, TYPE_CHECKING, Union

from .registry import Registry
from .variable import Variable

if TYPE_CHECKING:
    import sympy as sp
    ExprLike = Union[sp.Expr, int, float, str, Variable]
else:
    ExprLike = Union[Any, int, float, str, Variable]


def to_expr(x: ExprLike) -> Any:
    import sympy as sp

    if isinstance(x, sp.Expr):
        return x
    if isinstance(x, Variable):
        return x.symbol
    return sp.sympify(x)


def small_nonnegative_int(expr: Any, max_value: int = 32) -> Optional[int]:
    import sympy as sp

    expr = sp.sympify(expr)
    if getattr(expr, "free_symbols", set()):
        return None
    if expr.is_integer is False:
        return None
    try:
        value = int(expr)
    except (TypeError, ValueError):
        return None
    if value < 0 or value > max_value:
        return None
    delta = sp.simplify(expr - sp.Integer(value))
    if delta != 0:
        try:
            if float(delta) != 0.0:
                return None
        except (TypeError, ValueError):
            return None
    return value


def registered_free_variable_names(
    expr: Any,
    bound_symbols: Optional[Set[Any]] = None,
) -> Set[str]:
    bound_symbols = set(bound_symbols or set())
    return {
        v.name
        for sym in getattr(expr, "free_symbols", set()) - bound_symbols
        if (v := Registry.lookup_by_symbol(sym)) is not None
    }


def registered_variables_in_exprs(
    exprs: List[object],
    bound_symbols: Optional[Set[Any]] = None,
) -> List[Variable]:
    import sympy as sp

    out: List[Variable] = []
    seen: Set[str] = set()
    bound_symbols = set(bound_symbols or set())
    for expr in exprs:
        for sym in getattr(sp.sympify(expr), "free_symbols", set()) - bound_symbols:
            v = Registry.lookup_by_symbol(sym)
            if v is not None and v.name not in seen:
                out.append(v)
                seen.add(v.name)
    return out


def raw_dependency_symbols_for_exprs(
    exprs: List[object],
    bound_symbols: Optional[Set[Any]] = None,
) -> Set[Any]:
    import sympy as sp

    raw: Set[Any] = set()
    bound_symbols = set(bound_symbols or set())
    for expr in exprs:
        for sym in getattr(sp.sympify(expr), "free_symbols", set()) - bound_symbols:
            if isinstance(sym, sp.Dummy):
                continue
            if Registry.lookup_by_symbol(sym) is None:
                raw.add(sym)
    return raw


__all__ = [
    "ExprLike",
    "to_expr",
    "small_nonnegative_int",
    "registered_free_variable_names",
    "registered_variables_in_exprs",
    "raw_dependency_symbols_for_exprs",
]
