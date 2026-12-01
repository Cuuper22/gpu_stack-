"""
Public wrappers for the structural relation builders (lazy SymPy).
"""

from __future__ import annotations

from typing import Any, List, Tuple

from .equation_relations import (
    domain_relations_for_variable as _domain_relations_for_variable,
)
from .equation_relations import ge as _ge
from .equation_relations import gt as _gt
from .equation_relations import le as _le
from .equation_relations import lt as _lt
from .equation_relations import ne as _ne
from .equation_relations import valid_all as _valid_all
from .symbolic import ExprLike
from .variable import Variable


def gt(lhs: ExprLike, rhs: ExprLike) -> Any:
    return _gt(lhs, rhs)


def ge(lhs: ExprLike, rhs: ExprLike) -> Any:
    return _ge(lhs, rhs)


def lt(lhs: ExprLike, rhs: ExprLike) -> Any:
    return _lt(lhs, rhs)


def le(lhs: ExprLike, rhs: ExprLike) -> Any:
    return _le(lhs, rhs)


def ne(lhs: ExprLike, rhs: ExprLike) -> Any:
    return _ne(lhs, rhs)


def valid_all(*conditions: object) -> Any:
    return _valid_all(*conditions)


def domain_relations_for_variable(var: Variable) -> List[Tuple[str, Any]]:
    return _domain_relations_for_variable(var)


__all__ = [
    "gt",
    "ge",
    "lt",
    "le",
    "ne",
    "valid_all",
    "domain_relations_for_variable",
]
