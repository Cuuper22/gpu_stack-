"""
core
====

The engine of the model: variables, equations, units, and graph resolution.
Imports zero `sympy` at module import time; dimensional unit helpers are
loaded lazily via PEP 562 `__getattr__`.
"""

from __future__ import annotations

from typing import Any

from .registry import Registry
from .variable import (
    Variable, Constant, VariableKind, Extensivity, Reference,
)
from .equation import (
    Equation, Inequality, Approximation, PiecewiseEquation,
    DifferentialEquation, IterativeEquation, StochasticRelation,
    EquationKind, RelationRole, ExprLike,
    gt, ge, lt, le, ne, valid_all, domain_relations_for_variable,
)
from .system import System
from .graph import topological_sort, find_cycles, subgraph, to_dot
from .resolver import (
    AmbiguousVariant,
    ApproximationValidityCheck,
    ConstraintCheck,
    InvalidVariantSelector,
    ResolverError,
    ResolverResult,
    TraceStep,
    Underdetermined,
    resolve,
)
from .presets import (
    MissingFamilySummary,
    Preset,
    ScenarioReport,
    ScenarioTargetReport,
    combine as combine_presets,
)
from .engine import EngineError, HAS_NATIVE, active_backend, get_engine

_UNIT_EXPORTS = frozenset({
    "UnitError",
    "check_dimensional_consistency",
    "check_display_vs_sp_units",
    "infer_expr_units",
})


def __getattr__(name: str) -> Any:
    if name in _UNIT_EXPORTS:
        from . import units
        val = getattr(units, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def var(name: str, symbol: str, units: str, description: str,
        scope: str = "unknown", **kwargs: Any) -> Variable:
    """Shorthand for creating a Variable. Extra kwargs are forwarded unchanged."""
    return Variable(name, symbol, units, description, scope, **kwargs)


def eq(name: Any, lhs: Any, rhs: Any, description: Any, references: Any = None,
       check_units: bool = False, role: Any = None, variant: Any = None) -> Equation:
    """Shorthand for creating an algebraic Equation."""
    return Equation(name, lhs, rhs, description, references, check_units,
                    role=role, variant=variant)


__all__ = [
    "Registry",
    "Variable", "Constant", "VariableKind", "Extensivity", "Reference",
    "Equation", "Inequality", "Approximation", "PiecewiseEquation",
    "DifferentialEquation", "IterativeEquation", "StochasticRelation",
    "EquationKind", "RelationRole", "ExprLike",
    "gt", "ge", "lt", "le", "ne", "valid_all", "domain_relations_for_variable",
    "System",
    "var", "eq",
    "topological_sort", "find_cycles", "subgraph", "to_dot",
    "resolve", "ResolverResult", "TraceStep", "ConstraintCheck",
    "ApproximationValidityCheck",
    "ResolverError", "Underdetermined", "AmbiguousVariant",
    "InvalidVariantSelector",
    "MissingFamilySummary", "ScenarioReport", "ScenarioTargetReport",
    "Preset", "combine_presets",
    "EngineError", "HAS_NATIVE", "active_backend", "get_engine",
    "UnitError", "check_dimensional_consistency", "check_display_vs_sp_units", "infer_expr_units",
]
