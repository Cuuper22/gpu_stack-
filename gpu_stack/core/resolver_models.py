"""
The resolver's vocabulary: its error types, NumericValue float wrapper, and
result dataclasses (zero top-level SymPy import).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple, Union

from .equation import RelationRole
from .variable import Variable


class NumericValue(float):
    """Lightweight float64 result compatible with SymPy scalar inspection (`free_symbols`, `evalf`)."""

    free_symbols: FrozenSet[Any] = frozenset()
    is_Number: bool = True

    def evalf(self, n: int = 15) -> "NumericValue":
        return self


AssignmentKey = Union[Variable, Any, str]
AssignmentValue = Union[float, int, Any]


class ResolverError(RuntimeError):
    """Base error for the scenario resolver."""


class Underdetermined(ResolverError):
    """Raised when the scenario does not pin down enough values to proceed."""

    def __init__(
        self,
        message: str,
        missing: Optional[Set[str]] = None,
        unresolved_inputs: Optional[List["UnresolvedInput"]] = None,
    ):
        super().__init__(message)
        self.missing = set(missing or set())
        self.unresolved_inputs = list(unresolved_inputs or [])


class AmbiguousVariant(ResolverError):
    """Raised when multiple variant relations match without a selector."""


class InvalidVariantSelector(ResolverError):
    """Raised when a variant selector does not name a valid variant family."""


@dataclass
class TraceStep:
    variable: str
    equation: str
    role: RelationRole
    variant: Optional[str]
    value: Any
    selection_reason: Optional[str] = None
    fallback_from: Optional[str] = None
    system_peers: Optional[Tuple[str, ...]] = None


@dataclass
class ConstraintCheck:
    equation: str
    variable: str
    relation: Any
    evaluated: Any
    satisfied: Optional[bool]
    missing: Set[str] = field(default_factory=set)
    inputs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ApproximationValidityCheck:
    equation: str
    variable: str
    validity: Any
    evaluated: Any
    satisfied: Optional[bool]
    missing: Set[str] = field(default_factory=set)


@dataclass(frozen=True)
class UnresolvedInput:
    variable: str
    symbol: str
    units: str
    scope: str
    kind: str
    reason: str
    description: str
    variant_keys: Tuple[str, ...] = ()
    defining_equations: Tuple[str, ...] = ()
    direct_dependents: Tuple[str, ...] = ()
    dependents_count: int = 0
    family: str = ""
    boundary_category: str = ""
    primitive_boundary: bool = False
    not_selectable_alternatives: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ConstraintViolation:
    equation: str
    variable: str
    relation: Any
    evaluated: Any
    description: str
    missing: Set[str] = field(default_factory=set)
    inputs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ResolverResult:
    value: Any
    trace: List[TraceStep] = field(default_factory=list)
    values: Dict[str, Any] = field(default_factory=dict)
    missing: Set[str] = field(default_factory=set)
    constraints: List[ConstraintCheck] = field(default_factory=list)
    approximation_validity: List[ApproximationValidityCheck] = field(default_factory=list)
    unresolved_inputs: List[UnresolvedInput] = field(default_factory=list)
    violated_constraints: List[ConstraintViolation] = field(default_factory=list)
