"""
core/variable.py
================

A Variable is one named quantity in the model: a clock frequency, a die
area, a token count. It carries human-readable metadata (units, description,
scope, domain bounds, default_variant) and back-references that wire it into
the dependency graph.

When loaded from `gpu_stack/data/graph_ir.json`, SymPy `Symbol` and `sp_units`
objects are materialized strictly lazily on first access so cold load and
numeric resolution import zero SymPy.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Set, Tuple, TYPE_CHECKING

from .registry import Registry

if TYPE_CHECKING:
    from .equation import Equation

_UNSET = object()


class VariableKind(Enum):
    ROOT_INPUT    = auto()  # Must be supplied externally; no value-defining relation.
    DERIVED       = auto()  # Has one or more value-defining relations.
    MEASURED      = auto()  # Has an empirical value (e.g., a benchmark number).
    DEFINITIONAL  = auto()  # A name for a concept, not a quantity (e.g. "vocab").


class Extensivity(Enum):
    NONE      = auto()  # dimensionless count / ratio / fraction
    INTENSIVE = auto()  # does not scale with system size (temperature, voltage)
    EXTENSIVE = auto()  # scales with system size (power, mass, compute)


@dataclass(frozen=True)
class Reference:
    """Structured bibliographic reference."""
    citation: str
    kind: str = "paper"    # "paper" | "textbook" | "blog" | "datasheet" | "memo"
    url: Optional[str] = None
    year: Optional[int] = None
    doi: Optional[str] = None


class Variable:
    """One named quantity in the model."""

    def __init__(
        self,
        name: str,
        symbol: str,
        units: str,
        description: str,
        scope: str = "unknown",
        positive: Optional[bool] = None,
        real: Optional[bool] = True,
        integer: Optional[bool] = None,
        negative: bool = False,
        nonnegative: bool = False,
        nonpositive: bool = False,
        noninteger: bool = False,
        binary: bool = False,
        signed: bool = False,
        value_range: Optional[Tuple[float, float]] = None,
        kind: VariableKind = VariableKind.DERIVED,
        extensivity: Extensivity = Extensivity.NONE,
        shape: Optional[Tuple[int, ...]] = None,
        sp_units: Optional[Any] = None,
        references: Optional[List[Reference]] = None,
        default_variant: Optional[str] = None,
        *,
        _lazy_symbol: bool = False,
        _sp_units_str: Optional[str] = None,
    ):
        self.name = name
        if binary:
            if noninteger:
                raise ValueError(f"{name}: binary variables must be integer.")
            integer = True
            nonnegative = True
            if value_range is None:
                value_range = (0.0, 1.0)

        sign_constraints = [
            positive is True,
            negative,
            nonnegative,
            nonpositive,
        ]
        if sum(1 for flag in sign_constraints if flag) > 1:
            raise ValueError(
                f"{name}: choose only one sign constraint among positive, "
                "negative, nonnegative, and nonpositive."
            )
        if integer is True and noninteger:
            raise ValueError(f"{name}: integer and noninteger cannot both be true.")

        assumptions: Dict[str, Any] = {}
        if real is not None:
            assumptions["real"] = real
        if positive is True:
            assumptions["positive"] = True
        elif negative:
            assumptions["negative"] = True
        elif nonnegative:
            assumptions["nonnegative"] = True
        elif nonpositive:
            assumptions["nonpositive"] = True

        if integer is True:
            assumptions["integer"] = True
        elif noninteger:
            assumptions["integer"] = False

        self.symbol_name: str = str(symbol)
        self.assumptions: Dict[str, Any] = dict(assumptions)
        self._symbol: Optional[Any] = None
        if not _lazy_symbol:
            import sympy as sp
            self._symbol = sp.Symbol(self.symbol_name, **assumptions)

        self.signed = bool(signed or positive is False)
        self.binary = binary
        self.units = units
        self.description = description
        self.scope = scope
        self.value_range = value_range
        self.kind = kind
        self.extensivity = extensivity
        self.shape = shape
        self._sp_units_str: Optional[str] = _sp_units_str
        self._sp_units: Any = _UNSET if (_lazy_symbol and sp_units is None and _sp_units_str is not None) else sp_units
        self.default_variant: Optional[str] = default_variant
        self.references: List[Reference] = list(references) if references else []
        self._defined_by: List["Equation"] = []
        self._used_in: List["Equation"] = []
        Registry.register_variable(self)

    @property
    def symbol(self) -> Any:
        if self._symbol is None:
            import sympy as sp
            sym = sp.Symbol(self.symbol_name, **self.assumptions)
            object.__setattr__(self, "_symbol", sym)
            if Registry._variables.get(self.name) is self:
                Registry._symbol_cache[id(sym)] = self
        return self._symbol

    @symbol.setter
    def symbol(self, value: Any) -> None:
        object.__setattr__(self, "_symbol", value)
        if value is not None and Registry._variables.get(self.name) is self:
            Registry._symbol_cache[id(value)] = self

    @property
    def sp_units(self) -> Any:
        if self._sp_units is _UNSET:
            from .units import parse_sp_units
            parsed = parse_sp_units(self._sp_units_str)
            object.__setattr__(self, "_sp_units", parsed)
        return self._sp_units

    @sp_units.setter
    def sp_units(self, value: Any) -> None:
        object.__setattr__(self, "_sp_units", value)

    @property
    def has_sp_units(self) -> bool:
        if self._sp_units is _UNSET:
            return self._sp_units_str is not None
        return self._sp_units is not None

    # ----- wiring -----

    def defined_by(self, eq: "Equation") -> None:
        if eq not in self._defined_by:
            self._defined_by.append(eq)

    def used_in(self, eq: "Equation") -> None:
        if eq not in self._used_in:
            self._used_in.append(eq)

    @property
    def defining_equations(self) -> List["Equation"]:
        return list(self._defined_by)

    @property
    def appearances(self) -> List["Equation"]:
        return list(self._used_in)

    @property
    def is_root_input(self) -> bool:
        from .equation_types import RelationRole
        return not any(e.role is not RelationRole.CONSTRAINT for e in self._defined_by)

    # ----- role-filtered defining-equation access -----

    def identities(self) -> List["Equation"]:
        from .equation_types import RelationRole
        return [e for e in self._defined_by if e.role == RelationRole.IDENTITY]

    def constraints(self) -> List["Equation"]:
        from .equation_types import RelationRole
        return [e for e in self._defined_by if e.role == RelationRole.CONSTRAINT]

    def approximations(self) -> List["Equation"]:
        from .equation_types import RelationRole
        return [e for e in self._defined_by if e.role == RelationRole.APPROXIMATION]

    def variants(self, key: Optional[str] = None) -> List["Equation"]:
        from .equation_types import RelationRole
        vs = [e for e in self._defined_by if e.role == RelationRole.VARIANT]
        if key is not None:
            vs = [e for e in vs if e.variant == key]
        return vs

    def has_multiple_definitions(self) -> bool:
        return len(self._defined_by) > 1

    # ----- dependency traversal -----

    def direct_dependencies(
        self,
        include_constraints: bool = False,
    ) -> Set["Variable"]:
        from .equation_types import RelationRole
        deps: Set[Variable] = set()
        for eq in self._defined_by:
            if not include_constraints and eq.role == RelationRole.CONSTRAINT:
                continue
            if include_constraints and eq.role == RelationRole.CONSTRAINT:
                related = eq.variables_in_relation()
            else:
                related = eq.variables_on_rhs()
            for v in related:
                if v is not self:
                    deps.add(v)
        return deps

    def dependencies(
        self,
        _seen: Optional[Set["Variable"]] = None,
        include_constraints: bool = False,
    ) -> Set["Variable"]:
        if _seen is None:
            _seen = set()
        if self in _seen:
            return set()
        _seen.add(self)
        out: Set[Variable] = set()
        for v in self.direct_dependencies(include_constraints=include_constraints):
            if v in _seen:
                continue
            out.add(v)
            out |= v.dependencies(_seen, include_constraints=include_constraints)
        return out

    def direct_dependents(
        self,
        include_constraints: bool = False,
    ) -> Set["Variable"]:
        from .equation_types import RelationRole
        deps: Set[Variable] = set()
        for eq in self._used_in:
            if not include_constraints and eq.role == RelationRole.CONSTRAINT:
                continue
            if include_constraints and eq.role == RelationRole.CONSTRAINT:
                for lhs in eq.variables_on_lhs():
                    if lhs is not self:
                        deps.add(lhs)
                continue
            defined = eq.lhs_variable()
            if defined is not None and defined is not self:
                deps.add(defined)
        return deps

    def dependents(
        self,
        _seen: Optional[Set["Variable"]] = None,
        include_constraints: bool = False,
    ) -> Set["Variable"]:
        if _seen is None:
            _seen = set()
        if self in _seen:
            return set()
        _seen.add(self)
        out: Set[Variable] = set()
        for v in self.direct_dependents(include_constraints=include_constraints):
            if v in _seen:
                continue
            out.add(v)
            out |= v.dependents(_seen, include_constraints=include_constraints)
        return out

    # ----- validation -----

    def in_range(self, value: float) -> bool:
        if self.value_range is None:
            return True
        lo, hi = self.value_range
        return lo <= value <= hi

    # ----- pretty -----

    def __repr__(self) -> str:
        return f"<Var {self.name} [{self.symbol_name}] ({self.units})>"

    def __str__(self) -> str:
        return self.name

    def __hash__(self) -> int:
        return hash(self.name)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Variable) and other.name == self.name


class Constant(Variable):
    """A universal physics constant (immutable value & source, cannot be defined by equations)."""

    value: float
    source: str

    def __init__(
        self,
        name: str,
        symbol: str,
        units: str,
        description: str,
        value: float,
        source: str = "",
        sp_units: Optional[Any] = None,
        *,
        _lazy_symbol: bool = False,
        _sp_units_str: Optional[str] = None,
    ):
        super().__init__(
            name=name, symbol=symbol, units=units, description=description,
            scope="physics",
            positive=True,
            kind=VariableKind.DEFINITIONAL,
            extensivity=Extensivity.NONE,
            sp_units=sp_units,
            _lazy_symbol=_lazy_symbol,
            _sp_units_str=_sp_units_str,
        )
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "_locked", True)

    def defined_by(self, eq: "Equation") -> None:
        raise TypeError(
            f"{self.name} is a universal physics constant and cannot be "
            "redefined by an equation."
        )

    def __setattr__(self, key: str, val: Any) -> None:
        if getattr(self, "_locked", False) and key in ("value", "source"):
            raise AttributeError(f"Constant {self.name} is immutable")
        object.__setattr__(self, key, val)

    def as_sympy_float(self) -> Any:
        import sympy as sp
        return sp.Float(self.value)

    def __repr__(self) -> str:
        return f"<Const {self.name} = {self.value} {self.units}>"


__all__ = [
    "Variable",
    "Constant",
    "VariableKind",
    "Extensivity",
    "Reference",
]
