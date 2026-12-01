"""
The base Equation class: an algebraic relation `lhs = rhs` over Variables.

Supports both zero-SymPy construction from compiled `graph_ir.json` records
(with lazy SymPy materialization via `symbolic_bridge`) and direct SymPy
construction in unit tests and interactive sessions.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Union

from .equation_metadata import normalize_references
from .equation_roles import (
    resolve_relation_role,
    validate_relation_variant,
    validate_value_lhs,
)
from .equation_types import EquationKind, RelationRole
from .registry import Registry
from .symbolic import (
    ExprLike,
    raw_dependency_symbols_for_exprs,
    registered_variables_in_exprs,
    to_expr,
)
from .variable import Reference, Variable

_UNSET = object()


class Equation:
    """An algebraic relation ``lhs = rhs`` over Variable symbols."""

    kind: EquationKind = EquationKind.ALGEBRAIC
    default_role: RelationRole = RelationRole.IDENTITY

    def __init__(
        self,
        name: str,
        lhs: ExprLike,
        rhs: ExprLike,
        description: str,
        references: Optional[List[Union[str, Reference]]] = None,
        check_units: bool = False,
        role: Optional[RelationRole] = None,
        variant: Optional[str] = None,
    ):
        self.name = name
        self._ir: Optional[Dict[str, Any]] = None
        self._var_by_id: Optional[Sequence[Variable]] = None
        self._lhs_sym: Any = to_expr(lhs)
        self._rhs_sym: Any = to_expr(rhs)
        self._latex_cached: Optional[str] = None
        self.description = description
        self.references: List[Reference] = self._normalize_refs(references)
        self.role: RelationRole = resolve_relation_role(role, self.default_role)
        validate_relation_variant(
            name,
            self.role,
            variant,
            RelationRole.VARIANT,
        )
        self.variant: Optional[str] = variant
        self._check_units_flag = bool(check_units)
        validate_value_lhs(
            name,
            self.role,
            self.lhs_variable(),
            RelationRole.CONSTRAINT,
        )
        if check_units:
            self._check_units()
        Registry.register_equation(self)
        try:
            self._wire()
        except Exception:
            if Registry.equations.get(self.name) is self:
                del Registry.equations[self.name]
            raise

    @classmethod
    def _init_from_ir(
        cls,
        eq_ir: Dict[str, Any],
        var_by_id: Sequence[Variable],
    ) -> "Equation":
        """Zero-SymPy constructor used by `Registry._load_from_ir()`."""
        obj = cls.__new__(cls)
        obj.name = eq_ir["name"]
        obj._ir = eq_ir
        obj._var_by_id = var_by_id
        obj._lhs_sym = _UNSET
        obj._rhs_sym = _UNSET
        obj._latex_cached = eq_ir.get("latex")
        obj.description = eq_ir.get("description", "")
        obj.references = [
            Reference(
                citation=r["citation"],
                kind=r.get("kind", "paper"),
                url=r.get("url"),
                year=r.get("year"),
                doi=r.get("doi"),
            )
            for r in eq_ir.get("references", [])
        ]
        obj.role = RelationRole[eq_ir["role"]]
        obj.variant = eq_ir.get("variant")
        obj._check_units_flag = bool(eq_ir.get("check_units", False))
        Registry.register_equation(obj)
        obj._wire_from_ir(eq_ir, var_by_id)
        return obj

    def _wire_from_ir(self, eq_ir: Dict[str, Any], var_by_id: Sequence[Variable]) -> None:
        lhs_id = eq_ir.get("lhs_var_id")
        if lhs_id is not None:
            var_by_id[lhs_id].defined_by(self)
        elif self.role == RelationRole.CONSTRAINT:
            for vid in eq_ir.get("lhs_var_ids", []):
                var_by_id[vid].defined_by(self)
        for vid in eq_ir.get("rhs_var_ids", []):
            var_by_id[vid].used_in(self)

    def _id_to_symbols(self) -> List[Any]:
        assert self._var_by_id is not None
        return [v.symbol for v in self._var_by_id]

    @property
    def lhs(self) -> Any:
        if self._lhs_sym is _UNSET:
            from .symbolic_bridge import expr_ir_to_sympy
            assert self._ir is not None
            self._lhs_sym = expr_ir_to_sympy(self._ir["lhs_expr"], self._id_to_symbols())
        return self._lhs_sym

    @lhs.setter
    def lhs(self, value: Any) -> None:
        self._lhs_sym = value

    @property
    def rhs(self) -> Any:
        if self._rhs_sym is _UNSET:
            from .symbolic_bridge import expr_ir_to_sympy
            assert self._ir is not None
            self._rhs_sym = expr_ir_to_sympy(self._ir["rhs_expr"], self._id_to_symbols())
        return self._rhs_sym

    @rhs.setter
    def rhs(self, value: Any) -> None:
        self._rhs_sym = value

    @staticmethod
    def _normalize_refs(
        refs: Optional[List[Union[str, Reference]]]
    ) -> List[Reference]:
        return normalize_references(refs)

    def _wire(self) -> None:
        lhs_var = self.lhs_variable()
        if lhs_var is not None:
            lhs_var.defined_by(self)
        elif self.role == RelationRole.CONSTRAINT:
            for v in self.variables_on_lhs():
                v.defined_by(self)
        for v in self.variables_on_rhs():
            v.used_in(self)

    def _check_units(self) -> None:
        from .units import check_equation_units, infer_expr_units_with_coefficient

        lhs_v = self.lhs_variable()
        if lhs_v is not None and lhs_v.sp_units is None:
            return

        unit_lookup = self._unit_lookup_for_exprs([self.lhs, self.rhs])
        lhs_units = (
            (lhs_v.sp_units, 1.0)
            if lhs_v is not None
            else infer_expr_units_with_coefficient(self.lhs, unit_lookup, self.name)
        )
        rhs_units = infer_expr_units_with_coefficient(self.rhs, unit_lookup, self.name)
        check_equation_units(lhs_units, rhs_units, self.name)

    # ----- introspection -----

    def _unit_lookup_for_exprs(self, exprs: List[object]) -> Dict[Any, Any]:
        import sympy as sp

        lookup: Dict[Any, Any] = {}
        bound_symbols = self._bound_symbols()
        for expr in exprs:
            for sym in getattr(sp.sympify(expr), "free_symbols", set()) - bound_symbols:
                v = Registry.lookup_by_symbol(sym)
                if v is not None and v.sp_units is not None:
                    lookup[sym] = v.sp_units
        return lookup

    def lhs_variable(self) -> Optional[Variable]:
        if self._ir is not None and self._var_by_id is not None:
            lid = self._ir.get("lhs_var_id")
            return self._var_by_id[lid] if lid is not None else None
        import sympy as sp
        if isinstance(self.lhs, sp.Symbol):
            return Registry.lookup_by_symbol(self.lhs)
        return None

    def variables_on_lhs(self) -> List[Variable]:
        if self._ir is not None and self._var_by_id is not None:
            return [self._var_by_id[i] for i in self._ir.get("lhs_var_ids", [])]
        return self._registered_variables_in_exprs([self.lhs])

    def variables_on_rhs(self) -> List[Variable]:
        if self._ir is not None and self._var_by_id is not None:
            return [self._var_by_id[i] for i in self._ir.get("rhs_var_ids", [])]
        return self._registered_variables_in_exprs(self._dependency_exprs())

    def variables_in_relation(self) -> List[Variable]:
        if self._ir is not None and self._var_by_id is not None:
            return [self._var_by_id[i] for i in self._ir.get("all_var_ids", [])]
        return self._registered_variables_in_exprs([self.lhs, *self._dependency_exprs()])

    def _registered_variables_in_exprs(self, exprs: List[object]) -> List[Variable]:
        return registered_variables_in_exprs(exprs, self._bound_symbols())

    def _dependency_exprs(self) -> List[object]:
        return [self.rhs]

    def _value_dependency_exprs(self) -> List[object]:
        return [self.rhs]

    def _raw_symbol_exprs(self) -> List[object]:
        exprs: List[object] = list(self._dependency_exprs())
        if self.role == RelationRole.CONSTRAINT or self.lhs_variable() is None:
            exprs.append(self.lhs)
        return exprs

    def _bound_symbols(self) -> Set[Any]:
        return set()

    def raw_dependency_symbols(self) -> Set[Any]:
        if self._ir is not None and self._ir.get("eval_mode") == "scalar":
            return set()
        return raw_dependency_symbols_for_exprs(
            self._raw_symbol_exprs(),
            self._bound_symbols(),
        )

    def free_symbols(self) -> Set[Any]:
        symbols = set(self.lhs.free_symbols)
        bound_symbols = self._bound_symbols()
        for expr in self._dependency_exprs():
            symbols |= set(getattr(expr, "free_symbols", set())) - bound_symbols
        return symbols

    # ----- manipulation -----

    def as_sympy(self) -> Any:
        import sympy as sp
        return sp.Eq(self.lhs, self.rhs, evaluate=False)

    def latex(self) -> str:
        if self._latex_cached is not None:
            return self._latex_cached
        import sympy as sp
        return sp.latex(self.as_sympy())

    def pretty(self) -> str:
        import sympy as sp
        return sp.pretty(self.as_sympy(), use_unicode=True)

    def solve_for(self, var: Union[Variable, Any]) -> Any:
        import sympy as sp
        sym = var.symbol if isinstance(var, Variable) else var
        return sp.solve(sp.Eq(self.lhs, self.rhs, evaluate=False), sym)

    def substitute(self, assignments: Dict[Union[Variable, Any], float]) -> Any:
        import sympy as sp
        subs = {
            (k.symbol if isinstance(k, Variable) else k): v
            for k, v in assignments.items()
        }
        return sp.Eq(self.lhs.subs(subs), self.rhs.subs(subs), evaluate=False)

    def value_expr(self, subs: Optional[Mapping[Any, Any]] = None) -> Any:
        if not subs:
            return self.rhs
        rhs = self.rhs
        free = getattr(rhs, "free_symbols", None)
        if free:
            local = {k: v for k, v in subs.items() if k in free}
            if not local:
                return rhs
            return rhs.xreplace(local)
        return rhs

    def evaluate_rhs(self, assignments: Dict[Union[Variable, Any], float]) -> Any:
        import sympy as sp
        subs = {
            (k.symbol if isinstance(k, Variable) else k): sp.sympify(v)
            for k, v in assignments.items()
        }
        return self.value_expr(subs).simplify()

    def __repr__(self) -> str:
        if self._ir is not None and self._lhs_sym is _UNSET:
            return f"<{type(self).__name__} {self.name}: {self._ir['lhs_str']} = {self._ir['rhs_str']}>"
        return f"<{type(self).__name__} {self.name}: {self.as_sympy()}>"


__all__ = ["Equation"]
