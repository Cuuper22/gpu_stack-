"""
StochasticRelation: a relation whose left-hand side is a random variable.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from .equation_base import Equation, _UNSET
from .equation_types import EquationKind, RelationRole
from .symbolic import ExprLike, to_expr
from .variable import Variable


class StochasticRelation(Equation):
    """``lhs`` is drawn from a named distribution rather than computed."""

    kind = EquationKind.STOCHASTIC
    _raw_params: Dict[str, str]

    def __init__(
        self,
        name: str,
        lhs: Any,
        distribution: str,
        parameters: Dict[str, ExprLike],
        mean: Optional[ExprLike] = None,
        variance: Optional[ExprLike] = None,
        description: str = "",
        references: Any = None,
        role: Optional[RelationRole] = None,
        variant: Optional[str] = None,
    ):
        import sympy as sp
        self.distribution = distribution
        self._parameters_sym: Any = {k: to_expr(v) for k, v in parameters.items()}
        self._mean_sym: Any = to_expr(mean) if mean is not None else None
        self._variance_sym: Any = to_expr(variance) if variance is not None else None
        rhs = sp.Function(distribution)(*self._parameters_sym.values())
        super().__init__(
            name,
            lhs,
            rhs,
            description,
            references,
            role=role,
            variant=variant,
        )

    @classmethod
    def _init_from_ir(
        cls,
        eq_ir: Dict[str, Any],
        var_by_id: Sequence[Variable],
    ) -> "StochasticRelation":
        obj = super()._init_from_ir(eq_ir, var_by_id)
        assert isinstance(obj, StochasticRelation)
        meta = eq_ir.get("meta") or {}
        obj.distribution = str(meta.get("distribution") or "Unknown")
        obj._raw_params = dict(meta.get("parameters") or {})
        obj._parameters_sym = _UNSET
        obj._mean_sym = _UNSET
        obj._variance_sym = _UNSET
        return obj

    @property
    def parameters(self) -> Dict[str, Any]:
        if self._parameters_sym is _UNSET:
            import sympy as sp
            locals_map = {v.symbol_name: v.symbol for v in (self._var_by_id or ())}
            self._parameters_sym = {
                k: sp.sympify(v, locals=locals_map)
                for k, v in getattr(self, "_raw_params", {}).items()
            }
        return self._parameters_sym

    @property
    def mean_expr(self) -> Any:
        if self._mean_sym is _UNSET:
            assert self._ir is not None
            me = self._ir.get("mean_expr")
            if me is None:
                self._mean_sym = None
            else:
                from .symbolic_bridge import expr_ir_to_sympy
                self._mean_sym = expr_ir_to_sympy(me, self._id_to_symbols())
        return self._mean_sym

    @property
    def variance_expr(self) -> Any:
        if self._variance_sym is _UNSET:
            assert self._ir is not None
            ve = self._ir.get("variance_expr")
            if ve is None:
                self._variance_sym = None
            else:
                from .symbolic_bridge import expr_ir_to_sympy
                self._variance_sym = expr_ir_to_sympy(ve, self._id_to_symbols())
        return self._variance_sym

    def _dependency_exprs(self) -> List[object]:
        exprs: List[object] = [self.rhs]
        exprs.extend(self.parameters.values())
        exprs.append(self.mean_expr)
        exprs.append(self.variance_expr)
        return [expr for expr in exprs if expr is not None]

    def _value_dependency_exprs(self) -> List[object]:
        exprs: List[object] = [self.rhs]
        exprs.extend(self.parameters.values())
        return [expr for expr in exprs if expr is not None]


__all__ = ["StochasticRelation"]
