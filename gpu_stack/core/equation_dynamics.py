"""
Relations defined by change or by repetition: DifferentialEquation & IterativeEquation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Union

from .equation_base import Equation, _UNSET
from .equation_types import EquationKind, RelationRole
from .symbolic import (
    ExprLike,
    registered_free_variable_names,
    small_nonnegative_int,
    to_expr,
)
from .variable import Variable


class DifferentialEquation(Equation):
    """``d^order(lhs) / d(indep_var)^order == rhs``."""

    kind = EquationKind.DIFFERENTIAL
    _indep_var_id: Optional[int]
    _indep_var_name: str

    def __init__(
        self,
        name: str,
        lhs: Any,
        rhs: Any,
        indep_var: Union[Variable, Any],
        order: int = 1,
        boundary: Optional[Dict[Any, Any]] = None,
        description: str = "",
        references: Any = None,
        check_units: bool = False,
        role: Optional[RelationRole] = None,
        variant: Optional[str] = None,
    ):
        self._indep_sym: Any = (
            indep_var.symbol if isinstance(indep_var, Variable) else indep_var
        )
        self.order = order
        self.boundary = boundary or {}
        super().__init__(
            name,
            lhs,
            rhs,
            description,
            references,
            check_units,
            role=role,
            variant=variant,
        )

    @classmethod
    def _init_from_ir(
        cls,
        eq_ir: Dict[str, Any],
        var_by_id: Sequence[Variable],
    ) -> "DifferentialEquation":
        obj = super()._init_from_ir(eq_ir, var_by_id)
        assert isinstance(obj, DifferentialEquation)
        meta = eq_ir.get("meta") or {}
        obj._indep_sym = _UNSET
        obj._indep_var_id = meta.get("indep_var_id")
        obj._indep_var_name = meta.get("indep_var", "t")
        obj.order = int(meta.get("order", 1))
        obj.boundary = dict(meta.get("boundary") or {})
        return obj

    @property
    def indep_sym(self) -> Any:
        if self._indep_sym is _UNSET:
            indep_id = getattr(self, "_indep_var_id", None)
            if indep_id is not None and self._var_by_id is not None:
                self._indep_sym = self._var_by_id[indep_id].symbol
            else:
                import sympy as sp
                self._indep_sym = sp.Symbol(getattr(self, "_indep_var_name", "t"))
        return self._indep_sym

    @indep_sym.setter
    def indep_sym(self, value: Any) -> None:
        self._indep_sym = value

    def _check_units(self) -> None:
        from .registry import Registry
        from .units import check_equation_units, infer_expr_units_with_coefficient

        lhs_v = self.lhs_variable()
        indep_v = Registry.lookup_by_symbol(self.indep_sym)
        if (
            lhs_v is None
            or lhs_v.sp_units is None
            or indep_v is None
            or indep_v.sp_units is None
        ):
            return
        unit_lookup = self._unit_lookup_for_exprs([self.lhs, self.rhs])
        lhs_units = (lhs_v.sp_units / indep_v.sp_units**self.order, 1.0)
        rhs_units = infer_expr_units_with_coefficient(self.rhs, unit_lookup, self.name)
        check_equation_units(lhs_units, rhs_units, self.name)

    def as_sympy(self) -> Any:
        import sympy as sp
        lhs_expr = self.lhs
        if isinstance(lhs_expr, sp.Symbol):
            f = sp.Function(str(lhs_expr))
            deriv = sp.Derivative(f(self.indep_sym), (self.indep_sym, self.order))
        else:
            deriv = sp.Derivative(lhs_expr, (self.indep_sym, self.order))
        return sp.Eq(deriv, self.rhs)

    def _dependency_exprs(self) -> List[object]:
        return [self.rhs, self.indep_sym]


class IterativeEquation(Equation):
    """Iterative map relation with local binder excluded from model dependencies."""

    kind = EquationKind.ITERATIVE
    _meta_iter: Dict[str, Any]

    def __init__(
        self,
        name: str,
        lhs: Any,
        map_expr: ExprLike,
        iteration_variable: Union[Variable, Any, str],
        initial: Optional[ExprLike] = None,
        n_iter: Optional[ExprLike] = None,
        convergence: Optional[Any] = None,
        description: str = "",
        references: Any = None,
        check_units: bool = False,
        role: Optional[RelationRole] = None,
        variant: Optional[str] = None,
    ):
        import sympy as sp
        self._map_expr_sym: Any = to_expr(map_expr)
        if isinstance(iteration_variable, Variable):
            self._iter_sym: Any = iteration_variable.symbol
        elif isinstance(iteration_variable, sp.Symbol):
            self._iter_sym = iteration_variable
        else:
            self._iter_sym = sp.Symbol(str(iteration_variable))
        self._initial_sym: Any = to_expr(initial) if initial is not None else None
        self._n_iter_sym: Any = to_expr(n_iter) if n_iter is not None else None
        self._convergence_sym: Any = convergence
        super().__init__(
            name,
            lhs,
            self._map_expr_sym,
            description,
            references,
            check_units,
            role=role,
            variant=variant,
        )

    @classmethod
    def _init_from_ir(
        cls,
        eq_ir: Dict[str, Any],
        var_by_id: Sequence[Variable],
    ) -> "IterativeEquation":
        obj = super()._init_from_ir(eq_ir, var_by_id)
        assert isinstance(obj, IterativeEquation)
        obj._meta_iter = eq_ir.get("meta") or {}
        obj._map_expr_sym = _UNSET
        obj._iter_sym = _UNSET
        obj._initial_sym = _UNSET
        obj._n_iter_sym = _UNSET
        obj._convergence_sym = _UNSET
        return obj

    def _materialize_iter_sympy(self) -> None:
        if self._iter_sym is not _UNSET:
            return
        import sympy as sp
        meta = getattr(self, "_meta_iter", {}) or {}
        locals_map = {v.symbol_name: v.symbol for v in (self._var_by_id or ())}
        iv_name = str(meta.get("iter_var") or "_X_iter").lstrip("_")
        dummy = sp.Dummy(iv_name)
        locals_map[str(meta.get("iter_var") or "_X_iter")] = dummy
        locals_map["Transpose"] = sp.Function("Transpose")
        self._iter_sym = dummy
        self._map_expr_sym = sp.sympify(meta.get("map_expr") or self._ir["rhs_str"], locals=locals_map) if self._ir else self.rhs
        init_s = meta.get("initial")
        self._initial_sym = sp.sympify(init_s, locals=locals_map) if init_s is not None else None
        ni_s = meta.get("n_iter")
        self._n_iter_sym = sp.sympify(ni_s, locals=locals_map) if ni_s is not None else None
        conv_s = meta.get("convergence")
        if conv_s is not None:
            locals_map["_r_ns_opt"] = sp.Dummy("r_ns_opt")
            self._convergence_sym = sp.sympify(conv_s, locals=locals_map)
        else:
            self._convergence_sym = None
        # Ensure self._rhs_sym uses the same dummy binder
        self._rhs_sym = self._map_expr_sym

    @property
    def map_expr(self) -> Any:
        self._materialize_iter_sympy()
        return self._map_expr_sym

    @property
    def iter_sym(self) -> Any:
        self._materialize_iter_sympy()
        return self._iter_sym

    @property
    def initial(self) -> Any:
        self._materialize_iter_sympy()
        return self._initial_sym

    @property
    def n_iter(self) -> Any:
        self._materialize_iter_sympy()
        return self._n_iter_sym

    @property
    def convergence(self) -> Any:
        self._materialize_iter_sympy()
        return self._convergence_sym

    def unfold(self, k: int) -> Any:
        if self.initial is None:
            raise ValueError("No initial value set for this IterativeEquation.")
        x = self.initial
        for _ in range(k):
            x = self.map_expr.subs(self.iter_sym, x)
        return x

    def as_sympy(self) -> Any:
        import sympy as sp
        return sp.Eq(self.lhs, self.value_expr({}), evaluate=False)

    def _dependency_exprs(self) -> List[object]:
        return self._iteration_exprs()

    def _value_dependency_exprs(self) -> List[object]:
        return self._iteration_exprs()

    def _iteration_exprs(self) -> List[object]:
        exprs: List[object] = [
            self.map_expr,
            self.initial,
            self.n_iter,
            self.convergence,
        ]
        return [expr for expr in exprs if expr is not None]

    def _bound_symbols(self) -> Set[Any]:
        return {self.iter_sym}

    def value_expr(self, subs: Optional[Mapping[Any, Any]] = None) -> Any:
        import sympy as sp
        bound_symbols = self._bound_symbols()
        subs_map = {
            sym: value
            for sym, value in dict(subs or {}).items()
            if sym not in bound_symbols
        }
        map_expr = self.map_expr.subs(subs_map)
        initial = (
            self.initial.subs(subs_map)
            if self.initial is not None
            else None
        )
        n_iter = (
            self.n_iter.subs(subs_map)
            if self.n_iter is not None
            else sp.oo
        )

        k = small_nonnegative_int(n_iter)
        if initial is not None and k is not None:
            unresolved = (
                registered_free_variable_names(map_expr, bound_symbols)
                | registered_free_variable_names(initial, bound_symbols)
            )
            if not unresolved:
                x = initial
                for _ in range(k):
                    x = map_expr.subs(self.iter_sym, x)
                return x

        args = [sp.Lambda(self.iter_sym, map_expr)]
        if initial is not None:
            args.append(initial)
        args.append(n_iter)
        return sp.Function("iterate")(*args)


__all__ = ["DifferentialEquation", "IterativeEquation"]
