"""
Relations that hold only sometimes: approximations and piecewise equations.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from .equation_base import Equation, _UNSET
from .equation_relations import domain_validity_for_exprs as _domain_validity_for_exprs
from .equation_structural import valid_all
from .equation_types import EquationKind, RelationRole
from .symbolic import ExprLike, to_expr
from .variable import Variable


class Approximation(Equation):
    """``lhs ~= rhs``, trustworthy only while ``validity`` holds."""

    kind = EquationKind.APPROXIMATION
    default_role = RelationRole.APPROXIMATION

    def __init__(
        self,
        name: str,
        lhs: Any,
        rhs: Any,
        validity: Any,
        description: str,
        references: Any = None,
        check_units: bool = False,
        role: Optional[RelationRole] = None,
        variant: Optional[str] = None,
    ):
        self._validity_sym: Any = self._normalize_validity(name, rhs, validity)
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
    ) -> "Approximation":
        obj = super()._init_from_ir(eq_ir, var_by_id)
        assert isinstance(obj, Approximation)
        obj._validity_sym = _UNSET
        return obj

    @property
    def validity(self) -> Any:
        if self._validity_sym is _UNSET:
            assert self._ir is not None
            vcond = self._ir.get("validity_cond")
            if vcond is None:
                import sympy as sp
                self._validity_sym = sp.S.true
            else:
                from .symbolic_bridge import cond_ir_to_sympy
                self._validity_sym = cond_ir_to_sympy(vcond, self._id_to_symbols())
        return self._validity_sym

    @validity.setter
    def validity(self, value: Any) -> None:
        self._validity_sym = value
        from .registry import Registry
        Registry._ir_pristine = False

    def as_sympy(self) -> Any:
        import sympy as sp
        return sp.Eq(self.lhs, self.rhs, evaluate=False)

    @staticmethod
    def _normalize_validity(name: str, rhs: ExprLike, validity: Any) -> Any:
        import sympy as sp
        validity = sp.sympify(validity)
        if validity is sp.S.false:
            raise ValueError(f"{name}: Approximation validity collapsed to False.")
        if validity is sp.S.true:
            recovered = _domain_validity_for_exprs([to_expr(rhs)])
            return valid_all(*recovered)
        return validity

    def _dependency_exprs(self) -> List[object]:
        return [self.rhs, self.validity]

    def __repr__(self) -> str:
        if self._ir is not None and self._lhs_sym is _UNSET:
            return f"<Approximation {self.name}: {self._ir['lhs_str']} ≈ {self._ir['rhs_str']}>"
        return (
            f"<Approximation {self.name}: "
            f"{self.lhs} ≈ {self.rhs} when {self.validity}>"
        )


class PiecewiseEquation(Equation):
    """``lhs == Piecewise((expr1, cond1), ..., (default_expr, True))``."""

    kind = EquationKind.PIECEWISE

    def __init__(
        self,
        name: str,
        lhs: Any,
        pieces: List[Tuple[ExprLike, Any]],
        description: str,
        references: Any = None,
        check_units: bool = False,
        role: Optional[RelationRole] = None,
        variant: Optional[str] = None,
    ):
        import sympy as sp
        self._pieces_sym: Any = [(to_expr(e), c) for e, c in pieces]
        rhs = sp.Piecewise(*self._pieces_sym, evaluate=False)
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
    ) -> "PiecewiseEquation":
        obj = super()._init_from_ir(eq_ir, var_by_id)
        assert isinstance(obj, PiecewiseEquation)
        obj._pieces_sym = _UNSET
        return obj

    @property
    def pieces(self) -> List[Tuple[Any, Any]]:
        if self._pieces_sym is _UNSET:
            from .symbolic_bridge import cond_ir_to_sympy, expr_ir_to_sympy
            assert self._ir is not None
            syms = self._id_to_symbols()
            self._pieces_sym = [
                (expr_ir_to_sympy(be, syms), cond_ir_to_sympy(bc, syms))
                for be, bc in self._ir["rhs_expr"]["branches"]
            ]
        return self._pieces_sym

    @pieces.setter
    def pieces(self, value: List[Tuple[Any, Any]]) -> None:
        self._pieces_sym = value

    def _dependency_exprs(self) -> List[object]:
        exprs: List[object] = [self.rhs]
        for expr, condition in self.pieces:
            exprs.append(expr)
            exprs.append(condition)
        return exprs


__all__ = ["Approximation", "PiecewiseEquation"]
