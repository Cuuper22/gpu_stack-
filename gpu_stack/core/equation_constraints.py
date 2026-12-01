"""
Inequality: a relation that bounds a variable without defining it.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from .equation_base import Equation
from .equation_roles import resolve_relation_role, validate_inequality_role
from .equation_types import EquationKind, RelationRole
from .variable import Variable


def _rel_cls_for_op(op: str) -> Any:
    import sympy as sp
    return {
        "<": sp.StrictLessThan,
        "<=": sp.LessThan,
        ">": sp.StrictGreaterThan,
        ">=": sp.GreaterThan,
    }[op]


class Inequality(Equation):
    """``lhs <op> rhs`` where op is one of <, <=, >, >=."""

    kind = EquationKind.INEQUALITY
    default_role = RelationRole.CONSTRAINT
    _OPS = {"<", "<=", ">", ">="}

    def __init__(
        self,
        name: str,
        lhs: Any,
        rhs: Any,
        op: str,
        description: str,
        references: Any = None,
        check_units: bool = False,
        role: Optional[RelationRole] = None,
        variant: Optional[str] = None,
    ):
        if op not in self._OPS:
            raise ValueError(f"op must be one of {self._OPS}; got {op!r}")
        requested_role = resolve_relation_role(role, self.default_role)
        validate_inequality_role(name, requested_role, RelationRole.CONSTRAINT)
        self.op = op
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
    ) -> "Inequality":
        obj = super()._init_from_ir(eq_ir, var_by_id)
        assert isinstance(obj, Inequality)
        obj.op = str(eq_ir.get("op") or "<=")
        return obj

    def as_sympy(self) -> Any:
        return _rel_cls_for_op(self.op)(self.lhs, self.rhs, evaluate=False)

    def is_trivially_true(self) -> bool:
        import sympy as sp
        return _rel_cls_for_op(self.op)(self.lhs, self.rhs) is sp.S.true

    def is_trivially_false(self) -> bool:
        import sympy as sp
        return _rel_cls_for_op(self.op)(self.lhs, self.rhs) is sp.S.false


__all__ = ["Inequality"]
