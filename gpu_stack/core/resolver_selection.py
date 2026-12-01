"""
Equation selection for the scenario resolver (supports `default_variant`, lazy SymPy).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

from .equation import Equation, RelationRole
from .registry import Registry
from .resolver_models import (
    AmbiguousVariant,
    AssignmentKey,
    AssignmentValue,
    InvalidVariantSelector,
    ResolverError,
)
from .variable import Variable


def _normalize_assignments(
    assignments: Mapping[AssignmentKey, AssignmentValue],
) -> Dict[str, Any]:
    """Convert {Variable|Symbol|name: number|expr} into {name: sp.Expr}."""
    import sympy as sp

    out: Dict[str, Any] = {}
    for k, v in assignments.items():
        if isinstance(k, Variable):
            name = k.name
        elif isinstance(k, sp.Symbol):
            var = Registry.lookup_by_symbol(k)
            if var is None:
                raise ResolverError(f"unknown symbol in assignments: {k}")
            name = var.name
        elif isinstance(k, str):
            if k not in Registry.variables:
                raise ResolverError(f"unknown variable name in assignments: {k!r}")
            name = k
        else:
            raise ResolverError(f"bad assignment key type: {type(k).__name__}")
        out[name] = sp.sympify(v)
    return out


def _variant_keys(var: Variable) -> List[str]:
    """Registered variant keys for a variable, sorted for stable diagnostics."""
    return sorted(
        key for key in {eq.variant for eq in var.variants()}
        if key is not None
    )


def _validate_variant_selectors(variants: Mapping[str, str]) -> None:
    """Fail fast on typoed or nonsensical variant selectors."""
    for name, key in variants.items():
        var = Registry.variables.get(name)
        if var is None:
            raise InvalidVariantSelector(
                f"unknown variant selector variable: {name!r}"
            )
        keys = _variant_keys(var)
        if not keys:
            raise InvalidVariantSelector(
                f"{name!r} has no VARIANT relations; cannot select {key!r}"
            )
        if key not in keys:
            raise InvalidVariantSelector(
                f"{name!r}: variant key {key!r} does not match any of {keys!r}"
            )


def _select_equation(
    var: Variable,
    variants: Mapping[str, str],
) -> Optional[Equation]:
    """Pick one defining relation for `var`, respecting `variants` and `var.default_variant`."""
    identities = [e for e in var.defining_equations if e.role == RelationRole.IDENTITY]
    if len(identities) == 1:
        return identities[0]
    if len(identities) > 1:
        raise AmbiguousVariant(
            f"{var.name} has {len(identities)} identity relations. "
            "Re-tag with VARIANT roles or narrow the resolver call."
        )

    variant_eqs = [e for e in var.defining_equations if e.role == RelationRole.VARIANT]
    if variant_eqs:
        key = variants.get(var.name, getattr(var, "default_variant", None))
        if key is None:
            keys = _variant_keys(var)
            raise AmbiguousVariant(
                f"{var.name} has variant relations {keys!r}. "
                f"Pass variants={{'{var.name}': <one-of>}} to select one."
            )
        matching = [e for e in variant_eqs if e.variant == key]
        if not matching:
            keys = _variant_keys(var)
            raise AmbiguousVariant(
                f"{var.name}: variant key {key!r} does not match any of {keys!r}."
            )
        if len(matching) > 1:
            raise AmbiguousVariant(
                f"{var.name}: variant key {key!r} matches {len(matching)} relations."
            )
        return matching[0]

    approximations = [e for e in var.defining_equations if e.role == RelationRole.APPROXIMATION]
    if len(approximations) == 1:
        return approximations[0]
    if len(approximations) > 1:
        raise AmbiguousVariant(
            f"{var.name} has {len(approximations)} approximation relations. "
            "Narrow the resolver call."
        )

    return None
