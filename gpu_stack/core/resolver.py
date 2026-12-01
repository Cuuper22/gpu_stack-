"""
core/resolver.py
================

The scenario resolver: given a target variable and a set of input values,
compute the target by chaining equations through the dependency graph.

Fast path (ZERO SymPy imported):
  Numeric calls against the canonical IR graph dispatch directly through
  `gpu_stack.core.engine` (Rust `_gpu_stack_native` when available, else
  pure-Python `python_eval.py`).

Symbolic path (lazy SymPy):
  Partial-input symbolic expressions, symbolic assignments, custom test
  registries after `Registry.reset()`, or advanced flags (`solve_systems`,
  `fallback_on_violated_validity`, `explain_selection`) run transparently
  through the lazy SymPy backend.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple, Union

from .engine import EngineError, get_engine
from .equation_types import RelationRole
from .registry import Registry
from .resolver_diagnostics import (
    _boundary_family,  # noqa: F401  (re-exported for cli_root_debt)
    _constraint_evaluation_scope,
    _describe_constraint_violations,
    _describe_unresolved_inputs,
    _format_underdetermined_message,
)
from .resolver_evaluation import (
    _equation_value,
    _evaluate_approximation_validity,
    _evaluate_constraints,
    _evaluate_domain_constraints,
    _missing_from_expr,
)
from .resolver_graph import _resolution_cone, _value_dependencies, topo_order_restricted
from .resolver_models import (
    AmbiguousVariant,
    ApproximationValidityCheck,
    AssignmentKey,
    AssignmentValue,
    ConstraintCheck,
    ConstraintViolation,
    InvalidVariantSelector,
    NumericValue,
    ResolverError,
    ResolverResult,
    TraceStep,
    Underdetermined,
    UnresolvedInput,
)
from .resolver_selection import (
    _normalize_assignments,
    _select_equation,
    _validate_variant_selectors,
)
from .variable import Variable


def _try_extract_numeric_fast_inputs(
    target: Any,
    assignments: Optional[Mapping[AssignmentKey, AssignmentValue]],
) -> Optional[Tuple[str, Dict[str, float]]]:
    """Return `(target_name, numeric_assignments)` if the call needs zero SymPy, else None."""
    if isinstance(target, str):
        target_name = target
    elif isinstance(target, Variable):
        target_name = target.name
    else:
        return None

    num_assign: Dict[str, float] = {}
    if assignments:
        for k, v in assignments.items():
            if isinstance(k, str):
                kname = k
            elif isinstance(k, Variable):
                kname = k.name
            else:
                return None
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return None
            fv = float(v)
            if not math.isfinite(fv):
                return None
            num_assign[kname] = fv
    return target_name, num_assign


def _resolve_fast_numeric(
    target_name: str,
    numeric_assignments: Dict[str, float],
    variants_map: Dict[str, str],
    backend: str = "auto",
) -> Optional[ResolverResult]:
    """Attempt zero-SymPy numeric resolution via Rust/Python IR engine.

    Returns a complete `ResolverResult` when the target resolves numerically
    with zero missing inputs; returns `None` when the caller should fall back
    to the symbolic SymPy path (e.g., partial-input closed-form expression or
    non-scalar equation).
    """
    engine = get_engine(backend)
    try:
        raw = engine.resolve(target_name, numeric_assignments, variants_map, None)
    except EngineError as exc:
        if exc.kind == "unknown_variable":
            if target_name in Registry.variables:
                raise ResolverError(f"unknown variable name in assignments: {exc.message}") from exc
            raise ResolverError(exc.message) from exc
        if exc.kind == "unknown_preset":
            raise ResolverError(exc.message) from exc
        if exc.kind == "invalid_variant_selector":
            raise InvalidVariantSelector(exc.message) from exc
        if exc.kind == "ambiguous_variant":
            raise AmbiguousVariant(exc.message) from exc
        if exc.kind == "cycle_detected":
            raise ResolverError(exc.message) from exc
        return None

    if raw["value"] is None or raw["missing"]:
        # If target did not resolve numerically, check if it's a pure missing root input
        # (Underdetermined) vs a partial-input symbolic formula (fall back to SymPy).
        return None

    # Guard against NaN or JSON-null non-finite values (e.g. Rust f64::INFINITY -> null)
    val = float(raw["value"])
    if not math.isfinite(val):
        return None
    if any(st["value"] is None for st in raw["trace"]) or any(v is None for v in raw["values"].values()):
        return None

    trace = [
        TraceStep(
            variable=st["variable"],
            equation=st["equation"],
            role=RelationRole[st["role"]],
            variant=st.get("variant"),
            value=NumericValue(st["value"]),
        )
        for st in raw["trace"]
    ]
    values: Dict[str, Any] = {
        k: NumericValue(v) for k, v in raw["values"].items()
    }
    constraints: List[ConstraintCheck] = []
    for c in raw["constraints"]:
        eq_name = c["equation"]
        c_inputs: Dict[str, Any] = {}
        if eq_name.startswith("domain."):
            vname = c["variable"]
            if vname in values:
                c_inputs[vname] = values[vname]
        else:
            eq_obj = Registry.equations.get(eq_name)
            if eq_obj is not None:
                for rv in eq_obj.variables_in_relation():
                    if rv.name in values:
                        c_inputs[rv.name] = values[rv.name]
                    elif c["satisfied"] is False:
                        try:
                            rv_res = engine.resolve(rv.name, numeric_assignments, variants_map, None)
                            if rv_res["value"] is not None:
                                c_inputs[rv.name] = NumericValue(rv_res["value"])
                        except EngineError:
                            pass
            elif c["variable"] in values:
                c_inputs[c["variable"]] = values[c["variable"]]
        constraints.append(
            ConstraintCheck(
                equation=eq_name,
                variable=c["variable"],
                relation=eq_name,
                evaluated=c["satisfied"],
                satisfied=c["satisfied"],
                missing=set(c.get("missing") or ()),
                inputs=c_inputs,
            )
        )
    approx_validity: List[ApproximationValidityCheck] = [
        ApproximationValidityCheck(
            equation=a["equation"],
            variable=a["variable"],
            validity=a["equation"],
            evaluated=a["satisfied"],
            satisfied=a["satisfied"],
            missing=set(a.get("missing") or ()),
        )
        for a in raw["approximation_validity"]
    ]
    violated_constraints = _describe_constraint_violations(constraints)

    return ResolverResult(
        value=NumericValue(val),
        trace=trace,
        values=values,
        missing=set(),
        constraints=constraints,
        approximation_validity=approx_validity,
        unresolved_inputs=[],
        violated_constraints=violated_constraints,
    )


def resolve(
    target: Union[Variable, Any, str],
    assignments: Optional[Mapping[AssignmentKey, AssignmentValue]] = None,
    variants: Optional[Mapping[str, str]] = None,
    fallback_on_violated_validity: bool = False,
    solve_systems: bool = False,
    explain_selection: bool = False,
    *,
    backend: str = "auto",
) -> ResolverResult:
    """Evaluate `target` under a scenario (fast zero-SymPy numeric path + lazy SymPy fallback)."""
    Registry.ensure_loaded()
    variants_map = dict(variants or {})

    # Fast zero-SymPy path for numeric scenarios against the canonical IR graph
    if (
        Registry._ir_pristine
        and not fallback_on_violated_validity
        and not solve_systems
        and not explain_selection
    ):
        fast_in = _try_extract_numeric_fast_inputs(target, assignments)
        if fast_in is not None:
            tname, num_assign = fast_in
            fast_res = _resolve_fast_numeric(tname, num_assign, variants_map, backend=backend)
            if fast_res is not None:
                return fast_res

    # ---- Lazy SymPy symbolic / partial / mutated-registry / advanced path ----
    import sympy as sp

    if isinstance(target, str):
        target_var = Registry.variables.get(target)
        if target_var is None:
            raise ResolverError(f"unknown variable name: {target!r}")
    elif isinstance(target, sp.Symbol):
        target_var = Registry.lookup_by_symbol(target)
        if target_var is None:
            raise ResolverError(f"unknown symbol: {target}")
    elif isinstance(target, Variable):
        target_var = target
    else:
        raise ResolverError(f"bad target type: {type(target).__name__}")

    assignments_map = _normalize_assignments(assignments or {})
    _validate_variant_selectors(variants_map)

    values: Dict[str, Any] = dict(assignments_map)
    trace: List[TraceStep] = []
    missing: Set[str] = set()

    cone = sorted(
        _resolution_cone(target_var, set(values), variants_map),
        key=lambda v: v.name,
    )
    cone_order, cyclic_names = _topo_order_with_cycle_handling(
        cone, variants_map, set(values), allow_cycles=solve_systems
    )

    for v in cone_order:
        if v.name in values:
            continue
        from .variable import Constant
        if isinstance(v, Constant):
            values[v.name] = sp.Float(v.value)
            continue

        eq = _select_equation(v, variants_map)
        if eq is None:
            missing.add(v.name)
            continue

        if fallback_on_violated_validity:
            from .resolver_advanced import _check_validity_violated, try_fallback_for_step
            if _check_validity_violated(eq, values):
                fallback_step = try_fallback_for_step(
                    v, eq, variants_map, values, explain=explain_selection
                )
                if fallback_step is not None:
                    values[v.name] = fallback_step.value
                    trace.append(fallback_step)
                    continue

        rhs_value = _equation_value(eq, values)
        values[v.name] = rhs_value

        if explain_selection:
            from .resolver_advanced import _selection_reason_for_equation
            reason = _selection_reason_for_equation(eq, v)
            step = TraceStep(
                variable=v.name,
                equation=eq.name,
                role=eq.role,
                variant=eq.variant,
                value=rhs_value,
                selection_reason=reason,
            )
        else:
            step = TraceStep(
                variable=v.name,
                equation=eq.name,
                role=eq.role,
                variant=eq.variant,
                value=rhs_value,
            )
        trace.append(step)

    for name in cyclic_names:
        if name not in values:
            missing.add(name)

    if solve_systems and missing:
        cyclic_vars = [v for v in cone if v.name in cyclic_names]
        _attempt_system_solve(
            missing, values, trace, cyclic_vars, variants_map, explain_selection
        )

    if target_var.name not in values:
        unresolved_inputs = _describe_unresolved_inputs(missing)
        if explain_selection:
            unresolved_inputs = _enrich_unresolved_with_alternatives(
                unresolved_inputs, missing, values
            )
        raise Underdetermined(
            _format_underdetermined_message(
                target_var.name,
                unresolved_inputs,
                missing,
            ),
            missing=missing,
            unresolved_inputs=unresolved_inputs,
        )
    missing |= _missing_from_expr(values[target_var.name], values)

    constraint_scope = _constraint_evaluation_scope(cone, missing)
    constraints = _evaluate_constraints(constraint_scope, values, variants_map)
    constraints.extend(_evaluate_domain_constraints(constraint_scope, values))
    approximation_validity = _evaluate_approximation_validity(
        trace,
        values,
        variants_map,
    )
    unresolved_inputs = _describe_unresolved_inputs(missing)
    if explain_selection:
        unresolved_inputs = _enrich_unresolved_with_alternatives(
            unresolved_inputs, missing, values
        )
    violated_constraints = _describe_constraint_violations(constraints)

    return ResolverResult(
        value=values[target_var.name],
        trace=trace,
        values=values,
        missing=missing,
        constraints=constraints,
        approximation_validity=approximation_validity,
        unresolved_inputs=unresolved_inputs,
        violated_constraints=violated_constraints,
    )


def _topo_order_with_cycle_handling(
    cone: List[Variable],
    variants_map: Mapping[str, str],
    boundary_names: Set[str],
    allow_cycles: bool,
) -> Tuple[List[Variable], Set[str]]:
    if not allow_cycles:
        return (
            [v for v in topo_order_restricted(cone, variants_map, boundary_names)
             if v.name not in boundary_names],
            set(),
        )

    try:
        order = [
            v for v in topo_order_restricted(cone, variants_map, boundary_names)
            if v.name not in boundary_names
        ]
        return order, set()
    except ResolverError:
        pass

    cone_set = {v.name for v in cone}
    by_name = {v.name: v for v in cone}
    in_deg: Dict[str, int] = {}
    deps_map: Dict[str, List[str]] = {}
    rev_map: Dict[str, List[str]] = {}

    for v in cone:
        if v.name in boundary_names:
            deps_map[v.name] = []
            in_deg[v.name] = 0
            continue
        try:
            eq = _select_equation(v, variants_map)
        except ResolverError:
            eq = None
        if eq is None:
            deps_map[v.name] = []
            in_deg[v.name] = 0
            continue
        dep_names = [
            d.name for d in _value_dependencies(eq)
            if d.name in cone_set and d.name not in boundary_names
        ]
        deps_map[v.name] = dep_names
        in_deg[v.name] = len(dep_names)

    for v in cone:
        for dep_name in deps_map.get(v.name, []):
            rev_map.setdefault(dep_name, []).append(v.name)

    ready = [n for n in in_deg if in_deg[n] == 0]
    resolved_order = []
    while ready:
        name = ready.pop()
        resolved_order.append(by_name[name])
        for dep in rev_map.get(name, []):
            in_deg[dep] -= 1
            if in_deg[dep] == 0:
                ready.append(dep)

    cyclic_names = {
        n for n, deg in in_deg.items()
        if deg > 0 and n not in boundary_names
    }
    return resolved_order, cyclic_names


def _attempt_system_solve(
    missing: Set[str],
    values: Dict[str, Any],
    trace: List[TraceStep],
    cyclic_vars: List[Variable],
    variants_map: Mapping[str, str],
    explain: bool,
) -> None:
    if not cyclic_vars:
        return
    from .resolver_advanced import _find_small_cycles, resolve_small_system

    cycles = _find_small_cycles(cyclic_vars, values, variants_map)
    for group in cycles:
        if not all(v.name in missing for v in group):
            continue
        steps = resolve_small_system(group, values, variants_map, explain)
        if steps is None:
            continue
        for step in steps:
            values[step.variable] = step.value
            missing.discard(step.variable)
            trace.append(step)


def _enrich_unresolved_with_alternatives(
    unresolved_inputs: List[UnresolvedInput],
    missing: Set[str],
    values: Mapping[str, Any],
) -> List[UnresolvedInput]:
    from .resolver_advanced import _not_selectable_alternatives

    out = []
    for item in unresolved_inputs:
        var = Registry.variables.get(item.variable)
        if var is None:
            out.append(item)
            continue
        alternatives = _not_selectable_alternatives(var, None, values)
        out.append(UnresolvedInput(
            variable=item.variable,
            symbol=item.symbol,
            units=item.units,
            scope=item.scope,
            kind=item.kind,
            reason=item.reason,
            description=item.description,
            variant_keys=item.variant_keys,
            defining_equations=item.defining_equations,
            direct_dependents=item.direct_dependents,
            dependents_count=item.dependents_count,
            family=item.family,
            boundary_category=item.boundary_category,
            primitive_boundary=item.primitive_boundary,
            not_selectable_alternatives=alternatives,
        ))
    return out


__all__ = [
    "ResolverError",
    "Underdetermined",
    "AmbiguousVariant",
    "InvalidVariantSelector",
    "NumericValue",
    "TraceStep",
    "ConstraintCheck",
    "ApproximationValidityCheck",
    "UnresolvedInput",
    "ConstraintViolation",
    "ResolverResult",
    "resolve",
]
