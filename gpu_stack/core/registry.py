"""
core/registry.py
================

The global phone book of the model: every Variable, Constant, Equation, and
System registers itself here, keyed by name.

Populated directly from `gpu_stack/data/graph_ir.json` in ~15 ms with ZERO
`sympy` import via `Registry.ensure_loaded()`. Also supports manual registration
after `Registry.reset()` for isolated unit tests.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .variable import Variable
    from .equation import Equation
    from .system import System


class _RegistryMeta(type):
    if TYPE_CHECKING:
        _variables: Dict[str, "Variable"]
        _equations: Dict[str, "Equation"]
        _systems: Dict[str, "System"]
        _symbol_cache: Dict[int, "Variable"]
        _initialized: bool
        _loading: bool
        _explicitly_reset: bool
        _ir_pristine: bool

        def ensure_loaded(cls) -> None: ...

    @property
    def variables(cls) -> Dict[str, "Variable"]:
        cls.ensure_loaded()
        return cls._variables

    @variables.setter
    def variables(cls, value: Dict[str, "Variable"]) -> None:
        cls._variables = value
        cls._symbol_cache = {
            id(v._symbol): v for v in value.values() if getattr(v, "_symbol", None) is not None
        }
        cls._symbol_name_cache = {v.symbol_name: v for v in value.values()}
        if not cls._loading:
            cls._initialized = True
            cls._ir_pristine = False

    @property
    def equations(cls) -> Dict[str, "Equation"]:
        cls.ensure_loaded()
        return cls._equations

    @equations.setter
    def equations(cls, value: Dict[str, "Equation"]) -> None:
        cls._equations = value
        if not cls._loading:
            cls._initialized = True
            cls._ir_pristine = False

    @property
    def systems(cls) -> Dict[str, "System"]:
        cls.ensure_loaded()
        return cls._systems

    @systems.setter
    def systems(cls, value: Dict[str, "System"]) -> None:
        cls._systems = value
        if not cls._loading:
            cls._initialized = True


class Registry(metaclass=_RegistryMeta):
    _variables: Dict[str, "Variable"] = {}
    _equations: Dict[str, "Equation"] = {}
    _systems: Dict[str, "System"] = {}

    # ----- O(1) symbol -> variable lookup cache -----
    _symbol_cache: Dict[int, "Variable"] = {}  # id(symbol) -> Variable
    _symbol_name_cache: Dict[str, "Variable"] = {}

    # ----- Dual-hook lazy initialization state -----
    _initialized: bool = False
    _loading: bool = False
    _explicitly_reset: bool = False
    _ir_pristine: bool = False

    @classmethod
    def ensure_loaded(cls) -> None:
        if cls._initialized or cls._loading or cls._explicitly_reset:
            return
        cls._load_from_ir()

    @classmethod
    def _load_from_ir(cls) -> None:
        """Populate Registry directly from compiled `gpu_stack/data/graph_ir.json` (zero SymPy!)."""
        from .equation_approximations import Approximation, PiecewiseEquation
        from .equation_base import Equation, _UNSET as _EQ_UNSET
        from .equation_constraints import Inequality
        from .equation_dynamics import DifferentialEquation, IterativeEquation
        from .equation_stochastic import StochasticRelation
        from .equation_types import RelationRole
        from .python_eval import load_raw_graph_ir
        from .system import System
        from .variable import (
            Constant,
            Extensivity,
            Reference,
            Variable,
            VariableKind,
            _UNSET as _VAR_UNSET,
        )

        prev_loading = cls._loading
        cls._loading = True
        cls._explicitly_reset = False
        try:
            cls._clear()
            raw = load_raw_graph_ir()

            var_by_id: List[Variable] = []
            vars_dict = cls._variables
            sym_name_cache = cls._symbol_name_cache
            kind_enum = VariableKind
            ext_none = Extensivity.NONE
            ref_cls = Reference
            var_new = Variable.__new__
            const_new = Constant.__new__
            obj_setattr = object.__setattr__

            ref_cache: Dict[tuple, Reference] = {}

            def _intern_refs(refs_raw: Any) -> List[Reference]:
                if not refs_raw:
                    return []
                out_refs: List[Reference] = []
                for r in refs_raw:
                    key = (
                        r["citation"],
                        r.get("kind", "paper"),
                        r.get("url"),
                        r.get("year"),
                        r.get("doi"),
                    )
                    cached = ref_cache.get(key)
                    if cached is None:
                        cached = ref_cls(*key)
                        ref_cache[key] = cached
                    out_refs.append(cached)
                return out_refs

            for v_ir in raw["variables"]:
                refs = _intern_refs(v_ir.get("references"))
                is_const = bool(v_ir.get("is_constant"))
                v_name = v_ir["name"]
                v_sym = v_ir["symbol"]
                sp_u_str = v_ir.get("sp_units")
                if is_const:
                    v_obj: Variable = const_new(Constant)
                    assump: Dict[str, Any] = {"real": True, "positive": True}
                    v_kind = kind_enum.DEFINITIONAL
                    v_scope = "physics"
                    vr = None
                    binary = False
                else:
                    v_obj = var_new(Variable)
                    assump = {"real": True}
                    if v_ir.get("positive"):
                        assump["positive"] = True
                    elif v_ir.get("negative"):
                        assump["negative"] = True
                    elif v_ir.get("nonnegative"):
                        assump["nonnegative"] = True
                    elif v_ir.get("nonpositive"):
                        assump["nonpositive"] = True
                    if v_ir.get("integer"):
                        assump["integer"] = True
                    elif v_ir.get("noninteger"):
                        assump["integer"] = False
                    v_kind = kind_enum[v_ir["kind"]]
                    v_scope = v_ir["scope"]
                    vr_raw = v_ir.get("value_range")
                    vr = (float(vr_raw[0]), float(vr_raw[1])) if vr_raw is not None else None
                    binary = bool(v_ir.get("binary"))

                d = v_obj.__dict__
                d["name"] = v_name
                d["symbol_name"] = v_sym
                d["assumptions"] = assump
                d["_symbol"] = None
                d["signed"] = not (
                    is_const
                    or v_ir.get("positive")
                    or v_ir.get("negative")
                    or v_ir.get("nonnegative")
                    or v_ir.get("nonpositive")
                )
                d["binary"] = binary
                d["units"] = v_ir["units"]
                d["description"] = v_ir["description"]
                d["scope"] = v_scope
                d["value_range"] = vr
                d["kind"] = v_kind
                d["extensivity"] = ext_none
                d["shape"] = None
                d["_sp_units_str"] = sp_u_str
                d["_sp_units"] = _VAR_UNSET if sp_u_str is not None else None
                d["default_variant"] = v_ir.get("default_variant")
                d["references"] = refs
                d["_defined_by"] = []
                d["_used_in"] = []
                if is_const:
                    obj_setattr(v_obj, "value", float(v_ir["constant_value"]))
                    obj_setattr(v_obj, "source", str(v_ir.get("constant_source") or ""))
                    obj_setattr(v_obj, "_locked", True)

                vars_dict[v_name] = v_obj
                sym_name_cache[v_sym] = v_obj
                var_by_id.append(v_obj)

            kind_cls: Dict[str, type[Equation]] = {
                "algebraic": Equation,
                "inequality": Inequality,
                "approximation": Approximation,
                "piecewise": PiecewiseEquation,
                "differential": DifferentialEquation,
                "iterative": IterativeEquation,
                "stochastic": StochasticRelation,
            }
            eqs_dict = cls._equations
            role_enum = RelationRole
            eq_by_id: List[Equation] = []
            for e_ir in raw["equations"]:
                eq_kind = e_ir["kind"]
                eq_cls = kind_cls.get(eq_kind, Equation)
                eq_obj: Equation = object.__new__(eq_cls)
                ed = eq_obj.__dict__
                e_name = e_ir["name"]
                e_role = role_enum[e_ir["role"]]
                ed["name"] = e_name
                ed["_ir"] = e_ir
                ed["_var_by_id"] = var_by_id
                ed["_lhs_sym"] = _EQ_UNSET
                ed["_rhs_sym"] = _EQ_UNSET
                ed["_latex_cached"] = e_ir.get("latex")
                ed["description"] = e_ir.get("description", "")
                ed["references"] = _intern_refs(e_ir.get("references"))
                ed["role"] = e_role
                ed["variant"] = e_ir.get("variant")
                ed["_check_units_flag"] = bool(e_ir.get("check_units", False))

                if eq_kind == "inequality":
                    ed["op"] = str(e_ir.get("op") or "<=")
                elif eq_kind == "approximation":
                    ed["_validity_sym"] = _EQ_UNSET
                elif eq_kind == "piecewise":
                    ed["_pieces_sym"] = _EQ_UNSET
                elif eq_kind == "differential":
                    meta = e_ir.get("meta") or {}
                    ed["_indep_sym"] = _EQ_UNSET
                    ed["_indep_var_id"] = meta.get("indep_var_id")
                    ed["_indep_var_name"] = meta.get("indep_var", "t")
                    ed["order"] = int(meta.get("order", 1))
                    ed["boundary"] = dict(meta.get("boundary") or {})
                elif eq_kind == "iterative":
                    ed["_meta_iter"] = e_ir.get("meta") or {}
                    ed["_map_expr_sym"] = _EQ_UNSET
                    ed["_iter_sym"] = _EQ_UNSET
                    ed["_initial_sym"] = _EQ_UNSET
                    ed["_n_iter_sym"] = _EQ_UNSET
                    ed["_convergence_sym"] = _EQ_UNSET
                elif eq_kind == "stochastic":
                    meta = e_ir.get("meta") or {}
                    ed["distribution"] = str(meta.get("distribution") or "Unknown")
                    ed["_raw_params"] = dict(meta.get("parameters") or {})
                    ed["_parameters_sym"] = _EQ_UNSET
                    ed["_mean_sym"] = _EQ_UNSET
                    ed["_variance_sym"] = _EQ_UNSET

                eqs_dict[e_name] = eq_obj
                lhs_id = e_ir.get("lhs_var_id")
                if lhs_id is not None:
                    var_by_id[lhs_id]._defined_by.append(eq_obj)
                elif e_role == role_enum.CONSTRAINT:
                    for vid in e_ir.get("lhs_var_ids", []):
                        var_by_id[vid]._defined_by.append(eq_obj)
                for vid in e_ir.get("rhs_var_ids", []):
                    var_by_id[vid]._used_in.append(eq_obj)
                eq_by_id.append(eq_obj)

            for s_ir in raw["systems"]:
                sys_obj = System(
                    name=s_ir["name"],
                    scope=s_ir["scope"],
                    description=s_ir.get("description", ""),
                    tier=s_ir.get("tier", "core"),
                )
                sys_obj.variables = [var_by_id[i] for i in s_ir["var_ids"]]
                sys_obj.equations = [eq_by_id[i] for i in s_ir["eq_ids"]]

            cls._initialized = True
            cls._ir_pristine = True
        finally:
            cls._loading = prev_loading

    @classmethod
    def _clear(cls) -> None:
        for v in cls._variables.values():
            v._defined_by.clear()
            v._used_in.clear()
        cls._variables.clear()
        cls._equations.clear()
        cls._systems.clear()
        cls._symbol_cache.clear()
        cls._symbol_name_cache.clear()
        cls._ir_pristine = False

    @classmethod
    def register_variable(cls, var: "Variable") -> None:
        if not cls._loading and not cls._initialized and not cls._explicitly_reset:
            cls.ensure_loaded()
        existing = cls._variables.get(var.name)
        if existing is not None and existing is not var:
            raise ValueError(
                f"Variable name collision: {var.name!r} already registered."
            )
        cls._variables[var.name] = var
        cls._symbol_name_cache[var.symbol_name] = var
        if getattr(var, "_symbol", None) is not None:
            cls._symbol_cache[id(var._symbol)] = var
        if not cls._loading:
            cls._ir_pristine = False

    @classmethod
    def register_equation(cls, eq: "Equation") -> None:
        if not cls._loading and not cls._initialized and not cls._explicitly_reset:
            cls.ensure_loaded()
        existing = cls._equations.get(eq.name)
        if existing is not None and existing is not eq:
            raise ValueError(
                f"Equation name collision: {eq.name!r} already registered."
            )
        cls._equations[eq.name] = eq
        if not cls._loading:
            cls._ir_pristine = False

    @classmethod
    def register_system(cls, sys: "System") -> None:
        if not cls._loading and not cls._initialized and not cls._explicitly_reset:
            cls.ensure_loaded()
        existing = cls._systems.get(sys.name)
        if existing is not None and existing is not sys:
            raise ValueError(
                f"System name collision: {sys.name!r} already registered."
            )
        cls._systems[sys.name] = sys

    @classmethod
    def lookup_by_symbol(cls, sym: Any) -> Optional["Variable"]:
        """Map a SymPy symbol back to its registered Variable, or None."""
        cls.ensure_loaded()
        v = cls._symbol_cache.get(id(sym))
        if v is not None:
            return v
        # Fast O(1) lookup by symbol name string (handles lazy symbols without scanning)
        sym_name = getattr(sym, "name", None)
        if isinstance(sym_name, str):
            cand = cls._symbol_name_cache.get(sym_name)
            if cand is not None and cand.symbol == sym:
                cls._symbol_cache[id(sym)] = cand
                return cand
        for var in cls._variables.values():
            if var.symbol == sym:
                cls._symbol_cache[id(sym)] = var
                return var
        return None

    @classmethod
    def reset(cls) -> None:
        """Clear everything, including per-Variable back-references."""
        cls._clear()
        cls._initialized = False
        cls._explicitly_reset = True

    # ----- query helpers -----

    @classmethod
    def by_scope(cls, scope: str) -> List["Variable"]:
        cls.ensure_loaded()
        return [v for v in cls._variables.values() if v.scope == scope]

    @classmethod
    def by_name_prefix(cls, prefix: str) -> List["Variable"]:
        cls.ensure_loaded()
        return [v for v in cls._variables.values() if v.name.startswith(prefix)]

    @classmethod
    def roots(cls) -> List["Variable"]:
        cls.ensure_loaded()
        from .variable import Constant
        return [
            v for v in cls._variables.values()
            if v.is_root_input and not isinstance(v, Constant)
        ]

    @classmethod
    def leaves(cls) -> List["Variable"]:
        cls.ensure_loaded()
        return [v for v in cls._variables.values() if not v.appearances]

    @classmethod
    def stats(cls) -> Dict[str, int]:
        cls.ensure_loaded()
        from .variable import Constant
        return {
            "variables": len(cls._variables),
            "constants": sum(1 for v in cls._variables.values() if isinstance(v, Constant)),
            "equations": len(cls._equations),
            "systems": len(cls._systems),
            "root_inputs": len(cls.roots()),
            "leaves": len(cls.leaves()),
        }

    # ----- metadata introspection -----

    @classmethod
    def by_kind(cls, kind: Any) -> List["Variable"]:
        return [v for v in cls.variables.values() if v.kind == kind]

    @classmethod
    def by_extensivity(cls, extensivity: Any) -> List["Variable"]:
        return [v for v in cls.variables.values() if v.extensivity == extensivity]

    @classmethod
    def auto_classify_kinds(cls) -> int:
        from .variable import Constant, VariableKind
        changed = 0
        for v in cls.variables.values():
            if isinstance(v, Constant):
                continue
            if v.is_root_input:
                target = VariableKind.ROOT_INPUT
            elif v.kind == VariableKind.ROOT_INPUT:
                target = VariableKind.DERIVED
            else:
                target = v.kind
            if v.kind != target:
                v.kind = target
                changed += 1
        return changed

    @classmethod
    def coverage(cls) -> Dict[str, int]:
        from .variable import Constant
        non_constant = [v for v in cls.variables.values() if not isinstance(v, Constant)]
        with_sp_units = sum(1 for v in non_constant if v.has_sp_units)
        with_refs = sum(1 for v in non_constant if v.references)
        eqs_with_refs = sum(1 for e in cls.equations.values() if e.references)
        eqs_with_unit_check = sum(
            1 for e in cls.equations.values()
            if getattr(e, "_check_units_flag", False)
        )
        return {
            "non_constant_variables": len(non_constant),
            "with_sp_units": with_sp_units,
            "with_references": with_refs,
            "equations": len(cls.equations),
            "equations_with_references": eqs_with_refs,
            "equations_with_unit_check": eqs_with_unit_check,
        }


__all__ = ["Registry"]
