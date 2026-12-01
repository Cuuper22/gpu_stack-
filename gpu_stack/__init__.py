"""
gpu_stack
=========

A dependency graph of the GPU training stack connecting physical transport
and transistors up through kernels, collectives, clusters, thermal plants,
and economics.

Uses PEP 562 lazy attribute loading (``__getattr__``) paired with IR-backed
``Registry.ensure_loaded()`` so lightweight consumers such as
``gpu_stack.research.heatwave_sim`` import in milliseconds with zero SymPy
and zero graph-loading overhead, and full graph loading completes in <50 ms
with zero SymPy.
"""

from __future__ import annotations

import sys

__version__ = "0.27.0"

_CORE_EXPORTS = (
    "AmbiguousVariant",
    "ApproximationValidityCheck",
    "Constant",
    "ConstraintCheck",
    "Equation",
    "Inequality",
    "InvalidVariantSelector",
    "RelationRole",
    "Registry",
    "ResolverError",
    "ResolverResult",
    "System",
    "TraceStep",
    "Underdetermined",
    "Variable",
    "eq",
    "find_cycles",
    "resolve",
    "subgraph",
    "to_dot",
    "topological_sort",
    "var",
)

_SCOPE_NAMES = (
    "physical",
    "memory_cell",
    "memory_subsystem",
    "precision",
    "parallelism",
    "architecture",
    "arithmetic",
    "optimizer",
    "gpu",
    "interconnect",
    "kernel",
    "collective",
    "training",
    "cluster",
    "thermal",
    "economics",
    "power_forecast",
)


def _ensure_graph_loaded() -> None:
    from importlib import import_module

    core_mod = import_module(".core", package=__name__)
    core_mod.Registry.ensure_loaded()


def bootstrap(*, _reuse_constants: bool = False) -> dict[str, int]:
    """
    Rebuild the global Registry from `gpu_stack/data/graph_ir.json` and return its stats.

    Safe to call from fresh state or after ``Registry.reset()`` — zero SymPy imported.
    """
    from importlib import import_module

    core_mod = import_module(".core", package=__name__)
    registry = core_mod.Registry
    registry._load_from_ir()

    constants_mod = import_module(".constants", package=__name__)
    constants_mod._populate()

    scopes_mod = import_module(".scopes", package=__name__)
    loaded_list = scopes_mod.register_scope_modules()
    for scope_name in loaded_list:
        globals()[scope_name] = sys.modules[f"{__name__}.scopes.{scope_name}"]

    globals()["core"] = core_mod
    globals()["constants"] = constants_mod
    globals()["scopes"] = scopes_mod
    globals()["SCOPE_MODULES"] = scopes_mod.SCOPE_MODULES
    globals()["SCOPE_DESCRIPTIONS"] = scopes_mod.SCOPE_DESCRIPTIONS
    globals()["LOADED_SCOPE_MODULES"] = loaded_list
    globals()["loaded_scopes"] = scopes_mod.loaded_scopes
    for export_name in _CORE_EXPORTS:
        globals()[export_name] = getattr(core_mod, export_name)

    return registry.stats()


def __getattr__(name: str) -> object:
    if (
        name
        in (
            "core",
            "constants",
            "scopes",
            "SCOPE_MODULES",
            "SCOPE_DESCRIPTIONS",
            "LOADED_SCOPE_MODULES",
            "loaded_scopes",
        )
        or name in _CORE_EXPORTS
        or name in _SCOPE_NAMES
    ):
        from importlib import import_module

        _ensure_graph_loaded()
        if name in globals():
            return globals()[name]
        core_mod = import_module(".core", package=__name__)
        if name == "core":
            return core_mod
        if name in _CORE_EXPORTS:
            return getattr(core_mod, name)
        if name == "constants":
            mod = import_module(".constants", package=__name__)
            mod._populate()
            return mod
        scopes_mod = import_module(".scopes", package=__name__)
        if name == "scopes":
            return scopes_mod
        if name in ("SCOPE_MODULES", "SCOPE_DESCRIPTIONS", "loaded_scopes"):
            return getattr(scopes_mod, name)
        if name == "LOADED_SCOPE_MODULES":
            return scopes_mod.register_scope_modules()
        if name in _SCOPE_NAMES:
            return getattr(scopes_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "__version__",
    "core",
    "constants",
    "scopes",
    *_CORE_EXPORTS,
    "bootstrap",
    "SCOPE_MODULES",
    "SCOPE_DESCRIPTIONS",
    "LOADED_SCOPE_MODULES",
    "loaded_scopes",
    *_SCOPE_NAMES,
]
