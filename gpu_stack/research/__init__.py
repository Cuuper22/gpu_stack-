"""Isolated Heatwave research closure for GPUSTACK (PEP 562 lazy exports).

Importing ``gpu_stack.research`` or ``gpu_stack.research.heatwave_sim`` loads
only the requested submodule — zero SymPy, zero ``gpu_stack.core``, and zero
legacy E001/E002 observatory modules.
"""

from __future__ import annotations

_SUBMODULES = {
    "heatwave_sim",
    "heatwave_thermal",
    "heatwave_events",
    "heatwave_packing",
    "heatwave_outage",
    "heatwave_cost",
}

__all__ = ["Site", *sorted(_SUBMODULES)]


def __getattr__(name: str) -> object:
    if name == "Site":
        from ._site import Site

        globals()["Site"] = Site
        return Site
    if name in _SUBMODULES:
        from importlib import import_module

        mod = import_module(f".{name}", package=__name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
