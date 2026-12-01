"""
scopes
======

IR-driven scope package for the 17 domains of the GPU training stack.

All domain variables, equations, metadata, and references are authored in
`specs/domains/<scope>.toml` and compiled into `gpu_stack/data/graph_ir.json`.
This facade replaces the 135 legacy Python boilerplate files while preserving
dynamic `gpu_stack.scopes.<scope>` / `gpu_stack.<scope>` module access,
`SCOPE_MODULES`, `SCOPE_DESCRIPTIONS`, and `loaded_scopes()` with ZERO SymPy
import overhead.
"""

from __future__ import annotations

import sys
import types
from typing import Any, Dict, List

SCOPE_MODULES: List[str] = [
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
]

SCOPE_DESCRIPTIONS: Dict[str, str] = {
    "physical":         "lithography resolution (k1 * wavelength / NA), process pitch, self-heating, transport, transistor, interconnect, CMOS logic",
    "memory_cell":      "SRAM 6T, DRAM 1T1C, flip-flop [circuit_reference]",
    "memory_subsystem": "register file, SMEM, TMEM, L1, L2, stacked-die/channelized HBM",
    "precision":        "FP formats, microscaling (MXFP4/NVFP4), stochastic rounding, active precision & throughput bridges",
    "parallelism":      "DP, TP, PP, EP, CP, FSDP memory, pipeline bubbles",
    "architecture":     "transformer block, attention variants, MoE, KV cache, 6*P*T",
    "arithmetic":       "ALU, FMA, Tensor Core MMA, peak SM FLOPs",
    "optimizer":        "AdamW, Muon, Lion, SGD, optimizer state memory",
    "gpu":              "SM count, die peak, package power, NVLink per GPU",
    "interconnect":     "NVLink, IB, Spectrum-X, alpha-beta cost model",
    "kernel":           "arithmetic intensity, roofline, matmul + attention kernels",
    "collective":       "AllReduce, AllGather, ReduceScatter, All-to-all, async-TP",
    "training":         "T_step = T_compute + T_ec + T_mb + T_bub, MFU, tokens/s",
    "cluster":          "node NIC topology -> rack -> cluster -> hyperscaler aggregation",
    "thermal":          "junction-to-ambient resistance, coolant flow, PUE",
    "economics":        "GPU amortization, $/kWh, $/token, run cost",
    "power_forecast":   "quantile power planning, stranded power, lumped RC thermal, early checkpoints, time-shifted $/token and CO2/token",
}

_SYS_ALIAS: Dict[str, str] = {
    "collective": "sys_col",
    "interconnect": "sys_link",
    "parallelism": "sys_par",
    "kernel": "sys_kernel",
    "cluster": "sys_cluster",
    "economics": "sys_econ",
    "power_forecast": "sys_power_forecast",
}


def _build_scope_module(scope_name: str) -> types.ModuleType:
    """Create a lightweight virtual module exposing one scope's System, Variables, and Equations."""
    from gpu_stack.core.registry import Registry

    Registry.ensure_loaded()
    fullname = f"{__name__}.{scope_name}"
    mod = types.ModuleType(fullname)
    mod.__doc__ = SCOPE_DESCRIPTIONS.get(scope_name, "")
    mod.__package__ = __name__

    sys_obj = Registry.systems.get(scope_name)
    vars_list = list(sys_obj.variables) if sys_obj is not None else Registry.by_scope(scope_name)
    eqs_list = list(sys_obj.equations) if sys_obj is not None else []

    setattr(mod, "SCOPE", scope_name)
    setattr(mod, "SYSTEM", sys_obj)
    setattr(mod, "system", sys_obj)
    setattr(mod, "tier", sys_obj.tier if sys_obj is not None else "core")
    setattr(mod, "VARIABLES", tuple(vars_list))
    setattr(mod, "EQUATIONS", tuple(eqs_list))
    setattr(mod, f"sys_{scope_name}", sys_obj)
    if scope_name in _SYS_ALIAS:
        setattr(mod, _SYS_ALIAS[scope_name], sys_obj)

    # Expose variables by sanitized short suffix and canonical symbol name
    for v in vars_list:
        setattr(mod, v.symbol_name, v)
        short = v.name.split(".", 1)[-1].replace(".", "_")
        if short.isidentifier() and not hasattr(mod, short):
            setattr(mod, short, v)

    sys.modules[fullname] = mod
    globals()[scope_name] = mod
    return mod


def register_scope_modules() -> List[str]:
    """Ensure all 17 IR-backed scope virtual modules are mounted in `sys.modules`."""
    from gpu_stack.core.registry import Registry

    Registry.ensure_loaded()
    for name in SCOPE_MODULES:
        _build_scope_module(name)
    return list(SCOPE_MODULES)


def loaded_scopes() -> List[str]:
    """Return the list of scope module names available from the compiled IR."""
    return register_scope_modules()


register_scope_modules()


def __getattr__(name: str) -> Any:
    if name in SCOPE_MODULES:
        return _build_scope_module(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(SCOPE_MODULES) | set(__all__))


__all__ = [
    "SCOPE_MODULES",
    "SCOPE_DESCRIPTIONS",
    "loaded_scopes",
    "register_scope_modules",
    *SCOPE_MODULES,
]
