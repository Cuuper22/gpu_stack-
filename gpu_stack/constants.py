"""
constants.py
============

Universal physical constants (18 CODATA 2018 / exact 2019 SI values) backed by
`specs/constants.toml` -> `gpu_stack/data/graph_ir.json` with ZERO SymPy import.
"""

from __future__ import annotations

from typing import Any, Dict, List

from .core.registry import Registry

_CONSTANT_MAP: Dict[str, str] = {
    "SPEED_OF_LIGHT": "physics.speed_of_light",
    "ELEMENTARY_CHARGE": "physics.elementary_charge",
    "EPSILON_0": "physics.vacuum_permittivity",
    "MU_0": "physics.vacuum_permeability",
    "FINE_STRUCTURE": "physics.fine_structure",
    "CONDUCTANCE_QUANTUM": "physics.conductance_quantum",
    "MAGNETIC_FLUX_QUANTUM": "physics.magnetic_flux_quantum",
    "VON_KLITZING": "physics.von_klitzing",
    "BOLTZMANN": "physics.boltzmann",
    "AVOGADRO": "physics.avogadro",
    "GAS_CONSTANT": "physics.gas_constant",
    "STEFAN_BOLTZMANN": "physics.stefan_boltzmann",
    "PLANCK": "physics.planck",
    "HBAR": "physics.hbar",
    "ELECTRON_MASS": "physics.electron_mass",
    "STANDARD_GRAVITY": "physics.standard_gravity",
    "STANDARD_ATMOSPHERE": "physics.standard_atmosphere",
    "ICE_POINT": "physics.ice_point",
}


def _populate() -> None:
    Registry.ensure_loaded()
    for export_name, var_name in _CONSTANT_MAP.items():
        var_obj = Registry._variables.get(var_name)
        if var_obj is not None:
            globals()[export_name] = var_obj


_populate()


def __getattr__(name: str) -> Any:
    if name in _CONSTANT_MAP:
        _populate()
        if name in globals():
            return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = list(_CONSTANT_MAP.keys())
