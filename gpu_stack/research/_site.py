"""Minimal Site capacity model extracted for the isolated Heatwave closure.

This module intentionally uses only the Python standard library (zero SymPy,
zero ``gpu_stack.core``, zero ``temporal``/``multisite`` imports) so
``Cuuper22/heatwave`` can import ``gpu_stack.research.heatwave_sim`` in <35 ms
under ``pip install --no-deps -e``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import Optional, Union

Number = Union[int, float]


def _nonempty(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _integer(value: int, name: str, *, minimum: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _number(
    value: Number,
    name: str,
    *,
    minimum: float = 0.0,
    strict: bool = False,
) -> None:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    if not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite real number")
    if strict and not float(value) > minimum:
        raise ValueError(f"{name} must be > {minimum}")
    if not strict and float(value) < minimum:
        raise ValueError(f"{name} must be >= {minimum}")


@dataclass(frozen=True)
class Site:
    """Explicit compute, I/O, and facility capacities of one site."""

    site_id: str
    accelerator_type: str
    accelerator_count: int
    accelerator_flops_per_second: Number
    collective_bandwidth_bytes_per_second: Number
    state_transfer_bandwidth_bytes_per_second: Number
    checkpoint_bandwidth_bytes_per_second: Number
    base_power_w: Number
    accelerator_power_w: Number
    power_cap_w: Number
    cooling_capacity_w: Number
    grid_import_limit_w: Number

    def __post_init__(self) -> None:
        _nonempty(self.site_id, "site_id")
        _nonempty(self.accelerator_type, "accelerator_type")
        _integer(self.accelerator_count, "accelerator_count", minimum=1)
        for name in (
            "accelerator_flops_per_second",
            "collective_bandwidth_bytes_per_second",
            "state_transfer_bandwidth_bytes_per_second",
            "checkpoint_bandwidth_bytes_per_second",
            "accelerator_power_w",
        ):
            _number(getattr(self, name), name, strict=True)
        for name in (
            "base_power_w",
            "power_cap_w",
            "cooling_capacity_w",
            "grid_import_limit_w",
        ):
            _number(getattr(self, name), name)
        self.validate_power_cap(self.power_cap_w)

    def validate_power_cap(self, power_cap_w: Number) -> None:
        _number(power_cap_w, "power_cap_w")
        if float(power_cap_w) < float(self.base_power_w):
            raise ValueError(
                f"site {self.site_id!r} power cap must cover base_power_w"
            )
        hard_limit = min(
            float(self.cooling_capacity_w),
            float(self.grid_import_limit_w),
        )
        if float(power_cap_w) > hard_limit:
            raise ValueError(
                f"site {self.site_id!r} power cap exceeds cooling/grid limit"
            )

    def effective_accelerators(self, power_cap_w: Optional[Number] = None) -> int:
        cap = self.power_cap_w if power_cap_w is None else power_cap_w
        self.validate_power_cap(cap)
        headroom = max(0.0, float(cap) - float(self.base_power_w))
        power_limited = int(
            math.floor(headroom / float(self.accelerator_power_w) + 1e-12)
        )
        return min(self.accelerator_count, power_limited)

    def to_dict(self) -> dict[str, object]:
        return {
            "site_id": self.site_id,
            "accelerator_type": self.accelerator_type,
            "accelerator_count": self.accelerator_count,
            "accelerator_flops_per_second": self.accelerator_flops_per_second,
            "collective_bandwidth_bytes_per_second": (
                self.collective_bandwidth_bytes_per_second
            ),
            "state_transfer_bandwidth_bytes_per_second": (
                self.state_transfer_bandwidth_bytes_per_second
            ),
            "checkpoint_bandwidth_bytes_per_second": (
                self.checkpoint_bandwidth_bytes_per_second
            ),
            "base_power_w": self.base_power_w,
            "accelerator_power_w": self.accelerator_power_w,
            "power_cap_w": self.power_cap_w,
            "cooling_capacity_w": self.cooling_capacity_w,
            "grid_import_limit_w": self.grid_import_limit_w,
        }


__all__ = ["Number", "Site"]
