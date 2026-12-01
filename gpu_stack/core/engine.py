"""Runtime backend dispatcher: auto-selects Rust `_gpu_stack_native` when available,
falling back seamlessly to zero-`rustc`, zero-SymPy `python_eval.py`.

Set `GPU_STACK_BACKEND=rust` or `GPU_STACK_BACKEND=python` (or pass `backend=`)
to select a backend explicitly for benchmarking or parity testing.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .python_eval import EngineError, PythonEngine, load_raw_graph_ir_text

try:
    import _gpu_stack_native as _native_mod  # type: ignore[import-not-found]
    HAS_NATIVE = True
except ImportError:
    _native_mod = None
    HAS_NATIVE = False


class _RustEngineAdapter:
    """Thin Python wrapper around `_gpu_stack_native.NativeEngine`."""

    backend_name = "rust"

    def __init__(self, graph_ir_json: Optional[str] = None) -> None:
        if not HAS_NATIVE or _native_mod is None:
            raise RuntimeError("_gpu_stack_native is not installed")
        self._inner = _native_mod.NativeEngine(graph_ir_json)

    @staticmethod
    def _raise_native_error(exc: ValueError) -> None:
        msg = str(exc)
        try:
            payload = json.loads(msg)
            if isinstance(payload, dict) and "kind" in payload:
                kind = payload["kind"]
                message = payload.get("message")
                if not message:
                    if kind == "unknown_variable":
                        message = f"unknown variable name: {payload.get('name')!r}"
                    elif kind == "unknown_preset":
                        message = f"unknown preset name: {payload.get('name')!r}"
                    else:
                        message = msg
                raise EngineError(
                    kind,
                    message,
                    variable=payload.get("variable") or payload.get("name"),
                    missing=payload.get("missing"),
                ) from exc
        except json.JSONDecodeError:
            pass
        raise EngineError("native_error", msg) from exc

    def resolve(
        self,
        target: str,
        overrides: Optional[Mapping[str, float]] = None,
        variants: Optional[Mapping[str, str]] = None,
        preset_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        try:
            raw = self._inner.resolve(
                target,
                json.dumps(dict(overrides or {})),
                json.dumps(dict(variants or {})),
                preset_id,
            )
        except ValueError as exc:
            self._raise_native_error(exc)
        return json.loads(raw)

    def resolve_batch(
        self,
        target: str,
        base_overrides: Mapping[str, float],
        variants: Mapping[str, str],
        var_names: Sequence[str],
        sample_columns: Sequence[Sequence[float]],
    ) -> List[float]:
        return list(
            self._inner.resolve_batch(
                target,
                json.dumps(dict(base_overrides)),
                json.dumps(dict(variants)),
                list(var_names),
                [list(col) for col in sample_columns],
            )
        )

    def monte_carlo(
        self,
        target: str,
        overrides: Mapping[str, float],
        variants: Mapping[str, str],
        uncertain: Sequence[Mapping[str, Any]],
        n_samples: int = 1000,
        seed: int = 0,
    ) -> Dict[str, Any]:
        raw = self._inner.monte_carlo(
            target,
            json.dumps(dict(overrides)),
            json.dumps(dict(variants)),
            json.dumps(list(uncertain)),
            int(n_samples),
            int(seed),
        )
        return json.loads(raw)

    def sobol(
        self,
        target: str,
        overrides: Mapping[str, float],
        variants: Mapping[str, str],
        params: Sequence[Mapping[str, Any]],
        n_samples: int = 1024,
        seed: int = 0,
        use_log_output: bool = True,
    ) -> Dict[str, Any]:
        raw = self._inner.sobol(
            target,
            json.dumps(dict(overrides)),
            json.dumps(dict(variants)),
            json.dumps(list(params)),
            int(n_samples),
            int(seed),
            bool(use_log_output),
        )
        return json.loads(raw)

    def audit(self) -> Dict[str, Any]:
        return json.loads(self._inner.audit())

    def root_debt(self, limit: Optional[int] = None, scope: Optional[str] = None) -> List[Dict[str, Any]]:
        return json.loads(self._inner.root_debt(limit, scope))

    def export_graph_json(self) -> str:
        return self._inner.export_graph_json()

    def catalog_json(self) -> str:
        return self._inner.catalog_json()

    def evaluate_calculator(self, inputs: Mapping[str, Any]) -> Dict[str, Any]:
        return json.loads(self._inner.evaluate_calculator(json.dumps(dict(inputs))))

    def check_published_runs(self) -> Dict[str, Any]:
        return json.loads(self._inner.check_published_runs())

    def causal_cone(
        self,
        target: str,
        overrides: Optional[Mapping[str, float]] = None,
        variants: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, Any]:
        return json.loads(
            self._inner.causal_cone(
                target,
                json.dumps(dict(overrides or {})),
                json.dumps(dict(variants or {})),
            )
        )

    def sweep_1d(
        self,
        target: str,
        sweep_var: str,
        min_val: float,
        max_val: float,
        steps: int = 50,
        overrides: Optional[Mapping[str, float]] = None,
        variants: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, Any]:
        return json.loads(
            self._inner.sweep_1d(
                target,
                sweep_var,
                float(min_val),
                float(max_val),
                int(steps),
                json.dumps(dict(overrides or {})),
                json.dumps(dict(variants or {})),
            )
        )


class _PythonEngineAdapter(PythonEngine):
    backend_name = "python"

    def export_graph_json(self) -> str:
        return load_raw_graph_ir_text()


_CACHED_RUST: Optional[_RustEngineAdapter] = None
_CACHED_PYTHON: Optional[_PythonEngineAdapter] = None


def get_engine(backend: str = "auto") -> Any:
    """Return the active engine instance (`'auto'`, `'rust'`, or `'python'`)."""
    global _CACHED_RUST, _CACHED_PYTHON

    selected = backend
    if selected == "auto":
        env = os.environ.get("GPU_STACK_BACKEND", "auto").strip().lower()
        if env in ("rust", "python"):
            selected = env
        else:
            selected = "rust" if HAS_NATIVE else "python"

    if selected == "rust":
        if not HAS_NATIVE:
            raise RuntimeError("Rust backend requested, but _gpu_stack_native is not installed")
        if _CACHED_RUST is None:
            _CACHED_RUST = _RustEngineAdapter()
        return _CACHED_RUST
    if selected == "python":
        if _CACHED_PYTHON is None:
            _CACHED_PYTHON = _PythonEngineAdapter()
        return _CACHED_PYTHON
    raise ValueError(f"unknown backend {backend!r}; expected 'auto', 'rust', or 'python'")


def active_backend() -> str:
    return get_engine("auto").backend_name


__all__ = [
    "EngineError",
    "HAS_NATIVE",
    "PythonEngine",
    "active_backend",
    "get_engine",
]
