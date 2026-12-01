"""Snapshot-and-restore helpers for tests that mutate the global Registry.

The Registry is process-wide state: variables, equations, systems, and a
symbol cache. A test that adds or edits entries would leak them into every
later test. These helpers copy that state before the test runs and put it
back afterward, so each test sees a clean registry.
"""

from __future__ import annotations

from contextlib import contextmanager

import pytest

from gpu_stack import Registry


@contextmanager
def snapshot_registry_state():
    variables = dict(Registry.variables)
    equations = dict(Registry.equations)
    systems = dict(Registry.systems)
    symbol_cache = dict(Registry._symbol_cache)
    ir_pristine = Registry._ir_pristine
    backrefs = {
        name: (list(v._defined_by), list(v._used_in))
        for name, v in variables.items()
    }

    try:
        yield
    finally:
        for name, (defined_by, used_in) in backrefs.items():
            v = variables[name]
            v._defined_by[:] = defined_by
            v._used_in[:] = used_in
        Registry.variables = variables
        Registry.equations = equations
        Registry.systems = systems
        Registry._symbol_cache = symbol_cache
        Registry._ir_pristine = ir_pristine


@pytest.fixture
def registry_snapshot():
    with snapshot_registry_state():
        yield


def failed_constraint(result, equation):
    """Return the named constraint check, asserting it failed with no missing inputs."""
    check = next(c for c in result.constraints if c.equation == equation)
    assert check.satisfied is False
    assert check.missing == set()
    return check
