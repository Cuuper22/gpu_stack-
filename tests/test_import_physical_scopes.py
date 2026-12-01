"""Imports every IR-driven scope module in a clean subprocess with zero SymPy."""

import json
import subprocess
import sys
from pathlib import Path

from gpu_stack.scopes import SCOPE_MODULES

REPO_ROOT = Path(__file__).resolve().parents[1]
SCOPES_PACKAGE = "gpu_stack.scopes"


def test_physical_scopes_import_in_clean_process():
    modules = [f"{SCOPES_PACKAGE}.{name}" for name in SCOPE_MODULES]
    assert f"{SCOPES_PACKAGE}.physical" in modules

    script = """
import importlib
import json
import sys

for module_name in json.loads(sys.argv[1]):
    mod = importlib.import_module(module_name)
    assert hasattr(mod, "VARIABLES")
    assert hasattr(mod, "EQUATIONS")
assert "sympy" not in sys.modules, "IR-driven scope import must not eagerly import sympy"
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, json.dumps(modules)],
        cwd=REPO_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    assert completed.returncode == 0, (
        "IR-driven scope imports failed.\n"
        f"Modules: {modules}\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )
