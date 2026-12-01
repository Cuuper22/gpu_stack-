"""
docs_stats_check.py
====================

Freshness gate: parse numeric claims in checked docs/artifacts and compare them
against live registry/IR values.

Supports:
  README.md                           "stats code block" and "Current Snapshot" table
  site/public/data/graph-catalog.json compiled site catalog counts (live IR sync)
  docs/index.html                     optional legacy HTML stat-grid (gracefully skipped if docs/ retired)
  docs/app.js                         optional legacy app.js facts (gracefully skipped if docs/ retired)
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Live truth (zero-SymPy IR path when pristine)
# ---------------------------------------------------------------------------

def _live_stats(repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Return registry stats, coverage, and derived audit numbers."""
    from gpu_stack import Registry, find_cycles, topological_sort
    from importlib.metadata import version as _pkg_version

    stats = Registry.stats()
    coverage = Registry.coverage()
    cycles = find_cycles()
    topo = topological_sort()

    if Registry._ir_pristine:
        collapsed = 0
        raw_symbols = sum(
            1 for e in Registry.equations.values()
            if getattr(e, "_ir", {}).get("eval_mode") != "scalar"
            and e.raw_dependency_symbols()
        )
    else:
        import sympy as sp
        collapsed = sum(
            1 for e in Registry.equations.values()
            if e.as_sympy() in (sp.S.true, sp.S.false)
        )
        raw_symbols = sum(
            1 for e in Registry.equations.values()
            if e.raw_dependency_symbols()
        )
    hard_failures = (len(cycles) if isinstance(cycles, list) else int(cycles)) + collapsed + raw_symbols

    from gpu_stack.core.resolver import _boundary_family
    from gpu_stack.cli_root_debt import _root_debt_families, RootDebtEntry
    roots = Registry.roots()
    rows = []
    for root in roots:
        rows.append(
            RootDebtEntry(
                dependents=len(root.dependents(include_constraints=False)),
                name=root.name,
                units=root.units,
                scope=root.scope,
                family=_boundary_family(root),
                boundary_category="primitive-root",
                primitive_boundary=root.is_root_input,
            )
        )
    rows.sort(key=lambda r: (-r.dependents, r.name))
    family_rows = _root_debt_families(rows)

    pkg_version = None
    pyproject_path = None if repo_root is None else repo_root / "pyproject.toml"
    if pyproject_path is not None and pyproject_path.is_file():
        project_text = pyproject_path.read_text(encoding="utf-8")
        project_block = re.search(
            r"(?ms)^\[project\]\s*$.*?(?=^\[|\Z)",
            project_text,
        )
        if project_block is not None:
            version_match = re.search(
                r'(?m)^version\s*=\s*"([^"]+)"\s*$',
                project_block.group(0),
            )
            if version_match is not None:
                pkg_version = version_match.group(1)
    if pkg_version is None:
        try:
            pkg_version = _pkg_version("gpu_stack")
        except Exception:
            pkg_version = "unknown"

    return {
        "systems": stats["systems"],
        "variables": stats["variables"],
        "constants": stats["constants"],
        "equations": stats["equations"],
        "root_inputs": stats["root_inputs"],
        "leaves": stats["leaves"],
        "non_constant_variables": coverage["non_constant_variables"],
        "with_sp_units": coverage["with_sp_units"],
        "with_references": coverage["with_references"],
        "equations_with_references": coverage["equations_with_references"],
        "equations_with_unit_check": coverage["equations_with_unit_check"],
        "cycles": len(cycles) if isinstance(cycles, list) else int(cycles),
        "topological_order_length": len(topo),
        "hard_audit_failures": hard_failures,
        "root_debt_families": len(family_rows),
        "_pkg_version": pkg_version,
    }


@dataclass(frozen=True)
class StatMismatch:
    file: str
    claim_id: str
    expected: str
    found: str

    def __str__(self) -> str:
        return (
            f"[{self.file}:{self.claim_id}] "
            f"expected {self.expected!r}, found {self.found!r}"
        )


_README_STATS_BLOCK_KEYS = {
    "systems":        "systems",
    "variables":      "variables",
    "constants":      "constants",
    "equations":      "equations",
    "root_inputs":    "root_inputs",
    "leaves":         "leaves",
    "non_constant_variables":         "non_constant_variables",
    "with_sp_units":                  "with_sp_units",
    "with_references":                "with_references",
    "equations_with_references":      "equations_with_references",
    "equations_with_unit_check":      "equations_with_unit_check",
}

_STATS_LINE_RE = re.compile(r"^\s+(\w+)\s+(\d+)\s*$")


def _parse_readme_stats_block(text: str) -> Dict[str, int]:
    found: Dict[str, int] = {}
    in_block = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```text"):
            in_block = True
            continue
        if in_block and stripped.startswith("```"):
            in_block = False
            continue
        if not in_block:
            continue
        m = _STATS_LINE_RE.match(line)
        if m:
            key = m.group(1)
            if key in _README_STATS_BLOCK_KEYS:
                found[key] = int(m.group(2))
    return found


_README_TABLE_LABELS: Dict[str, str] = {
    "Systems":                                    "systems",
    "Variables":                                  "variables",
    "Constants":                                  "constants",
    "Equations":                                  "equations",
    "Root inputs":                                "root_inputs",
    "Leaves":                                     "leaves",
    "Cycles":                                     "cycles",
    "Topological order length":                   "topological_order_length",
    "Hard audit failures":                        "hard_audit_failures",
    "Non-constant variables with `sp_units`":     "with_sp_units",
    "Non-constant variables with references":     "with_references",
    "Equations with references":                  "equations_with_references",
    "Equations with unit checks":                 "equations_with_unit_check",
    "Root-debt families":                         "root_debt_families",
    "Package version":                            "_version",
}

_TABLE_ROW_RE = re.compile(r"^\|\s*(.+?)\s*\|\s*([^\|]+?)\s*\|")


def _parse_readme_snapshot_table(text: str) -> Dict[str, str]:
    found: Dict[str, str] = {}
    in_section = False
    for line in text.splitlines():
        if "## Current Snapshot" in line:
            in_section = True
            continue
        if in_section and line.startswith("## "):
            break
        if not in_section:
            continue
        m = _TABLE_ROW_RE.match(line)
        if not m:
            continue
        label = m.group(1).strip()
        value = m.group(2).strip()
        if label in _README_TABLE_LABELS:
            found[label] = value
    return found


_STAT_GRID_CELL_RE = re.compile(
    r'<div class="stat">\s*<b>(\d+)</b>\s*<span>([^<]+)</span>'
)

_HTML_STAT_LABELS: Dict[str, str] = {
    "registered variables":          "variables",
    "equations connecting them":     "equations",
    "root inputs":                   "root_inputs",
    "equations with unit checks":    "equations_with_unit_check",
}


def _parse_html_stat_grid(text: str) -> Dict[str, int]:
    found: Dict[str, int] = {}
    for m in _STAT_GRID_CELL_RE.finditer(text):
        value = int(m.group(1))
        label = m.group(2).strip()
        for fragment, key in _HTML_STAT_LABELS.items():
            if fragment in label:
                found[key] = value
    return found


_APPJS_PATTERNS: List[Tuple[str, re.Pattern[str], str]] = [
    (
        "appjs:fact_variables_and_equations",
        re.compile(
            r"The registry currently names\s+(\d+)\s+variables and\s+(\d+)\s+equations"
        ),
        "variables,equations",
    ),
    (
        "appjs:fact_unit_checks",
        re.compile(r"(\d+)\s+equations are currently covered by unit checks"),
        "equations_with_unit_check",
    ),
    (
        "appjs:fact_root_inputs",
        re.compile(r"(\d+)\s+root inputs are still visible in the current summary"),
        "root_inputs",
    ),
]


def _parse_appjs_facts(text: str) -> Dict[str, int]:
    found: Dict[str, int] = {}
    for _claim_id, pattern, keys in _APPJS_PATTERNS:
        m = pattern.search(text)
        if m is None:
            continue
        key_list = keys.split(",")
        for i, key in enumerate(key_list):
            found[key] = int(m.group(i + 1))
    return found


DEFAULT_FILES: Tuple[str, ...] = ("README.md",)
KNOWN_FILES: Tuple[str, ...] = (
    "README.md",
    "site/public/data/graph-catalog.json",
    "docs/index.html",
    "docs/app.js",
)


def _mismatch(
    file: str, claim_id: str, expected: str, found: Optional[str]
) -> Optional[StatMismatch]:
    if found == expected:
        return None
    return StatMismatch(
        file=file,
        claim_id=claim_id,
        expected=expected,
        found="<not found>" if found is None else found,
    )


def _check_readme(text: str, live: Dict[str, Any]) -> List[StatMismatch]:
    out: List[Optional[StatMismatch]] = []
    block = _parse_readme_stats_block(text)
    for key, stats_key in _README_STATS_BLOCK_KEYS.items():
        found = block.get(key)
        out.append(_mismatch(
            "README.md", f"stats_block:{key}", str(live[stats_key]),
            None if found is None else str(found),
        ))
    table = _parse_readme_snapshot_table(text)
    for label, stats_key in _README_TABLE_LABELS.items():
        expected = (
            str(live["_pkg_version"]) if stats_key == "_version"
            else str(live[stats_key])
        )
        out.append(_mismatch(
            "README.md", f"snapshot_table:{label}", expected, table.get(label),
        ))
    return [m for m in out if m is not None]


def _check_catalog_json(text: str, live: Dict[str, Any]) -> List[StatMismatch]:
    payload = json.loads(text)
    counts = payload.get("counts", {})
    out: List[Optional[StatMismatch]] = []
    for key in ("systems", "variables", "constants", "equations"):
        found = counts.get(key)
        out.append(_mismatch(
            "site/public/data/graph-catalog.json",
            f"catalog.counts:{key}",
            str(live[key]),
            None if found is None else str(found),
        ))
    return [m for m in out if m is not None]


def _check_html(text: str, live: Dict[str, Any]) -> List[StatMismatch]:
    out: List[Optional[StatMismatch]] = []
    stats = _parse_html_stat_grid(text)
    for key, stats_key in _HTML_STAT_LABELS.items():
        found = stats.get(stats_key)
        out.append(_mismatch(
            "docs/index.html", f"stat_grid:{key}", str(live[stats_key]),
            None if found is None else str(found),
        ))
    return [m for m in out if m is not None]


def _check_appjs(text: str, live: Dict[str, Any]) -> List[StatMismatch]:
    out: List[Optional[StatMismatch]] = []
    vals = _parse_appjs_facts(text)
    for stats_key, claim_id in (
        ("variables", "appjs:fact_variables_and_equations:variables"),
        ("equations", "appjs:fact_variables_and_equations:equations"),
        ("equations_with_unit_check", "appjs:fact_unit_checks"),
        ("root_inputs", "appjs:fact_root_inputs"),
    ):
        found = vals.get(stats_key)
        out.append(_mismatch(
            "docs/app.js", claim_id, str(live[stats_key]),
            None if found is None else str(found),
        ))
    return [m for m in out if m is not None]


_FILE_CHECKERS = {
    "README.md": _check_readme,
    "site/public/data/graph-catalog.json": _check_catalog_json,
    "docs/index.html": _check_html,
    "docs/app.js": _check_appjs,
}


def check_docs_stats(
    repo_root: Path, files: Sequence[str] = DEFAULT_FILES
) -> List[StatMismatch]:
    """Compute live registry truth, parse the requested files, return mismatches."""
    unknown = [f for f in files if f not in _FILE_CHECKERS]
    if unknown:
        raise ValueError(
            f"unknown file(s) {unknown!r}; known: {', '.join(KNOWN_FILES)}"
        )
    live = _live_stats(repo_root)
    mismatches: List[StatMismatch] = []
    for name in files:
        fpath = repo_root / name
        if not fpath.is_file():
            # Legacy docs/ files may be retired once site/ replaces docs/.
            if name.startswith("docs/"):
                continue
            mismatches.append(
                StatMismatch(file=name, claim_id="file_exists", expected="present", found="<missing>")
            )
            continue
        text = fpath.read_text(encoding="utf-8")
        mismatches.extend(_FILE_CHECKERS[name](text, live))
    return mismatches


def run_docs_stats_gate(
    repo_root: Path, files: Sequence[str] = DEFAULT_FILES
) -> int:
    mismatches = check_docs_stats(repo_root, files)
    if not mismatches:
        print("docs-stats: OK")
        return 0
    print(f"docs-stats: {len(mismatches)} mismatch(es) found")
    for mm in mismatches:
        print(f"  {mm}")
    return 1


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    from gpu_stack.cli_common import _repo_root, _require_source_tree

    parser = argparse.ArgumentParser(
        prog="docs-stats-check",
        description="Check that registry numbers quoted in docs/catalog match the live registry.",
    )
    parser.add_argument(
        "--repo-root",
        help="path to the repository root; defaults to auto-detected repo root",
    )
    parser.add_argument(
        "--files",
        nargs="+",
        default=list(DEFAULT_FILES),
        choices=KNOWN_FILES,
        help="files to check, relative to the repo root (default: README.md)",
    )
    args = parser.parse_args(argv)
    root = _require_source_tree(
        "docs_stats_check",
        Path(args.repo_root).resolve() if args.repo_root else _repo_root(),
    )
    return run_docs_stats_gate(root, args.files)


if __name__ == "__main__":
    sys.exit(main())
