# Changelog

The old pass-by-pass work log (1,350 lines) is in git at commit 7a5838870e553cf9bef683f55b2e1d87343e6281 (`git show 7a58388:CHANGELOG.md`).

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions come from `pyproject.toml` bumps in git history. The pre-overhaul v1 baseline and archived raw traces are tagged at `archive/v1-pre-overhaul` (commit `6520f81`). Versions before 0.23.0 predate this repository's history. Conclusion names such as `candidate_falsified_*` are the strings the code recorded at the time, not endorsed verdicts.

## [Unreleased]

Path B overhaul after the 0.27.0 bump (`pyproject.toml` remains 0.27.0).

### Added
- Declarative model specifications in `specs/` (19 TOML files: `constants.toml`, `presets.toml`, and 17 domain files covering 1,323 variables, 18 constants, 768 equations, and 38 presets) compiled deterministically into `gpu_stack/data/graph_ir.json` and `site/public/data/graph-catalog.json`.
- Rust workspace in `crates/`:
  - `crates/gpu_stack_core`: native DAG evaluator, resolver, Sobol sensitivity, Monte Carlo uncertainty, calculator, structural audit, `gpu-stack-rs` CLI, and `compile_specs` compiler.
  - `crates/gpu_stack_py`: optional PyO3 native Python extension (`_gpu_stack_native`).
  - `crates/gpu_stack_wasm`: WebAssembly engine (`wasm-bindgen --target web`) powering live 768-equation evaluation, Sobol sensitivity, Monte Carlo, causal DAG cones, and 1D sweeps in the browser.
- Pure-Python zero-SymPy fallback (`gpu_stack/core/python_eval.py`) and dual-hook lazy initialization so `pip install -e .` stays Colab-safe without `rustc`, while matching Rust and legacy SymPy within `rtol <= 1e-12`.
- Cross-scope wiring (W1) connecting `collective`, `precision`, `kernel`, and `optimizer` into `training` and `parallelism`, with `memory_cell` marked `circuit_reference`.
- Unified Vite + Preact + TypeScript + Vanilla CSS web app in `site/` with 6 views (`Story`, `Calculator`, `DAG`, `Reference`, `Heatwave`, `Lab`), `Ctrl+K` / `Cmd+K` search, optional desktop Split-Pane, Archival Paper and Hardware Ink themes, 9 story figures, and 38 inline explainers.
- Distilled E001/E002 lab summary (`site/public/data/e001-e002-lab-summary-v1.json`, 81.6 KB, reduced from 106.7 MB) with SHA-256 provenance pointing to `archive/v1-pre-overhaul`.
- Packaged Heatwave support files (`gpu_stack/data/e002_power_levels_summary.json`, `gpu_stack/data/hardware_specs.json`, `gpu_stack/research/_site.py`) and external contract test (`tests/test_heatwave_external_contract.py`).
- GitHub Actions Pages workflow (`.github/workflows/pages.yml`) and updated CI workflow (`.github/workflows/ci.yml`) covering Rust core/determinism, WASM/site build, pure-Python tests/audit/lint/mypy, and PyO3 native parity.

### Changed
- Decoupled the 8-file Heatwave simulator closure (`gpu_stack/research/`) from `docs/data/e002-checkpoint-power-raw-v1.json` and lazy-loaded it with zero SymPy and fast cold import.
- Fixed HBM unit scaling (`bit / SECOND`), pure-Python `uncertainty.py` fallback without NumPy, optional dependency declarations, and live `docs_stats_check.py` synchronization against `README.md` and `site/public/data/graph-catalog.json`.
- Consolidated the 135 legacy Python scope files into declarative `specs/` backed by a slim compatibility loader in `gpu_stack/scopes/__init__.py`.
- Reconciled `README.md`, `PRODUCT.md`, `DESIGN.md`, `ROADMAP.md`, and `gpu_stack/cli_verify.py` with the overhauled architecture.

### Removed
- Retired legacy `docs/` (including the 4-layer Observatory CSS tower, WebMCP scripts, `MutationObserver` text scrubber, and 100+ MB of raw JSON traces) in favor of `site/` and GitHub Actions Pages, keeping a lightweight `site/public/observatory.html` redirect stub for old bookmarks.
- Removed 32 retired non-Heatwave research modules, `cli_research.py`, legacy `tests/*.mjs` files (superseded by `site/tests/`), unreferenced `tests/fixtures/explain-demo.html`, and 255 Colab shard files. All removed v1 artifacts remain preserved at git tag `archive/v1-pre-overhaul`.

## [0.27.0] - 2026-07-12

- E001 redirected to an equal-work contrast. LC2 v1 and v2 were kept as recorded protocol failures (`protocol_failed_warm_start_not_late_stage`, `protocol_failed_calibration_validity`).
- LC3 equal-work run: 12 held-out fixed-versus-adaptive observations over six failure schedules. Recorded conclusion `candidate_falsified_equal_canonical_work`, decided by sampled device energy (median ratio 1.068, 90 percent upper bound 1.134, ceiling 1.05).
- New compact observatory artifact `docs/data/e001-equal-work-v1.json`.

## [0.26.0] - 2026-07-12

- E001-LC1 learning calibration: 40 real runs (10 calibration, 30 held-out) on one RTX 3060 Laptop GPU with a 1.87M-parameter byte-level decoder.
- Recorded conclusion `candidate_falsified_small_model_calibration`. Every policy crossed the calibration target at the first observation.
- Added the learning-calibration runner, its result file and the observatory learning view.

## [0.25.0] - 2026-07-12

- First recovery-backed E001 loop: four recovery policies (synchronous wait and restore, fixed-local restart, adaptive, future-trace oracle) compared on one matched two-failure scenario.
- Added the recovery runner and runtime, a content-addressed result, and the observatory failure-clock view.
- Recorded status `inconclusive_frontier_hypothesis`, because learning was a shared declared prior.

## [0.24.0] - 2026-07-12

- Reoriented the project around a "virtual datacenter" simulator and an experiment program. Added `gpu_stack/research/` (multi-site event simulator, protocols, evaluation, observations, temporal model) and the `experiments/` tree with protocols E001 to E006.
- Added research commands to the CLI and the E001 screening run.
- Added the observatory page (`docs/observatory.html`) and its design notes in `docs/design/`.
- Added three literature observations (SmolLM-360M, Muon; transcribed from arXiv 2606.30634, not run here).

## [0.23.0] - 2026-06-11

- Equation graph grew from 314 variables and 113 equations to 1,517 variables, 24 constants and 959 equations across 16 systems (counts from the old log). Scopes were split into small modules.
- Core: relation roles (identity, constraint, approximation, variant), `Inequality.as_sympy()` no longer collapses to `True`, unit checking on expression relations, a scenario resolver with opt-in fallback and small simultaneous-system solving, and `pyproject.toml` packaging with tests.
- Eight sourced scenario packs (DGX H100 power and full-TCO closure, Pythia-160M, commercial tariff), a `scenario-audit` command, and physical boundary-hardening constraints for lithography source, plasma, imaging medium and nuclear roots.
- Added Monte Carlo uncertainty propagation (`gpu_stack.uncertainty`), a dependency-cone browser on the site with `export-graph-json`, and a docs-stats gate that checks README and site numbers against the registry.
- Added the `gpu-stack` CLI, a CI verify job, Python 3.13 support and a tag-gated release workflow.
- Added the GitHub Pages site.
