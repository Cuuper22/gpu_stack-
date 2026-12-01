# Roadmap

What is worth doing next. Nothing here is scheduled.

## Completed in the v2 overhaul

- Wired the previously detached `collective`, `precision`, `kernel`, and `optimizer` scopes into
  the main training and parallelism paths, and tagged `memory_cell` explicitly as
  `circuit_reference`.
- Replaced the slow SymPy runtime path with declarative TOML specs (`specs/`), a Rust core engine
  (`crates/gpu_stack_core`), optional PyO3 bindings (`crates/gpu_stack_py`), a WebAssembly build
  (`crates/gpu_stack_wasm`), and a zero-SymPy pure-Python fallback.
- Distilled the E001 and E002 Observatory data from 106.7 MB to an 81.6 KB summary while keeping
  the full raw traces and retired v1 code archived at git tag `archive/v1-pre-overhaul`.
- Decoupled the 8-file Heatwave simulator (`gpu_stack/research/`) from `docs/data/` so
  `Cuuper22/heatwave` installs cleanly without Rust or archived Observatory files.
- Rebuilt the showcase site in `site/` (Story, Calculator, DAG, Reference, Heatwave, Lab) and
  switched deployment to GitHub Actions Pages.

## Open items

1. Audit the remaining three economics presets where facility overhead (PUE), demand charges,
   and 4-year versus facility depreciation lifetimes still need tighter separation.

2. Add multi-GPU or rack-level cumulative energy measurements to test whether the single-GPU
   checkpoint-energy findings hold when server overhead and interconnect traffic scale up.

3. Expand calibration runs beyond the 27 published training runs as newer public cluster reports
   publish measured wall-clock time, MFU, and power together.

4. Publish prebuilt PyO3 wheels alongside the pure-Python wheel on versioned releases if users
   want native speed without installing Rust locally.
