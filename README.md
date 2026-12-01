# gpu_stack

**Where does the cost of training an AI model come from?**

I'm Cuper. People usually explain AI training with "more GPUs, more data, more money." It's true, and it never told me anything, so I followed that sentence down until it hit something physical: what the money buys, what the GPUs are doing, and what decides how fast they can do it. This repository is the map I built on the way, the engine and calculator that run on it, and a small lab where I tried training across unreliable datacenters.

The easiest way in is the site, which tells the story with figures you can play with, a short explanation behind every technical word, and interactive tools compiled to WebAssembly:

**<https://cuuper22.github.io/gpu_stack-/>**

![The gpu_stack site showing the Story view and interactive stack tools.](site/public/assets/readme-hero.png)

## What I found

**The bill collapses into one short line.** Training needs about 6 arithmetic operations per model parameter per token it reads. Divide that by how fast your GPUs really run and multiply by what an hour of GPU costs you. The chip's speed on paper, the share of that speed you actually get, and the size of the model move the cost by the same amount, because each appears in that line once. After those comes how long you keep the hardware before replacing it.

**The share of speed you actually get is the one people underestimate.** The spec sheet number is a ceiling. Meta reports about 40 percent for Llama 3, and that counts as good.

**Electricity is a small slice, though not as small as I first wrote.** For a 7 billion parameter model trained on 2 trillion tokens on 1,024 H100s, power and cooling come to about 7.4 percent of the cost. Earlier versions of this page said about 6 percent; an audit against 2026 prices, measured server power and a separate term for the building moved it ([what changed and why](experiments/e003-heatwave/cost_audit/CORRECTION.md)). At the industrial electricity prices of different places, with the calculator's other defaults (5.5-year server life, PUE 1.2), the same run ranges from about 5 percent (New Mexico average) to about 16 percent (California average). The rest is expensive hardware gradually becoming old hardware.

**How the chip is made doesn't change the bill.** The map once went down to lithography, atoms and even quarks. All of it reaches the cost through one number, how fast the GPU is, and that number is already on the spec sheet. I removed the quarks and kept a short layer on how chips are printed.

**The calculator is as good as a rule of thumb, and no better.** Checked against 27 published training runs (Llama, Pythia, BLOOM, OLMo and others), it usually lands within about a fifth of the reported GPU time. So does "6 times parameters times tokens, divided by 40 percent of the GPU's top speed." Energy and money can't be checked fairly, because published figures for them are mostly hours multiplied by a rated power or a rental price.

**Spreading a run across flaky datacenters costs something whichever way you do it.** On a tiny model trained on my laptop GPU, with the sites and outages simulated, a controller I wrote lost to simply letting each site train alone and averaging their weights every 8 steps. That plain approach also beat keeping the sites in lockstep, which a rerun on fresh seeds traced to a known effect: averaging smooths the jitter of training at a fixed learning rate. Letting the surviving site keep going through an outage did a few percent less work and learned about 1 percent worse.

## Try it

The Python package stays pure Python so `pip install -e .` works anywhere (including Google Colab) without a Rust toolchain:

```bash
python -m pip install -e .
gpu-stack estimate --params 7e9 --tokens 2e12 --gpu H100-SXM --gpus 1024
```

```text
7 billion parameters, 2 trillion tokens, 1,024 x H100-SXM
(MFU 40%, PUE 1.2, electricity $0.0851/kWh)
  Training time              2.4 days
  GPU-hours                  58,958
  Energy                     67.8 MWh
  Electricity cost           $5,766
  Hardware cost (amortized)  $71,910
  Total cost                 $77,675
  Cost per million tokens    $0.0388
```

Add `--explain` to see what each number is made of, down to the equation, and whether each input was something you entered, a cited hardware spec, or an assumption. The same from Python:

```python
from gpu_stack.calculator import estimate, format_breakdown

result = estimate(params=7e9, tokens=2e12, gpu="H100-SXM", n_gpus=1024)
print(round(result.training_days, 1), round(result.total_cost))
print(format_breakdown(result))
```

If you have Rust installed, you can also run the native CLI or build the optional PyO3 extension (`_gpu_stack_native`) for native speed in Python:

```bash
cargo test -p gpu_stack_core -p gpu_stack_wasm
cargo run -p gpu_stack_core --bin gpu-stack-rs -- estimate --params 7e9 --tokens 2e12 --gpu H100-SXM --gpus 1024
maturin develop --release -m crates/gpu_stack_py/Cargo.toml
```

`python -m pytest -q` runs the Python suite (a couple of minutes). To test and build the web app from a fresh clone, compile the WebAssembly package first:

```bash
wasm-pack build crates/gpu_stack_wasm --target web --release --out-dir ../../site/src/wasm/pkg
cd site && npm test && npm run build
```

## Architecture and layout

The repository was overhauled around declarative equation specs, a Rust-first engine that targets native CLI, Python, and WebAssembly, a pure-Python fallback, and a single showcase web app deployed through GitHub Actions Pages. The pre-overhaul baseline and 100+ MB of raw experiment traces remain archived at git tag `archive/v1-pre-overhaul`.

```text
specs/           19 TOML files (17 domains, 1,323 variables, 18 constants, 768 equations,
                 38 presets; memory_cell marked circuit_reference; cross-scope wiring
                 across collective, precision, kernel, and optimizer)
crates/
  gpu_stack_core Rust equation engine, resolver, Sobol, Monte Carlo, audit, gpu-stack-rs CLI,
                 and deterministic compile_specs compiler
  gpu_stack_py   optional PyO3 extension (_gpu_stack_native)
  gpu_stack_wasm WebAssembly engine compiled to site/src/wasm/pkg/
gpu_stack/
  core/          engine dispatch + pure-Python zero-SymPy fallback (python_eval.py) over
                 gpu_stack/data/graph_ir.json, plus lazy SymPy unit and symbolic bridge
  presets/       hardware specs and example scenarios with citations
  scopes/        Python scope compatibility layer backed by compiled graph IR
  calculator.py  the calculator, built on the map
  drivers.py     Sobol sensitivity analysis of cost drivers
  research/      isolated 8-file Heatwave closure decoupled from docs/data/ for Cuuper22/heatwave
site/            unified Vite + Preact + TypeScript + Vanilla CSS web app:
                 Story (9 figures, 38 explainers), WASM Calculator (live Sobol & Monte Carlo),
                 live Causal DAG, Ctrl+K / Cmd+K search, optional desktop Split-Pane,
                 17-scope Reference Explorer, 4-tab Heatwave Lab, and distilled 81.6 KB
                 E001/E002 Lab (deployed via .github/workflows/pages.yml)
experiments/     Heatwave input scenarios and committed result files
scripts/         spec compilation and site data builders
tests/           Python, Rust/Python parity, Heatwave external contract, and CLI tests
```

## How I built it

I built this with AI coding agents. They write quickly, and they grade their own work unreliably in both directions: some real results were marked as failures because the pass mark was impossible, and some accidents were written up as insights. Going back through every result from the raw files taught me more than building the map did, and it's why the conclusions above are smaller than the early drafts claimed. What's left to fix is in [ROADMAP.md](ROADMAP.md).

<details>
<summary>The map in numbers</summary>

```text
Registry stats:
  systems        17
  variables      1323
  constants      18
  equations      768
  root_inputs    594
  leaves         241

Coverage:
  non_constant_variables         1305
  with_sp_units                  1305
  with_references                1305
  equations                      768
  equations_with_references      768
  equations_with_unit_check      705
```

## Current Snapshot

| Signal | Value |
|---|---:|
| Systems | 17 |
| Variables | 1323 |
| Constants | 18 |
| Equations | 768 |
| Root inputs | 594 |
| Leaves | 241 |
| Cycles | 0 |
| Topological order length | 1323 |
| Hard audit failures | 0 |
| Non-constant variables with `sp_units` | 1305 |
| Non-constant variables with references | 1305 |
| Equations with references | 768 |
| Equations with unit checks | 705 |
| Root-debt families | 145 |
| Package version | 0.27.0 |

</details>
