# Product

A short brief for anyone (person or agent) changing the README or the site.

## What this is

A personal project by Cuper: a first-person story of tracing what AI training costs, from the
bill down to how chips are printed, paired with live tools built on the same compiled equation
graph. The unified web app in `site/` exposes six views under one shell:

- **Story**: the guided essay with 9 interactive figures and 38 inline term explainers.
- **Calculator**: turns model size, data, and hardware into time, energy, and cost in WebAssembly,
  with clickable causal step chains plus live Sobol sensitivity and Monte Carlo uncertainty.
- **DAG**: an interactive causal dependency graph across all 17 domains with live values and
  upstream/downstream cone highlighting.
- **Reference**: a searchable 17-scope explorer covering all variables, equations, and presets
  (with `memory_cell` marked `circuit_reference`), plus inline WebAssembly evaluation and 1D sweeps.
- **Heatwave**: a 4-tab simulator view covering job packing under power caps, outage responses,
  cheaper and cleaner hours, and known-input ablations.
- **Lab**: a compact 4-tab summary (81.6 KB) of the single-GPU recovery, learning, adaptive
  controller, power-sensor, and checkpoint-energy experiments, with archived raw traces cited at
  git tag `archive/v1-pre-overhaul`.

## Who it is for

First, a smart reader with no ML or GPU background. Then hiring managers skimming for a minute.
Then ML infrastructure engineers who want the numbers. If the first group can't follow the first
screen, the first screen is wrong.

## Voice

Cuper's: plain, direct, calm, a little dry. Explain things the way you would to a friend at a
table. Numbers only when they build intuition, rounded and explained where they appear. A joke
is welcome when it carries a fact. No hooks, no hype, no growth-thread rhythm, no exclamation
points, no em dashes, no study codes or verdict tables in public text.

## Honesty

Say what the evidence supports and no more. The calculator is about as accurate as a rule of
thumb; say so. Small experiments are small; say so. Simulated clusters are simulated; say so.
When something was wrong, fix it and keep the story readable rather than turning the page into
an audit.

## Design

Archival paper by default with a dark hardware-instrument mode, built in layered Vanilla CSS.
The Story view opens straight into the essay with normal document scroll, no SaaS hero banner,
and no telemetry bar above the prose. Interactive tool views add a compact live telemetry strip,
keyboard search (`Ctrl+K` / `Cmd+K`), and an optional desktop Split-Pane mode to read beside a
live tool. A small `CuperOS` heritage badge in the top bar keeps the link back to the portfolio.
Every technical word gets a hover or tap explainer; every section gets a figure that carries the
idea on its own. Works on a phone, works with reduced motion, keyboard reachable.
