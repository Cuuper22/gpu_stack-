import { evaluateCalculatorModel } from "./calcFallback";
import { fetchJson } from "./dataCache";
import type {
  CalculatorEvalResult,
  CalculatorModel,
  CalculatorStepValue,
  CausalConeExport,
  GraphCatalog,
  MonteCarloResult,
  ResolveResult,
  SobolResult,
  SweepResult,
} from "./types";

export type EngineStatus = "idle" | "loading" | "ready" | "fallback";

type WasmModule = typeof import("../wasm/pkg/gpu_stack_wasm.js");

let wasmMod: WasmModule | null = null;
let status: EngineStatus = "idle";
let initPromise: Promise<EngineStatus> | null = null;
let lastError: string | null = null;
const listeners = new Set<(s: EngineStatus) => void>();

function setStatus(next: EngineStatus): void {
  status = next;
  for (const fn of listeners) fn(next);
}

export function subscribeEngineStatus(fn: (s: EngineStatus) => void): () => void {
  listeners.add(fn);
  fn(status);
  return () => listeners.delete(fn);
}

export function getEngineStatus(): EngineStatus {
  return status;
}

export function getEngineError(): string | null {
  return lastError;
}

/**
 * Lazily load and initialize the Rust/WASM engine using a standard Vite asset URL.
 * Safe to call repeatedly; shares a single in-flight promise.
 */
export async function initEngine(): Promise<EngineStatus> {
  if (status === "ready" && wasmMod) return "ready";
  if (initPromise) return initPromise;

  setStatus("loading");
  initPromise = (async () => {
    try {
      const mod = await import("../wasm/pkg/gpu_stack_wasm.js");
      const wasmUrl = new URL("../wasm/pkg/gpu_stack_wasm_bg.wasm", import.meta.url);
      await mod.default({ module_or_path: wasmUrl });
      wasmMod = mod;
      lastError = null;
      setStatus("ready");
      return "ready" as const;
    } catch (err) {
      lastError = err instanceof Error ? err.message : String(err);
      setStatus("fallback");
      return "fallback" as const;
    }
  })();

  return initPromise;
}

/**
 * Test-only hook to attach a synchronously initialized WASM module in Node/Vitest.
 */
export function attachWasmModuleForTests(mod: WasmModule): void {
  wasmMod = mod;
  setStatus("ready");
}

function nowUs(): number {
  return typeof performance !== "undefined" ? performance.now() * 1000 : Date.now() * 1000;
}

/**
 * Evaluate the 14-input training-cost calculator.
 * Uses the live Rust WASM engine when ready; otherwise falls back immediately
 * to the exported expression-tree evaluator so UI updates never stall.
 */
export function evaluateCalculator(
  model: CalculatorModel,
  gpu: string,
  vals: Record<string, number>
): CalculatorEvalResult {
  const t0 = nowUs();
  if (wasmMod && status === "ready") {
    try {
      const payload = {
        params: vals.params,
        tokens: vals.tokens,
        gpu,
        n_gpus: vals.n_gpus,
        peak_flops: vals.peak_flops,
        tdp_w: vals.tdp_w,
        mfu: vals.mfu,
        pue: vals.pue,
        electricity_price: vals.electricity_price,
        gpu_price: vals.gpu_price,
        useful_life_years: vals.useful_life_years,
        residual_fraction: vals.residual_fraction,
        other_hardware_fraction: vals.other_hardware_fraction,
        gpu_power_fraction: vals.gpu_power_fraction,
        server_power_fraction: vals.server_power_fraction,
      };
      const raw = wasmMod.evaluate_calculator_json(JSON.stringify(payload));
      const parsed = JSON.parse(raw) as Record<string, unknown>;
      if (!parsed.error) {
        const jsEval = evaluateCalculatorModel(model, vals);
        const outputs: Record<string, number> = {};
        const steps: Record<string, CalculatorStepValue[]> = {};
        const wasmChains = (parsed.chains || {}) as Record<
          string,
          Array<{ var: string; equation: string | null; value: number; unit: string; kind: string }>
        >;

        for (const oid of model.output_order) {
          outputs[oid] = Number(parsed[oid]);
          const wasmChain = wasmChains[oid];
          const jsChain = jsEval.steps[oid] || [];
          const jsByVar = new Map(jsChain.map((s) => [s.variable, s]));

          if (Array.isArray(wasmChain) && wasmChain.length > 0) {
            steps[oid] = wasmChain.map((ws) => {
              const meta = jsByVar.get(ws.var);
              return {
                variable: ws.var,
                label: meta ? meta.label : ws.var,
                formula: meta ? meta.formula : ws.equation || ws.var,
                unit: meta ? meta.unit : ws.unit,
                kind: meta ? meta.kind : ws.kind,
                equation: ws.equation,
                value: ws.value,
              };
            });
          } else {
            steps[oid] = jsChain;
          }
        }
        return {
          outputs,
          steps,
          engine: "wasm",
          evalUs: Math.max(1, Math.round(nowUs() - t0)),
        };
      }
    } catch {
      // Fall through to instant JS evaluator on unexpected runtime errors
    }
  }

  const fallback = evaluateCalculatorModel(model, vals);
  return {
    outputs: fallback.outputs,
    steps: fallback.steps,
    engine: "js",
    evalUs: Math.max(1, Math.round(nowUs() - t0)),
  };
}

let catalogCache: Promise<GraphCatalog> | null = null;

export function loadCatalog(): Promise<GraphCatalog> {
  if (catalogCache) return catalogCache;
  catalogCache = fetchJson<GraphCatalog>("graph-catalog.json").catch((err) => {
    if (wasmMod && status === "ready") {
      return JSON.parse(wasmMod.catalog_json()) as GraphCatalog;
    }
    catalogCache = null;
    throw err;
  });
  return catalogCache;
}

export function resolveTarget(
  target: string,
  overrides: Record<string, number> = {},
  variants: Record<string, string> = {},
  presetId: string | null = null
): ResolveResult {
  if (!wasmMod || status !== "ready") {
    return {
      target,
      unit: "",
      value: null,
      trace: [],
      values: {},
      missing: [],
      violated_constraints: [],
      violated_approximation_validity: [],
      error: "WASM engine is still loading.",
    };
  }
  const raw = wasmMod.resolve_json(
    target,
    JSON.stringify(overrides),
    JSON.stringify(variants),
    presetId || undefined
  );
  return JSON.parse(raw) as ResolveResult;
}

export function getCausalCone(
  target: string,
  overrides: Record<string, number> = {},
  variants: Record<string, string> = {}
): CausalConeExport {
  if (!wasmMod || status !== "ready") {
    return {
      target,
      nodes: [],
      edges: [],
      missing: [],
      error: "WASM engine is still loading.",
    };
  }
  const raw = wasmMod.causal_cone_json(
    target,
    JSON.stringify(overrides),
    JSON.stringify(variants)
  );
  return JSON.parse(raw) as CausalConeExport;
}

export function runSobol(
  target: string,
  payload: Record<string, unknown>,
  nSamples = 512,
  seed = 42
): SobolResult {
  if (!wasmMod || status !== "ready") {
    return {
      target,
      unit: "",
      n_samples: 0,
      rows: [],
      error: "WASM engine is still loading.",
    };
  }
  const t0 = nowUs();
  const raw = wasmMod.sobol_sensitivity_json(
    target,
    JSON.stringify(payload),
    nSamples,
    BigInt(seed)
  );
  const res = JSON.parse(raw) as SobolResult;
  res.elapsedMs = Math.max(0.1, (nowUs() - t0) / 1000);
  return res;
}

export function runMonteCarlo(
  target: string,
  payload: Record<string, unknown>,
  nSamples = 2000,
  seed = 42
): MonteCarloResult {
  if (!wasmMod || status !== "ready") {
    return {
      target,
      unit: "",
      sample_count: 0,
      failure_count: 0,
      mean: null,
      std: null,
      p05: null,
      p50: null,
      p95: null,
      histogram: [],
      error: "WASM engine is still loading.",
    };
  }
  const t0 = nowUs();
  const raw = wasmMod.monte_carlo_json(
    target,
    JSON.stringify(payload),
    nSamples,
    BigInt(seed)
  );
  const res = JSON.parse(raw) as MonteCarloResult;
  res.elapsedMs = Math.max(0.1, (nowUs() - t0) / 1000);
  return res;
}

export function runSweep1d(
  target: string,
  sweepVar: string,
  min: number,
  max: number,
  steps = 24,
  overrides: Record<string, number> = {},
  variants: Record<string, string> = {}
): SweepResult {
  if (!wasmMod || status !== "ready") {
    return {
      target,
      target_unit: "",
      sweep_var: sweepVar,
      sweep_unit: "",
      points: [],
      error: "WASM engine is still loading.",
    };
  }
  const raw = wasmMod.sweep_1d_json(
    target,
    sweepVar,
    min,
    max,
    steps,
    JSON.stringify(overrides),
    JSON.stringify(variants)
  );
  return JSON.parse(raw) as SweepResult;
}

/**
 * Build the graph-variable assignment map corresponding to the calculator inputs.
 * Used by Calculator Sobol/MC and Causal DAG live evaluation so everything shares
 * the exact same scenario state.
 */
export function calculatorInputsToGraphAssignments(vals: Record<string, number>): {
  assignments: Record<string, number>;
  variants: Record<string, string>;
} {
  const secondsPerYear = 365.25 * 86400;
  const gpuCapex = vals.gpu_price * (1 + vals.other_hardware_fraction);
  const serverLifeS = vals.useful_life_years * secondsPerYear;
  const amortRate = (gpuCapex * (1 - vals.residual_fraction)) / serverLifeS;
  const facRate = (11.3 * vals.tdp_w * (1 + vals.server_power_fraction)) / (13 * secondsPerYear);

  const gpuFlopsEff = vals.peak_flops * vals.mfu;
  const dcPowerW =
    vals.pue *
    vals.n_gpus *
    vals.tdp_w *
    vals.gpu_power_fraction *
    (1 + vals.server_power_fraction);
  const jobCapexRate = vals.n_gpus * (amortRate + facRate);

  return {
    assignments: {
      "arch.params_total_dense": vals.params,
      "training.total_tokens": vals.tokens,
      "par.n_gpus": vals.n_gpus,
      "arch.tokens_per_step": 4194304,
      "training.recompute_overhead": 1.0,
      "training.optimizer_flop_multiplier": 1.0,
      "training.t_exposed_comm": 0.0,
      "training.t_mem_bound": 0.0,
      "training.overhead_fraction": 0.0,
      "training.cluster_availability": 1.0,
      "econ.job.share_of_cluster": 1.0,
      "econ.run.opex_misc_cost": 0.0,
      "econ.power.price_kwh_peak": vals.electricity_price,
      "econ.power.price_kwh_offpeak": vals.electricity_price,
      "econ.power.peak_energy_fraction": 0.0,
      "gpu.peak_flops_power_limited": gpuFlopsEff,
      "thermal.dc.total_power": dcPowerW,
      "econ.job.capex_rate": jobCapexRate,
    },
    variants: {
      "training.flops_per_step": "dense",
      "training.scaling_params": "dense",
    },
  };
}
