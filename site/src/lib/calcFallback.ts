import type { CalculatorModel, CalculatorStepValue } from "./types";

/**
 * Pure JavaScript/TypeScript expression-tree evaluator matching
 * `calculator-model.json` generated from the equation graph.
 * Provides instant zero-wait calculation before the Rust WASM bundle finishes streaming.
 */
export function evalTree(node: unknown, env: Record<string, number>): number {
  if (typeof node === "number") return node;
  if (typeof node === "string") {
    if (!(node in env)) throw new Error(`missing input ${node}`);
    return env[node];
  }
  if (!Array.isArray(node) || node.length === 0) {
    throw new Error("invalid expression tree node");
  }
  const op = node[0];
  if (op === "add") {
    let acc = 0;
    for (let i = 1; i < node.length; i++) acc += evalTree(node[i], env);
    return acc;
  }
  if (op === "mul") {
    let acc = 1;
    for (let i = 1; i < node.length; i++) acc *= evalTree(node[i], env);
    return acc;
  }
  if (op === "pow") {
    return Math.pow(evalTree(node[1], env), evalTree(node[2], env));
  }
  throw new Error(`unknown operation ${String(op)}`);
}

export function evaluateCalculatorModel(
  model: CalculatorModel,
  inputs: Record<string, number>
): { outputs: Record<string, number>; steps: Record<string, CalculatorStepValue[]> } {
  const outputs: Record<string, number> = {};
  const steps: Record<string, CalculatorStepValue[]> = {};
  for (const oid of model.output_order) {
    const spec = model.outputs[oid];
    outputs[oid] = evalTree(spec.expr, inputs);
    steps[oid] = spec.chain.map((s) => ({
      variable: s.variable,
      label: s.label,
      formula: s.formula,
      unit: s.unit,
      kind: s.kind,
      equation: s.equation,
      value: evalTree(s.expr, inputs),
    }));
  }
  return { outputs, steps };
}

export function groupNum(n: number): string {
  return Math.round(n).toLocaleString("en-US");
}

export function sig(v: number, digits: number): string {
  if (!Number.isFinite(v)) return "n/a";
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= 1e6 || a < 1e-3) {
    return v
      .toExponential(digits - 1)
      .replace("e+", " x 10^")
      .replace("e-", " x 10^-");
  }
  const d = Math.max(0, digits - 1 - Math.floor(Math.log10(a)));
  return Number(v.toFixed(Math.min(d, 8))).toLocaleString("en-US", {
    maximumFractionDigits: 8,
  });
}

export function si(v: number, unit: string): string {
  const prefixes: Array<[number, string]> = [
    [1e18, "E"],
    [1e15, "P"],
    [1e12, "T"],
    [1e9, "G"],
    [1e6, "M"],
    [1e3, "k"],
  ];
  const a = Math.abs(v);
  for (const [scale, p] of prefixes) {
    if (a >= scale) return `${sig(v / scale, 4)} ${p}${unit}`;
  }
  return `${sig(v, 4)} ${unit}`;
}

export function countLabel(v: number): string {
  const a = Math.abs(v);
  if (a >= 1e12) return `${sig(v / 1e12, 3)} trillion`;
  if (a >= 1e9) return `${sig(v / 1e9, 3)} billion`;
  if (a >= 1e6) return `${sig(v / 1e6, 3)} million`;
  return groupNum(v);
}

export function money(v: number): string {
  if (!Number.isFinite(v)) return "n/a";
  if (Math.abs(v) >= 1000) return `$${groupNum(v)}`;
  if (Math.abs(v) >= 1) return `$${v.toFixed(2)}`;
  if (Math.abs(v) >= 0.01) return `$${v.toFixed(4)}`;
  return `$${sig(v, 3)}`;
}

export function formatValue(v: number, unit: string): string {
  switch (unit) {
    case "USD":
      return money(v);
    case "USD/s":
      return `${money(v)} per second`;
    case "USD/token":
      return `$${sig(v, 3)} per token`;
    case "USD/kWh":
      return `$${sig(v, 3)} per kWh`;
    case "USD/(W*s)":
      return `$${sig(v, 3)} per watt-second`;
    case "FLOP/s":
      return si(v, "FLOP/s");
    case "FLOP":
      return si(v, "FLOP");
    case "W":
      return si(v, "W");
    case "s":
      return `${sig(v, 4)} s`;
    case "days":
      return `${sig(v, 3)} days`;
    case "MWh":
      return `${sig(v, 3)} MWh`;
    case "GPU-hours":
      return `${groupNum(v)} GPU-hours`;
    case "parameters":
      return `${countLabel(v)} parameters`;
    case "tokens":
      return `${countLabel(v)} tokens`;
    case "GPUs":
      return `${groupNum(v)} GPUs`;
    case "steps":
      return `${groupNum(v)} steps`;
    case "x":
      return `${sig(v, 3)}x`;
    case "years":
      return `${sig(v, 3)} years`;
    default:
      if (unit && unit.startsWith("fraction")) return `${sig(v * 100, 3)}%`;
      return `${sig(v, 4)}${unit ? ` ${unit}` : ""}`;
  }
}

export function headlineValue(oid: string, v: number): { big: string; small: string } {
  if (oid === "training_days") {
    if (v < 1) return { big: sig(v * 24, 3), small: "hours" };
    return { big: sig(v, 3), small: "days" };
  }
  if (oid === "gpu_hours") return { big: groupNum(v), small: "GPU-hours" };
  if (oid === "energy_mwh") {
    if (v < 1) return { big: sig(v * 1000, 3), small: "kWh" };
    return { big: sig(v, 3), small: "MWh" };
  }
  if (oid === "cost_per_million_tokens") {
    return { big: money(v), small: "per million tokens" };
  }
  return { big: money(v), small: "" };
}

export const MINOR_STEPS = new Set([
  "training.flops_per_step",
  "training.flops_executed_per_step",
  "training.t_step_nominal",
  "training.t_bubbles",
  "training.t_step",
  "training.wallclock_nominal",
  "econ.power.price_kwh",
  "econ.power.price_ws",
]);

export const ADV_SCALE: Record<string, number> = {
  mfu: 100,
  residual_fraction: 100,
  other_hardware_fraction: 100,
  gpu_power_fraction: 100,
  server_power_fraction: 100,
};

export const ADV_UNIT: Record<string, string> = {
  mfu: "%",
  pue: "x",
  electricity_price: "$ per kWh",
  gpu_price: "$ per GPU",
  useful_life_years: "years",
  residual_fraction: "% of price",
  other_hardware_fraction: "% of GPU price",
  gpu_power_fraction: "% of rating",
  server_power_fraction: "% of GPU power",
};

export const ADV_STEP: Record<string, string> = {
  mfu: "1",
  pue: "0.05",
  electricity_price: "0.005",
  gpu_price: "500",
  useful_life_years: "0.5",
  residual_fraction: "1",
  other_hardware_fraction: "5",
  gpu_power_fraction: "5",
  server_power_fraction: "5",
};
