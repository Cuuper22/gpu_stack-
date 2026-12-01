import { describe, expect, it, beforeAll } from "vitest";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { evaluateCalculatorModel } from "../src/lib/calcFallback";
import * as wasm from "../src/wasm/pkg/gpu_stack_wasm.js";
import type { CalculatorModel } from "../src/lib/types";

const here = path.dirname(fileURLToPath(import.meta.url));
const siteRoot = path.resolve(here, "..");
const model: CalculatorModel = JSON.parse(
  readFileSync(path.join(siteRoot, "public", "data", "calculator-model.json"), "utf8")
);

beforeAll(() => {
  const bytes = readFileSync(path.join(siteRoot, "src", "wasm", "pkg", "gpu_stack_wasm_bg.wasm"));
  wasm.initSync({ module: bytes });
});

describe("Calculator model and JS/WASM parity", () => {
  it("has the expected schema and 3 Python golden test cases", () => {
    expect(model.tests.length).toBe(3);
    expect(model.output_order).toEqual(Object.keys(model.outputs));
    expect(model.accuracy.text).toMatch(/Checked against 27 published training runs/);
    for (const oid of model.output_order) {
      expect(model.outputs[oid].chain.length).toBeGreaterThan(0);
    }
  });

  for (const [i, t] of model.tests.entries()) {
    it(`case ${i + 1} (${t.name}): JS fallback matches Python golden (< 1e-9)`, () => {
      const { outputs } = evaluateCalculatorModel(model, t.inputs);
      for (const [k, expected] of Object.entries(t.expected)) {
        const got = outputs[k];
        const rel = Math.abs(got - expected) / Math.max(Math.abs(expected), 1e-300);
        expect(rel, `${k}: js ${got} vs python ${expected}`).toBeLessThan(1e-9);
      }
    });

    it(`case ${i + 1} (${t.name}): Rust WASM matches Python golden (< 1e-9)`, () => {
      const gpuName = t.inputs.peak_flops < 500e12 ? "A100-80GB-SXM" : "H100-SXM";
      const out = JSON.parse(
        wasm.evaluate_calculator_json(JSON.stringify({ ...t.inputs, gpu: gpuName }))
      ) as Record<string, number>;
      expect(out.error).toBeUndefined();
      for (const [k, expected] of Object.entries(t.expected)) {
        const got = out[k];
        const rel = Math.abs(got - expected) / Math.max(Math.abs(expected), 1e-300);
        expect(rel, `${k}: wasm ${got} vs python ${expected}`).toBeLessThan(1e-9);
      }
    });
  }

  it("last step of each chain equals the output", () => {
    const { outputs, steps } = evaluateCalculatorModel(model, model.tests[0].inputs);
    for (const oid of model.output_order) {
      const last = steps[oid][steps[oid].length - 1];
      const rel = Math.abs(last.value - outputs[oid]) / Math.abs(outputs[oid]);
      expect(rel).toBeLessThan(1e-9);
    }
  });

  it("more GPUs halves training time without changing cost per million tokens", () => {
    const base = { ...model.tests[0].inputs };
    const more = { ...base, n_gpus: base.n_gpus * 2 };
    const a = evaluateCalculatorModel(model, base).outputs;
    const b = evaluateCalculatorModel(model, more).outputs;
    expect(Math.abs(a.training_days / b.training_days - 2)).toBeLessThan(1e-9);
    expect(Math.abs(a.cost_per_million_tokens / b.cost_per_million_tokens - 1)).toBeLessThan(1e-9);
  });

  it("exposes live WASM resolve, causal cone, Sobol, Monte Carlo, and 1D sweep", () => {
    const resolved = JSON.parse(wasm.resolve_json("par.bpp", "{}", "{}", undefined));
    expect(resolved.value).toBe(2.0);

    const cone = JSON.parse(wasm.causal_cone_json("econ.cost.per_token", "{}", "{}"));
    expect(cone.nodes.length).toBeGreaterThan(5);
    expect(cone.edges.length).toBeGreaterThan(4);

    const sobol = JSON.parse(
      wasm.sobol_sensitivity_json(
        "econ.gpu.hourly_amortized",
        JSON.stringify({
          "econ.gpu.capex": 55875,
          "econ.asset.residual_fraction": 0.05,
          "econ.asset.useful_life": 5.5 * 365.25 * 86400,
        }),
        64,
        42n
      )
    );
    expect(sobol.rows.length).toBeGreaterThan(0);

    const mc = JSON.parse(
      wasm.monte_carlo_json(
        "econ.gpu.hourly_amortized",
        JSON.stringify({
          "econ.gpu.capex": 55875,
          "econ.asset.residual_fraction": 0.05,
          "econ.asset.useful_life": 5.5 * 365.25 * 86400,
        }),
        200,
        42n
      )
    );
    expect(mc.p50).toBeGreaterThan(0);
    expect(mc.histogram.length).toBeGreaterThan(0);

    const sweep = JSON.parse(
      wasm.sweep_1d_json(
        "econ.gpu.hourly_amortized",
        "econ.gpu.capex",
        30000,
        60000,
        10,
        JSON.stringify({
          "econ.asset.residual_fraction": 0.05,
          "econ.asset.useful_life": 5.5 * 365.25 * 86400,
        }),
        "{}"
      )
    );
    expect(sweep.points.length).toBe(10);
  });
});
