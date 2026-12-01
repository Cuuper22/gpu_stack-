import { useEffect, useMemo, useState } from "preact/hooks";
import { ProvenanceBadge } from "../components/ProvenanceBadge";
import { TelemetryStrip } from "../components/TelemetryStrip";
import {
  ADV_SCALE,
  ADV_STEP,
  ADV_UNIT,
  MINOR_STEPS,
  formatValue,
  headlineValue,
  money,
  si,
  sig,
} from "../lib/calcFallback";
import {
  calculatorInputsToGraphAssignments,
  runMonteCarlo,
  runSobol,
  type EngineStatus,
} from "../lib/engine";
import type {
  CalculatorEvalResult,
  CalculatorFormState,
  CalculatorModel,
  GraphCatalog,
  MonteCarloResult,
  RouteState,
  SobolResult,
  ViewId,
} from "../lib/types";

const QUICK_RUNS = [
  { label: "Small: 1B on 0.3T tokens, 64 GPUs", paramsB: 1, tokensT: 0.3, gpus: 64 },
  { label: "Medium: 7B on 2T tokens, 1,024 GPUs", paramsB: 7, tokensT: 2, gpus: 1024 },
  { label: "Large: 70B on 2T tokens, 4,096 GPUs", paramsB: 70, tokensT: 2, gpus: 4096 },
];

const OUTPUT_TO_DAG_VAR: Record<string, string> = {
  training_days: "training.wallclock",
  gpu_hours: "training.wallclock",
  energy_mwh: "econ.run.power_cost",
  electricity_cost: "econ.run.power_cost",
  hardware_cost: "econ.run.hw_cost",
  total_cost: "econ.run.total_cost",
  cost_per_million_tokens: "econ.cost.per_token",
};

interface Props {
  model: CalculatorModel | null;
  catalog: GraphCatalog | null;
  form: CalculatorFormState;
  resolvedVals: Record<string, number> | null;
  resolvedTags: Record<string, string> | null;
  validationError: string;
  evalResult: CalculatorEvalResult | null;
  engineStatus: EngineStatus;
  initialPreset: string | null;
  isSecondaryPane?: boolean;
  onChangeForm: (next: CalculatorFormState) => void;
  onNavigate: (route: Partial<RouteState> & { view: ViewId }) => void;
}

export function CalculatorView({
  model,
  catalog,
  form,
  resolvedVals,
  resolvedTags,
  validationError,
  evalResult,
  engineStatus,
  initialPreset,
  isSecondaryPane = false,
  onChangeForm,
  onNavigate,
}: Props) {
  const [openOutput, setOpenOutput] = useState<string | null>("total_cost");
  const [showAllSteps, setShowAllSteps] = useState(false);
  const [sobol, setSobol] = useState<SobolResult | null>(null);
  const [mc, setMc] = useState<MonteCarloResult | null>(null);
  const [sobolSeed, setSobolSeed] = useState(42);
  const [mcSeed, setMcSeed] = useState(42);

  useEffect(() => {
    if (initialPreset && catalog && initialPreset !== form.selectedCatalogPreset) {
      applyCatalogPreset(initialPreset);
    }
  }, [initialPreset, catalog]);

  const byId = useMemo(() => {
    const map: Record<string, CalculatorModel["inputs"][number]> = {};
    if (model) {
      for (const inp of model.inputs) map[inp.id] = inp;
    }
    return map;
  }, [model]);

  const advInputs = useMemo(
    () => (model ? model.inputs.filter((i) => i.advanced && i.id !== "peak_flops" && i.id !== "tdp_w") : []),
    [model]
  );

  const selectedPresetObj = useMemo(
    () => catalog?.presets.find((p) => p.name === form.selectedCatalogPreset) || null,
    [catalog, form.selectedCatalogPreset]
  );

  function applyCatalogPreset(presetName: string) {
    if (!presetName) {
      onChangeForm({ ...form, selectedCatalogPreset: "" });
      return;
    }
    const preset = catalog?.presets.find((p) => p.name === presetName);
    if (!preset) return;
    const next: CalculatorFormState = {
      ...form,
      adv: { ...form.adv },
      selectedCatalogPreset: preset.name,
    };
    const a = preset.assignments || {};
    if (a["arch.params_total_dense"]) next.paramsB = Number((a["arch.params_total_dense"] / 1e9).toPrecision(4));
    if (a["training.total_tokens"]) next.tokensT = Number((a["training.total_tokens"] / 1e12).toPrecision(4));
    if (a["par.n_gpus"]) next.gpus = Math.max(1, Math.round(a["par.n_gpus"]));
    if (a["training.mfu"] && a["training.mfu"] > 0 && a["training.mfu"] <= 1) {
      next.adv.mfu = Number((a["training.mfu"] * 100).toPrecision(4));
    }
    if (a["thermal.dc.pue"] && a["thermal.dc.pue"] >= 1) {
      next.adv.pue = Number(a["thermal.dc.pue"].toPrecision(4));
    }
    if (a["econ.power.price_kwh_peak"] && a["econ.power.price_kwh_peak"] >= 0) {
      next.adv.electricity_price = Number(a["econ.power.price_kwh_peak"].toPrecision(4));
    }
    if (/a100/i.test(preset.name)) next.gpu = "A100-80GB-SXM";
    else if (/h100/i.test(preset.name)) next.gpu = "H100-SXM";
    onChangeForm(next);
  }

  function triggerSobol(seedVal = sobolSeed) {
    if (!resolvedVals || engineStatus !== "ready") return;
    const { assignments, variants } = calculatorInputsToGraphAssignments(resolvedVals);
    const params = [
      {
        name: "gpu.peak_flops_power_limited",
        label: "Effective GPU speed (peak x MFU)",
        lo: assignments["gpu.peak_flops_power_limited"] * 0.5,
        hi: assignments["gpu.peak_flops_power_limited"] * 2.0,
        log_uniform: true,
      },
      {
        name: "arch.params_total_dense",
        label: "Model size (parameters)",
        lo: assignments["arch.params_total_dense"] * 0.5,
        hi: assignments["arch.params_total_dense"] * 2.0,
        log_uniform: true,
      },
      {
        name: "econ.job.capex_rate",
        label: "Hardware and facility amortization rate",
        lo: assignments["econ.job.capex_rate"] * 0.5,
        hi: assignments["econ.job.capex_rate"] * 2.0,
        log_uniform: true,
      },
      {
        name: "thermal.dc.total_power",
        label: "Cluster power draw (including PUE)",
        lo: assignments["thermal.dc.total_power"] * 0.5,
        hi: assignments["thermal.dc.total_power"] * 2.0,
        log_uniform: true,
      },
      {
        name: "econ.power.price_kwh_offpeak",
        label: "Electricity price ($/kWh)",
        lo: Math.max(0.01, assignments["econ.power.price_kwh_offpeak"] * 0.5),
        hi: Math.max(0.02, assignments["econ.power.price_kwh_offpeak"] * 2.0),
        log_uniform: true,
      },
    ];
    const res = runSobol("econ.cost.per_token", { assignments, variants, params, use_log_output: true }, 256, seedVal);
    setSobol(res);
  }

  function triggerMonteCarlo(seedVal = mcSeed) {
    if (!resolvedVals || engineStatus !== "ready") return;
    const { assignments, variants } = calculatorInputsToGraphAssignments(resolvedVals);
    const uncertain = [
      {
        name: "gpu.peak_flops_power_limited",
        distribution: {
          kind: "uniform",
          low: assignments["gpu.peak_flops_power_limited"] * 0.75,
          high: assignments["gpu.peak_flops_power_limited"] * 1.25,
        },
      },
      {
        name: "econ.job.capex_rate",
        distribution: {
          kind: "uniform",
          low: assignments["econ.job.capex_rate"] * 0.85,
          high: assignments["econ.job.capex_rate"] * 1.15,
        },
      },
      {
        name: "econ.power.price_kwh_offpeak",
        distribution: {
          kind: "uniform",
          low: Math.max(0.01, assignments["econ.power.price_kwh_offpeak"] * 0.6),
          high: Math.max(0.02, assignments["econ.power.price_kwh_offpeak"] * 1.6),
        },
      },
    ];
    const res = runMonteCarlo("econ.cost.per_token", { assignments, variants, uncertain }, 1500, seedVal);
    setMc(res);
  }

  // Run initial live WASM Sobol + MC automatically once WASM is ready
  useEffect(() => {
    if (engineStatus === "ready" && resolvedVals && !validationError) {
      triggerSobol(sobolSeed);
      triggerMonteCarlo(mcSeed);
    }
  }, [engineStatus, resolvedVals?.params, resolvedVals?.tokens, resolvedVals?.n_gpus, resolvedVals?.mfu, resolvedVals?.gpu_price, resolvedVals?.electricity_price]);

  const gpuSpec = model ? model.gpus[form.gpu] : null;
  const openSpec = model && openOutput ? model.outputs[openOutput] : null;
  const openSteps = evalResult && openOutput ? evalResult.steps[openOutput] || [] : [];
  const minorCount = openSteps.filter((s) => MINOR_STEPS.has(s.variable)).length;

  return (
    <div class="view-container" id="view-calculator">
      <TelemetryStrip form={form} evalResult={evalResult} engineStatus={engineStatus} />

      <div class="view-header">
        {isSecondaryPane ? <h2>Training cost calculator</h2> : <h1>Training cost calculator</h1>}
        <p>
          Every output below is resolved live from the equation graph in WebAssembly. Click any output card to inspect its causal step chain or jump straight into the full DAG.
        </p>
      </div>

      {!model ? (
        <p class="muted">Loading calculator model...</p>
      ) : (
        <>
          <div class="gsc">
            <div class="gsc-layout">
              <form class="gsc-inputs" novalidate onSubmit={(e) => e.preventDefault()}>
                <div class="gsc-presets" role="group" aria-label="Example runs">
                  {QUICK_RUNS.map((p) => (
                    <button
                      key={p.label}
                      type="button"
                      class="gsc-chip"
                      onClick={() =>
                        onChangeForm({
                          ...form,
                          paramsB: p.paramsB,
                          tokensT: p.tokensT,
                          gpus: p.gpus,
                          selectedCatalogPreset: "",
                        })
                      }
                    >
                      {p.label}
                    </button>
                  ))}
                </div>

                {catalog && (
                  <div class="gsc-catalog-preset">
                    <label class="gsc-label" for="calc-catalog-preset">
                      Model and hardware presets ({catalog.presets.length} in registry)
                    </label>
                    <select
                      id="calc-catalog-preset"
                      value={form.selectedCatalogPreset}
                      onChange={(e) => applyCatalogPreset((e.target as HTMLSelectElement).value)}
                    >
                      <option value="">Custom scenario</option>
                      {catalog.presets.map((p) => (
                        <option key={p.name} value={p.name}>
                          [{p.module}] {p.name}
                        </option>
                      ))}
                    </select>
                    {selectedPresetObj && (
                      <p class="gsc-note">
                        {selectedPresetObj.description}{" "}
                        <a
                          href={`#reference?preset=${encodeURIComponent(selectedPresetObj.name)}`}
                          onClick={(e) => {
                            e.preventDefault();
                            onNavigate({ view: "reference", preset: selectedPresetObj.name });
                          }}
                        >
                          Inspect preset in Reference
                        </a>
                      </p>
                    )}
                  </div>
                )}

                <div class="gsc-basics">
                  <div class="gsc-field">
                    <div class="gsc-field-head">
                      <label class="gsc-label" for="calc-params">Model size</label>
                      <ProvenanceBadge label="you entered" kind="user" />
                    </div>
                    <div class="gsc-input-row">
                      <input
                        id="calc-params"
                        type="number"
                        inputmode="decimal"
                        min="0.001"
                        step="any"
                        value={form.paramsB}
                        onInput={(e) =>
                          onChangeForm({ ...form, paramsB: Number((e.target as HTMLInputElement).value) })
                        }
                      />
                      <span class="gsc-unit">billion parameters</span>
                    </div>
                  </div>

                  <div class="gsc-field">
                    <div class="gsc-field-head">
                      <label class="gsc-label" for="calc-tokens">Training data</label>
                      <ProvenanceBadge label="you entered" kind="user" />
                    </div>
                    <div class="gsc-input-row">
                      <input
                        id="calc-tokens"
                        type="number"
                        inputmode="decimal"
                        min="0.001"
                        step="any"
                        value={form.tokensT}
                        onInput={(e) =>
                          onChangeForm({ ...form, tokensT: Number((e.target as HTMLInputElement).value) })
                        }
                      />
                      <span class="gsc-unit">trillion tokens</span>
                    </div>
                  </div>

                  <div class="gsc-field">
                    <div class="gsc-field-head">
                      <label class="gsc-label" for="calc-gpu">GPU type</label>
                      <ProvenanceBadge label="hardware spec" kind="spec" />
                    </div>
                    <div class="gsc-input-row">
                      <select
                        id="calc-gpu"
                        value={form.gpu}
                        onChange={(e) =>
                          onChangeForm({ ...form, gpu: (e.target as HTMLSelectElement).value })
                        }
                      >
                        {Object.entries(model.gpus).map(([k, spec]) => (
                          <option key={k} value={k}>
                            {spec.label}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>

                  <div class="gsc-field">
                    <div class="gsc-field-head">
                      <label class="gsc-label" for="calc-gpus">Number of GPUs</label>
                      <ProvenanceBadge label="you entered" kind="user" />
                    </div>
                    <div class="gsc-input-row">
                      <input
                        id="calc-gpus"
                        type="number"
                        inputmode="numeric"
                        min="1"
                        step="1"
                        value={form.gpus}
                        onInput={(e) =>
                          onChangeForm({ ...form, gpus: Number((e.target as HTMLInputElement).value) })
                        }
                      />
                      <span class="gsc-unit">GPUs</span>
                    </div>
                  </div>
                </div>

                <details class="gsc-advanced">
                  <summary>Advanced: change the assumptions</summary>
                  <div class="gsc-adv-grid">
                    {advInputs.map((spec) => {
                      const sc = ADV_SCALE[spec.id] || 1;
                      const currentVal = resolvedVals ? resolvedVals[spec.id] * sc : spec.default * sc;
                      const tagText = resolvedTags ? resolvedTags[spec.id] : spec.tag;
                      return (
                        <div class="gsc-field" key={spec.id}>
                          <div class="gsc-field-head">
                            <label class="gsc-label" for={`calc-adv-${spec.id}`}>
                              {spec.label}
                            </label>
                            <ProvenanceBadge label={tagText} />
                          </div>
                          <div class="gsc-input-row">
                            <input
                              id={`calc-adv-${spec.id}`}
                              type="number"
                              inputmode="decimal"
                              step={ADV_STEP[spec.id] || "any"}
                              value={
                                form.adv[spec.id] !== undefined
                                  ? form.adv[spec.id]
                                  : Number(currentVal.toPrecision(6))
                              }
                              onInput={(e) => {
                                const raw = (e.target as HTMLInputElement).value.trim();
                                const nextAdv = { ...form.adv };
                                if (raw === "" || Number.isNaN(Number(raw))) delete nextAdv[spec.id];
                                else nextAdv[spec.id] = Number(raw);
                                onChangeForm({ ...form, adv: nextAdv });
                              }}
                            />
                            <span class="gsc-unit">{ADV_UNIT[spec.id] || ""}</span>
                          </div>
                        </div>
                      );
                    })}
                  </div>

                  {gpuSpec && (
                    <p class="gsc-spec-note">
                      {gpuSpec.label}: {si(gpuSpec.peak_flops, "FLOP/s")} peak (dense BF16),{" "}
                      {gpuSpec.tdp_w} W power rating, {gpuSpec.memory_gb} GB memory. Hardware spec:{" "}
                      {gpuSpec.cite} Price: {gpuSpec.price_note}
                    </p>
                  )}

                  <button
                    type="button"
                    class="inst-btn"
                    onClick={() => onChangeForm({ ...form, adv: {} })}
                  >
                    Reset assumptions to defaults
                  </button>
                </details>
              </form>

              <div class="gsc-results" aria-live="polite">
                {validationError && (
                  <p class="gsc-error" role="alert">
                    {validationError}
                  </p>
                )}

                <div class="gsc-cards">
                  {model.output_order.map((oid) => {
                    const spec = model.outputs[oid];
                    const val = evalResult?.outputs[oid];
                    const h = val !== undefined ? headlineValue(oid, val) : { big: "-", small: "" };
                    const isOpen = openOutput === oid;
                    return (
                      <div class="gsc-card-wrap" key={oid}>
                        <button
                          type="button"
                          class={`gsc-card gsc-card-${oid} ${isOpen ? "is-open" : ""}`}
                          aria-expanded={isOpen}
                          data-output={oid}
                          onClick={() => setOpenOutput(isOpen ? null : oid)}
                        >
                          <span class="gsc-card-label">{spec.label}</span>
                          <span class="gsc-card-big">{h.big}</span>
                          <span class="gsc-card-small">{h.small}</span>
                          <span class="gsc-card-more">What is this made of?</span>
                        </button>
                      </div>
                    );
                  })}
                </div>

                {openOutput && openSpec && evalResult && resolvedVals && resolvedTags && (
                  <div class="gsc-panel" data-testid="calculator-step-chain">
                    <div class="gsc-panel-head">
                      <h3 class="gsc-panel-title">{openSpec.label}: what this is made of</h3>
                      <button
                        type="button"
                        class="inst-btn"
                        onClick={() =>
                          onNavigate({
                            view: "graph",
                            targetVar: OUTPUT_TO_DAG_VAR[openOutput] || "econ.cost.per_token",
                          })
                        }
                      >
                        Inspect in DAG
                      </button>
                    </div>
                    <p class="gsc-panel-intro">
                      Read from the top. Each line is one step of the calculation resolved through the graph, using the lines above it and the inputs below.
                    </p>

                    {minorCount > 0 && (
                      <button
                        type="button"
                        class="inst-btn"
                        onClick={() => setShowAllSteps((s) => !s)}
                      >
                        {showAllSteps
                          ? "Show only the key steps"
                          : `Show the ${minorCount} small steps in between`}
                      </button>
                    )}

                    <ol class="gsc-chain">
                      {openSteps
                        .filter((s) => showAllSteps || !MINOR_STEPS.has(s.variable))
                        .map((s) => {
                          const kindText =
                            s.kind === "graph equation"
                              ? "equation in the model"
                              : s.kind === "setting"
                                ? "setting chosen by the calculator"
                                : "unit conversion";
                          return (
                            <li
                              key={`${s.variable}-${s.equation || "u"}`}
                              class={`gsc-step gsc-step-${s.kind.split(" ")[0]}`}
                            >
                              <span class="gsc-step-label">{s.label}</span>
                              <span class="gsc-step-value">{formatValue(s.value, s.unit)}</span>
                              <span class="gsc-step-formula">= {s.formula}</span>
                              <span class="gsc-step-kind" title={s.equation || ""}>
                                {kindText}
                                {s.equation ? ` (${s.equation})` : ""}
                              </span>
                            </li>
                          );
                        })}
                    </ol>

                    <h4 style={{ margin: "14px 0 6px", fontSize: "14.5px" }}>Inputs used</h4>
                    <ul class="gsc-inputs-used">
                      {openSpec.inputs.map((iid) => {
                        const s = byId[iid];
                        if (!s) return null;
                        return (
                          <li key={iid}>
                            <span class="gsc-in-label">{s.label}</span>
                            <span class="gsc-in-value">{formatValue(resolvedVals[iid], s.unit)}</span>
                            <ProvenanceBadge label={resolvedTags[iid]} />
                          </li>
                        );
                      })}
                    </ul>

                    <details style={{ marginTop: "12px", fontSize: "13.5px" }}>
                      <summary style={{ cursor: "pointer", fontWeight: 600 }}>
                        Other settings held at neutral values
                      </summary>
                      <ul style={{ margin: "6px 0 0", paddingLeft: "18px" }}>
                        {model.neutral_settings.map((n) => (
                          <li key={n.variable}>{n.text}</li>
                        ))}
                      </ul>
                    </details>
                  </div>
                )}

                <p class="gsc-accuracy">{model.accuracy.text}</p>
                <p class="gsc-note">
                  <strong>Not included: </strong>
                  {model.not_included}
                </p>
              </div>
            </div>
          </div>

          {/* Live WASM Sobol Sensitivity & Monte Carlo Uncertainty */}
          <div class="analysis-grid">
            <section class="inst-panel" aria-label="Live Sobol sensitivity" data-testid="sobol-panel">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px", marginBottom: "8px" }}>
                <h2 style={{ margin: 0, fontSize: "17px" }}>Live Sobol sensitivity (WASM)</h2>
                <button
                  type="button"
                  class="inst-btn"
                  id="btn-run-sobol"
                  disabled={engineStatus !== "ready" || Boolean(validationError)}
                  onClick={() => {
                    const nextSeed = sobolSeed + 1;
                    setSobolSeed(nextSeed);
                    triggerSobol(nextSeed);
                  }}
                >
                  Re-run Sobol
                </button>
              </div>
              <p class="muted" style={{ margin: "0 0 12px", fontSize: "13.5px" }}>
                Variance decomposition of <span class="mono">econ.cost.per_token</span> under +/-2x log-uniform perturbations around your current inputs. Dark bar is first-order index S_i; outline is total index S_Ti.
              </p>

              {sobol && !sobol.error && sobol.rows.length > 0 ? (
                <>
                  {sobol.rows.map((r) => {
                    const s1 = Math.max(0, Math.min(1, r.first_order));
                    const st = Math.max(s1, Math.min(1, r.total_order));
                    return (
                      <div class="sobol-row" key={r.var}>
                        <span title={r.var}>{r.label}</span>
                        <div class="sobol-track" aria-label={`${r.label}: ${(r.share * 100).toFixed(1)}% share`}>
                          <div class="sobol-fill-total" style={{ width: `${(st * 100).toFixed(1)}%` }} />
                          <div class="sobol-fill-first" style={{ width: `${(s1 * 100).toFixed(1)}%` }} />
                        </div>
                        <span class="mono" style={{ textAlign: "right" }}>
                          {(r.share * 100).toFixed(1)}%
                        </span>
                      </div>
                    );
                  })}
                  <p class="muted mono" style={{ margin: "10px 0 0", fontSize: "12px" }}>
                    {sobol.n_samples} Sobol base samples | computed in {sobol.elapsedMs?.toFixed(1)} ms in Rust/WASM
                  </p>
                </>
              ) : (
                <p class="muted" style={{ fontSize: "13.5px" }}>
                  {sobol?.error || "Waiting for WASM engine..."}
                </p>
              )}
            </section>

            <section class="inst-panel" aria-label="Live Monte Carlo uncertainty" data-testid="mc-panel">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px", marginBottom: "8px" }}>
                <h2 style={{ margin: 0, fontSize: "17px" }}>Live Monte Carlo uncertainty (WASM)</h2>
                <button
                  type="button"
                  class="inst-btn"
                  id="btn-run-mc"
                  disabled={engineStatus !== "ready" || Boolean(validationError)}
                  onClick={() => {
                    const nextSeed = mcSeed + 1;
                    setMcSeed(nextSeed);
                    triggerMonteCarlo(nextSeed);
                  }}
                >
                  Re-sample
                </button>
              </div>
              <p class="muted" style={{ margin: "0 0 10px", fontSize: "13.5px" }}>
                1,500 draws of <span class="mono">cost per million tokens</span> varying effective GPU speed (+/-25%), hardware cost rate (+/-15%), and power price (-40% to +60%).
              </p>

              {mc && !mc.error && mc.p50 !== null ? (
                <>
                  <div class="mc-stats">
                    <div class="mc-stat">
                      <span class="mc-stat-k">p05</span>
                      <span class="mc-stat-v">{money((mc.p05 || 0) * 1e6)}</span>
                    </div>
                    <div class="mc-stat">
                      <span class="mc-stat-k">Median (p50)</span>
                      <span class="mc-stat-v">{money((mc.p50 || 0) * 1e6)}</span>
                    </div>
                    <div class="mc-stat">
                      <span class="mc-stat-k">p95</span>
                      <span class="mc-stat-v">{money((mc.p95 || 0) * 1e6)}</span>
                    </div>
                    <div class="mc-stat">
                      <span class="mc-stat-k">Mean</span>
                      <span class="mc-stat-v">{money((mc.mean || 0) * 1e6)}</span>
                    </div>
                  </div>

                  {mc.histogram.length > 0 && (() => {
                    const maxCount = Math.max(1, ...mc.histogram.map((b) => b.count));
                    const W = 420;
                    const H = 132;
                    const L = 12;
                    const R = 12;
                    const T = 10;
                    const B = 24;
                    const bw = (W - L - R) / mc.histogram.length;
                    return (
                      <svg
                        viewBox={`0 0 ${W} ${H}`}
                        class="svg-chart-box"
                        role="img"
                        aria-label="Monte Carlo histogram of cost per million tokens"
                      >
                        {mc.histogram.map((bin, idx) => {
                          const bh = ((H - T - B) * bin.count) / maxCount;
                          return (
                            <rect
                              key={idx}
                              x={(L + idx * bw + 1).toFixed(1)}
                              y={(H - B - bh).toFixed(1)}
                              width={Math.max(2, bw - 2).toFixed(1)}
                              height={bh.toFixed(1)}
                              fill="var(--accent-primary)"
                              opacity="0.82"
                            >
                              <title>
                                {money(bin.lo * 1e6)} to {money(bin.hi * 1e6)}: {bin.count} draws
                              </title>
                            </rect>
                          );
                        })}
                        <text x={L} y={H - 6} class="lab-axis">
                          {money(mc.histogram[0].lo * 1e6)}
                        </text>
                        <text x={W - R} y={H - 6} text-anchor="end" class="lab-axis">
                          {money(mc.histogram[mc.histogram.length - 1].hi * 1e6)} / M tok
                        </text>
                      </svg>
                    );
                  })()}

                  <p class="muted mono" style={{ margin: "8px 0 0", fontSize: "12px" }}>
                    {mc.sample_count} draws ({mc.failure_count} failed) | computed in {mc.elapsedMs?.toFixed(1)} ms in Rust/WASM
                  </p>
                </>
              ) : (
                <p class="muted" style={{ fontSize: "13.5px" }}>
                  {mc?.error || "Waiting for WASM engine..."}
                </p>
              )}
            </section>
          </div>
        </>
      )}
    </div>
  );
}
