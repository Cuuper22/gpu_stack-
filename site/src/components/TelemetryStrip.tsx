import { money, sig } from "../lib/calcFallback";
import type { EngineStatus } from "../lib/engine";
import type { CalculatorEvalResult, CalculatorFormState } from "../lib/types";

interface Props {
  form: CalculatorFormState;
  evalResult: CalculatorEvalResult | null;
  engineStatus: EngineStatus;
}

export function TelemetryStrip({ form, evalResult, engineStatus }: Props) {
  const out = evalResult?.outputs;
  const days = out ? (out.training_days < 1 ? `${sig(out.training_days * 24, 3)} h` : `${sig(out.training_days, 3)} d`) : "...";
  const energy = out ? `${sig(out.energy_mwh, 3)} MWh` : "...";
  const total = out ? money(out.total_cost) : "...";
  const perM = out ? `${money(out.cost_per_million_tokens)} / M tok` : "...";
  const gpuShort = form.gpu.replace("-80GB", "").replace("-SXM", "");

  const isWasm = engineStatus === "ready";
  const badgeText = isWasm
    ? "WASM ready"
    : engineStatus === "loading"
      ? "WASM loading"
      : "JS fallback";

  return (
    <div class="telemetry-strip" role="status" aria-label="Live training estimate telemetry" data-testid="telemetry-strip">
      <div class="telemetry-group">
        <span class="telemetry-item">
          <span class="telemetry-label">Run</span>
          <strong>
            {form.paramsB}B / {form.tokensT}T tok / {Math.round(form.gpus).toLocaleString("en-US")}x {gpuShort}
          </strong>
        </span>
        <span class="telemetry-sep" aria-hidden="true">|</span>
        <span class="telemetry-item">
          <span class="telemetry-label">Time</span>
          <strong>{days}</strong>
        </span>
        <span class="telemetry-item">
          <span class="telemetry-label">Energy</span>
          <strong>{energy}</strong>
        </span>
        <span class="telemetry-item">
          <span class="telemetry-label">Total</span>
          <strong>{total}</strong>
        </span>
        <span class="telemetry-item">
          <span class="telemetry-label">Rate</span>
          <strong>{perM}</strong>
        </span>
      </div>
      <div class="telemetry-group">
        <span class={`engine-badge ${isWasm ? "is-wasm" : "is-js"}`} data-testid="engine-status-badge">
          {badgeText}
        </span>
        {evalResult && (
          <span class="telemetry-item muted" title="Last evaluation time">
            {evalResult.evalUs} us
          </span>
        )}
      </div>
    </div>
  );
}
