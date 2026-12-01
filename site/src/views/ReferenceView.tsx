import { useEffect, useMemo, useState } from "preact/hooks";
import { ProvenanceBadge } from "../components/ProvenanceBadge";
import { TelemetryStrip } from "../components/TelemetryStrip";
import { sig } from "../lib/calcFallback";
import {
  calculatorInputsToGraphAssignments,
  resolveTarget,
  runSweep1d,
  type EngineStatus,
} from "../lib/engine";
import type {
  CalculatorEvalResult,
  CalculatorFormState,
  CatalogEq,
  CatalogVar,
  GraphCatalog,
  ResolveResult,
  RouteState,
  SweepResult,
  ViewId,
} from "../lib/types";

type RefTab = "variables" | "equations" | "presets";

interface Props {
  catalog: GraphCatalog | null;
  form: CalculatorFormState;
  resolvedVals: Record<string, number> | null;
  evalResult: CalculatorEvalResult | null;
  engineStatus: EngineStatus;
  initialScope: string | null;
  initialVar: string | null;
  initialPreset: string | null;
  isSecondaryPane?: boolean;
  onNavigate: (route: Partial<RouteState> & { view: ViewId }) => void;
}

export function ReferenceView({
  catalog,
  form,
  resolvedVals,
  evalResult,
  engineStatus,
  initialScope,
  initialVar,
  initialPreset,
  isSecondaryPane = false,
  onNavigate,
}: Props) {
  const [activeScope, setActiveScope] = useState<string>(initialScope || "all");
  const [tab, setTab] = useState<RefTab>(initialPreset ? "presets" : "variables");
  const [query, setQuery] = useState("");
  const [selectedVarName, setSelectedVarName] = useState<string>(initialVar || "econ.cost.per_token");
  const [selectedEqName, setSelectedEqName] = useState<string | null>(null);
  const [selectedPresetName, setSelectedPresetName] = useState<string | null>(initialPreset);
  const [evalPreset, setEvalPreset] = useState<string>("");
  const [overridesText, setOverridesText] = useState<string>("{}");
  const [evalOutput, setEvalOutput] = useState<ResolveResult | null>(null);
  const [sweepVar, setSweepVar] = useState<string>("");
  const [sweepResult, setSweepResult] = useState<SweepResult | null>(null);
  const [pageLimit, setPageLimit] = useState(60);

  useEffect(() => {
    if (initialScope) setActiveScope(initialScope);
    if (initialVar) {
      setTab("variables");
      setSelectedVarName(initialVar);
    }
    if (initialPreset) {
      setTab("presets");
      setSelectedPresetName(initialPreset);
    }
  }, [initialScope, initialVar, initialPreset]);

  const varByName = useMemo(() => {
    const m = new Map<string, CatalogVar>();
    if (catalog) for (const v of catalog.variables) m.set(v.name, v);
    return m;
  }, [catalog]);

  const eqByName = useMemo(() => {
    const m = new Map<string, CatalogEq>();
    if (catalog) for (const e of catalog.equations) m.set(e.name, e);
    return m;
  }, [catalog]);

  const filteredVars = useMemo(() => {
    if (!catalog) return [];
    const q = query.trim().toLowerCase();
    return catalog.variables.filter((v) => {
      if (activeScope !== "all" && v.scope !== activeScope) return false;
      if (!q) return true;
      return (
        v.name.toLowerCase().includes(q) ||
        v.symbol.toLowerCase().includes(q) ||
        v.units.toLowerCase().includes(q) ||
        v.description.toLowerCase().includes(q)
      );
    });
  }, [catalog, activeScope, query]);

  const filteredEqs = useMemo(() => {
    if (!catalog) return [];
    const q = query.trim().toLowerCase();
    return catalog.equations.filter((e) => {
      if (activeScope !== "all" && e.scope !== activeScope) return false;
      if (!q) return true;
      return (
        e.name.toLowerCase().includes(q) ||
        e.lhs.toLowerCase().includes(q) ||
        e.rhs.toLowerCase().includes(q) ||
        e.description.toLowerCase().includes(q)
      );
    });
  }, [catalog, activeScope, query]);

  const filteredPresets = useMemo(() => {
    if (!catalog) return [];
    const q = query.trim().toLowerCase();
    return catalog.presets.filter((p) => {
      if (!q) return true;
      return (
        p.name.toLowerCase().includes(q) ||
        p.module.toLowerCase().includes(q) ||
        p.description.toLowerCase().includes(q)
      );
    });
  }, [catalog, query]);

  const activeVar = useMemo(() => {
    if (!catalog) return null;
    return varByName.get(selectedVarName) || filteredVars[0] || catalog.variables[0] || null;
  }, [catalog, varByName, selectedVarName, filteredVars]);

  const activeEq = useMemo(() => {
    if (!catalog) return null;
    if (selectedEqName && eqByName.has(selectedEqName)) return eqByName.get(selectedEqName)!;
    if (activeVar && activeVar.defined_by.length > 0) return eqByName.get(activeVar.defined_by[0]) || null;
    return filteredEqs[0] || null;
  }, [catalog, selectedEqName, eqByName, activeVar, filteredEqs]);

  const activePreset = useMemo(() => {
    if (!catalog || !selectedPresetName) return null;
    return catalog.presets.find((p) => p.name === selectedPresetName) || null;
  }, [catalog, selectedPresetName]);

  const upstreamVars = useMemo(() => {
    if (!activeVar || !catalog) return [];
    const set = new Set<string>();
    for (const eqName of activeVar.defined_by) {
      const eq = eqByName.get(eqName);
      if (eq) for (const r of eq.rhs_vars) set.add(r);
    }
    return Array.from(set);
  }, [activeVar, catalog, eqByName]);

  const downstreamVars = useMemo(() => {
    if (!activeVar || !catalog) return [];
    const set = new Set<string>();
    for (const eqName of activeVar.used_in) {
      const eq = eqByName.get(eqName);
      if (eq?.lhs_var) set.add(eq.lhs_var);
    }
    return Array.from(set);
  }, [activeVar, catalog, eqByName]);

  function runInlineEval() {
    if (!activeVar || engineStatus !== "ready") return;
    let userOverrides: Record<string, number> = {};
    try {
      const parsed = JSON.parse(overridesText || "{}");
      if (parsed && typeof parsed === "object") userOverrides = parsed;
    } catch {
      setEvalOutput({
        target: activeVar.name,
        unit: activeVar.units,
        value: null,
        trace: [],
        values: {},
        missing: [],
        violated_constraints: [],
        violated_approximation_validity: [],
        error: "Overrides must be valid JSON like {\"par.n_gpus\": 2048}",
      });
      return;
    }

    const base = resolvedVals
      ? calculatorInputsToGraphAssignments(resolvedVals)
      : { assignments: {}, variants: {} };
    const merged = evalPreset ? userOverrides : { ...base.assignments, ...userOverrides };
    const res = resolveTarget(activeVar.name, merged, base.variants, evalPreset || null);
    setEvalOutput(res);

    // Pick a default sweep variable from resolved values or upstream
    const candidate =
      sweepVar && merged[sweepVar] > 0
        ? sweepVar
        : upstreamVars.find((u) => merged[u] > 0) ||
          Object.keys(merged).find((k) => merged[k] > 0) ||
          "";
    if (candidate) {
      setSweepVar(candidate);
      const val = merged[candidate];
      if (val && val > 0) {
        const sw = runSweep1d(activeVar.name, candidate, val * 0.5, val * 2.0, 20, merged, base.variants);
        setSweepResult(sw.error ? null : sw);
      } else {
        setSweepResult(null);
      }
    } else {
      setSweepResult(null);
    }
  }

  useEffect(() => {
    setEvalOutput(null);
    setSweepResult(null);
    setSweepVar("");
  }, [activeVar?.name]);

  return (
    <div class="view-container" id="view-reference">
      <TelemetryStrip form={form} evalResult={evalResult} engineStatus={engineStatus} />

      <div class="view-header">
        {isSecondaryPane ? <h2>Model reference explorer</h2> : <h1>Model reference explorer</h1>}
        <p>
          Auto-generated from the compiled equation graph:{" "}
          <span class="mono">
            {catalog ? `${catalog.counts.variables.toLocaleString("en-US")} variables, ${catalog.counts.equations.toLocaleString("en-US")} equations, ${catalog.counts.systems} scopes, ${catalog.counts.presets} presets` : "loading..."}
          </span>
          . Inspect formulas, citations, causal neighbors, and evaluate any quantity live in WebAssembly.
        </p>
      </div>

      {!catalog ? (
        <p class="muted">Loading graph catalog...</p>
      ) : (
        <div class="ref-layout">
          {/* Left sidebar: 17 scopes */}
          <aside class="ref-scopes" aria-label="Model scopes" data-testid="reference-scope-list">
            <p class="story-rail-title" style={{ marginBottom: "8px" }}>
              Scopes ({catalog.scopes.length})
            </p>
            <ul class="ref-scope-list">
              <li>
                <button
                  type="button"
                  class={`ref-scope-btn ${activeScope === "all" ? "is-active" : ""}`}
                  onClick={() => {
                    setActiveScope("all");
                    setPageLimit(60);
                  }}
                >
                  <span>All scopes</span>
                  <span class="ref-scope-meta">{catalog.counts.variables}</span>
                </button>
              </li>
              {catalog.scopes.map((sc) => (
                <li key={sc.scope}>
                  <button
                    type="button"
                    class={`ref-scope-btn ${activeScope === sc.scope ? "is-active" : ""}`}
                    data-scope={sc.scope}
                    onClick={() => {
                      setActiveScope(sc.scope);
                      setPageLimit(60);
                    }}
                  >
                    <span style={{ display: "flex", flexDirection: "column", gap: "2px", minWidth: 0 }}>
                      <span class="mono" style={{ fontSize: "12.5px" }}>{sc.scope}</span>
                      {sc.tier === "circuit_reference" && (
                        <ProvenanceBadge label="circuit_reference" kind="assumption" />
                      )}
                    </span>
                    <span class="ref-scope-meta">
                      {sc.var_count}v/{sc.eq_count}e
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          </aside>

          {/* Center: Filterable table */}
          <section style={{ minWidth: 0 }}>
            <div style={{ display: "flex", flexWrap: "wrap", gap: "8px", alignItems: "center", marginBottom: "10px" }}>
              <input
                id="reference-search"
                type="search"
                class="inst-input"
                style={{ flex: "1 1 200px" }}
                placeholder="Filter by name, symbol, formula, or unit..."
                value={query}
                onInput={(e) => {
                  setQuery((e.target as HTMLInputElement).value);
                  setPageLimit(60);
                }}
                aria-label="Filter reference table"
              />
              <div role="tablist" aria-label="Reference catalog kind" style={{ display: "flex", flexWrap: "wrap", gap: "4px" }}>
                <button
                  type="button"
                  role="tab"
                  aria-selected={tab === "variables"}
                  class={`tb-btn ${tab === "variables" ? "is-active" : ""}`}
                  aria-pressed={tab === "variables"}
                  onClick={() => setTab("variables")}
                >
                  Variables ({filteredVars.length})
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={tab === "equations"}
                  class="tb-btn"
                  aria-pressed={tab === "equations"}
                  onClick={() => setTab("equations")}
                >
                  Equations ({filteredEqs.length})
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={tab === "presets"}
                  class="tb-btn"
                  aria-pressed={tab === "presets"}
                  onClick={() => setTab("presets")}
                >
                  Presets ({filteredPresets.length})
                </button>
              </div>
            </div>

            <div class="ref-table-wrap">
              {tab === "variables" && (
                <table class="ref-table" data-testid="reference-vars-table">
                  <thead>
                    <tr>
                      <th>Variable</th>
                      <th>Units</th>
                      <th>Scope</th>
                      <th>Kind</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredVars.slice(0, pageLimit).map((v) => (
                      <tr
                        key={v.name}
                        class={activeVar?.name === v.name ? "is-selected" : ""}
                        onClick={() => {
                          setSelectedVarName(v.name);
                          setSelectedEqName(v.defined_by[0] || null);
                        }}
                      >
                        <td class="mono" style={{ fontSize: "12.5px", fontWeight: 600 }}>
                          {v.name}
                        </td>
                        <td class="mono muted" style={{ fontSize: "12px" }}>
                          {v.units || "1"}
                        </td>
                        <td class="mono" style={{ fontSize: "12px" }}>
                          {v.scope}
                        </td>
                        <td class="muted" style={{ fontSize: "12px" }}>
                          {v.is_constant ? "CONSTANT" : v.defined_by.length > 0 ? "DERIVED" : "ROOT"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}

              {tab === "equations" && (
                <table class="ref-table">
                  <thead>
                    <tr>
                      <th>Equation</th>
                      <th>Formula</th>
                      <th>Role</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredEqs.slice(0, pageLimit).map((eq) => (
                      <tr
                        key={eq.name}
                        class={activeEq?.name === eq.name ? "is-selected" : ""}
                        onClick={() => {
                          setSelectedEqName(eq.name);
                          if (eq.lhs_var) setSelectedVarName(eq.lhs_var);
                        }}
                      >
                        <td class="mono" style={{ fontSize: "12px", fontWeight: 600 }}>
                          {eq.name}
                        </td>
                        <td class="mono muted" style={{ fontSize: "12px", maxWidth: "240px", overflowWrap: "anywhere" }}>
                          {eq.lhs} = {eq.rhs.slice(0, 56)}
                          {eq.rhs.length > 56 ? "..." : ""}
                        </td>
                        <td class="mono" style={{ fontSize: "11.5px" }}>
                          {eq.role}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}

              {tab === "presets" && (
                <table class="ref-table">
                  <thead>
                    <tr>
                      <th>Preset</th>
                      <th>Module</th>
                      <th>Values</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredPresets.map((p) => (
                      <tr
                        key={p.name}
                        class={activePreset?.name === p.name ? "is-selected" : ""}
                        onClick={() => setSelectedPresetName(p.name)}
                      >
                        <td class="mono" style={{ fontSize: "12.5px", fontWeight: 600 }}>
                          {p.name}
                        </td>
                        <td class="mono muted" style={{ fontSize: "12px" }}>
                          {p.module}
                        </td>
                        <td class="mono" style={{ fontSize: "12px" }}>
                          {Object.keys(p.assignments).length}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>

            {((tab === "variables" && filteredVars.length > pageLimit) ||
              (tab === "equations" && filteredEqs.length > pageLimit)) && (
              <div style={{ marginTop: "10px" }}>
                <button type="button" class="inst-btn" onClick={() => setPageLimit((n) => n + 80)}>
                  Show more rows
                </button>
              </div>
            )}
          </section>

          {/* Right: Detail Inspector + Inline WASM Evaluator */}
          <aside class="ref-inspector" aria-label="Detail inspector" data-testid="reference-inspector">
            {tab === "presets" && activePreset ? (
              <>
                <div style={{ display: "flex", gap: "6px", alignItems: "center" }}>
                  <ProvenanceBadge label={activePreset.module} kind="spec" />
                  <ProvenanceBadge label={`${Object.keys(activePreset.assignments).length} assignments`} kind="simulated" />
                </div>
                <h3 class="mono" style={{ margin: 0, fontSize: "15px" }}>
                  {activePreset.name}
                </h3>
                <p style={{ margin: 0, fontSize: "14px" }}>{activePreset.description}</p>
                {activePreset.source && (
                  <p class="muted" style={{ margin: 0, fontSize: "13px" }}>
                    Source: {activePreset.source}
                  </p>
                )}
                <div class="ref-formula-box">
                  {Object.entries(activePreset.assignments).map(([k, v]) => (
                    <div key={k}>
                      {k} = {sig(v, 5)}
                    </div>
                  ))}
                  {Object.keys(activePreset.assignments).length === 0 && (
                    <div>Variant selector preset: {JSON.stringify(activePreset.variants)}</div>
                  )}
                </div>
                <button
                  type="button"
                  class="inst-btn is-primary"
                  onClick={() => onNavigate({ view: "calculator", preset: activePreset.name })}
                >
                  Apply preset in Calculator
                </button>
              </>
            ) : activeVar ? (
              <>
                <div style={{ display: "flex", flexWrap: "wrap", gap: "6px", alignItems: "center" }}>
                  <ProvenanceBadge label={activeVar.scope} kind="simulated" />
                  {activeVar.scope === "memory_cell" && (
                    <ProvenanceBadge label="circuit_reference" kind="assumption" />
                  )}
                  <ProvenanceBadge label={activeVar.units || "dimensionless"} kind="spec" />
                  {activeVar.default_variant && (
                    <ProvenanceBadge label={`default: ${activeVar.default_variant}`} kind="user" />
                  )}
                </div>

                <div>
                  <h3 class="mono" style={{ margin: "0 0 4px", fontSize: "15.5px", overflowWrap: "anywhere" }}>
                    {activeVar.name}
                  </h3>
                  <p class="muted mono" style={{ margin: 0, fontSize: "12.5px" }}>
                    symbol: {activeVar.symbol} | kind: {activeVar.kind}
                    {activeVar.constant_value !== null ? ` | exact value: ${sig(activeVar.constant_value, 6)}` : ""}
                  </p>
                </div>

                {activeVar.description && (
                  <p style={{ margin: 0, fontSize: "14px" }}>{activeVar.description}</p>
                )}

                {activeEq && (
                  <div>
                    <span class="telemetry-label">
                      Equation ({activeEq.role}
                      {activeEq.variant ? ` | ${activeEq.variant}` : ""})
                    </span>
                    <div class="ref-formula-box" style={{ marginTop: "4px" }}>
                      {activeEq.lhs} = {activeEq.rhs}
                    </div>
                    {activeEq.description && (
                      <p class="muted" style={{ margin: "6px 0 0", fontSize: "13px" }}>
                        {activeEq.description}
                      </p>
                    )}
                  </div>
                )}

                <div>
                  <span class="telemetry-label">Upstream dependencies ({upstreamVars.length})</span>
                  <div class="ref-link-list" style={{ marginTop: "6px" }}>
                    {upstreamVars.length === 0 ? (
                      <span class="muted" style={{ fontSize: "13px" }}>Root input or constant</span>
                    ) : (
                      upstreamVars.map((u) => (
                        <button
                          key={u}
                          type="button"
                          class="ref-var-link"
                          onClick={() => {
                            setTab("variables");
                            setSelectedVarName(u);
                            setSelectedEqName(varByName.get(u)?.defined_by[0] || null);
                          }}
                        >
                          {u}
                        </button>
                      ))
                    )}
                  </div>
                </div>

                <div>
                  <span class="telemetry-label">Downstream dependents ({downstreamVars.length})</span>
                  <div class="ref-link-list" style={{ marginTop: "6px" }}>
                    {downstreamVars.length === 0 ? (
                      <span class="muted" style={{ fontSize: "13px" }}>Leaf output</span>
                    ) : (
                      downstreamVars.slice(0, 14).map((d) => (
                        <button
                          key={d}
                          type="button"
                          class="ref-var-link"
                          onClick={() => {
                            setTab("variables");
                            setSelectedVarName(d);
                            setSelectedEqName(varByName.get(d)?.defined_by[0] || null);
                          }}
                        >
                          {d}
                        </button>
                      ))
                    )}
                  </div>
                </div>

                {/* Inline Live WASM Evaluator */}
                <div style={{ borderTop: "1px solid var(--border-hairline)", paddingTop: "12px" }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px", marginBottom: "8px" }}>
                    <span class="telemetry-label" style={{ fontWeight: 700, color: "var(--ink-primary)" }}>
                      Inline live WASM evaluator
                    </span>
                    <button
                      type="button"
                      class="inst-btn"
                      onClick={() => onNavigate({ view: "graph", targetVar: activeVar.name })}
                    >
                      Open in DAG
                    </button>
                  </div>

                  <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1fr)", gap: "8px" }}>
                    <select
                      class="inst-select"
                      style={{ width: "100%", maxWidth: "100%", minWidth: 0 }}
                      aria-label="Preset for inline evaluation"
                      value={evalPreset}
                      onChange={(e) => setEvalPreset((e.target as HTMLSelectElement).value)}
                    >
                      <option value="">Use active Calculator scenario</option>
                      {catalog.presets.map((p) => (
                        <option key={p.name} value={p.name}>
                          Preset: {p.name}
                        </option>
                      ))}
                    </select>

                    <input
                      type="text"
                      class="inst-input mono"
                      aria-label="JSON numeric overrides"
                      value={overridesText}
                      onInput={(e) => setOverridesText((e.target as HTMLInputElement).value)}
                      placeholder='{"par.n_gpus": 2048}'
                    />

                    <button
                      type="button"
                      class="inst-btn is-primary"
                      id="btn-ref-eval"
                      disabled={engineStatus !== "ready"}
                      onClick={runInlineEval}
                    >
                      {engineStatus === "ready" ? "Evaluate in WASM" : "Loading WASM..."}
                    </button>
                  </div>

                  {evalOutput && (
                    <div style={{ marginTop: "10px" }} data-testid="ref-eval-result">
                      {evalOutput.error ? (
                        <p class="gsc-error" style={{ fontSize: "13px" }}>
                          {evalOutput.error}
                        </p>
                      ) : (
                        <>
                          <div class="ref-formula-box">
                            <strong>
                              {evalOutput.value !== null ? sig(evalOutput.value, 6) : "unresolved"}
                            </strong>{" "}
                            {evalOutput.unit}
                            <div class="muted" style={{ fontSize: "11.5px", marginTop: "4px" }}>
                              Resolved via {evalOutput.trace.length} graph steps
                            </div>
                          </div>

                          {sweepResult && sweepResult.points.some((p) => p.y !== null) && (() => {
                            const pts = sweepResult.points.filter((p): p is { x: number; y: number } => p.y !== null && Number.isFinite(p.y));
                            if (pts.length < 2) return null;
                            const xs = pts.map((p) => p.x);
                            const ys = pts.map((p) => p.y);
                            const x0 = Math.min(...xs);
                            const x1 = Math.max(...xs);
                            const y0 = Math.min(...ys);
                            const y1 = Math.max(...ys);
                            const W = 320;
                            const H = 110;
                            const L = 12;
                            const R = 12;
                            const T = 10;
                            const B = 22;
                            const X = (v: number) => L + ((W - L - R) * (v - x0)) / Math.max(1e-30, x1 - x0);
                            const Y = (v: number) => T + (H - T - B) * (1 - (v - y0) / Math.max(1e-30, y1 - y0));
                            return (
                              <div style={{ marginTop: "10px" }}>
                                <span class="telemetry-label">
                                  1D sweep vs {sweepResult.sweep_var} (0.5x to 2x)
                                </span>
                                <svg viewBox={`0 0 ${W} ${H}`} class="svg-chart-box" style={{ marginTop: "4px" }}>
                                  <polyline
                                    fill="none"
                                    stroke="var(--accent-signal)"
                                    stroke-width="2"
                                    points={pts.map((p) => `${X(p.x).toFixed(1)},${Y(p.y).toFixed(1)}`).join(" ")}
                                  />
                                  <text x={L} y={H - 5} class="lab-axis">
                                    {sig(x0, 3)}
                                  </text>
                                  <text x={W - R} y={H - 5} text-anchor="end" class="lab-axis">
                                    {sig(x1, 3)}
                                  </text>
                                </svg>
                              </div>
                            );
                          })()}
                        </>
                      )}
                    </div>
                  )}
                </div>

                {(activeVar.references.length > 0 || (activeEq && activeEq.references.length > 0)) && (
                  <div style={{ borderTop: "1px solid var(--border-hairline)", paddingTop: "10px" }}>
                    <span class="telemetry-label">References</span>
                    <ul style={{ margin: "6px 0 0", paddingLeft: "18px", fontSize: "12.5px", color: "var(--ink-secondary)" }}>
                      {[...activeVar.references, ...(activeEq?.references || [])].slice(0, 5).map((r, i) => (
                        <li key={i}>{r.citation || r.source || JSON.stringify(r)}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </>
            ) : null}
          </aside>
        </div>
      )}
    </div>
  );
}
