import { lazy, Suspense } from "preact/compat";
import { useEffect, useMemo, useState } from "preact/hooks";
import { CommandPalette } from "./components/CommandPalette";
import { SplitPane } from "./components/SplitPane";
import { TopBar } from "./components/TopBar";
import { ADV_SCALE } from "./lib/calcFallback";
import { fetchJson } from "./lib/dataCache";
import {
  evaluateCalculator,
  initEngine,
  loadCatalog,
  subscribeEngineStatus,
  type EngineStatus,
} from "./lib/engine";
import { navigateTo, parseHash } from "./lib/router";
import { buildSearchIndex, type SearchItem } from "./lib/searchIndex";
import { applyTheme, readInitialTheme, type ThemeMode } from "./lib/theme";
import type {
  CalculatorEvalResult,
  CalculatorFormState,
  CalculatorModel,
  ExplainersDoc,
  GraphCatalog,
  RouteState,
  ViewId,
} from "./lib/types";
import { StoryView } from "./views/StoryView";

const CalculatorView = lazy(() =>
  import("./views/CalculatorView").then((m) => ({ default: m.CalculatorView }))
);
const CausalDagView = lazy(() =>
  import("./views/CausalDagView").then((m) => ({ default: m.CausalDagView }))
);
const ReferenceView = lazy(() =>
  import("./views/ReferenceView").then((m) => ({ default: m.ReferenceView }))
);
const HeatwaveView = lazy(() =>
  import("./views/HeatwaveView").then((m) => ({ default: m.HeatwaveView }))
);
const LabView = lazy(() => import("./views/LabView").then((m) => ({ default: m.LabView })));

const DEFAULT_FORM: CalculatorFormState = {
  paramsB: 7,
  tokensT: 2,
  gpus: 1024,
  gpu: "H100-SXM",
  adv: {},
  selectedCatalogPreset: "",
};

function computeInputs(
  model: CalculatorModel | null,
  form: CalculatorFormState
): {
  vals: Record<string, number> | null;
  tags: Record<string, string> | null;
  error: string;
} {
  if (!model) return { vals: null, tags: null, error: "" };
  const gpu = model.gpus[form.gpu] || model.gpus["H100-SXM"];
  const vals: Record<string, number> = {
    params: form.paramsB * 1e9,
    tokens: form.tokensT * 1e12,
    n_gpus: form.gpus,
    peak_flops: gpu.peak_flops,
    tdp_w: gpu.tdp_w,
  };
  const tags: Record<string, string> = {
    params: model.tags.user,
    tokens: model.tags.user,
    n_gpus: model.tags.user,
    peak_flops: model.tags.spec,
    tdp_w: model.tags.spec,
  };

  for (const spec of model.inputs) {
    if (spec.id in vals) continue;
    const typed = form.adv[spec.id];
    if (typed !== undefined) {
      vals[spec.id] = typed / (ADV_SCALE[spec.id] || 1);
      tags[spec.id] = model.tags.user;
    } else if (spec.id === "gpu_price") {
      vals[spec.id] = gpu.price_usd;
      tags[spec.id] = model.tags.assumption;
    } else {
      vals[spec.id] = spec.default;
      tags[spec.id] = spec.tag;
    }
  }

  let error = "";
  if (!(vals.params > 0)) error = "Model size must be above zero.";
  else if (!(vals.tokens > 0)) error = "Training data must be above zero.";
  else if (!(vals.n_gpus >= 1)) error = "You need at least one GPU.";
  else if (!(vals.mfu > 0 && vals.mfu <= 1)) error = "GPU speed achieved (MFU) must be between 1% and 100%.";
  else if (!(vals.pue >= 1)) error = "Datacenter overhead (PUE) cannot be below 1.";
  else if (!(vals.useful_life_years > 0)) error = "Years of use must be above zero.";
  else if (!(vals.residual_fraction >= 0 && vals.residual_fraction < 1)) {
    error = "Resale value must be between 0% and 99%.";
  } else {
    for (const k of [
      "electricity_price",
      "gpu_price",
      "other_hardware_fraction",
      "gpu_power_fraction",
      "server_power_fraction",
    ]) {
      if (!(vals[k] >= 0)) {
        error = "Values cannot be negative.";
        break;
      }
    }
  }

  return { vals, tags, error };
}

export function App() {
  const [route, setRoute] = useState<RouteState>(() =>
    parseHash(typeof window !== "undefined" ? window.location.hash : "")
  );
  const [theme, setTheme] = useState<ThemeMode>(() => readInitialTheme());
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [engineStatus, setEngineStatus] = useState<EngineStatus>("idle");
  const [catalog, setCatalog] = useState<GraphCatalog | null>(null);
  const [calcModel, setCalcModel] = useState<CalculatorModel | null>(null);
  const [explainers, setExplainers] = useState<ExplainersDoc["entries"]>([]);
  const [form, setForm] = useState<CalculatorFormState>(DEFAULT_FORM);

  // Sync theme attribute on documentElement
  useEffect(() => {
    applyTheme(theme);
  }, [theme]);

  // Listen to hash changes
  useEffect(() => {
    const onHash = () => setRoute(parseHash(window.location.hash));
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  // Close any active explainer popover whenever CommandPalette opens
  useEffect(() => {
    if (paletteOpen && typeof window !== "undefined") {
      (window as unknown as { GPUStackExplain?: { close?: () => void } }).GPUStackExplain?.close?.();
    }
  }, [paletteOpen]);

  // Global Cmd+K / Ctrl+K shortcut
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((open) => {
          const next = !open;
          if (next && typeof window !== "undefined") {
            (window as unknown as { GPUStackExplain?: { close?: () => void } }).GPUStackExplain?.close?.();
          }
          return next;
        });
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // Subscribe to WASM engine status & load shared lightweight metadata
  useEffect(() => {
    const unsub = subscribeEngineStatus(setEngineStatus);
    loadCatalog().then(setCatalog).catch(() => {});
    fetchJson<CalculatorModel>("calculator-model.json").then(setCalcModel).catch(() => {});
    fetchJson<ExplainersDoc>("explainers.json")
      .then((d) => setExplainers(d.entries || []))
      .catch(() => {});
    return unsub;
  }, []);

  // Lazily initialize Rust/WASM when entering any interactive workbench view (or during idle)
  useEffect(() => {
    const needsWasm =
      route.view === "calculator" ||
      route.view === "graph" ||
      route.view === "reference" ||
      route.splitView === "calculator" ||
      route.splitView === "graph" ||
      route.splitView === "reference";
    if (needsWasm) {
      initEngine();
    } else if (typeof window !== "undefined") {
      const id = window.setTimeout(() => initEngine(), 1200);
      return () => window.clearTimeout(id);
    }
  }, [route.view, route.splitView]);

  const { vals: resolvedVals, tags: resolvedTags, error: validationError } = useMemo(
    () => computeInputs(calcModel, form),
    [calcModel, form]
  );

  const evalResult = useMemo<CalculatorEvalResult | null>(() => {
    if (!calcModel || !resolvedVals || validationError) return null;
    return evaluateCalculator(calcModel, form.gpu, resolvedVals);
  }, [calcModel, resolvedVals, validationError, form.gpu, engineStatus]);

  const searchItems = useMemo(
    () => buildSearchIndex(catalog, explainers),
    [catalog, explainers]
  );

  function handleNavigate(next: Partial<RouteState> & { view: ViewId }) {
    const merged: RouteState = {
      view: next.view,
      splitView: next.splitView !== undefined ? next.splitView : route.splitView,
      targetVar: next.targetVar ?? null,
      scope: next.scope ?? null,
      preset: next.preset ?? null,
      tab: next.tab ?? null,
      term: next.term ?? null,
    };
    setRoute(merged);
    navigateTo(merged);
    if (!merged.splitView && typeof window !== "undefined") {
      window.scrollTo({ top: 0, behavior: "auto" });
    }
  }

  function handleToggleSplit() {
    if (route.splitView) {
      handleNavigate({ ...route, splitView: null });
    } else {
      const rightDefault: ViewId = route.view === "calculator" ? "graph" : "calculator";
      handleNavigate({ ...route, splitView: rightDefault });
    }
  }

  function handleSearchSelect(item: SearchItem) {
    handleNavigate(item.target);
    if (item.anchor) {
      setTimeout(() => {
        const el = document.getElementById(item.anchor!);
        if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
      }, 60);
    }
  }

  function renderView(viewId: ViewId, isSecondaryPane: boolean) {
    switch (viewId) {
      case "story":
        return (
          <StoryView
            catalog={catalog}
            highlightTerm={isSecondaryPane ? null : route.term}
            isSecondaryPane={isSecondaryPane}
            onNavigate={handleNavigate}
          />
        );
      case "calculator":
        return (
          <CalculatorView
            model={calcModel}
            catalog={catalog}
            form={form}
            resolvedVals={resolvedVals}
            resolvedTags={resolvedTags}
            validationError={validationError}
            evalResult={evalResult}
            engineStatus={engineStatus}
            initialPreset={isSecondaryPane ? null : route.preset}
            isSecondaryPane={isSecondaryPane}
            onChangeForm={setForm}
            onNavigate={handleNavigate}
          />
        );
      case "graph":
        return (
          <CausalDagView
            catalog={catalog}
            form={form}
            resolvedVals={resolvedVals}
            evalResult={evalResult}
            engineStatus={engineStatus}
            initialTarget={isSecondaryPane ? null : route.targetVar}
            isSecondaryPane={isSecondaryPane}
            onNavigate={handleNavigate}
          />
        );
      case "reference":
        return (
          <ReferenceView
            catalog={catalog}
            form={form}
            resolvedVals={resolvedVals}
            evalResult={evalResult}
            engineStatus={engineStatus}
            initialScope={isSecondaryPane ? null : route.scope}
            initialVar={isSecondaryPane ? null : route.targetVar}
            initialPreset={isSecondaryPane ? null : route.preset}
            isSecondaryPane={isSecondaryPane}
            onNavigate={handleNavigate}
          />
        );
      case "heatwave":
        return <HeatwaveView isSecondaryPane={isSecondaryPane} />;
      case "lab":
        return <LabView isSecondaryPane={isSecondaryPane} />;
    }
  }

  const fallbackLoader = (
    <div class="view-container">
      <p class="muted">Loading view...</p>
    </div>
  );

  return (
    <div class="app-shell">
      <TopBar
        activeView={route.view}
        splitActive={!!route.splitView}
        theme={theme}
        onSelectView={(v) => handleNavigate({ view: v })}
        onToggleSplit={handleToggleSplit}
        onToggleTheme={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
        onOpenSearch={() => {
          if (typeof window !== "undefined") {
            (window as unknown as { GPUStackExplain?: { close?: () => void } }).GPUStackExplain?.close?.();
          }
          setPaletteOpen(true);
        }}
      />

      <main class={`app-main ${route.splitView ? "is-split" : ""}`}>
        {route.splitView ? (
          <SplitPane
            leftView={route.view}
            rightView={route.splitView}
            onChangeRightView={(v) => handleNavigate({ ...route, splitView: v })}
            onCloseSplit={() => handleNavigate({ ...route, splitView: null })}
            leftContent={<Suspense fallback={fallbackLoader}>{renderView(route.view, false)}</Suspense>}
            rightContent={<Suspense fallback={fallbackLoader}>{renderView(route.splitView, true)}</Suspense>}
          />
        ) : (
          <Suspense fallback={fallbackLoader}>{renderView(route.view, false)}</Suspense>
        )}
      </main>

      {!route.splitView && (
        <footer class="site-footer">
          <span>
            gpu_stack by Cuper | Rust/WASM equation engine + first-principles AI training cost study
          </span>
          <span class="mono">
            {catalog
              ? `${catalog.counts.variables.toLocaleString("en-US")} vars | ${catalog.counts.equations.toLocaleString("en-US")} eqs | ${catalog.counts.systems} scopes`
              : "1,323 vars | 768 eqs | 17 scopes"}
          </span>
        </footer>
      )}

      <CommandPalette
        open={paletteOpen}
        items={searchItems}
        onClose={() => setPaletteOpen(false)}
        onSelect={handleSearchSelect}
      />
    </div>
  );
}
