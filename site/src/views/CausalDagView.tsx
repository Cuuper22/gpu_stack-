import { useEffect, useMemo, useRef, useState } from "preact/hooks";
import { ProvenanceBadge } from "../components/ProvenanceBadge";
import { TelemetryStrip } from "../components/TelemetryStrip";
import { sig } from "../lib/calcFallback";
import {
  calculatorInputsToGraphAssignments,
  getCausalCone,
  type EngineStatus,
} from "../lib/engine";
import type {
  CalculatorEvalResult,
  CalculatorFormState,
  CausalConeEdge,
  CausalConeExport,
  CausalConeNode,
  GraphCatalog,
  RouteState,
  ViewId,
} from "../lib/types";

const QUICK_TARGETS = [
  "econ.cost.per_token",
  "training.wallclock",
  "econ.run.total_cost",
  "thermal.dc.total_power",
  "physical.lithography.cd_min",
  "par.memory_total",
];

interface Props {
  catalog: GraphCatalog | null;
  form: CalculatorFormState;
  resolvedVals: Record<string, number> | null;
  evalResult: CalculatorEvalResult | null;
  engineStatus: EngineStatus;
  initialTarget: string | null;
  isSecondaryPane?: boolean;
  onNavigate: (route: Partial<RouteState> & { view: ViewId }) => void;
}

function fallbackConeFromCatalog(catalog: GraphCatalog, target: string): CausalConeExport {
  const varByName = new Map(catalog.variables.map((v) => [v.name, v]));
  const inEdges = new Map<string, CausalConeEdge[]>();
  for (const e of catalog.edges) {
    const arr = inEdges.get(e.to) || [];
    arr.push({ from: e.from, to: e.to, equation: e.equation });
    inEdges.set(e.to, arr);
  }
  const visited = new Map<string, number>();
  const edges: CausalConeEdge[] = [];
  const queue: Array<[string, number]> = [[target, 0]];
  visited.set(target, 0);

  while (queue.length > 0 && visited.size < 45) {
    const [cur, depth] = queue.shift()!;
    const incoming = inEdges.get(cur) || [];
    // Keep only the first equation's inputs to avoid mixing variants in fallback
    const firstEq = incoming[0]?.equation;
    for (const e of incoming) {
      if (firstEq && e.equation !== firstEq) continue;
      edges.push(e);
      if (!visited.has(e.from)) {
        visited.set(e.from, depth + 1);
        queue.push([e.from, depth + 1]);
      }
    }
  }

  const nodes: CausalConeNode[] = [];
  for (const [name, depth] of visited.entries()) {
    const v = varByName.get(name);
    nodes.push({
      id: v ? v.id : nodes.length,
      name,
      symbol: v ? v.symbol : name,
      scope: v ? v.scope : "unknown",
      units: v ? v.units : "",
      kind: v ? v.kind : "DERIVED",
      assigned: false,
      value: v?.constant_value ?? null,
      equation: v?.defined_by[0] ?? null,
      depth,
    });
  }
  return { target, nodes, edges, missing: [] };
}

export function CausalDagView({
  catalog,
  form,
  resolvedVals,
  evalResult,
  engineStatus,
  initialTarget,
  isSecondaryPane = false,
  onNavigate,
}: Props) {
  const [target, setTarget] = useState(initialTarget || "econ.cost.per_token");
  const [scopeFilter, setScopeFilter] = useState<string>("all");
  const [rootDebtOnly, setRootDebtOnly] = useState(false);
  const [selectedNode, setSelectedNode] = useState<string | null>(null);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 16, y: 16 });
  const svgRef = useRef<SVGSVGElement>(null);
  const dragRef = useRef<{ x: number; y: number; px: number; py: number } | null>(null);

  useEffect(() => {
    if (initialTarget && initialTarget !== target) {
      setTarget(initialTarget);
      setSelectedNode(initialTarget);
    }
  }, [initialTarget]);

  const cone = useMemo<CausalConeExport | null>(() => {
    if (engineStatus === "ready") {
      const { assignments, variants } = resolvedVals
        ? calculatorInputsToGraphAssignments(resolvedVals)
        : { assignments: {}, variants: {} };
      const res = getCausalCone(target, assignments, variants);
      if (!res.error && res.nodes.length > 0) return res;
    }
    if (catalog) {
      return fallbackConeFromCatalog(catalog, target);
    }
    return null;
  }, [target, engineStatus, resolvedVals, catalog]);

  const filteredNodes = useMemo(() => {
    if (!cone) return [];
    return cone.nodes.filter((n) => {
      if (scopeFilter !== "all" && n.scope !== scopeFilter) return false;
      if (rootDebtOnly && n.equation !== null && !n.assigned) return false;
      return true;
    });
  }, [cone, scopeFilter, rootDebtOnly]);

  const visibleNames = useMemo(() => new Set(filteredNodes.map((n) => n.name)), [filteredNodes]);

  const filteredEdges = useMemo(() => {
    if (!cone) return [];
    return cone.edges.filter((e) => visibleNames.has(e.from) && visibleNames.has(e.to));
  }, [cone, visibleNames]);

  // Layered left-to-right layout: root inputs (high depth) on the left, target (depth 0) on the right
  const layout = useMemo(() => {
    const NODE_W = 186;
    const NODE_H = 46;
    const COL_GAP = 42;
    const ROW_GAP = 14;

    const maxDepth = filteredNodes.reduce((m, n) => Math.max(m, n.depth), 0);
    const byCol = new Map<number, CausalConeNode[]>();
    for (const n of filteredNodes) {
      const col = maxDepth - n.depth;
      const arr = byCol.get(col) || [];
      arr.push(n);
      byCol.set(col, arr);
    }

    const pos = new Map<string, { x: number; y: number; node: CausalConeNode }>();
    let maxW = 480;
    let maxH = 300;

    for (const [col, list] of byCol.entries()) {
      list.sort((a, b) => a.scope.localeCompare(b.scope) || a.name.localeCompare(b.name));
      list.forEach((node, rowIdx) => {
        const x = col * (NODE_W + COL_GAP);
        const y = rowIdx * (NODE_H + ROW_GAP);
        pos.set(node.name, { x, y, node });
        maxW = Math.max(maxW, x + NODE_W + 24);
        maxH = Math.max(maxH, y + NODE_H + 24);
      });
    }

    return { pos, NODE_W, NODE_H, maxW, maxH };
  }, [filteredNodes]);

  function fitToViewport() {
    const rect = svgRef.current?.getBoundingClientRect();
    const vw = rect && rect.width > 100 ? rect.width : 820;
    const vh = rect && rect.height > 100 ? rect.height : 540;
    const fitScale = Math.max(
      0.24,
      Math.min(1, Math.min((vw - 32) / Math.max(1, layout.maxW), (vh - 32) / Math.max(1, layout.maxH)))
    );
    setZoom(Number(fitScale.toFixed(3)));
    setPan({
      x: Math.max(14, Math.round((vw - layout.maxW * fitScale) / 2)),
      y: Math.max(14, Math.round((vh - layout.maxH * fitScale) / 2)),
    });
  }

  useEffect(() => {
    fitToViewport();
  }, [target, scopeFilter, rootDebtOnly, layout.maxW, layout.maxH]);

  // Compute highlighted upstream + downstream cone from selectedNode
  const highlightSet = useMemo(() => {
    if (!selectedNode || !cone) return null;
    const up = new Map<string, string[]>();
    const down = new Map<string, string[]>();
    for (const e of cone.edges) {
      up.set(e.to, [...(up.get(e.to) || []), e.from]);
      down.set(e.from, [...(down.get(e.from) || []), e.to]);
    }
    const set = new Set<string>([selectedNode]);
    const walk = (start: string, adj: Map<string, string[]>) => {
      const q = [start];
      while (q.length) {
        const c = q.shift()!;
        for (const nxt of adj.get(c) || []) {
          if (!set.has(nxt)) {
            set.add(nxt);
            q.push(nxt);
          }
        }
      }
    };
    walk(selectedNode, up);
    walk(selectedNode, down);
    return set;
  }, [selectedNode, cone]);

  const activeNodeObj = useMemo(() => {
    const key = selectedNode || target;
    return cone?.nodes.find((n) => n.name === key) || cone?.nodes[0] || null;
  }, [cone, selectedNode, target]);

  const activeUpstream = useMemo(
    () => (cone && activeNodeObj ? cone.edges.filter((e) => e.to === activeNodeObj.name).map((e) => e.from) : []),
    [cone, activeNodeObj]
  );

  const activeDownstream = useMemo(
    () => (cone && activeNodeObj ? cone.edges.filter((e) => e.from === activeNodeObj.name).map((e) => e.to) : []),
    [cone, activeNodeObj]
  );

  const scopeTierMap = useMemo(() => {
    const m = new Map<string, string>();
    if (catalog) for (const s of catalog.scopes) m.set(s.scope, s.tier);
    return m;
  }, [catalog]);

  function onPointerDown(e: PointerEvent) {
    if ((e.target as HTMLElement).closest(".dag-node")) return;
    dragRef.current = { x: e.clientX, y: e.clientY, px: pan.x, py: pan.y };
  }

  function onPointerMove(e: PointerEvent) {
    if (!dragRef.current) return;
    setPan({
      x: dragRef.current.px + (e.clientX - dragRef.current.x),
      y: dragRef.current.py + (e.clientY - dragRef.current.y),
    });
  }

  function onPointerUp() {
    dragRef.current = null;
  }

  return (
    <div class="view-container" id="view-graph">
      <TelemetryStrip form={form} evalResult={evalResult} engineStatus={engineStatus} />

      <div class="view-header">
        {isSecondaryPane ? <h2>Causal equation graph</h2> : <h1>Causal equation graph</h1>}
        <p>
          Explore the upstream dependency cone resolved live in WebAssembly across all 17 scopes. Click any node to highlight its upstream causes and downstream effects.
        </p>
      </div>

      <div class="dag-toolbar">
        <div style={{ display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap", minWidth: 0, maxWidth: "100%" }}>
          <label class="mono" for="dag-target-select" style={{ fontSize: "13px", fontWeight: 600 }}>
            Target
          </label>
          <select
            id="dag-target-select"
            class="inst-select mono"
            style={{ minWidth: 0, maxWidth: "100%" }}
            value={target}
            onChange={(e) => {
              const v = (e.target as HTMLSelectElement).value;
              setTarget(v);
              setSelectedNode(v);
            }}
          >
            {!QUICK_TARGETS.includes(target) && <option value={target}>{target}</option>}
            {QUICK_TARGETS.map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
            {catalog?.variables
              .filter((v) => v.defined_by.length > 0 && !QUICK_TARGETS.includes(v.name))
              .slice(0, 80)
              .map((v) => (
                <option key={v.name} value={v.name}>
                  {v.name} ({v.scope})
                </option>
              ))}
          </select>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap", minWidth: 0, maxWidth: "100%" }}>
          <label class="mono" for="dag-scope-filter" style={{ fontSize: "13px", fontWeight: 600 }}>
            Scope
          </label>
          <select
            id="dag-scope-filter"
            class="inst-select"
            style={{ minWidth: 0, maxWidth: "100%" }}
            value={scopeFilter}
            onChange={(e) => setScopeFilter((e.target as HTMLSelectElement).value)}
          >
            <option value="all">All 17 scopes</option>
            {catalog?.scopes.map((s) => (
              <option key={s.scope} value={s.scope}>
                {s.scope}
                {s.tier === "circuit_reference" ? " [circuit_reference]" : ""} ({s.var_count})
              </option>
            ))}
          </select>
        </div>

        <label style={{ display: "inline-flex", alignItems: "center", gap: "6px", fontSize: "13.5px", cursor: "pointer" }}>
          <input
            type="checkbox"
            checked={rootDebtOnly}
            onChange={(e) => setRootDebtOnly((e.target as HTMLInputElement).checked)}
          />
          Root inputs only (modeling debt)
        </label>

        <span class="mono muted" style={{ marginLeft: "auto", fontSize: "12.5px" }}>
          {filteredNodes.length} nodes / {filteredEdges.length} edges
        </span>
      </div>

      <div class="dag-quick-targets" role="group" aria-label="Quick DAG targets">
        {QUICK_TARGETS.map((t) => (
          <button
            key={t}
            type="button"
            class={`dag-chip ${target === t ? "is-active" : ""}`}
            onClick={() => {
              setTarget(t);
              setSelectedNode(t);
            }}
          >
            {t}
          </button>
        ))}
      </div>

      <div class="dag-workspace">
        <div class="dag-canvas-wrap">
          <div class="dag-zoom-controls">
            <button type="button" class="tb-btn" onClick={() => setZoom((z) => Math.min(2.4, Number((z + 0.15).toFixed(2))))} aria-label="Zoom in">
              +
            </button>
            <button type="button" class="tb-btn" onClick={() => setZoom((z) => Math.max(0.2, Number((z - 0.15).toFixed(2))))} aria-label="Zoom out">
              -
            </button>
            <button
              type="button"
              class="tb-btn"
              onClick={() => {
                setSelectedNode(null);
                fitToViewport();
              }}
            >
              Fit
            </button>
          </div>

          <svg
            ref={svgRef}
            class="dag-svg"
            data-testid="causal-dag-svg"
            role="img"
            aria-label={`Causal dependency graph for ${target} with ${filteredNodes.length} nodes and ${filteredEdges.length} edges`}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={onPointerUp}
            onPointerLeave={onPointerUp}
          >
            <g transform={`translate(${pan.x}, ${pan.y}) scale(${zoom})`}>
              {filteredEdges.map((edge, idx) => {
                const a = layout.pos.get(edge.from);
                const b = layout.pos.get(edge.to);
                if (!a || !b) return null;
                const x1 = a.x + layout.NODE_W;
                const y1 = a.y + layout.NODE_H / 2;
                const x2 = b.x;
                const y2 = b.y + layout.NODE_H / 2;
                const mid = (x1 + x2) / 2;
                const isHi = highlightSet && highlightSet.has(edge.from) && highlightSet.has(edge.to);
                const isDim = highlightSet && !isHi;
                return (
                  <path
                    key={`${edge.from}-${edge.to}-${idx}`}
                    d={`M ${x1} ${y1} C ${mid} ${y1}, ${mid} ${y2}, ${x2} ${y2}`}
                    class={`dag-edge ${isHi ? "is-highlight" : ""} ${isDim ? "is-dim" : ""}`}
                  />
                );
              })}

              {filteredNodes.map((n) => {
                const p = layout.pos.get(n.name);
                if (!p) return null;
                const isTarget = n.name === target;
                const isSel = n.name === selectedNode;
                const isDim = highlightSet && !highlightSet.has(n.name);
                const shortName = n.name.length > 26 ? `...${n.name.slice(-24)}` : n.name;
                const valStr =
                  n.value !== null && Number.isFinite(n.value)
                    ? `${sig(n.value, 3)}${n.units ? ` ${n.units}` : ""}`
                    : n.scope;
                return (
                  <g
                    key={n.name}
                    class={`dag-node ${isTarget ? "is-target" : ""} ${isSel ? "is-selected" : ""} ${n.assigned ? "is-assigned" : ""} ${isDim ? "is-dim" : ""}`}
                    transform={`translate(${p.x}, ${p.y})`}
                    tabIndex={0}
                    role="button"
                    aria-label={`${n.name}, value ${valStr}`}
                    onClick={() => setSelectedNode(n.name)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        setSelectedNode(n.name);
                      }
                    }}
                  >
                    <rect width={layout.NODE_W} height={layout.NODE_H} />
                    <text x={8} y={19} class="dag-node-name">
                      {shortName}
                    </text>
                    <text x={8} y={37} class="dag-node-val">
                      {valStr.slice(0, 27)}
                    </text>
                  </g>
                );
              })}
            </g>
          </svg>
        </div>

        <aside class="ref-inspector" aria-label="Selected node inspector">
          {activeNodeObj ? (
            <>
              <div>
                <div style={{ display: "flex", flexWrap: "wrap", gap: "6px", alignItems: "center", marginBottom: "6px" }}>
                  <ProvenanceBadge label={activeNodeObj.scope} kind="simulated" />
                  {scopeTierMap.get(activeNodeObj.scope) === "circuit_reference" && (
                    <ProvenanceBadge label="circuit_reference" kind="assumption" />
                  )}
                  {activeNodeObj.assigned && <ProvenanceBadge label="assigned input" kind="user" />}
                </div>
                <h3 class="mono" style={{ margin: "0 0 4px", fontSize: "15px", overflowWrap: "anywhere" }}>
                  {activeNodeObj.name}
                </h3>
                <p class="mono" style={{ margin: 0, fontSize: "14px", color: "var(--accent-primary)" }}>
                  {activeNodeObj.value !== null && Number.isFinite(activeNodeObj.value)
                    ? `${sig(activeNodeObj.value, 5)} ${activeNodeObj.units || ""}`
                    : "Unassigned / symbolic"}
                </p>
              </div>

              {activeNodeObj.equation && (
                <div>
                  <span class="telemetry-label">Defined by equation</span>
                  <div class="ref-formula-box">{activeNodeObj.equation}</div>
                </div>
              )}

              <div>
                <span class="telemetry-label">Upstream inputs ({activeUpstream.length})</span>
                <div class="ref-link-list" style={{ marginTop: "6px" }}>
                  {activeUpstream.length === 0 ? (
                    <span class="muted" style={{ fontSize: "13px" }}>
                      Root input (no upstream equation in this cone)
                    </span>
                  ) : (
                    activeUpstream.map((u) => (
                      <button
                        key={u}
                        type="button"
                        class="ref-var-link"
                        onClick={() => setSelectedNode(u)}
                      >
                        {u}
                      </button>
                    ))
                  )}
                </div>
              </div>

              <div>
                <span class="telemetry-label">Downstream dependents ({activeDownstream.length})</span>
                <div class="ref-link-list" style={{ marginTop: "6px" }}>
                  {activeDownstream.length === 0 ? (
                    <span class="muted" style={{ fontSize: "13px" }}>
                      Target leaf of current cone
                    </span>
                  ) : (
                    activeDownstream.map((d) => (
                      <button
                        key={d}
                        type="button"
                        class="ref-var-link"
                        onClick={() => setSelectedNode(d)}
                      >
                        {d}
                      </button>
                    ))
                  )}
                </div>
              </div>

              <div style={{ display: "flex", flexWrap: "wrap", gap: "8px", paddingTop: "6px" }}>
                {activeNodeObj.name !== target && (
                  <button
                    type="button"
                    class="inst-btn"
                    onClick={() => setTarget(activeNodeObj.name)}
                  >
                    Focus as target
                  </button>
                )}
                <button
                  type="button"
                  class="inst-btn is-primary"
                  onClick={() =>
                    onNavigate({
                      view: "reference",
                      targetVar: activeNodeObj.name,
                      scope: activeNodeObj.scope,
                    })
                  }
                >
                  Open in Reference
                </button>
              </div>
            </>
          ) : (
            <p class="muted">Select a node in the DAG to inspect its units, equation, and causal cone.</p>
          )}
        </aside>
      </div>
    </div>
  );
}
