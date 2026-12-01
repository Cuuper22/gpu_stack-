export type ViewId = "story" | "calculator" | "graph" | "reference" | "heatwave" | "lab";

export interface RouteState {
  view: ViewId;
  splitView: ViewId | null;
  targetVar: string | null;
  scope: string | null;
  preset: string | null;
  tab: string | null;
  term: string | null;
}

export interface ScopeSummary {
  scope: string;
  tier: string;
  description: string;
  var_count: number;
  eq_count: number;
  incoming_scopes: string[];
  outgoing_scopes: string[];
}

export interface ReferenceCitation {
  citation?: string;
  kind?: string;
  source?: string;
  where?: string;
  url?: string;
}

export interface CatalogVar {
  id: number;
  name: string;
  symbol: string;
  units: string;
  scope: string;
  kind: string;
  description: string;
  is_constant: boolean;
  constant_value: number | null;
  default_variant: string | null;
  value_range: [number, number] | null;
  defined_by: string[];
  used_in: string[];
  references: ReferenceCitation[];
}

export interface CatalogEq {
  id: number;
  name: string;
  scope: string;
  kind: string;
  role: string;
  variant: string | null;
  eval_mode: string;
  lhs: string;
  rhs: string;
  latex: string;
  description: string;
  lhs_var: string | null;
  rhs_vars: string[];
  references: ReferenceCitation[];
}

export interface CatalogPreset {
  name: string;
  module: string;
  description: string;
  source: string;
  notes: string[];
  assignments: Record<string, number>;
  variants: Record<string, string>;
}

export interface CatalogEdge {
  from: string;
  to: string;
  equation: string;
  role: string;
}

export interface GraphCatalog {
  schema: string;
  counts: {
    variables: number;
    constants: number;
    equations: number;
    scalar_equations: number;
    non_scalar_equations: number;
    inequalities: number;
    approximations: number;
    piecewise: number;
    systems: number;
    presets: number;
  };
  scopes: ScopeSummary[];
  variables: CatalogVar[];
  equations: CatalogEq[];
  presets: CatalogPreset[];
  edges: CatalogEdge[];
}

export interface CalculatorInputSpec {
  id: string;
  label: string;
  unit: string;
  tooltip: string;
  default: number;
  tag: string;
  advanced: boolean;
}

export interface CalculatorGpuSpec {
  label: string;
  peak_flops: number;
  tdp_w: number;
  memory_gb: number;
  price_usd: number;
  cite: string;
  price_note: string;
}

export interface CalculatorStepSpec {
  variable: string;
  label: string;
  formula: string;
  unit: string;
  kind: string;
  equation: string | null;
  expr: unknown;
}

export interface CalculatorOutputSpec {
  label: string;
  unit: string;
  tooltip: string;
  expr: unknown;
  inputs: string[];
  chain: CalculatorStepSpec[];
}

export interface CalculatorModel {
  version: string;
  note: string;
  tags: {
    user: string;
    spec: string;
    assumption: string;
  };
  inputs: CalculatorInputSpec[];
  gpus: Record<string, CalculatorGpuSpec>;
  outputs: Record<string, CalculatorOutputSpec>;
  output_order: string[];
  neutral_settings: Array<{ variable: string; text: string }>;
  not_included: string;
  accuracy: {
    text: string;
    n_runs?: number;
    median_error?: number;
  };
  tests: Array<{
    name: string;
    inputs: Record<string, number>;
    expected: Record<string, number>;
  }>;
}

export interface CalculatorFormState {
  paramsB: number;
  tokensT: number;
  gpus: number;
  gpu: string;
  adv: Record<string, number>;
  selectedCatalogPreset: string;
}

export interface CalculatorStepValue {
  variable: string;
  label: string;
  formula: string;
  unit: string;
  kind: string;
  equation: string | null;
  value: number;
}

export interface CalculatorEvalResult {
  outputs: Record<string, number>;
  steps: Record<string, CalculatorStepValue[]>;
  engine: "wasm" | "js";
  evalUs: number;
}

export interface ResolveTraceStep {
  variable: string;
  equation: string;
  role: string;
  variant: string | null;
  value: number;
}

export interface ResolveResult {
  target: string;
  unit: string;
  value: number | null;
  trace: ResolveTraceStep[];
  values: Record<string, number>;
  missing: string[];
  violated_constraints: string[];
  violated_approximation_validity: string[];
  error?: string;
}

export interface CausalConeNode {
  id: number;
  name: string;
  symbol: string;
  scope: string;
  units: string;
  kind: string;
  assigned: boolean;
  value: number | null;
  equation: string | null;
  depth: number;
}

export interface CausalConeEdge {
  from: string;
  to: string;
  equation: string;
}

export interface CausalConeExport {
  target: string;
  nodes: CausalConeNode[];
  edges: CausalConeEdge[];
  missing: string[];
  error?: string;
}

export interface SobolRow {
  var: string;
  label: string;
  first_order: number;
  total_order: number;
  share: number;
}

export interface SobolResult {
  target: string;
  unit: string;
  n_samples: number;
  rows: SobolRow[];
  elapsedMs?: number;
  error?: string;
}

export interface MonteCarloResult {
  target: string;
  unit: string;
  sample_count: number;
  failure_count: number;
  mean: number | null;
  std: number | null;
  p05: number | null;
  p50: number | null;
  p95: number | null;
  histogram: Array<{ lo: number; hi: number; count: number }>;
  elapsedMs?: number;
  error?: string;
}

export interface SweepResult {
  target: string;
  target_unit: string;
  sweep_var: string;
  sweep_unit: string;
  points: Array<{ x: number; y: number | null }>;
  error?: string;
}

export interface ExplainerEntry {
  id: string;
  term: string;
  title: string;
  body: string;
  visual: string;
  review: string;
  aliases?: string[];
  alt?: string;
  link?: { href: string; label: string };
}

export interface ExplainersDoc {
  entries: ExplainerEntry[];
}
