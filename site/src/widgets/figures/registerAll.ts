import "./index.js";
import "./hook-gpu-hours.js";
import "./cost-ladder.js";
import "./drivers.js";
import "./lithography.js";
import "./accuracy.js";
import "./flaky-sites.js";
import "./agents-report-card.js";
import "./packing-tradeoff.js";
import "./known-future.js";

export interface FiguresRegistry {
  ids: string[];
  defs: Record<string, { title: string; label: string; summary: string; build: unknown }>;
  mount: (el: Element, id: string) => unknown;
  mountAll: (scope?: ParentNode) => unknown[];
}

export function getFiguresRegistry(): FiguresRegistry {
  return (globalThis as unknown as { GPUStackFigures: FiguresRegistry }).GPUStackFigures;
}
