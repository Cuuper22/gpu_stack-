import type { ExplainerEntry, GraphCatalog, RouteState, ViewId } from "./types";

export type SearchKind = "variable" | "equation" | "preset" | "term" | "chapter";

export interface SearchItem {
  id: string;
  kind: SearchKind;
  title: string;
  subtitle: string;
  badge: string;
  haystack: string;
  target: Partial<RouteState> & { view: ViewId };
  anchor?: string;
}

export const STORY_CHAPTERS: Array<{ id: string; num: string; title: string; summary: string }> = [
  { id: "story-1", num: "01", title: "Why does training need so many GPUs?", summary: "Tokens, parameters, and 31 million GPU-hours" },
  { id: "story-2", num: "02", title: "What is the cost made of?", summary: "Following cost per token down the equation map" },
  { id: "story-3", num: "03", title: "What actually moves the bill?", summary: "MFU, hardware wear, and the electricity share" },
  { id: "story-4", num: "04", title: "How is the chip made, and does it matter here?", summary: "EUV lithography, wavelength, and numerical aperture" },
  { id: "story-5", num: "05", title: "How close does the map get to real training runs?", summary: "27 published training runs against the one-line rule" },
  { id: "story-6", num: "06", title: "Can a training run survive flaky datacenters?", summary: "Multi-site outages, weight averaging, and sensors" },
  { id: "story-heatwave", num: "07", title: "What is a forecast worth to a GPU cluster?", summary: "Quantile power packing, outages, and grid shifting" },
  { id: "story-7", num: "08", title: "How did I build it?", summary: "Checking AI coding agents against raw files" },
];

export function buildSearchIndex(
  catalog: GraphCatalog | null,
  explainers: ExplainerEntry[]
): SearchItem[] {
  const items: SearchItem[] = [];

  for (const ch of STORY_CHAPTERS) {
    items.push({
      id: `ch:${ch.id}`,
      kind: "chapter",
      title: `${ch.num}. ${ch.title}`,
      subtitle: ch.summary,
      badge: "Story",
      haystack: `${ch.title} ${ch.summary} story chapter`.toLowerCase(),
      target: { view: "story" },
      anchor: ch.id,
    });
  }

  for (const ex of explainers) {
    items.push({
      id: `term:${ex.id}`,
      kind: "term",
      title: ex.term,
      subtitle: ex.body.slice(0, 92) + (ex.body.length > 92 ? "..." : ""),
      badge: "Glossary",
      haystack: `${ex.id} ${ex.term} ${ex.title} ${(ex.aliases || []).join(" ")} ${ex.body}`.toLowerCase(),
      target: { view: "story", term: ex.id },
    });
  }

  if (catalog) {
    for (const p of catalog.presets) {
      items.push({
        id: `preset:${p.name}`,
        kind: "preset",
        title: p.name,
        subtitle: p.description || `${p.module} preset`,
        badge: p.module,
        haystack: `${p.name} ${p.module} ${p.description} ${p.source}`.toLowerCase(),
        target: { view: "calculator", preset: p.name },
      });
    }

    for (const v of catalog.variables) {
      items.push({
        id: `var:${v.name}`,
        kind: "variable",
        title: v.name,
        subtitle: `${v.units || "dimensionless"} | ${v.description || v.symbol}`,
        badge: v.scope,
        haystack: `${v.name} ${v.symbol} ${v.scope} ${v.units} ${v.description}`.toLowerCase(),
        target: { view: "reference", targetVar: v.name, scope: v.scope },
      });
    }

    for (const eq of catalog.equations) {
      items.push({
        id: `eq:${eq.name}`,
        kind: "equation",
        title: eq.name,
        subtitle: `${eq.lhs} = ${eq.rhs}`,
        badge: eq.scope,
        haystack: `${eq.name} ${eq.scope} ${eq.lhs} ${eq.rhs} ${eq.description} ${eq.lhs_var || ""}`.toLowerCase(),
        target: {
          view: "reference",
          targetVar: eq.lhs_var || eq.name,
          scope: eq.scope,
        },
      });
    }
  }

  return items;
}

export function querySearchIndex(items: SearchItem[], rawQuery: string, limit = 40): SearchItem[] {
  const q = rawQuery.trim().toLowerCase();
  if (!q) {
    // Show chapters + curated entry points when query is empty
    const defaults = items.filter((it) => it.kind === "chapter").slice(0, 8);
    const featuredVars = items
      .filter(
        (it) =>
          it.kind === "variable" &&
          (it.title === "econ.cost.per_token" ||
            it.title === "training.wallclock" ||
            it.title === "training.mfu" ||
            it.title === "physical.lithography.cd_min")
      )
      .slice(0, 4);
    const featuredPresets = items
      .filter((it) => it.kind === "preset" && /h100|llama/i.test(it.title))
      .slice(0, 4);
    return [...defaults, ...featuredVars, ...featuredPresets].slice(0, limit);
  }

  const tokens = q.split(/\s+/).filter(Boolean);
  const scored: Array<{ item: SearchItem; score: number }> = [];

  for (const item of items) {
    let matched = true;
    for (const tok of tokens) {
      if (!item.haystack.includes(tok)) {
        matched = false;
        break;
      }
    }
    if (!matched) continue;

    const titleLow = item.title.toLowerCase();
    let score = 10;
    if (titleLow === q) score += 100;
    else if (titleLow.startsWith(q)) score += 60;
    else if (titleLow.includes(q)) score += 35;

    if (item.kind === "variable") score += 8;
    else if (item.kind === "term") score += 7;
    else if (item.kind === "preset") score += 6;
    else if (item.kind === "chapter") score += 5;

    scored.push({ item, score });
  }

  scored.sort((a, b) => b.score - a.score || a.item.title.localeCompare(b.item.title));
  return scored.slice(0, limit).map((s) => s.item);
}
