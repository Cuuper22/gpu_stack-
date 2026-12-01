import { describe, expect, it } from "vitest";
import { readdirSync, readFileSync, statSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { buildSearchIndex, querySearchIndex } from "../src/lib/searchIndex";
import type { ExplainersDoc, GraphCatalog } from "../src/lib/types";

const here = path.dirname(fileURLToPath(import.meta.url));
const siteRoot = path.resolve(here, "..");
const dataDir = path.join(siteRoot, "public", "data");

describe("O2 Distilled Lab, Registry, Voice, and CSS Architecture Guards", () => {
  it("O2 e001-e002-lab-summary-v1.json is under 250 KB with all 7 studies and SHA-256 provenance", () => {
    const file = path.join(dataDir, "e001-e002-lab-summary-v1.json");
    const size = statSync(file).size;
    expect(size).toBeLessThan(250 * 1024);

    const doc = JSON.parse(readFileSync(file, "utf8"));
    expect(doc.schema).toBe("gpu-stack.e001-e002-lab-summary.v1");
    expect(doc.provenance.archive_tag).toBe("archive/v1-pre-overhaul");

    const sourceKeys = Object.keys(doc.provenance.source_artifacts);
    expect(sourceKeys.length).toBe(7);
    for (const [k, digest] of Object.entries(doc.provenance.source_artifacts)) {
      expect(String(digest), `SHA-256 for ${k}`).toMatch(/^[a-f0-9]{64}$/);
    }

    const rawTraceEntries = Object.entries(doc.provenance.archived_raw_traces);
    expect(rawTraceEntries.length).toBe(3);
    for (const [k, rawEntry] of rawTraceEntries) {
      const entry = rawEntry as { path: string; bytes: number; sha256: string };
      expect(typeof entry.path, `path for ${k}`).toBe("string");
      expect(entry.bytes, `bytes for ${k}`).toBeGreaterThan(0);
      expect(entry.sha256, `SHA-256 for ${k}`).toMatch(/^[a-f0-9]{64}$/);
    }

    for (const section of [
      "recovery_mechanics",
      "screening_mechanics",
      "learning_calibration",
      "equal_work",
      "semantic_consistency",
      "checkpoint_power_sensor",
      "checkpoint_energy_factorial",
    ]) {
      expect(doc[section], `missing section ${section}`).toBeDefined();
    }
  });

  it("LabView.tsx has zero study codes in public prose/headings and zero MutationObserver", () => {
    const src = readFileSync(path.join(siteRoot, "src", "views", "LabView.tsx"), "utf8");
    expect(src).not.toContain("MutationObserver");
    expect(src).not.toMatch(/[—–]/);

    // Strip only the Provenance details block & data-key mapping constants, then check all JSX text nodes across LabView and all 4 tab sub-components
    const withoutProvenance = src.replace(/<details class="lab-provenance"[\s\S]*?<\/details>/g, "");
    const jsxPart = withoutProvenance.slice(withoutProvenance.indexOf("export function LabView"));
    const visibleStrings = [...jsxPart.matchAll(/>([^<>{}]+)</g)].map((m) => m[1].trim()).filter(Boolean);
    const studyCodeRe = /\b(E001-SC1|E001|E002|LC1|LC2|LC3|PW1|PW2|PW3|R001|SC1)\b/;
    for (const text of visibleStrings) {
      expect(text, `study code leaked in public Lab text: "${text}"`).not.toMatch(studyCodeRe);
      expect(text.includes("!"), `exclamation point in Lab text: "${text}"`).toBe(false);
    }
  });

  it("CSS stylesheets contain ZERO !important and ZERO Tailwind dependencies", () => {
    const pkg = JSON.parse(readFileSync(path.join(siteRoot, "package.json"), "utf8"));
    const deps = { ...(pkg.dependencies || {}), ...(pkg.devDependencies || {}) };
    expect(Object.keys(deps).some((k) => k.includes("tailwind"))).toBe(false);

    const stylesDir = path.join(siteRoot, "src", "styles");
    const cssFiles = readdirSync(stylesDir).filter((f) => f.endsWith(".css"));
    expect(cssFiles.length).toBeGreaterThanOrEqual(7);

    for (const f of cssFiles) {
      const content = readFileSync(path.join(stylesDir, f), "utf8");
      expect(content.includes("!important"), `!important found in ${f}`).toBe(false);
    }
  });

  it("public view components contain zero em/en dashes and StoryView uses dynamic registry counts", () => {
    const viewsDir = path.join(siteRoot, "src", "views");
    for (const f of readdirSync(viewsDir).filter((n) => n.endsWith(".tsx"))) {
      const src = readFileSync(path.join(viewsDir, f), "utf8");
      expect(src, `em/en dash in ${f}`).not.toMatch(/[—–]/);
    }

    const storySrc = readFileSync(path.join(viewsDir, "StoryView.tsx"), "utf8");
    expect(storySrc).not.toContain("1,267");
    expect(storySrc).not.toContain("701");
    expect(storySrc).toContain("catalog.counts.variables");
    expect(storySrc).toContain("catalog.counts.equations");
  });

  it("graph-catalog.json matches live engine counts (1,323 vars, 768 eqs, 17 scopes, 38 presets) and powers instant search", () => {
    const catalog: GraphCatalog = JSON.parse(
      readFileSync(path.join(dataDir, "graph-catalog.json"), "utf8")
    );
    const explainers: ExplainersDoc = JSON.parse(
      readFileSync(path.join(dataDir, "explainers.json"), "utf8")
    );

    expect(catalog.counts.variables).toBe(1323);
    expect(catalog.counts.equations).toBe(768);
    expect(catalog.counts.systems).toBe(17);
    expect(catalog.counts.presets).toBe(38);
    expect(catalog.variables.length).toBe(1323);
    expect(catalog.equations.length).toBe(768);
    expect(catalog.scopes.length).toBe(17);
    expect(catalog.presets.length).toBe(38);

    const memCell = catalog.scopes.find((s) => s.scope === "memory_cell");
    expect(memCell).toBeDefined();
    expect(memCell!.tier).toBe("circuit_reference");

    const idx = buildSearchIndex(catalog, explainers.entries);
    expect(idx.length).toBe(1323 + 768 + 38 + 38 + 8);
    expect(querySearchIndex(idx, "mfu").length).toBeGreaterThan(0);
    expect(querySearchIndex(idx, "h100").length).toBeGreaterThan(0);
    expect(querySearchIndex(idx, "lithography").length).toBeGreaterThan(0);
  });
});
