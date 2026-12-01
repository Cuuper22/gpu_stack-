import { describe, expect, it } from "vitest";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { getFiguresRegistry } from "../src/widgets/figures/registerAll";

const here = path.dirname(fileURLToPath(import.meta.url));
const siteRoot = path.resolve(here, "..");
const figDir = path.join(siteRoot, "src", "widgets", "figures");

const IDS = [
  "hook-gpu-hours",
  "cost-ladder",
  "drivers",
  "lithography",
  "accuracy",
  "flaky-sites",
  "agents-report-card",
  "packing-tradeoff",
  "known-future",
];

describe("9 Story figures and 27 Tier-A published runs", () => {
  const F = getFiguresRegistry();

  it("registers all 9 figures and the why-so-many-gpus alias", () => {
    expect(typeof F.mount).toBe("function");
    expect(F.ids).toEqual(IDS);
    const indexSrc = readFileSync(path.join(figDir, "index.js"), "utf8");
    expect(indexSrc).toMatch(/"why-so-many-gpus": "hook-gpu-hours"/);
  });

  for (const id of IDS) {
    it(`figure ${id} has accessible metadata and follows voice rules`, () => {
      const def = F.defs[id];
      expect(def).toBeDefined();
      expect(typeof def.build).toBe("function");
      expect(def.title.length).toBeGreaterThan(0);
      expect(def.title.length).toBeLessThan(40);
      expect(def.label.length).toBeGreaterThan(20);
      expect(def.summary.length).toBeGreaterThan(60);

      const src = readFileSync(path.join(figDir, `${id}.js`), "utf8");
      expect(src).not.toMatch(/[—–]/);
      expect(src.length).toBeLessThan(25 * 1024);

      for (const text of [def.title, def.label, def.summary]) {
        expect(text.includes("!")).toBe(false);
        expect(text).not.toMatch(/[—–]/);
      }
    });
  }

  it("hook-gpu-hours shows no dollar figures", () => {
    const src = readFileSync(path.join(figDir, "hook-gpu-hours.js"), "utf8");
    expect(src.includes("$")).toBe(false);
  });

  it("published-runs.json has 27 Tier-A rows matching accuracy.js fallback", () => {
    const doc = JSON.parse(
      readFileSync(path.join(siteRoot, "public", "data", "published-runs.json"), "utf8")
    );
    expect(doc.rows.length).toBe(27);
    for (const row of doc.rows) {
      expect(row.tier).toBe("A");
      expect(row.reported_per_trillion_tokens).toBeGreaterThan(0);
      expect(row.predicted_rule_40pct_mfu_per_trillion_tokens).toBeGreaterThan(0);
      expect(row.predicted_graph_per_trillion_tokens).toBeGreaterThan(0);
      const cites = Object.values(row.citations).flat() as Array<{ source?: string; where?: string }>;
      expect(cites.length).toBeGreaterThanOrEqual(3);
      for (const c of cites) {
        expect(Boolean(c.source && c.where)).toBe(true);
      }
    }
    expect(Math.abs(doc.median_error.rule_of_thumb - 0.22)).toBeLessThan(0.01);
    expect(Math.abs(doc.median_error.graph - 0.22)).toBeLessThan(0.01);

    const accSrc = readFileSync(path.join(figDir, "accuracy.js"), "utf8");
    const match = accSrc.match(/var FALLBACK = (\[\[.*\]\]);/);
    expect(match).not.toBeNull();
    const fallback = JSON.parse(match![1]);
    expect(fallback.length).toBe(doc.rows.length);
    fallback.forEach((r: number[], i: number) => {
      const row = doc.rows[i];
      expect(r[1]).toBe(row.reported_per_trillion_tokens);
      expect(r[2]).toBe(row.predicted_rule_40pct_mfu_per_trillion_tokens);
      expect(r[3]).toBe(row.predicted_graph_per_trillion_tokens);
    });
  });
});
