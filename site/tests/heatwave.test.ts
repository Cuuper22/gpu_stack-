import { describe, expect, it } from "vitest";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const siteRoot = path.resolve(here, "..");
const dataDir = path.join(siteRoot, "public", "data");

function readJson(name: string) {
  return JSON.parse(readFileSync(path.join(dataDir, name), "utf8"));
}

function stripJsx(markup: string): string {
  return markup
    .replace(/<[^>]+>/g, "")
    .replace(/&amp;/g, "&")
    .replace(/\s+/g, " ")
    .trim();
}

describe("Heatwave Lab data and Story-Number provenance", () => {
  it("Heatwave lab module stays small, voice-clean, and exports mount", () => {
    const src = readFileSync(
      path.join(siteRoot, "src", "widgets", "heatwave", "heatwave-lab.js"),
      "utf8"
    );
    expect(src).not.toMatch(/[—–]/);
    expect(src.length).toBeLessThan(40 * 1024);
    expect(src).toContain("function mount(");
  });

  it("e003-heatwave-lab-v1.json has all 21 quantiles under 1.5 MB and matches story file", () => {
    const labRaw = readFileSync(path.join(dataDir, "e003-heatwave-lab-v1.json"), "utf8");
    const storyRaw = readFileSync(path.join(dataDir, "e003-heatwave-story-v1.json"), "utf8");
    expect(labRaw.length).toBeLessThan(1.5 * 1024 * 1024);
    expect(storyRaw.length).toBeLessThan(150 * 1024);

    const lab = JSON.parse(labRaw);
    const story = JSON.parse(storyRaw);
    expect(lab.schema).toBe("gpu-stack.e003-heatwave-lab.v1");
    expect(story.schema).toBe("gpu-stack.e003-heatwave-story.v1");
    expect(lab.packing.quantile_levels.length).toBe(21);
    expect(story.packing.trace.runs).toBeUndefined();

    for (const q of lab.packing.quantile_levels) {
      const key = `timestral-5M/q${q}`;
      expect(lab.packing.trace.runs[key]).toBeDefined();
      expect(lab.packing.trace.runs[key].matches_committed_part).toBe(true);
      expect(lab.packing.policies[key]).toBeDefined();
    }
  });

  it("every Heatwave paragraph data-hw id in StoryView.tsx matches e003-heatwave-story-v1.json", () => {
    const storyTsx = readFileSync(
      path.join(siteRoot, "src", "views", "StoryView.tsx"),
      "utf8"
    );
    const sectionMatch = storyTsx.match(
      /<section class="story-section" id="story-heatwave">([\s\S]*?)<\/section>/
    );
    expect(sectionMatch).not.toBeNull();
    const body = sectionMatch![1];

    const story = readJson("e003-heatwave-story-v1.json");
    const byId = new Map<string, { id: string; text: string }>(
      story.story_numbers.map((n: { id: string; text: string }) => [n.id, n])
    );
    expect(byId.size).toBe(story.story_numbers.length);

    const ALLOW = new Set(["1", "5", "10", "21", "99", "90", "2026"]);
    const paragraphs = [...body.matchAll(/<p(?:\s+data-hw="([^"]*)")?>([\s\S]*?)<\/p>/g)];
    let cited = 0;

    for (const m of paragraphs) {
      const idsAttr = (m[1] || "").trim();
      const text = stripJsx(m[2]);
      expect(text).not.toMatch(/[—–]/);
      expect(text.includes("!")).toBe(false);

      const ids = idsAttr ? idsAttr.split(/\s+/) : [];
      const covered = ids
        .map((id) => {
          expect(byId.has(id), `unknown story_number id: ${id}`).toBe(true);
          const n = byId.get(id)!;
          expect(text.includes(n.text), `paragraph missing "${n.text}" (${id})`).toBe(true);
          cited += 1;
          return n.text;
        })
        .join(" | ");

      const numericTokens = text.replace(/\b[HB]\d{3}\b/g, "").match(/\d[\d,]*(?:\.\d+)?/g) || [];
      for (const tok of numericTokens) {
        const clean = tok.replace(/,$/, "");
        expect(
          ALLOW.has(clean) || covered.includes(clean),
          `unsourced number ${clean} in: ${text.slice(0, 70)}`
        ).toBe(true);
      }
    }

    expect(cited).toBeGreaterThanOrEqual(40);
  });

  it("Heatwave statistical interval claims hold in e003-heatwave-story-v1.json", () => {
    const d = readJson("e003-heatwave-story-v1.json");
    expect(d.forecast.n_series_both_sizes_lower).toBe(d.forecast.n_series);
    const u2 = d.outage.versions.v2.policies.ts28m.useful_gpu_h_vs_reactive;
    expect(u2.lo < 0 && u2.hi > 0).toBe(true);
    const u3 = d.outage.versions.v3.policies.ts28m.useful_gpu_h_vs_reactive;
    expect(u3.lo < 0 && u3.hi > 0).toBe(true);
    const l3 = d.outage.versions.v3.policies.ts28m.lost_gpu_h_vs_reactive;
    expect(l3.hi < 0).toBe(true);
    const lv = d.packing.learned_vs_reactive;
    expect(lv["10"].vs_reactive.lo < 0 && lv["10"].vs_reactive.hi > 0).toBe(true);
    expect(lv["40"].vs_reactive.lo > 0 && lv["160"].vs_reactive.lo > 0 && lv["2.5"].vs_reactive.hi < 0).toBe(true);
  });
});
