import { describe, expect, it } from "vitest";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import visuals from "../src/widgets/explain/explain-visuals.js";
import type { ExplainersDoc } from "../src/lib/types";

const here = path.dirname(fileURLToPath(import.meta.url));
const siteRoot = path.resolve(here, "..");
const data: ExplainersDoc = JSON.parse(
  readFileSync(path.join(siteRoot, "public", "data", "explainers.json"), "utf8")
);
const entries = data.entries;

const BANNED_PHRASES = [
  "fun fact",
  "buckle up",
  "spoiler",
  "let's dive in",
  "game-changer",
  "game changer",
  "passionate",
  "here's the thing",
  "let that sink in",
  "the result?",
  "turns out",
  "most people don't know",
  "this changes everything",
  "read that again",
  "mind-blowing",
  "insane",
  "massive",
  "the secret",
];

function wordCount(s: string): number {
  return s.trim().split(/\s+/).filter(Boolean).length;
}

describe("Explainers and 37 animated SVG visuals contract", () => {
  it("has 38 entries with unique kebab-case ids and no alias collisions", () => {
    expect(entries.length).toBe(38);
    const seen = new Map<string, string>();
    for (const e of entries) {
      expect(e.id).toMatch(/^[a-z0-9][a-z0-9-]*$/);
      expect(["draft", "edited"]).toContain(e.review);
      expect(visuals.has(e.visual), `unknown visual ${e.visual}`).toBe(true);
      for (const k of [e.id, ...(e.aliases || [])]) {
        const low = k.toLowerCase();
        expect(!seen.has(low) || seen.get(low) === e.id, `collision on ${k}`).toBe(true);
        seen.set(low, e.id);
      }
    }
  });

  it("keeps bodies between 12 and 59 words and obeys plain voice rules", () => {
    const emoji = /\p{Extended_Pictographic}/u;
    for (const e of entries) {
      const n = wordCount(e.body);
      expect(n, `${e.id}: ${n} words`).toBeGreaterThanOrEqual(12);
      expect(n, `${e.id}: ${n} words`).toBeLessThan(60);

      const texts = [e.term, e.title, e.body, ...(e.aliases || [])];
      if (e.link) texts.push(e.link.label);
      if (e.alt) texts.push(e.alt);

      for (const t of texts) {
        expect(t, `${e.id} dash`).not.toMatch(/[—–]/);
        expect(t.includes("!"), `${e.id} bang`).toBe(false);
        expect(emoji.test(t), `${e.id} emoji`).toBe(false);
        const low = t.toLowerCase();
        for (const p of BANNED_PHRASES) {
          expect(low.includes(p), `${e.id} banned phrase ${p}`).toBe(false);
        }
      }
    }
  });

  it("renders 37 balanced SVGs with reduced-motion CSS and zero voice violations", () => {
    expect(visuals.ids.length).toBe(37);
    const src = readFileSync(
      path.join(siteRoot, "src", "widgets", "explain", "explain-visuals.js"),
      "utf8"
    );
    expect(src).not.toMatch(/[—–]/);

    for (const id of visuals.ids) {
      const svg = visuals.svg(id);
      expect(svg.startsWith("<svg") && svg.endsWith("</svg>"), id).toBe(true);
      expect(visuals.alt(id).length, id).toBeGreaterThan(20);
      expect(svg).not.toMatch(/NaN|undefined/);

      const stack: string[] = [];
      for (const m of svg.matchAll(/<(\/?)([a-zA-Z][\w:-]*)([^>]*?)(\/?)>/g)) {
        const [, close, name, , self] = m;
        if (self) continue;
        if (close) expect(stack.pop(), `${id} </${name}>`).toBe(name);
        else stack.push(name);
      }
      expect(stack.length, `${id} unclosed: ${stack.join(",")}`).toBe(0);

      for (const m of svg.matchAll(/>([^<]+)</g)) {
        expect(m[1].includes("!"), `${id} bang in label`).toBe(false);
        expect(/\p{Extended_Pictographic}/u.test(m[1]), `${id} emoji`).toBe(false);
      }
    }

    const css = visuals.css();
    expect(css).not.toMatch(/NaN|undefined/);
    expect(css).toContain("prefers-reduced-motion");
  });
});
