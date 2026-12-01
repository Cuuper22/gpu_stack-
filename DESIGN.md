---
name: gpu_stack
description: Unified archival-paper and hardware-instrument Vanilla CSS design system for the gpu_stack interactive showcase.
colors:
  paper-ground: "#FAF9F6"
  paper-surface: "#F3F0E8"
  paper-elevated: "#FFFFFF"
  paper-well: "#ECE8DE"
  paper-border-hairline: "#D8D2C5"
  paper-ink-primary: "#17191E"
  paper-ink-secondary: "#505664"
  paper-accent-primary: "#1D4E89"
  paper-accent-signal: "#0F766E"
  ink-ground: "#111318"
  ink-surface: "#171B23"
  ink-elevated: "#1E232D"
  ink-well: "#0C0E12"
  ink-border-hairline: "#2A3140"
  ink-primary: "#ECEFF4"
  ink-secondary: "#96A0B2"
  ink-accent-primary: "#60A5FA"
  ink-accent-signal: "#38BDF8"
typography:
  body:
    fontFamily: "IBM Plex Sans, system-ui, -apple-system, Segoe UI, sans-serif"
    fontSize: "16px"
    fontWeight: 400
    lineHeight: 1.65
    letterSpacing: "0"
  mono:
    fontFamily: "IBM Plex Mono, ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
    fontSize: "14px"
    fontWeight: 500
    lineHeight: 1.55
    letterSpacing: "0"
  heritage-badge:
    fontFamily: "Pixelify Sans, ui-monospace, monospace"
    fontSize: "13px"
    fontWeight: 500
    lineHeight: 1.2
    letterSpacing: "0"
rounded:
  instrument: "2px"
  badge: "0px"
spacing:
  topbar: "48px"
  xs: "4px"
  sm: "8px"
  md: "16px"
  lg: "24px"
  xl: "32px"
---

# Design System: gpu_stack

## 1. Overview

**Direction: Archival Paper + Hardware Instrument**

The site moved away from the trapped retro desktop window manager to a single full-page web app
built in Vanilla CSS (`site/src/styles/`). Landing on the page opens straight into Cuper's essay
with natural document scroll, no marketing hero, and no metrics banner above the prose. Switching
to Calculator, DAG, or Reference brings up hardware-instrument controls backed by the live
WebAssembly engine. A subtle `CuperOS` heritage badge in the top bar preserves the tie back to
Cuper's portfolio without locking the whole reading experience inside fake OS windows.

**Key Characteristics:**
- Layered Vanilla CSS only: `@layer reset, tokens, layout, components, figures, explainers, labs, utilities;`.
- Zero Tailwind and zero CSS `important` overrides.
- Two coherent themes: Archival Paper (`#FAF9F6`, light default) and Hardware Ink (`#111318`, dark mode via `data-theme="dark"`).
- Sharp `2px` instrument corners (`0px` on the `CuperOS` heritage badge) and `1px solid` hairlines.
- Optional desktop Split-Pane tiling (`>=1100px`) so a reader can keep Story open beside Calculator, DAG, Reference, Heatwave, or Lab.

## 2. Colors

Every view, all 9 story figures, all 37 animated explainer SVGs, and both labs read semantic CSS
custom properties from `site/src/styles/tokens.css`.

### Archival Paper (`:root` default)
- **Ground and surfaces**: `#FAF9F6` (`--bg-ground`), `#F3F0E8` (`--bg-surface`), `#FFFFFF` (`--bg-elevated`), `#ECE8DE` (`--bg-well`).
- **Borders**: `#D8D2C5` (`--border-hairline`), `#AEA697` (`--border-strong`).
- **Ink**: `#17191E` (`--ink-primary`), `#505664` (`--ink-secondary`).
- **Accents and status**: technical slate-blue `#1D4E89` (`--accent-primary`), teal `#0F766E` (`--accent-signal`), spec green `#15803D` (`--status-spec`), assumption ochre `#B45309` (`--status-assume`), alert red `#B91C1C` (`--status-alert`).

### Hardware Ink (`:root[data-theme="dark"]`)
- **Ground and surfaces**: `#111318` (`--bg-ground`), `#171B23` (`--bg-surface`), `#1E232D` (`--bg-elevated`), `#0C0E12` (`--bg-well`).
- **Borders**: `#2A3140` (`--border-hairline`), `#3F495E` (`--border-strong`).
- **Ink**: `#ECEFF4` (`--ink-primary`), `#96A0B2` (`--ink-secondary`).
- **Accents and status**: blue `#60A5FA` (`--accent-primary`), cyan `#38BDF8` (`--accent-signal`), emerald `#34D399` (`--status-spec`), amber `#FBBF24` (`--status-assume`), coral `#F87171` (`--status-alert`).

### Color Rules
- **No purple-on-dark**: dark mode uses cool graphite, slate-blue, cyan, emerald, amber, and coral only.
- **Status as signal**: green, amber, and red carry provenance badges, passing/failing gates, and threshold lines, never decorative background washes.

## 3. Typography

- **IBM Plex Sans** carries all prose, headings, labels, navigation, and controls. Story prose runs at `16px` with `1.65` line height in a centered reading column (`~68ch`).
- **IBM Plex Mono** carries every numeric readout, unit, equation, variable ID, SHA-256 digest, and table cell, with `font-variant-numeric: tabular-nums` so numbers align cleanly while sliders move.
- **Pixelify Sans (weight 500 only)** with `font-synthesis-weight: none` is used strictly on the subtle `CuperOS` heritage badge in the top bar. Weight 500 prevents synthetic bold from closing `C` into `O`, and no body text, headings, or data ever use the pixel font.

## 4. Layout and Elevation

Depth comes from subtle tonal separation (`--bg-ground` vs `--bg-surface` vs `--bg-elevated` vs `--bg-well`) and `1px solid` hairline borders rather than drop shadows, blur, or glassmorphism.

- **Top bar (`48px` sticky)**: `CuperOS` heritage badge and `gpu_stack` wordmark on the left, 6 view links (`Story`, `Calculator`, `DAG`, `Reference`, `Heatwave`, `Lab`) in the center, and `Search` (`Ctrl K`), desktop `Split`, theme toggle (`Ink`/`Paper`), and `GitHub` on the right.
- **Story view (`#story`)**: sticky left chapter rail on desktop (`>=1080px`) beside the centered essay column and slightly wider figure frames. Zero telemetry strip above the prose.
- **Tool telemetry strip**: mounted exclusively inside `Calculator`, `DAG`, and `Reference` to show live model status, engine mode (`WASM ready` vs `JS fallback`), and baseline summary numbers.
- **Optional Split-Pane (`>=1100px`)**: clicking `Split` switches to a resizable two-column CSS Grid (`grid-template-columns: var(--split-pct, 50%) 5px 1fr`) with a view selector in the secondary pane while maintaining a single `<h1>` on the page.
- **Mobile (`<=760px`)**: the top bar condenses to wordmark, search, and theme controls, with a sticky horizontal scrollable 6-tab bar directly beneath. Explainer popovers switch to bottom sheets at `<=600px`.

## 5. Components and Accessibility

- **Command Palette (`Ctrl+K` / `Cmd+K`)**: keyboard-navigable instant search across all 1,323 variables, 768 equations, 38 presets, 38 glossary terms, and 8 story chapters.
- **Provenance Badges**: explicit labels distinguishing `you entered`, `hardware spec`, `assumption`, `simulated`, and `circuit_reference`.
- **Explainers and Figures**: every technical term supports hover, focus, and tap; every figure includes `aria-label`, hidden caption summary, and a static final frame under `prefers-reduced-motion: reduce`.
- **Focus Ring**: `2px solid var(--status-assume)` with `2px` offset on `:focus-visible`.

## 6. Do's and Don'ts

### Do
- Keep the CSS cascade explicit with `@layer` in `site/src/styles/index.css`.
- Keep landing prose uncluttered and readable before exposing instrument controls.
- Use tabular monospace numbers and explicit provenance badges on computed outputs.
- Respect `prefers-reduced-motion` and keep desktop and mobile layouts free of horizontal overflow.

### Don't
- Do not add Tailwind or CSS `important` overrides.
- Do not use AI-slop visual clichés: purple-on-dark palettes, glowing colored borders, gradient keyword text, grid-line backgrounds, glassmorphism, headline biscuit pills, icon-stuffed bento grids, or over-nested rounded cards.
- Do not use em dashes, en dashes, exclamation points, or internal study codes in public copy.
- Do not use `Pixelify Sans` outside the `CuperOS` heritage badge.
