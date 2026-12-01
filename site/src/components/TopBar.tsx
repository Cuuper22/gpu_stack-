import { formatHash } from "../lib/router";
import type { ThemeMode } from "../lib/theme";
import type { ViewId } from "../lib/types";

export const NAV_ITEMS: Array<{ id: ViewId; label: string }> = [
  { id: "story", label: "Story" },
  { id: "calculator", label: "Calculator" },
  { id: "graph", label: "DAG" },
  { id: "reference", label: "Reference" },
  { id: "heatwave", label: "Heatwave" },
  { id: "lab", label: "Lab" },
];

interface Props {
  activeView: ViewId;
  splitActive: boolean;
  theme: ThemeMode;
  onSelectView: (view: ViewId) => void;
  onToggleSplit: () => void;
  onToggleTheme: () => void;
  onOpenSearch: () => void;
}

export function TopBar({
  activeView,
  splitActive,
  theme,
  onSelectView,
  onToggleSplit,
  onToggleTheme,
  onOpenSearch,
}: Props) {
  return (
    <>
      <header class="topbar">
        <div class="topbar-brand">
          <a
            class="cuperos-badge"
            href="https://cuuper22.github.io/"
            rel="noopener noreferrer"
            title="Back to CuperOS"
          >
            CuperOS
          </a>
          <a
            class="wordmark"
            href={formatHash({ view: "story" })}
            onClick={(e) => {
              e.preventDefault();
              onSelectView("story");
            }}
          >
            gpu_stack
          </a>
        </div>

        <nav class="topbar-nav" aria-label="Primary sections">
          {NAV_ITEMS.map((item) => (
            <a
              key={item.id}
              class="nav-tab"
              href={formatHash({ view: item.id })}
              aria-current={activeView === item.id ? "page" : undefined}
              onClick={(e) => {
                e.preventDefault();
                onSelectView(item.id);
              }}
            >
              {item.label}
            </a>
          ))}
        </nav>

        <div class="topbar-actions">
          <button
            type="button"
            class="tb-btn"
            id="btn-open-search"
            aria-label="Search variables, equations, presets, and terms"
            onClick={onOpenSearch}
          >
            <span class="tb-search-label">Search</span>
            <kbd class="tb-kbd">Ctrl K</kbd>
          </button>

          <button
            type="button"
            class="tb-btn tb-split-btn"
            id="btn-toggle-split"
            aria-pressed={splitActive}
            onClick={onToggleSplit}
            title="Toggle side-by-side split pane"
          >
            {splitActive ? "Single" : "Split"}
          </button>

          <button
            type="button"
            class="tb-btn"
            id="btn-toggle-theme"
            aria-label={theme === "dark" ? "Switch to Paper light theme" : "Switch to Ink dark theme"}
            onClick={onToggleTheme}
          >
            {theme === "dark" ? "Paper" : "Ink"}
          </button>

          <a
            class="tb-btn tb-github"
            href="https://github.com/Cuuper22/gpu_stack-"
            target="_blank"
            rel="noopener noreferrer"
          >
            GitHub
          </a>
        </div>
      </header>

      <nav class="mobile-tabbar" aria-label="Mobile sections">
        {NAV_ITEMS.map((item) => (
          <a
            key={item.id}
            class="nav-tab"
            href={formatHash({ view: item.id })}
            aria-current={activeView === item.id ? "page" : undefined}
            onClick={(e) => {
              e.preventDefault();
              onSelectView(item.id);
            }}
          >
            {item.label}
          </a>
        ))}
      </nav>
    </>
  );
}
