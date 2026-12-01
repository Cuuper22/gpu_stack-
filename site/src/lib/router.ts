import type { RouteState, ViewId } from "./types";

export const VALID_VIEWS: readonly ViewId[] = [
  "story",
  "calculator",
  "graph",
  "reference",
  "heatwave",
  "lab",
];

function isViewId(v: string | null | undefined): v is ViewId {
  return !!v && (VALID_VIEWS as readonly string[]).includes(v);
}

export function parseHash(hashStr: string): RouteState {
  const cleaned = (hashStr || "").replace(/^#/, "");
  const [rawView, rawQuery] = cleaned.split("?");
  const viewPart = (rawView || "").toLowerCase();

  // Support in-page chapter anchors like #story-3 or #story-heatwave
  let view: ViewId = "story";
  if (isViewId(viewPart)) {
    view = viewPart;
  } else if (viewPart.startsWith("story")) {
    view = "story";
  }

  const params = new URLSearchParams(rawQuery || "");
  const splitParam = params.get("split");
  const splitView = isViewId(splitParam) ? splitParam : null;

  return {
    view,
    splitView,
    targetVar: params.get("var"),
    scope: params.get("scope"),
    preset: params.get("preset"),
    tab: params.get("tab"),
    term: params.get("term"),
  };
}

export function formatHash(route: Partial<RouteState> & { view: ViewId }): string {
  const params = new URLSearchParams();
  if (route.splitView) params.set("split", route.splitView);
  if (route.targetVar) params.set("var", route.targetVar);
  if (route.scope) params.set("scope", route.scope);
  if (route.preset) params.set("preset", route.preset);
  if (route.tab) params.set("tab", route.tab);
  if (route.term) params.set("term", route.term);
  const qs = params.toString();
  return `#${route.view}${qs ? `?${qs}` : ""}`;
}

export function navigateTo(route: Partial<RouteState> & { view: ViewId }): void {
  if (typeof window === "undefined") return;
  const next = formatHash(route);
  if (window.location.hash !== next) {
    window.location.hash = next;
  }
}
