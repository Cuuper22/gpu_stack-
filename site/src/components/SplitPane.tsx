import type { ComponentChildren } from "preact";
import { useRef, useState } from "preact/hooks";
import type { ViewId } from "../lib/types";
import { NAV_ITEMS } from "./TopBar";

interface Props {
  leftView: ViewId;
  rightView: ViewId;
  onChangeRightView: (v: ViewId) => void;
  onCloseSplit: () => void;
  leftContent: ComponentChildren;
  rightContent: ComponentChildren;
}

export function SplitPane({
  leftView,
  rightView,
  onChangeRightView,
  onCloseSplit,
  leftContent,
  rightContent,
}: Props) {
  const [splitPct, setSplitPct] = useState(50);
  const [dragging, setDragging] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);

  function startDrag(e: PointerEvent) {
    e.preventDefault();
    setDragging(true);
    const el = containerRef.current;
    if (!el) return;

    function onMove(ev: PointerEvent) {
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const raw = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * 100;
      setSplitPct(Math.max(28, Math.min(72, raw)));
    }

    function onUp() {
      setDragging(false);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    }

    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
  }

  return (
    <div
      ref={containerRef}
      class="split-workbench"
      style={{ "--split-pct": `${splitPct}%` } as Record<string, string>}
      data-testid="split-pane"
    >
      <div class="split-pane-col" data-pane="left">
        <div class="split-pane-header">
          <span class="mono">Left pane: {leftView}</span>
        </div>
        {leftContent}
      </div>

      <div
        class={`split-divider ${dragging ? "is-dragging" : ""}`}
        role="separator"
        aria-orientation="vertical"
        aria-label="Resize split panes"
        tabIndex={0}
        onPointerDown={startDrag}
        onKeyDown={(e) => {
          if (e.key === "ArrowLeft") setSplitPct((p) => Math.max(28, p - 4));
          if (e.key === "ArrowRight") setSplitPct((p) => Math.min(72, p + 4));
        }}
      />

      <div class="split-pane-col" data-pane="right">
        <div class="split-pane-header">
          <label class="mono" for="split-right-select">
            Right pane
          </label>
          <div style={{ display: "flex", gap: "6px", alignItems: "center" }}>
            <select
              id="split-right-select"
              value={rightView}
              onChange={(e) => onChangeRightView((e.target as HTMLSelectElement).value as ViewId)}
            >
              {NAV_ITEMS.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.label}
                </option>
              ))}
            </select>
            <button type="button" class="tb-btn" onClick={onCloseSplit}>
              Close
            </button>
          </div>
        </div>
        {rightContent}
      </div>
    </div>
  );
}
