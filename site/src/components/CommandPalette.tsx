import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "preact/hooks";
import { querySearchIndex, type SearchItem } from "../lib/searchIndex";

interface Props {
  open: boolean;
  items: SearchItem[];
  onClose: () => void;
  onSelect: (item: SearchItem) => void;
}

export function CommandPalette({ open, items, onClose, onSelect }: Props) {
  const [query, setQuery] = useState("");
  const [selectedIdx, setSelectedIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);

  const results = useMemo(() => querySearchIndex(items, query, 36), [items, query]);

  useLayoutEffect(() => {
    if (!open) return;
    setQuery("");
    setSelectedIdx(0);
    if (typeof window !== "undefined") {
      (window as unknown as { GPUStackExplain?: { close?: () => void } }).GPUStackExplain?.close?.();
    }
    inputRef.current?.focus();
    const onWinKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener("keydown", onWinKeyDown, true);
    return () => window.removeEventListener("keydown", onWinKeyDown, true);
  }, [open, onClose]);

  useEffect(() => {
    setSelectedIdx(0);
  }, [query]);

  if (!open) return null;

  function handleKeyDown(e: KeyboardEvent) {
    if (e.key === "Escape") {
      e.preventDefault();
      onClose();
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      setSelectedIdx((i) => Math.min(results.length - 1, i + 1));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setSelectedIdx((i) => Math.max(0, i - 1));
    } else if (e.key === "Enter" && results[selectedIdx]) {
      e.preventDefault();
      onSelect(results[selectedIdx]);
      onClose();
    }
  }

  return (
    <div
      class="cmd-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Search variables, equations, presets, and terms"
      id="command-palette"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div class="cmd-dialog" onKeyDown={handleKeyDown}>
        <div class="cmd-input-wrap">
          <input
            ref={inputRef}
            id="command-palette-input"
            class="cmd-input"
            type="search"
            placeholder="Search 1,323 variables, 768 equations, 38 presets, 38 terms, or 8 chapters..."
            value={query}
            onInput={(e) => setQuery((e.target as HTMLInputElement).value)}
            aria-label="Search query"
            autocomplete="off"
          />
          <button type="button" class="tb-btn" onClick={onClose}>
            Esc
          </button>
        </div>

        <ul class="cmd-list" role="listbox" aria-label="Search results">
          {results.length === 0 ? (
            <li class="cmd-item">
              <span class="cmd-item-sub">No matching variables, equations, presets, or terms.</span>
            </li>
          ) : (
            results.map((item, idx) => (
              <li
                key={item.id}
                role="option"
                aria-selected={idx === selectedIdx}
                class={`cmd-item ${idx === selectedIdx ? "is-selected" : ""}`}
                onMouseEnter={() => setSelectedIdx(idx)}
                onClick={() => {
                  onSelect(item);
                  onClose();
                }}
              >
                <span class="cmd-item-title">{item.title}</span>
                <span class="cmd-item-badge">
                  {item.kind} | {item.badge}
                </span>
                <span class="cmd-item-sub">{item.subtitle}</span>
              </li>
            ))
          )}
        </ul>

        <div class="cmd-foot">
          <span>Use Up and Down arrows to move, Enter to open, Esc to close.</span>
          <span class="mono">{results.length} shown</span>
        </div>
      </div>
    </div>
  );
}
