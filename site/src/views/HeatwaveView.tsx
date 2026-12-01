import { useEffect, useRef } from "preact/hooks";
import { dataUrl, fetchJson } from "../lib/dataCache";
import GPUStackHeatwave from "../widgets/heatwave/heatwave-lab.js";

interface Props {
  isSecondaryPane?: boolean;
}

export function HeatwaveView({ isSecondaryPane = false }: Props) {
  const hostRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = hostRef.current;
    if (!el || !GPUStackHeatwave) return;
    const handle = GPUStackHeatwave.mount(el, {
      dataUrl: dataUrl("e003-heatwave-lab-v1.json"),
      fetchJson,
    });
    return () => {
      if (handle && typeof handle.destroy === "function") {
        handle.destroy();
      }
    };
  }, []);

  return (
    <div class="view-container" id="view-heatwave">
      <div class="view-header">
        {isSecondaryPane ? (
          <h2>Heatwave: cluster power and outage forecasts</h2>
        ) : (
          <h1>Heatwave: cluster power and outage forecasts</h1>
        )}
        <p>
          Explore the four Heatwave experiments directly from the committed result files: power-cap packing over 21 forecast quantiles, outage response comparisons, grid price and carbon shifting, and known-ahead input ablations.
        </p>
      </div>
      <div ref={hostRef} id="heatwave-root" data-testid="heatwave-root" />
    </div>
  );
}
