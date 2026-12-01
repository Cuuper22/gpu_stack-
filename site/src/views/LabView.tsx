import { useEffect, useState } from "preact/hooks";
import { ProvenanceBadge } from "../components/ProvenanceBadge";
import { fetchJson } from "../lib/dataCache";

type LabTabId = "recovery" | "learning" | "stress" | "energy";

interface LabData {
  schema: string;
  provenance: {
    archive_tag: string;
    source_artifacts: Record<string, string>;
    archived_raw_traces: Record<string, string | { path: string; bytes: number; sha256: string }>;
  };
  recovery_mechanics: {
    failure_intervals: Array<{
      id: string;
      site_id: string;
      cause: string;
      start_ns: number;
      end_ns: number;
      duration_ns: number;
    }>;
    policies: Array<{
      policy_id: string;
      policy_role: string;
      metrics: {
        mechanical_completion_time_ns: number;
        attempted_compute_flops: number;
        valid_final_state_compute_flops: number;
        lost_compute_flops: number;
        recomputed_compute_flops: number;
        total_inter_site_link_bytes: number;
        traffic_by_class: Record<string, number>;
        completed_collective_link_bytes: number;
        aborted_collective_link_bytes: number;
        remote_checkpoint_replication_link_bytes: number;
        remote_checkpoint_restore_link_bytes: number;
        planned_state_migration_link_bytes: number;
        recovery_state_redistribution_link_bytes: number;
      };
      episodes: Array<{
        episode_id: string;
        target_site_id: string;
        failure_observed_at_ns: number;
        physical_recovery_at_ns: number;
        restore_started_at_ns: number;
        restore_completed_at_ns: number;
        replay_completed_at_ns: number;
        membership_rejoined_at_ns: number;
      }>;
    }>;
  };
  screening_mechanics: {
    runs: Array<{
      policy: string;
      comparison_role: string;
      elapsed_ns: number;
      epoch_count: number;
      initial_local_steps: number;
      final_local_steps: number;
    }>;
  };
  learning_calibration: {
    target: { held_out_nll: number };
    learning_curves: Array<{
      arm_id: string;
      label: string;
      interrupted: boolean;
      points: Array<{ wall_tick: number; median_nll: number; minimum_nll: number; maximum_nll: number }>;
    }>;
    falsifier_results: Record<string, boolean>;
  };
  equal_work: {
    canonical_target: { canonical_tokens: number; logical_ticks: number };
    noninferiority_margin_nll: number;
    paired_effects: {
      adaptive_minus_fixed_nll: { median: number; lower_bound: number; upper_bound: number };
      adaptive_to_fixed_device_energy_ratio: { median: number; lower_bound: number; upper_bound: number };
      attempted_flop_savings: { median: number; lower_bound: number; upper_bound: number };
      opportunity_tick_savings: { median: number; lower_bound: number; upper_bound: number };
    };
    falsifier_results: Record<string, boolean>;
    learning_curves: Array<{
      policy_id: string;
      label: string;
      points: Array<{ wall_tick: number; median_nll: number }>;
    }>;
  };
  semantic_consistency: {
    paired_effects: Array<{
      effect_id: string;
      label: string;
      display_value: string;
      interval_display: string;
      passed: boolean;
    }>;
    families: Array<{
      family_id: string;
      ranking_state: string;
      learning_delta: number;
      learning_delta_display: string;
      completion_ratio: number;
      completion_ratio_display: string;
      wan_ratio: number;
      wan_ratio_display: string;
      replayed_work_display: string;
      energy_display: string;
      abstention_reason: string | null;
    }>;
  };
  checkpoint_power_sensor: {
    logger: {
      requested_poll_ms: number;
      effective_update_period_ms: number;
      selected_delay_ms: number;
    };
    arm_rows: Array<{
      arm_code: string;
      checkpoint_cadence: string;
      continuation: string;
      median_checkpoint_count: number;
      median_idle_subtracted_gpu_board_energy_j: number;
      run_count: number;
    }>;
  };
  checkpoint_energy_factorial: {
    counter_calibration: {
      api: string;
      requested_poll_interval_ms: number;
      effective_update_period_ms: number;
      effective_update_count: number;
    };
    arm_rows: Array<{
      arm_code: string;
      checkpoint_cadence: string;
      continuation: string;
      median_checkpoint_count: number;
      median_checkpoint_bytes: number;
      median_raw_run_energy_j: number;
      median_final_held_out_nll: number;
      median_opportunity_ticks: number;
    }>;
    sparse_continuation_salvage: {
      device_energy_ratio: { median: number; lower_bound: number; upper_bound: number };
      attempted_flop_saving_fraction: { median: number; lower_bound: number; upper_bound: number };
      opportunity_tick_saving: { median: number; lower_bound: number; upper_bound: number };
      nll_difference: { median: number; lower_bound: number; upper_bound: number };
    };
    mechanism_gates: Record<string, boolean>;
    salvage_gates: Record<string, boolean>;
  };
}

const POLICY_LABELS: Record<string, string> = {
  "synchronous-wait-restore": "Synchronous wait and restore",
  "fixed-local-checkpoint-restart": "Fixed local checkpoint restart",
  "adaptive-recovery": "Adaptive survivor continuation",
  "future-trace-recovery-oracle": "Future-trace oracle (upper bound)",
  synchronous: "Synchronous lockstep",
  fixed_local: "Fixed periodic averaging",
  adaptive_cadence: "Adaptive sync cadence",
};

const FAMILY_LABELS: Record<string, string> = {
  "E1-bursty-wan": "Bursty cross-site link",
  "E2-low-wan-then-failure": "Slow link followed by outage",
  "E3-power-throttle-with-fast-wan": "Power throttle on fast link",
  "E4-failure-inside-wan-collapse": "Outage during link collapse",
  "E5-short-alternating-stress": "Short alternating link and power stress",
  "E6-repeated-membership-loss": "Repeated site membership loss",
};

const RANKING_LABELS: Record<string, string> = {
  fixed_wins: "Fixed periodic averaging wins",
  abstain: "Abstain (inconclusive or unsafe)",
  unsupported: "Adaptive claim unsupported",
};

const ARM_LABELS: Record<string, string> = {
  A: "Arm A: Sparse checkpoints, rollback on outage",
  B: "Arm B: Dense checkpoints, rollback on outage",
  C: "Arm C: Sparse checkpoints, survivor continues",
  D: "Arm D: Dense checkpoints, survivor continues",
};

const LAB_TABS: Array<{ id: LabTabId; label: string }> = [
  { id: "recovery", label: "Recovery timeline" },
  { id: "learning", label: "Learning and equal work" },
  { id: "stress", label: "Adaptive controller under stress" },
  { id: "energy", label: "Power sensor and checkpoint energy" },
];

function fmtGb(bytes: number): string {
  return `${(bytes / 1e9).toFixed(2)} GB`;
}

function fmtMs(ns: number): string {
  return `${Math.round(ns / 1e6).toLocaleString("en-US")} ms`;
}

interface Props {
  isSecondaryPane?: boolean;
}

export function LabView({ isSecondaryPane = false }: Props) {
  const [data, setData] = useState<LabData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<LabTabId>("recovery");

  useEffect(() => {
    fetchJson<LabData>("e001-e002-lab-summary-v1.json")
      .then(setData)
      .catch((e) => setError(e instanceof Error ? e.message : String(e)));
  }, []);

  function onTabKeyDown(e: KeyboardEvent, idx: number) {
    let next: number | null = null;
    if (e.key === "ArrowRight") next = (idx + 1) % LAB_TABS.length;
    else if (e.key === "ArrowLeft") next = (idx - 1 + LAB_TABS.length) % LAB_TABS.length;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = LAB_TABS.length - 1;
    if (next !== null) {
      e.preventDefault();
      setActiveTab(LAB_TABS[next].id);
    }
  }

  return (
    <div class="view-container o2lab" id="view-lab" data-testid="lab-view">
      <div class="view-header">
        {isSecondaryPane ? (
          <h2>Training across unreliable datacenters</h2>
        ) : (
          <h1>Training across unreliable datacenters</h1>
        )}
        <p>
          Small-scale laptop GPU runs and discrete-event multi-site simulations testing what happens when one datacenter drops offline during training, how weight averaging behaves under stress, and why a slow power sensor ruined the first energy measurement.
        </p>
      </div>

      {error && <p class="gsc-error">Could not load lab summary: {error}</p>}
      {!data && !error && <p class="muted">Loading distilled datacenter lab results...</p>}

      {data && (
        <>
          <div class="lab-tabs" role="tablist" aria-label="Datacenter lab sections">
            {LAB_TABS.map((t, idx) => (
              <button
                key={t.id}
                type="button"
                role="tab"
                id={`lab-tab-${t.id}`}
                class="lab-tab-btn"
                aria-selected={activeTab === t.id}
                aria-controls="lab-panel"
                tabIndex={activeTab === t.id ? 0 : -1}
                onClick={() => setActiveTab(t.id)}
                onKeyDown={(e) => onTabKeyDown(e, idx)}
              >
                {t.label}
              </button>
            ))}
          </div>

          <div
            id="lab-panel"
            class="lab-body"
            role="tabpanel"
            aria-labelledby={`lab-tab-${activeTab}`}
            tabIndex={0}
          >
            {activeTab === "recovery" && <RecoveryTab data={data} />}
            {activeTab === "learning" && <LearningTab data={data} />}
            {activeTab === "stress" && <StressTab data={data} />}
            {activeTab === "energy" && <EnergyTab data={data} />}
          </div>

          <details class="lab-provenance" data-testid="lab-provenance">
            <summary>Provenance and archived traces</summary>
            <p class="lab-note" style={{ marginTop: "6px" }}>
              This view reads a single compact summary file distilled from the full experiment artifacts. Raw per-step traces and NVML waveform dumps remain preserved permanently in git at tag{" "}
              <code class="mono">{data.provenance.archive_tag}</code>.
            </p>
            <p class="lab-note" style={{ marginTop: "8px", fontWeight: 600 }}>
              Source artifact SHA-256 digests:
            </p>
            <ul class="lab-hash-list">
              {Object.entries(data.provenance.source_artifacts).map(([k, hash]) => (
                <li key={k}>
                  {k}: {hash}
                </li>
              ))}
            </ul>
            <p class="lab-note" style={{ marginTop: "10px", fontWeight: 600 }}>
              Archived raw trace digests (preserved at {data.provenance.archive_tag}):
            </p>
            <ul class="lab-hash-list">
              {Object.entries(data.provenance.archived_raw_traces).map(([k, entry]) => (
                <li key={k}>
                  {typeof entry === "string"
                    ? `${k}: ${entry}`
                    : `${k}: ${entry.path} (${(entry.bytes / 1e6).toFixed(1)} MB) - sha256: ${entry.sha256}`}
                </li>
              ))}
            </ul>
          </details>
        </>
      )}
    </div>
  );
}

function RecoveryTab({ data }: { data: LabData }) {
  const rm = data.recovery_mechanics;
  const maxNs = Math.max(...rm.policies.map((p) => p.metrics.mechanical_completion_time_ns), 1600e6);
  const W = 680;
  const H = 220;
  const L = 195;
  const R = 18;
  const T = 26;
  const B = 32;
  const rowH = (H - T - B) / rm.policies.length;
  const X = (ns: number) => L + ((W - L - R) * ns) / maxNs;

  return (
    <div class="lab-pane">
      <div class="lab-boundary">
        <strong>Evidence boundary:</strong> This simulation checks mechanical recovery time, work conservation, and network traffic only. It does not measure whether the model learned as well.
      </div>

      <p class="lab-caption">
        Four recovery policies face the exact same two site outages on a shared clock: a regional network isolation (180 ms to 320 ms) and an accelerator host loss (820 ms to 980 ms). Every policy reaches the same durable training step.
      </p>

      <div class="lab-scroll">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          class="lab-chart"
          role="img"
          aria-label="Shared-clock recovery timeline comparing four policies across two site outages"
        >
          {/* Failure interval bands */}
          {rm.failure_intervals.map((f) => (
            <g key={f.id}>
              <rect
                x={X(f.start_ns)}
                y={T}
                width={X(f.end_ns) - X(f.start_ns)}
                height={H - T - B}
                fill="var(--status-alert)"
                opacity="0.16"
              />
              <text x={X(f.start_ns) + 3} y={T - 6} class="lab-axis" style={{ fill: "var(--status-alert)" }}>
                Outage: {Math.round(f.start_ns / 1e6)} to {Math.round(f.end_ns / 1e6)} ms
              </text>
            </g>
          ))}

          {/* Policy bars */}
          {rm.policies.map((p, idx) => {
            const y = T + idx * rowH + 8;
            const bh = Math.max(18, rowH - 18);
            const endX = X(p.metrics.mechanical_completion_time_ns);
            return (
              <g key={p.policy_id}>
                <text x={L - 8} y={y + bh / 2 + 4} text-anchor="end" class="lab-axis">
                  {(POLICY_LABELS[p.policy_id] || p.policy_id).slice(0, 28)}
                </text>
                <rect
                  x={L}
                  y={y}
                  width={Math.max(4, endX - L)}
                  height={bh}
                  fill={p.policy_id === "adaptive-recovery" ? "var(--accent-primary)" : "var(--accent-signal)"}
                  opacity={p.policy_id === "adaptive-recovery" ? "0.85" : "0.45"}
                />
                {p.episodes.map((ep) => (
                  <rect
                    key={ep.episode_id}
                    x={X(ep.restore_started_at_ns)}
                    y={y + 3}
                    width={Math.max(4, X(ep.membership_rejoined_at_ns) - X(ep.restore_started_at_ns))}
                    height={bh - 6}
                    fill="var(--status-assume)"
                    opacity="0.9"
                  />
                ))}
                <text x={endX + 4} y={y + bh / 2 + 4} class="lab-axis">
                  {fmtMs(p.metrics.mechanical_completion_time_ns)}
                </text>
              </g>
            );
          })}

          {[0, 400e6, 800e6, 1200e6, 1600e6].map((tick) => (
            <g key={tick}>
              <line x1={X(tick)} x2={X(tick)} y1={T} y2={H - B} class="lab-grid" />
              <text x={X(tick)} y={H - 10} text-anchor="middle" class="lab-axis">
                {Math.round(tick / 1e6)} ms
              </text>
            </g>
          ))}
        </svg>
      </div>

      <p class="lab-legend">
        <span><i class="lab-key" style={{ background: "var(--accent-primary)" }} />Adaptive survivor continuation</span>
        <span><i class="lab-key" style={{ background: "var(--accent-signal)", opacity: 0.6 }} />Comparison policies</span>
        <span><i class="lab-key" style={{ background: "var(--status-assume)" }} />Restore and replay window</span>
        <span><i class="lab-key" style={{ background: "var(--status-alert)", opacity: 0.4 }} />Site outage</span>
      </p>

      <h3 class="lab-h">Work conservation and inter-site traffic</h3>
      <div class="lab-scroll">
        <table class="lab-table">
          <thead>
            <tr>
              <th>Policy</th>
              <th class="num">Completion</th>
              <th class="num">Retained / Attempted compute</th>
              <th class="num">Lost compute</th>
              <th class="num">Total WAN bytes</th>
              <th class="num">Collective / Checkpoint / Restore</th>
            </tr>
          </thead>
          <tbody>
            {rm.policies.map((p) => {
              const m = p.metrics;
              const retainedPct = ((m.valid_final_state_compute_flops / Math.max(1, m.attempted_compute_flops)) * 100).toFixed(1);
              const lostPct = ((m.lost_compute_flops / Math.max(1, m.attempted_compute_flops)) * 100).toFixed(1);
              return (
                <tr key={p.policy_id}>
                  <td>{POLICY_LABELS[p.policy_id] || p.policy_id}</td>
                  <td class="num">{fmtMs(m.mechanical_completion_time_ns)}</td>
                  <td class="num">{retainedPct}% retained</td>
                  <td class="num">{lostPct}%</td>
                  <td class="num">{fmtGb(m.total_inter_site_link_bytes)}</td>
                  <td class="num">
                    {fmtGb(m.completed_collective_link_bytes)} / {fmtGb(m.remote_checkpoint_replication_link_bytes)} / {fmtGb(m.remote_checkpoint_restore_link_bytes)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <h3 class="lab-h">Initial three-site cadence screening</h3>
      <div class="lab-scroll">
        <table class="lab-table">
          <thead>
            <tr>
              <th>Policy</th>
              <th class="num">Simulated wall time</th>
              <th class="num">Sync epochs</th>
              <th class="num">Local steps (start to end)</th>
            </tr>
          </thead>
          <tbody>
            {data.screening_mechanics.runs.map((r) => (
              <tr key={r.policy}>
                <td>{POLICY_LABELS[r.policy] || r.policy}</td>
                <td class="num">{Math.round(r.elapsed_ns / 1e9).toLocaleString("en-US")} s</td>
                <td class="num">{r.epoch_count}</td>
                <td class="num">
                  {r.initial_local_steps} to {r.final_local_steps}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function LearningTab({ data }: { data: LabData }) {
  const cal = data.learning_calibration;
  const eq = data.equal_work;
  const pe = eq.paired_effects;

  const renderNllChart = (
    curves: Array<{ label: string; points: Array<{ wall_tick: number; median_nll: number }> }>,
    title: string,
    targetNll?: number
  ) => {
    const allX = curves.flatMap((c) => c.points.map((p) => p.wall_tick));
    const allY = curves.flatMap((c) => c.points.map((p) => p.median_nll));
    if (targetNll) allY.push(targetNll);
    const x0 = Math.min(...allX);
    const x1 = Math.max(...allX);
    const y0 = Math.min(...allY) * 0.96;
    const y1 = Math.max(...allY) * 1.03;
    const W = 520;
    const H = 210;
    const L = 48;
    const R = 16;
    const T = 16;
    const B = 32;
    const X = (v: number) => L + ((W - L - R) * (v - x0)) / Math.max(1e-9, x1 - x0);
    const Y = (v: number) => T + (H - T - B) * (1 - (v - y0) / Math.max(1e-9, y1 - y0));
    const palette = [
      "var(--ink-secondary)",
      "var(--accent-signal)",
      "var(--status-alert)",
      "var(--status-spec)",
      "var(--accent-primary)",
    ];

    return (
      <div>
        <h3 class="lab-h" style={{ marginTop: 0 }}>{title}</h3>
        <svg viewBox={`0 0 ${W} ${H}`} class="svg-chart-box" role="img" aria-label={title}>
          {[0, 0.33, 0.66, 1].map((frac) => {
            const val = y0 + frac * (y1 - y0);
            return (
              <g key={frac}>
                <line x1={L} x2={W - R} y1={Y(val)} y2={Y(val)} class="lab-grid" />
                <text x={L - 6} y={Y(val) + 4} text-anchor="end" class="lab-axis">
                  {val.toFixed(2)}
                </text>
              </g>
            );
          })}
          {targetNll && (
            <line
              x1={L}
              x2={W - R}
              y1={Y(targetNll)}
              y2={Y(targetNll)}
              stroke="var(--status-assume)"
              stroke-dasharray="4 3"
              stroke-width="1.5"
            />
          )}
          {curves.map((c, i) => (
            <polyline
              key={c.label}
              fill="none"
              stroke={palette[i % palette.length]}
              stroke-width={i === curves.length - 1 ? 2.5 : 1.7}
              points={c.points.map((p) => `${X(p.wall_tick).toFixed(1)},${Y(p.median_nll).toFixed(1)}`).join(" ")}
            />
          ))}
          <text x={L} y={H - 8} class="lab-axis">
            tick {x0}
          </text>
          <text x={W - R} y={H - 8} text-anchor="end" class="lab-axis">
            wall ticks (end {x1})
          </text>
        </svg>
        <p class="lab-legend" style={{ marginTop: "8px" }}>
          {curves.map((c, i) => (
            <span key={c.label}>
              <i class="lab-key" style={{ background: palette[i % palette.length] }} />
              {c.label}
            </span>
          ))}
        </p>
      </div>
    );
  };

  return (
    <div class="lab-pane">
      <p class="lab-caption">
        Matched laptop-GPU runs testing whether letting the surviving site keep training during an outage preserves held-out loss at an equal budget of{" "}
        <span class="mono">{eq.canonical_target.canonical_tokens.toLocaleString("en-US")}</span> canonical tokens.
      </p>

      <div class="lab-summary-grid">
        <div class="lab-metric-card">
          <span class="lab-metric-label">Attempted work saved</span>
          <span class="lab-metric-value">
            -{(pe.attempted_flop_savings.median * 100).toFixed(2)}%
          </span>
          <p class="lab-metric-detail">
            90% interval [{(pe.attempted_flop_savings.lower_bound * 100).toFixed(2)}%, {(pe.attempted_flop_savings.upper_bound * 100).toFixed(2)}%]
          </p>
        </div>
        <div class="lab-metric-card">
          <span class="lab-metric-label">Wall ticks saved</span>
          <span class="lab-metric-value">{pe.opportunity_tick_savings.median.toFixed(0)} ticks</span>
          <p class="lab-metric-detail">
            90% interval [{pe.opportunity_tick_savings.lower_bound.toFixed(0)}, {pe.opportunity_tick_savings.upper_bound.toFixed(0)}]
          </p>
        </div>
        <div class="lab-metric-card">
          <span class="lab-metric-label">Held-out NLL difference</span>
          <span class="lab-metric-value">+{pe.adaptive_minus_fixed_nll.median.toFixed(4)}</span>
          <p class="lab-metric-detail">
            Within +/-{eq.noninferiority_margin_nll.toFixed(2)} margin (upper {pe.adaptive_minus_fixed_nll.upper_bound.toFixed(4)})
          </p>
        </div>
        <div class="lab-metric-card">
          <span class="lab-metric-label">Initial GPU energy ratio</span>
          <span class="lab-metric-value">{pe.adaptive_to_fixed_device_energy_ratio.median.toFixed(3)}x</span>
          <p class="lab-metric-detail">
            Failed 1.05x bound (upper {pe.adaptive_to_fixed_device_energy_ratio.upper_bound.toFixed(3)}x); investigated in Energy tab
          </p>
        </div>
      </div>

      <div class="lab-two-col">
        {renderNllChart(cal.learning_curves, "Five-arm calibration (held-out NLL over wall ticks)", cal.target.held_out_nll)}
        {renderNllChart(eq.learning_curves, "Equal-work comparison at 524,288 canonical tokens")}
      </div>

      <h3 class="lab-h">Equal-work falsifier checks</h3>
      <ul class="lab-gate-list">
        {Object.entries(eq.falsifier_results).map(([k, passed]) => (
          <li key={k} class="lab-gate-item">
            <span>{k.replace(/_/g, " ")}</span>
            <ProvenanceBadge label={passed ? "passed" : "failed"} kind={passed ? "spec" : "alert"} />
          </li>
        ))}
      </ul>
    </div>
  );
}

function StressTab({ data }: { data: LabData }) {
  const sc = data.semantic_consistency;
  const maxWan = Math.max(2.8, ...sc.families.map((f) => f.wan_ratio));
  const W = 640;
  const H = 220;
  const L = 195;
  const R = 24;
  const T = 20;
  const B = 28;
  const rowH = (H - T - B) / sc.families.length;
  const X = (v: number) => L + ((W - L - R) * v) / maxWan;

  return (
    <div class="lab-pane">
      <div class="lab-boundary">
        <strong>Honest outcome:</strong> The adaptive controller does not earn a win over plain periodic weight averaging across the six unseen stress families. The overall decision is to abstain from making a superiority claim.
      </div>

      <div class="lab-summary-grid">
        {sc.paired_effects.map((eff) => (
          <div class="lab-metric-card" key={eff.effect_id}>
            <span class="lab-metric-label">{eff.label}</span>
            <span class="lab-metric-value">{eff.display_value}</span>
            <p class="lab-metric-detail">
              Interval {eff.interval_display}{" "}
              <ProvenanceBadge label={eff.passed ? "within bound" : "outside bound"} kind={eff.passed ? "spec" : "alert"} />
            </p>
          </div>
        ))}
      </div>

      <p class="lab-caption">
        Across the six unseen stress regimes, the adaptive controller issued 32 total abstentions (48 warning steps and 24 hard fallbacks) while still sending roughly twice as many WAN bytes as fixed periodic averaging.
      </p>

      <div class="lab-scroll">
        <svg viewBox={`0 0 ${W} ${H}`} class="lab-chart" role="img" aria-label="Completion time ratio and WAN traffic ratio across six unseen stress families">
          <line x1={X(1)} x2={X(1)} y1={T} y2={H - B} stroke="var(--status-assume)" stroke-dasharray="4 3" stroke-width="1.5" />
          <text x={X(1)} y={T - 5} text-anchor="middle" class="lab-axis">1.0x (tie)</text>
          {sc.families.map((f, idx) => {
            const y = T + idx * rowH + 5;
            return (
              <g key={f.family_id}>
                <text x={L - 8} y={y + 14} text-anchor="end" class="lab-axis">
                  {(FAMILY_LABELS[f.family_id] || f.family_id).slice(0, 28)}
                </text>
                <rect x={L} y={y} width={Math.max(2, X(f.completion_ratio) - L)} height={9} fill="var(--accent-primary)" />
                <rect x={L} y={y + 11} width={Math.max(2, X(f.wan_ratio) - L)} height={9} fill="var(--status-alert)" opacity="0.78" />
                <text x={X(f.wan_ratio) + 4} y={y + 19} class="lab-axis">
                  {f.wan_ratio_display}
                </text>
              </g>
            );
          })}
          {[0, 0.5, 1, 1.5, 2, 2.5].map((tick) => (
            <text key={tick} x={X(tick)} y={H - 8} text-anchor="middle" class="lab-axis">
              {tick}x
            </text>
          ))}
        </svg>
      </div>
      <p class="lab-legend">
        <span><i class="lab-key" style={{ background: "var(--accent-primary)" }} />Completion time ratio (adaptive / fixed)</span>
        <span><i class="lab-key" style={{ background: "var(--status-alert)", opacity: 0.8 }} />WAN bytes ratio (adaptive / fixed)</span>
      </p>

      <div class="lab-scroll">
        <table class="lab-table">
          <thead>
            <tr>
              <th>Unseen stress family</th>
              <th class="num">Learning delta</th>
              <th class="num">Completion ratio</th>
              <th class="num">WAN ratio</th>
              <th>Outcome</th>
            </tr>
          </thead>
          <tbody>
            {sc.families.map((f) => (
              <tr key={f.family_id}>
                <td>{FAMILY_LABELS[f.family_id] || f.family_id}</td>
                <td class="num">{f.learning_delta_display}</td>
                <td class="num">{f.completion_ratio_display}</td>
                <td class="num">{f.wan_ratio_display}</td>
                <td>{RANKING_LABELS[f.ranking_state] || f.ranking_state}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function EnergyTab({ data }: { data: LabData }) {
  const sensor = data.checkpoint_power_sensor;
  const fac = data.checkpoint_energy_factorial;
  const salvage = fac.sparse_continuation_salvage;
  const maxJ = Math.max(185, ...fac.arm_rows.map((a) => a.median_raw_run_energy_j));
  const W = 540;
  const H = 190;
  const L = 190;
  const R = 56;
  const T = 16;
  const B = 28;
  const rowH = (H - T - B) / fac.arm_rows.length;
  const X = (j: number) => L + ((W - L - R) * j) / maxJ;

  return (
    <div class="lab-pane">
      <div class="lab-two-col">
        <div class="inst-panel" style={{ borderLeft: "3px solid var(--status-alert)" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px", marginBottom: "6px" }}>
            <h3 style={{ margin: 0, fontSize: "15.5px" }}>First measurement: sensor too slow</h3>
            <ProvenanceBadge label="rejected" kind="alert" />
          </div>
          <p class="lab-note">
            All 32 laptop GPU runs finished cleanly, but polling instantaneous power every{" "}
            <span class="mono">{sensor.logger.requested_poll_ms} ms</span> only returned fresh hardware readings every{" "}
            <span class="mono">{Math.round(sensor.logger.effective_update_period_ms)} ms</span> (about 24.7x coarser than requested). Those energy numbers were thrown out rather than reported as evidence.
          </p>
        </div>

        <div class="inst-panel" style={{ borderLeft: "3px solid var(--status-spec)" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px", marginBottom: "6px" }}>
            <h3 style={{ margin: 0, fontSize: "15.5px" }}>Follow-up: hardware energy counter</h3>
            <ProvenanceBadge label="mechanism confirmed" kind="spec" />
          </div>
          <p class="lab-note">
            Switching to the GPU's cumulative hardware energy counter (median refresh{" "}
            <span class="mono">{fac.counter_calibration.effective_update_period_ms.toFixed(1)} ms</span>) cleanly separated checkpoint frequency from survivor continuation. Dense checkpointing caused the extra energy cost (11.75 J per run interaction; 3.09 J in checkpoint phases).
          </p>
        </div>
      </div>

      <div class="lab-summary-grid">
        <div class="lab-metric-card">
          <span class="lab-metric-label">Cadence x continuation interaction</span>
          <span class="lab-metric-value">11.75 J / run</span>
          <p class="lab-metric-detail">Checkpoint-related group accounts for 3.09 J</p>
        </div>
        <div class="lab-metric-card">
          <span class="lab-metric-label">Sparse continuation energy ratio</span>
          <span class="lab-metric-value">{salvage.device_energy_ratio.median.toFixed(3)}x</span>
          <p class="lab-metric-detail">
            90% upper {salvage.device_energy_ratio.upper_bound.toFixed(3)}x (within 1.05x bound)
          </p>
        </div>
        <div class="lab-metric-card">
          <span class="lab-metric-label">Work and time saved</span>
          <span class="lab-metric-value">
            -{(salvage.attempted_flop_saving_fraction.median * 100).toFixed(2)}% / {salvage.opportunity_tick_saving.median.toFixed(0)} ticks
          </span>
          <p class="lab-metric-detail">Kept the recovery win with lower energy</p>
        </div>
      </div>

      <h3 class="lab-h">Four-arm cumulative GPU energy (2x2 factorial)</h3>
      <div class="lab-scroll">
        <svg viewBox={`0 0 ${W} ${H}`} class="lab-chart" role="img" aria-label="Median GPU energy per run across the four factorial arms A, B, C, and D">
          {fac.arm_rows.map((arm, idx) => {
            const y = T + idx * rowH + 6;
            const bh = Math.max(18, rowH - 14);
            const fill =
              arm.arm_code === "C"
                ? "var(--status-spec)"
                : arm.arm_code === "D"
                  ? "var(--status-alert)"
                  : "var(--accent-primary)";
            return (
              <g key={arm.arm_code}>
                <text x={L - 8} y={y + bh / 2 + 4} text-anchor="end" class="lab-axis">
                  Arm {arm.arm_code}: {arm.checkpoint_cadence}, {arm.continuation}
                </text>
                <rect x={L} y={y} width={Math.max(4, X(arm.median_raw_run_energy_j) - L)} height={bh} fill={fill} opacity="0.82" />
                <text x={X(arm.median_raw_run_energy_j) + 6} y={y + bh / 2 + 4} class="lab-axis">
                  {arm.median_raw_run_energy_j.toFixed(1)} J
                </text>
              </g>
            );
          })}
          {[0, 50, 100, 150].map((tick) => (
            <text key={tick} x={X(tick)} y={H - 8} text-anchor="middle" class="lab-axis">
              {tick} J
            </text>
          ))}
        </svg>
      </div>

      <div class="lab-scroll">
        <table class="lab-table">
          <thead>
            <tr>
              <th>Factorial arm</th>
              <th class="num">Checkpoints</th>
              <th class="num">Checkpoint bytes</th>
              <th class="num">Median GPU energy</th>
              <th class="num">Held-out NLL</th>
              <th class="num">Ticks</th>
            </tr>
          </thead>
          <tbody>
            {fac.arm_rows.map((a) => (
              <tr key={a.arm_code}>
                <td>{ARM_LABELS[a.arm_code] || a.arm_code}</td>
                <td class="num">{a.median_checkpoint_count}</td>
                <td class="num">{(a.median_checkpoint_bytes / 1e6).toFixed(0)} MB</td>
                <td class="num">{a.median_raw_run_energy_j.toFixed(1)} J</td>
                <td class="num">{a.median_final_held_out_nll.toFixed(4)}</td>
                <td class="num">{a.median_opportunity_ticks}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div class="lab-boundary">
        <strong>Evidence boundary:</strong> Measured on a single laptop RTX GPU with a small model. It isolates why dense checkpointing caused the earlier energy penalty, and does not prove frontier cluster savings without multi-node testing.
      </div>
    </div>
  );
}
