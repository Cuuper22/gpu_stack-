export type ProvenanceKind = "user" | "spec" | "assumption" | "simulated" | "alert";

interface Props {
  label: string;
  kind?: ProvenanceKind;
}

export function classifyTag(label: string): ProvenanceKind {
  const low = label.toLowerCase();
  if (low.includes("you entered") || low.includes("user")) return "user";
  if (low.includes("spec") || low.includes("measured") || low.includes("pass")) return "spec";
  if (low.includes("fail") || low.includes("invalid") || low.includes("alert")) return "alert";
  if (low.includes("simulated") || low.includes("circuit_reference")) return "simulated";
  return "assumption";
}

export function ProvenanceBadge({ label, kind }: Props) {
  const resolved = kind || classifyTag(label);
  const cls =
    resolved === "user"
      ? "prov-user"
      : resolved === "spec"
        ? "prov-spec"
        : resolved === "alert"
          ? "prov-alert"
          : resolved === "simulated"
            ? "prov-simulated"
            : "prov-assume";
  return <span class={`prov-badge ${cls}`}>{label}</span>;
}
