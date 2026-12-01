#!/usr/bin/env python3
"""
Distill the 7 compact E001/E002 Observatory JSONs in docs/data/ into a single
compact JSON fixture at site/public/data/e001-e002-lab-summary-v1.json
(target ~81 KB, strictly < 250 KB), preserving 100% of scientific findings
and SHA-256 provenance of all 10 E001/E002 source files (including the 3 raw
traces archived at archive/v1-pre-overhaul).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import pathlib
import subprocess
from typing import Any, Dict, List

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOCS_DATA = ROOT / "docs" / "data"
ARCHIVE_TAG = "archive/v1-pre-overhaul"
OUT_PATH = ROOT / "site" / "public" / "data" / "e001-e002-lab-summary-v1.json"

COMPACT_SOURCES = {
    "e001_recovery_v2": "e001-recovery-v2.json",
    "e001_screening_v1": "e001-screening-v1.json",
    "e001_learning_v1": "e001-learning-v1.json",
    "e001_equal_work_v1": "e001-equal-work-v1.json",
    "e001_semantic_consistency_v1": "e001-semantic-consistency-v1.json",
    "e002_checkpoint_power_v1": "e002-checkpoint-power-v1.json",
    "e002_checkpoint_energy_v2": "e002-checkpoint-energy-v2.json",
}

ARCHIVED_RAW_SOURCES = {
    "e001_semantic_consistency_raw_v1": "e001-semantic-consistency-raw-v1.json",
    "e002_checkpoint_energy_raw_v2": "e002-checkpoint-energy-raw-v2.json",
    "e002_checkpoint_power_raw_v1": "e002-checkpoint-power-raw-v1.json",
}


def read_source_bytes(name: str) -> bytes:
    local = DOCS_DATA / name
    if local.is_file():
        return local.read_bytes()
    proc = subprocess.run(
        ["git", "show", f"{ARCHIVE_TAG}:docs/data/{name}"],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        raise FileNotFoundError(
            f"Missing source {local} and could not read {ARCHIVE_TAG}:docs/data/{name}: "
            f"{proc.stderr.decode('utf-8', errors='replace').strip()}"
        )
    return proc.stdout


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_json(name: str) -> Dict[str, Any]:
    return json.loads(read_source_bytes(name).decode("utf-8"))


def distill_recovery(raw: Dict[str, Any]) -> Dict[str, Any]:
    failures_in = raw.get("scenario", {}).get("failures", [])
    failure_intervals: List[Dict[str, Any]] = []
    for f in failures_in:
        start_ns = int(f["failure_start_ns"])
        end_ns = int(f["recovery_ns"])
        failure_intervals.append({
            "id": f["failure_id"],
            "site_id": f["site_id"],
            "cause": f["cause"],
            "start_ns": start_ns,
            "end_ns": end_ns,
            "duration_ns": end_ns - start_ns,
        })

    policies: List[Dict[str, Any]] = []
    for run in raw["runs"]:
        episodes = []
        for ep in run.get("recovery_episodes", []):
            episodes.append({
                "episode_id": ep["episode_id"],
                "target_site_id": ep["target_site_id"],
                "failure_observed_at_ns": ep.get("failure_observed_at_ns"),
                "physical_recovery_at_ns": ep.get("physical_recovery_at_ns"),
                "restore_started_at_ns": ep.get("restore_started_at_ns"),
                "restore_completed_at_ns": ep.get("restore_completed_at_ns"),
                "replay_completed_at_ns": ep.get("replay_completed_at_ns"),
                "membership_rejoined_at_ns": ep.get("membership_rejoined_at_ns"),
                "timeline_records": ep.get("timeline_records", []),
            })
        link_segments = []
        for seg in run.get("link_segments", []):
            link_segments.append({
                "start_ns": seg["start_ns"],
                "end_ns": seg["end_ns"],
                "bytes": seg["link_bytes"],
                "traffic_class": seg["traffic_class"],
                "committed": seg["committed"],
            })
        policies.append({
            "policy_id": run["policy_id"],
            "policy_role": run["policy_role"],
            "summary": run["summary"],
            "metrics": run["metrics"],
            "episodes": episodes,
            "link_segments": link_segments,
        })

    return {
        "question": raw["question"],
        "status": raw["status"],
        "comparison": raw["comparison"],
        "matched_frontier": raw["matched_frontier"],
        "failure_intervals": failure_intervals,
        "policies": policies,
    }


def distill_screening(raw: Dict[str, Any]) -> Dict[str, Any]:
    runs = []
    for r in raw["runs"]:
        runs.append({
            "policy": r["policy"],
            "comparison_role": r["comparison_role"],
            "elapsed_ns": r["elapsed_ns"],
            "epoch_count": r["epoch_count"],
            "initial_local_steps": r["initial_local_steps"],
            "final_local_steps": r["final_local_steps"],
            "metrics": r["metrics"],
        })
    return {
        "question": raw["question"],
        "status": raw["status"],
        "runs": runs,
    }


def distill_learning(raw: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "conclusion": raw["conclusion"],
        "target": raw["target"],
        "policy_comparison": raw["policy_comparison"],
        "paired_effect": raw["paired_effect"],
        "falsifier_results": raw["falsifier_results"],
        "falsifier_labels": raw["falsifier_labels"],
        "evidence_boundary": raw["evidence_boundary"],
        "learning_curves": raw["learning_curves"],
    }


def distill_equal_work(raw: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "conclusion": raw["conclusion"],
        "canonical_target": raw["canonical_target"],
        "noninferiority_margin_nll": raw["noninferiority_margin_nll"],
        "policy_comparison": raw["policy_comparison"],
        "paired_effects": raw["paired_effects"],
        "falsifier_results": raw["falsifier_results"],
        "falsifier_labels": raw["falsifier_labels"],
        "evidence_boundary": raw["evidence_boundary"],
        "learning_curves": raw["learning_curves"],
    }


def distill_semantic_consistency(raw: Dict[str, Any]) -> Dict[str, Any]:
    researcher = raw["researcher"]
    paired_effects = [
        {
            "effect_id": pe["effect_id"],
            "label": pe["label"],
            "display_value": pe["display_value"],
            "interval_display": pe["interval_display"],
            "median": pe["median"],
            "lower": pe["lower"],
            "upper": pe["upper"],
            "passed": pe["passed"],
            "boundary": pe["boundary"],
            "meaning": pe["meaning"],
        }
        for pe in researcher.get("paired_effects", [])
    ]
    families = [
        {
            "family_id": fam["family_id"],
            "ranking_state": fam["ranking_state"],
            "learning_delta": fam["learning_delta"],
            "learning_delta_display": fam["learning_delta_display"],
            "completion_ratio": fam["completion_ratio"],
            "completion_ratio_display": fam["completion_ratio_display"],
            "wan_ratio": fam["wan_ratio"],
            "wan_ratio_display": fam["wan_ratio_display"],
            "replayed_work_display": fam["replayed_work_display"],
            "energy_display": fam["energy_display"],
            "abstention_reason": fam.get("abstention_reason"),
        }
        for fam in researcher.get("family_results", [])
    ]
    return {
        "question": raw["question"],
        "status": raw["status"],
        "freshman": raw["freshman"],
        "comparison": raw["comparison"],
        "evidence_boundary": raw["evidence_boundary"],
        "paired_effects": paired_effects,
        "families": families,
    }


def distill_checkpoint_power(raw: Dict[str, Any]) -> Dict[str, Any]:
    res = raw["researcher"]
    return {
        "question": raw["question"],
        "artifact_state": raw["artifact_state"],
        "freshman": raw["freshman"],
        "evidence_boundary": raw["evidence_boundary"],
        "logger": res["logger"],
        "invalidators": res["invalidators"],
        "arm_rows": res["arm_rows"],
    }


def distill_checkpoint_energy(raw: Dict[str, Any]) -> Dict[str, Any]:
    res = raw["researcher"]
    return {
        "question": raw["question"],
        "artifact_state": raw["artifact_state"],
        "freshman": raw["freshman"],
        "evidence_boundary": raw["evidence_boundary"],
        "counter_calibration": res["counter_calibration"],
        "arm_rows": res["arm_rows"],
        "primary_total_interaction": res["primary_total_interaction"],
        "checkpoint_related_group_interaction": res["checkpoint_related_group_interaction"],
        "checkpoint_snapshot_interaction": res["checkpoint_snapshot_interaction"],
        "penalty_removed_fraction": res["penalty_removed_fraction"],
        "sparse_continuation_salvage": res["sparse_continuation_salvage"],
        "block_interactions": res["block_interactions"],
        "phase_support": res["phase_support"],
        "mechanism_gates": res["mechanism_gates"],
        "salvage_gates": res["salvage_gates"],
    }


def main() -> None:
    source_artifacts: Dict[str, str] = {}
    for key, fname in COMPACT_SOURCES.items():
        raw_bytes = read_source_bytes(fname)
        source_artifacts[key] = sha256_bytes(raw_bytes)

    archived_raw_traces: Dict[str, Dict[str, Any]] = {}
    for key, fname in ARCHIVED_RAW_SOURCES.items():
        raw_bytes = read_source_bytes(fname)
        archived_raw_traces[key] = {
            "path": f"docs/data/{fname}",
            "bytes": len(raw_bytes),
            "sha256": sha256_bytes(raw_bytes),
        }

    payload = {
        "schema": "gpu-stack.e001-e002-lab-summary.v1",
        "provenance": {
            "archive_tag": ARCHIVE_TAG,
            "source_artifacts": source_artifacts,
            "archived_raw_traces": archived_raw_traces,
        },
        "recovery_mechanics": distill_recovery(load_json(COMPACT_SOURCES["e001_recovery_v2"])),
        "screening_mechanics": distill_screening(load_json(COMPACT_SOURCES["e001_screening_v1"])),
        "learning_calibration": distill_learning(load_json(COMPACT_SOURCES["e001_learning_v1"])),
        "equal_work": distill_equal_work(load_json(COMPACT_SOURCES["e001_equal_work_v1"])),
        "semantic_consistency": distill_semantic_consistency(
            load_json(COMPACT_SOURCES["e001_semantic_consistency_v1"])
        ),
        "checkpoint_power_sensor": distill_checkpoint_power(
            load_json(COMPACT_SOURCES["e002_checkpoint_power_v1"])
        ),
        "checkpoint_energy_factorial": distill_checkpoint_energy(
            load_json(COMPACT_SOURCES["e002_checkpoint_energy_v2"])
        ),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    OUT_PATH.write_bytes(encoded)
    gz_size = len(gzip.compress(encoded, compresslevel=9))
    raw_size = len(encoded)

    assert raw_size < 250_000, f"Distilled file too large: {raw_size} B (budget < 250,000 B)"
    print(f"Wrote {OUT_PATH.relative_to(ROOT)}: {raw_size:,} B ({raw_size/1024:.1f} KB) compact / {gz_size:,} B ({gz_size/1024:.1f} KB) gzip")


if __name__ == "__main__":
    main()
