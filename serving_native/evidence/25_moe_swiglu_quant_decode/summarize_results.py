#!/usr/bin/env python3
"""Recompute compact Task-25 tables from immutable serving-native results."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
AUDITS = HERE / "audits"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    lanes = []
    series_rows = []
    for path in sorted(RESULTS.glob("*.json")):
        document = json.loads(path.read_text())
        audit_path = AUDITS / f"{path.stem}.audit.txt"
        audit_text = audit_path.read_text().strip()
        if not audit_text.startswith("VALID "):
            raise RuntimeError(f"{audit_path} is not a valid standalone audit")
        aggregate = document["aggregate"]
        candidate = document["candidate"]
        implementation = document["implementations"]["candidate"]
        lane = {
            "result": path.name,
            "result_sha256": sha256(path),
            "audit": audit_path.name,
            "audit_sha256": sha256(audit_path),
            "workload": document["workload"]["name"],
            "family": document["workload"]["family"],
            "mode": document["execution"]["mode"],
            "candidate_identity": implementation["identity"],
            "identity_control": candidate["identity_control"],
            "correctness": document["correctness"]["status"],
            "self_audit_valid": document["self_audit"]["valid"],
            "gate": aggregate["performance_gate_passed"],
            "reference_median_ms": document["reference"]["median_ms"],
            "candidate_median_ms": candidate["median_ms"],
            "aggregate_estimates": aggregate["performance_estimates"],
            "minimum_series_estimates": {
                field: min(
                    item["performance_estimates"][field]
                    for item in document["series"]
                )
                for field in (
                    "pooled_speedup",
                    "order_balanced_speedup",
                    "ab_median_speedup",
                    "ba_median_speedup",
                )
            },
            "kernel_harness_head": document["provenance"]["repositories"][
                "kernel_harness"
            ]["head"],
            "kernel_harness_dirty": document["provenance"]["repositories"][
                "kernel_harness"
            ]["dirty"],
            "sglang_head": document["provenance"]["repositories"]["sglang"]["head"],
            "sglang_dirty": document["provenance"]["repositories"]["sglang"]["dirty"],
            "gpu_uuid": document["provenance"]["hardware"]["uuid"],
        }
        lanes.append(lane)
        for item in document["series"]:
            estimates = item["performance_estimates"]
            series_rows.append(
                {
                    "result": path.name,
                    "workload": lane["workload"],
                    "family": lane["family"],
                    "mode": lane["mode"],
                    "identity_control": lane["identity_control"],
                    "series": item["series_index"] + 1,
                    "pooled": estimates["pooled_speedup"],
                    "order_balanced": estimates["order_balanced_speedup"],
                    "ab_median": estimates["ab_median_speedup"],
                    "ba_median": estimates["ba_median_speedup"],
                    "gate": item["passes_3pct_gate"],
                }
            )

    summary = {
        "schema_version": 1,
        "kind": "glm52_task25_serving_native_summary",
        "result_count": len(lanes),
        "series_count": len(series_rows),
        "all_correct": all(lane["correctness"] == "pass" for lane in lanes),
        "all_self_audits_valid": all(lane["self_audit_valid"] for lane in lanes),
        "all_clean_provenance": all(
            not lane["kernel_harness_dirty"] and not lane["sglang_dirty"]
            for lane in lanes
        ),
        "candidate_region_gates_passed": sum(
            bool(lane["gate"])
            for lane in lanes
            if not lane["identity_control"]
            and lane["family"] == "moe_swiglu_region"
        ),
        "candidate_region_lane_count": sum(
            1
            for lane in lanes
            if not lane["identity_control"]
            and lane["family"] == "moe_swiglu_region"
        ),
        "disposition": "no-replacement",
        "lanes": lanes,
    }
    (HERE / "performance_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )

    fieldnames = list(series_rows[0])
    with (HERE / "performance_series.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(series_rows)
    print(
        f"summarized {len(lanes)} results / {len(series_rows)} series; "
        f"candidate region passes={summary['candidate_region_gates_passed']}/"
        f"{summary['candidate_region_lane_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
