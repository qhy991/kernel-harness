#!/usr/bin/env python3
"""Fail-closed auditor for the round-2 dsa_decode_attn decision dataset.

Every number the round reports is recomputed here **from the raw ordered pairs**,
never read back from a stored summary, and the whole dataset is rejected rather
than reported if it violates a structural precondition:

* it spans more than one physical GPU (the two B200s in this host are not
  interchangeable, so a ratio measured on one is not portable to the other);
* a gated comparison is missing a bucket, a lane, or a series;
* the same-binary null for a bucket/lane is missing.

The verdict rule is the plan's: **every estimator in every series** of a gated
lane must be >= 1.03, and a reading is only signal if it also sits outside the
worst same-binary null measured for that bucket and lane in this same lease.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

ESTIMATORS = (
    "pooled_ratio_of_medians",
    "ab_ratio_of_medians",
    "ba_ratio_of_medians",
    "order_balanced_sqrt_ab_ba",
)
GATE = 1.03
GATED_LANES = ("containing_graph", "leaf_graph")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--evidence-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--require-single-gpu", action="store_true", default=True)
    return ap.parse_args()


def ratio_of_medians(rows) -> float:
    return statistics.median(float(r["a_us"]) for r in rows) / statistics.median(
        float(r["b_us"]) for r in rows
    )


def recompute(rows) -> dict[str, float]:
    ab = [r for r in rows if r["order"] == "AB"]
    ba = [r for r in rows if r["order"] == "BA"]
    if not ab or not ba:
        raise AssertionError("both AB and BA observations are required")
    ab_m, ba_m = ratio_of_medians(ab), ratio_of_medians(ba)
    return {
        "pooled_ratio_of_medians": ratio_of_medians(rows),
        "ab_ratio_of_medians": ab_m,
        "ba_ratio_of_medians": ba_m,
        "order_balanced_sqrt_ab_ba": math.sqrt(ab_m * ba_m),
    }


def audit_file(path: Path) -> dict[str, object]:
    data = json.loads(path.read_text())
    lanes: dict[str, object] = {}
    for lane, details in data.get("lanes", {}).items():
        per_series = []
        for series in details["series"]:
            rows = series["raw_pairs"]
            recomputed = recompute(rows)
            stored = series["summary"]["estimators"]
            drift = {
                k: abs(recomputed[k] - float(stored[k]))
                for k in ESTIMATORS
                if k in stored
            }
            per_series.append(
                {
                    "series": series["series"],
                    "pairs": len(rows),
                    "estimators": recomputed,
                    "max_drift_vs_stored": max(drift.values()) if drift else None,
                    "a_median_us": statistics.median(
                        float(r["a_us"]) for r in rows
                    ),
                    "b_median_us": statistics.median(
                        float(r["b_us"]) for r in rows
                    ),
                }
            )
        values = [v for s in per_series for v in s["estimators"].values()]
        lanes[lane] = {
            "series_count": len(per_series),
            "estimator_count": len(values),
            "min": min(values),
            "max": max(values),
            "all_ge_gate": all(v >= GATE for v in values),
            "per_series": per_series,
        }
    return {
        "file": path.name,
        "m": data.get("m"),
        "a": data.get("a"),
        "b": data.get("b"),
        "comparison": data.get("comparison"),
        "variant": data.get("variant"),
        "is_null_control": bool(data.get("is_null_control")),
        "gpu_uuid": (data.get("gpu") or {}).get("uuid"),
        "lanes": lanes,
        "graph_only_selection_probe": data.get("graph_only_selection_probe"),
    }


def main() -> int:
    args = parse_args()
    ev = args.evidence_dir.resolve()
    audits = {}
    for path in sorted(ev.glob("*.json")):
        data = json.loads(path.read_text())
        if "lanes" not in data:
            continue
        audits[path.name] = audit_file(path)

    failures: list[str] = []
    gpu_uuids = sorted({a["gpu_uuid"] for a in audits.values() if a["gpu_uuid"]})
    if args.require_single_gpu and len(gpu_uuids) != 1:
        failures.append(
            f"decision dataset spans {len(gpu_uuids)} GPUs: {gpu_uuids}"
        )

    # Worst same-binary null per (bucket, lane): the largest deviation from 1.0
    # seen with identical binaries in both arms, in this same lease.
    nulls: dict[tuple[int, str], float] = {}
    for name, a in audits.items():
        if not (a["is_null_control"] or name.startswith("null_")):
            continue
        for lane, details in a["lanes"].items():
            key = (a["m"], lane)
            worst = max(abs(details["max"] - 1.0), abs(details["min"] - 1.0))
            nulls[key] = max(nulls.get(key, 0.0), worst)

    def verdict(name: str) -> dict[str, object]:
        a = audits[name]
        out = {}
        for lane in GATED_LANES:
            details = a["lanes"].get(lane)
            if details is None:
                failures.append(f"{name}: missing gated lane {lane}")
                continue
            null = nulls.get((a["m"], lane))
            out[lane] = {
                "min": details["min"],
                "max": details["max"],
                "estimators": details["estimator_count"],
                "all_ge_1_03": details["all_ge_gate"],
                "worst_same_binary_null": null,
                "clears_gate_outside_null": bool(
                    details["all_ge_gate"]
                    and null is not None
                    and (details["min"] - 1.0) > null
                ),
            }
        return out

    gated = {
        name: verdict(name)
        for name in audits
        if name.startswith("gate_")
    }
    reported = {
        name: verdict(name)
        for name in audits
        if name.startswith("stock_vs_")
    }
    for bucket in (16, 32):
        for lane in GATED_LANES:
            if (bucket, lane) not in nulls:
                failures.append(f"missing same-binary null for M{bucket}/{lane}")
        if f"gate_AvsB_m{bucket}.json" not in audits:
            failures.append(f"missing decision run for M{bucket}")

    decision_passes = bool(gated) and all(
        lane_result["all_ge_1_03"]
        for name in gated
        for lane_result in gated[name].values()
    )

    result = {
        "schema_version": 1,
        "evidence_dir": str(ev),
        "gate": GATE,
        "gated_lanes": list(GATED_LANES),
        "gpu_uuids": gpu_uuids,
        "single_gpu": len(gpu_uuids) == 1,
        "worst_same_binary_null_by_bucket_lane": {
            f"m{m}/{lane}": value for (m, lane), value in sorted(nulls.items())
        },
        "decision_vs_frozen_stack": gated,
        "reported_vs_installed_stock": reported,
        "max_estimator_drift_vs_stored": max(
            (
                s["max_drift_vs_stored"] or 0.0
                for a in audits.values()
                for lane in a["lanes"].values()
                for s in lane["per_series"]
            ),
            default=0.0,
        ),
        "structural_failures": failures,
        "dataset_admissible": not failures,
        "decision_passes_every_estimator_every_series": decision_passes,
        "files": {k: {"m": v["m"], "a": v["a"], "b": v["b"],
                      "comparison": v["comparison"],
                      "is_null_control": v["is_null_control"]}
                  for k, v in sorted(audits.items())},
        "per_file": audits,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "dataset_admissible": result["dataset_admissible"],
                "single_gpu": result["single_gpu"],
                "structural_failures": failures,
                "worst_same_binary_null": result[
                    "worst_same_binary_null_by_bucket_lane"
                ],
                "decision_vs_frozen_stack": gated,
                "reported_vs_installed_stock": reported,
                "decision_passes": decision_passes,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if (result["dataset_admissible"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
