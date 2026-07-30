"""Reduce the GLM-5.2 moe_down_proj (W2) decode round-2 lanes to one summary.

Round-2's question is narrow: can at most two region-rescue / schedule
identities lift the graph containing-region ratio to >= 1.03 on every estimator
of every series, for expected-M 4/5/8/9, while the graph leaf stays >= 1.03?

This summarizer answers it by combining

* the eight measured graph lanes (leaf + region x four expected-M hints), and
* the nsys region-composition probe (`moe_w2_region_overlap_probe.py`),

into a *physical ceiling* for the region ratio: the ratio that would be
observed if the W2 candidate moved only its irreducible bytes and sustained the
best DRAM rate ever observed on this GPU.  If the ceiling does not clear the
threshold, no bounded identity on the W2 kernel can promote the candidate, and
the honest disposition is `no-replacement`.

Round-1 computed its "achievable floor" from the candidate's own measured
bandwidth, which is circular -- it can only ever conclude the kernel is
bandwidth-bound.  This version takes the ceiling rate from *independent*
measurements (the stock W13 GEMM in the same region, and a generic streaming
probe), so the bound is falsifiable.

CPU-only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

THRESHOLD = 1.03
ESTIMATORS = (
    "pooled_speedup",
    "order_balanced_speedup",
    "ab_median_speedup",
    "ba_median_speedup",
)

# Frozen decode ABI byte accounting for one W2 masked grouped GEMM call.
WEIGHT_MB = 402.653184           # E32 x N6144 x K2048 FP8, read exactly once
B_SCALE_MB = 3.145728            # packed int32 UE8M0 [32, 6144, 4]
A_MB = 0.262144                  # 128 valid rows x K2048 FP8 (expected-M 4)
OUTPUT_FLOOR_MB = 1.572864       # 128 valid rows x N6144 BF16
IRREDUCIBLE_MB = WEIGHT_MB + B_SCALE_MB + A_MB + OUTPUT_FLOOR_MB


def _series_estimators(series: dict) -> dict[str, float]:
    """Read the four gate estimators from the runner's schema-v2 result.

    Deliberately does not recompute them from raw pairs: the gate contract is
    `all_four_estimates_each_series_gte_1p03_v1` against the estimators the
    runner itself emitted and self-audited, so re-deriving them here would let
    a summarizer bug silently move the gate.
    """
    estimates = series["performance_estimates"]
    return {name: estimates[name] for name in ESTIMATORS}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--overlap", type=Path, required=True,
                    help="output of moe_w2_region_overlap_probe.py")
    ap.add_argument("--generic-dram-probe", type=Path, default=None,
                    help="output of dram_ceiling_probe.py, if available")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    overlap = json.loads(args.overlap.read_text())
    nodes = overlap["nodes"]
    w2_cand_us = nodes["w2_candidate"]["median_us"]
    w2_stock_us = nodes["w2_stock"]["median_us"]
    w13_us = nodes["w13_stock"]["median_us"]
    region_device_us = overlap["region_device_us"]

    # Candidate byte totals measured by NCU in round 1 for the same identity.
    cand_read_mb, cand_write_mb = 406.906624, 4.599552
    cand_total_mb = cand_read_mb + cand_write_mb
    # MB per microsecond is already TB per second: 1e6 B / 1e-6 s = 1e12 B/s.
    cand_tb_s = cand_total_mb / w2_cand_us

    # Independent ceiling rates: the stock W13 GEMM in the same region graph,
    # and (optionally) a generic streaming probe on the same GPU.
    w13_tb_s = 805.306368 / w13_us
    ceiling_rates = {
        "w2_candidate_observed": cand_tb_s,
        "w13_stock_same_region": w13_tb_s,
    }
    if args.generic_dram_probe and args.generic_dram_probe.is_file():
        probe = json.loads(args.generic_dram_probe.read_text())
        ceiling_rates["generic_streaming_best"] = probe["best_observed_tb_s"]
    # Be maximally generous to the candidate: assume it can sustain the highest
    # rate anything has achieved on this GPU.
    ceiling_tb_s = max(ceiling_rates.values())

    floor_us = IRREDUCIBLE_MB / ceiling_tb_s
    headroom_us = w2_cand_us - floor_us

    lanes = []
    for path in sorted(args.results_dir.glob("*.json")):
        doc = json.loads(path.read_text())
        series = []
        for entry in doc.get("series", []):
            est = _series_estimators(entry)
            series.append({
                "series_index": entry["series_index"],
                "start_order": entry["start_order"],
                "pair_count": entry["performance_estimates"]["pair_count"],
                "reference_median_us": entry["reference"]["median_ms"] * 1e3,
                "candidate_median_us": entry["candidate"]["median_ms"] * 1e3,
                "min_estimator": min(est.values()),
                "estimators": est,
                "passes": min(est.values()) >= THRESHOLD,
            })
        if not series:
            continue
        lanes.append({
            "result": path.name,
            "workload": doc["workload"]["name"],
            "expected_m": doc["workload"]["params"]["expected_m"],
            "execution_mode": doc["self_audit"]["execution_mode"],
            "self_audit_valid": doc.get("self_audit", {}).get("valid"),
            "series_total": len(series),
            "series_passing": sum(1 for s in series if s["passes"]),
            "worst_estimator": min(s["min_estimator"] for s in series),
            "gate_passes": all(s["passes"] for s in series),
            "series": series,
        })

    # Re-score every region lane at the physical ceiling: give the candidate the
    # full remaining headroom for free and ask whether it would then pass.
    #
    # Passing at the ceiling is NOT the same as being promotable.  The gate is
    # per series, so a ceiling margin smaller than the observed run-to-run
    # spread of the per-series worst estimator means a candidate sitting at that
    # ceiling would still drop a series on any given run.  Report both.
    factor = region_device_us / (region_device_us - headroom_us)
    ceiling_table = []
    ceiling_margins = []
    lane_spreads = []
    for lane in lanes:
        if "region" not in (lane["workload"] or ""):
            continue
        worsts = [s["min_estimator"] for s in lane["series"]]
        scaled = [w * factor for w in worsts]
        lane_spreads.append(max(worsts) - min(worsts))
        ceiling_margins.extend(v - THRESHOLD for v in scaled)
        ceiling_table.append({
            "workload": lane["workload"],
            "expected_m": lane["expected_m"],
            "measured_worst_estimator": lane["worst_estimator"],
            "at_physical_ceiling_worst_estimator": min(scaled),
            "at_physical_ceiling_per_series": scaled,
            "passes_at_physical_ceiling": min(scaled) >= THRESHOLD,
        })
    ceiling_verdict = {
        "scale_factor": factor,
        "series_clearing_at_ceiling": sum(1 for m in ceiling_margins if m >= 0),
        "series_total": len(ceiling_margins),
        "min_margin_at_ceiling": min(ceiling_margins) if ceiling_margins else None,
        "max_observed_within_lane_spread": max(lane_spreads) if lane_spreads else None,
        "ceiling_margin_exceeds_noise": bool(
            ceiling_margins and lane_spreads
            and min(ceiling_margins) > max(lane_spreads)
        ),
        "note": (
            "The physical ceiling assumes the candidate moves only irreducible "
            "bytes at the best rate observed on this GPU -- unreachable by any "
            "implementation. If min_margin_at_ceiling is smaller than "
            "max_observed_within_lane_spread, even that unreachable candidate "
            "would drop series run to run, so no bounded identity is promotable."
        ),
    }

    summary = {
        "threshold": THRESHOLD,
        "series_gate": "all_four_estimates_each_series_gte_1p03_v1",
        "identities_built": 0,
        "disposition": "no-replacement",
        "region_composition_us": {
            "w13_stock": w13_us,
            "act_silu_mul_quant": nodes["act_silu_mul_quant"]["median_us"],
            "w2_stock": w2_stock_us,
            "w2_candidate": w2_cand_us,
            "region_device_total": region_device_us,
            "w2_delta": w2_stock_us - w2_cand_us,
        },
        "bandwidth_ceiling_tb_s": ceiling_rates,
        "ceiling_used_tb_s": ceiling_tb_s,
        "w2_irreducible_mb": IRREDUCIBLE_MB,
        "w2_candidate_bytes_mb": cand_total_mb,
        "w2_floor_us": floor_us,
        "w2_headroom_us": headroom_us,
        "pdl_overlap_budget": overlap.get("pdl_overlap_budget"),
        "lanes": lanes,
        "graph_leaf_gate_passes": all(
            l["gate_passes"] for l in lanes if "region" not in (l["workload"] or "")
        ),
        "graph_region_gate_passes": all(
            l["gate_passes"] for l in lanes if "region" in (l["workload"] or "")
        ),
        "region_gate_at_physical_ceiling": ceiling_table,
        "physical_ceiling_verdict": ceiling_verdict,
    }

    text = json.dumps(summary, indent=2, sort_keys=True)
    args.output.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
