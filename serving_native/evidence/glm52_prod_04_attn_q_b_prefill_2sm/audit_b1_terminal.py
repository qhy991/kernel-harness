#!/usr/bin/env python3
"""Terminal audit for the mandatory Task 04 CUTLASS B1 route."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

STOP_SPEEDUP_CEILING = 1.0 / 1.10
VARIANTS = ("direct_128", "direct_256", "transpose_128")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    root = args.root.resolve()
    correctness_path = root / "correctness.json"
    graph_path = root / "graph_geometry.json"
    topology_path = root / "topology_audit.json"
    timing_dir = root / "timings"
    correctness = json.loads(correctness_path.read_text())
    graph = json.loads(graph_path.read_text())
    topology = json.loads(topology_path.read_text())

    exit_codes = {}
    for line in (timing_dir / "runner_exit_codes.tsv").read_text().splitlines():
        name, status = line.split("\t")
        exit_codes[name] = int(status)

    timing_records = {}
    all_estimators = []
    for variant in VARIANTS:
        result_path = timing_dir / f"{variant}_leaf_eager.json"
        audit_path = timing_dir / (
            f"{variant}_leaf_eager.four_estimators.json"
        )
        result = json.loads(result_path.read_text())
        estimator_document = json.loads(audit_path.read_text())
        estimator_audit = estimator_document["inputs"][0]
        if estimator_audit["sha256"] != _sha256(result_path):
            raise RuntimeError(f"{variant}: estimator input hash drift")
        series = estimator_audit["series"]
        values = [
            value
            for item in series
            for value in item["estimators"].values()
        ]
        all_estimators.extend(values)
        implementation = result["implementations"]["candidate"]
        candidate_profile = result["execution"]["kernel_profiles"][
            "candidate"
        ]
        reference_profile = result["execution"]["kernel_profiles"][
            "reference"
        ]
        candidate_duration_us = sum(
            float(event["duration_us"])
            for event in candidate_profile["events"]
        )
        reference_duration_us = sum(
            float(event["duration_us"])
            for event in reference_profile["events"]
        )
        timing_records[variant] = {
            "result": {
                "path": str(result_path),
                "sha256": _sha256(result_path),
            },
            "four_estimator_audit": {
                "path": str(audit_path),
                "sha256": _sha256(audit_path),
            },
            "runner_exit_code": exit_codes.get(variant),
            "candidate_identity": implementation["identity"],
            "correctness_passed": result["correctness"]["status"] == "pass",
            "self_audit_valid": result["self_audit"]["valid"],
            "performance_gate_passed": result["aggregate"][
                "performance_gate_passed"
            ],
            "fallback_count": implementation["fallback_count"],
            "reference_delegations": implementation[
                "reference_delegations"
            ],
            "series_count": len(result["series"]),
            "pairs_per_series": [
                len(item["raw_ordered_samples"]) // 2
                for item in result["series"]
            ],
            "start_orders": [
                item["start_order"] for item in result["series"]
            ],
            "series_estimators": series,
            "best_required_estimator": max(values),
            "worst_required_estimator": min(values),
            "more_than_10pct_slower_on_every_required_estimator": (
                max(values) < STOP_SPEEDUP_CEILING
            ),
            "device_profile": {
                "reference_kernel_count": len(
                    reference_profile["events"]
                ),
                "candidate_kernel_count": len(
                    candidate_profile["events"]
                ),
                "reference_duration_us": reference_duration_us,
                "candidate_duration_us": candidate_duration_us,
                "profile_speedup": (
                    reference_duration_us / candidate_duration_us
                ),
            },
        }

    adversarial_variants = [
        record
        for scenario in correctness["scenarios"].values()
        for record in scenario["variants"].values()
    ]
    no_ncu_files = not any(
        "ncu" in path.name.lower() for path in root.rglob("*") if path.is_file()
    )
    passed = bool(
        correctness["passed"]
        and all(item["bitwise"] for item in adversarial_variants)
        and graph["passed"]
        and topology["passed"]
        and set(exit_codes) == set(VARIANTS)
        and all(code == 0 for code in exit_codes.values())
        and all(
            item["correctness_passed"]
            and item["self_audit_valid"]
            and not item["performance_gate_passed"]
            and item["fallback_count"] == 0
            and item["reference_delegations"] == 0
            and item["series_count"] == 3
            and item["pairs_per_series"] == [50, 50, 50]
            and item[
                "more_than_10pct_slower_on_every_required_estimator"
            ]
            for item in timing_records.values()
        )
        and no_ncu_files
    )
    document = {
        "schema": "task04_b1_terminal_audit_v1",
        "passed": passed,
        "route": "B1 CUTLASS 4.2.1 software-blockwise packed-scale 2SM",
        "correctness": {
            "path": str(correctness_path),
            "sha256": _sha256(correctness_path),
            "passed": correctness["passed"],
            "all_adversarial_outputs_bitwise": all(
                item["bitwise"] for item in adversarial_variants
            ),
        },
        "graph": {
            "path": str(graph_path),
            "sha256": _sha256(graph_path),
            "passed": graph["passed"],
        },
        "topology": {
            "path": str(topology_path),
            "sha256": _sha256(topology_path),
            "passed": topology["passed"],
        },
        "timings": timing_records,
        "stop_rule": {
            "definition": (
                "stop B1 when a correct tile is more than 10% slower than "
                "stock unless NCU identifies one tractable limiter"
            ),
            "speedup_ceiling_for_more_than_10pct_slower": (
                STOP_SPEEDUP_CEILING
            ),
            "best_estimator_across_all_variants_and_series": max(
                all_estimators
            ),
            "all_variants_trigger_stop": all(
                item[
                    "more_than_10pct_slower_on_every_required_estimator"
                ]
                for item in timing_records.values()
            ),
            "concrete_profiler_question": None,
            "ncu_invoked": False,
            "no_ncu_artifacts": no_ncu_files,
            "focused_refinements_run": 0,
            "refinement_eligible": False,
            "decision": (
                "Stop B1. Device profiles already show the candidate kernels "
                "substantially slower; no within-10% survivor or concrete "
                "tractable limiter exists to justify NCU or B2."
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "passed": passed,
                "best_estimator": max(all_estimators),
                "stop": document["stop_rule"]["all_variants_trigger_stop"],
                "profile_speedups": {
                    name: record["device_profile"]["profile_speedup"]
                    for name, record in timing_records.items()
                },
            },
            sort_keys=True,
        )
    )
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
