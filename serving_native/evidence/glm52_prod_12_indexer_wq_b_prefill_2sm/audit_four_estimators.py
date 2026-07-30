#!/usr/bin/env python3
"""Recompute Task 12's four order-aware estimators from raw samples."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

THRESHOLD = 1.03


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-9)


def audit_series(series: dict[str, Any]) -> dict[str, Any]:
    pairs: dict[int, dict[str, Any]] = {}
    reference_latencies: list[float] = []
    candidate_latencies: list[float] = []
    for sample in series["raw_ordered_samples"]:
        implementation = sample["implementation"]
        if implementation not in {"reference", "candidate"}:
            raise ValueError(f"unexpected implementation {implementation!r}")
        latency = float(sample["latency_ms"])
        if not math.isfinite(latency) or latency <= 0:
            raise ValueError("latencies must be finite and positive")
        pair = pairs.setdefault(
            int(sample["pair_index"]),
            {"order": sample["order"]},
        )
        if pair["order"] != sample["order"]:
            raise ValueError("order changes within a pair")
        if implementation in pair:
            raise ValueError("duplicate implementation within a pair")
        pair[implementation] = latency
        if implementation == "reference":
            reference_latencies.append(latency)
        else:
            candidate_latencies.append(latency)

    ratios_by_order: dict[str, list[float]] = {"AB": [], "BA": []}
    paired_ratios: list[float] = []
    for pair_index in sorted(pairs):
        pair = pairs[pair_index]
        if set(pair) != {"order", "reference", "candidate"}:
            raise ValueError(f"pair {pair_index} is incomplete")
        order = pair["order"]
        if order not in ratios_by_order:
            raise ValueError(f"unexpected order {order!r}")
        ratio = pair["reference"] / pair["candidate"]
        ratios_by_order[order].append(ratio)
        paired_ratios.append(ratio)
    if not ratios_by_order["AB"] or not ratios_by_order["BA"]:
        raise ValueError("both AB and BA samples are required")

    recorded = [float(value) for value in series.get("paired_speedups", [])]
    if recorded and (
        len(recorded) != len(paired_ratios)
        or any(
            not close(left, right)
            for left, right in zip(recorded, paired_ratios, strict=True)
        )
    ):
        raise ValueError("recorded paired speedups do not close")

    ab = statistics.median(ratios_by_order["AB"])
    ba = statistics.median(ratios_by_order["BA"])
    estimators = {
        "pooled_median_speedup": statistics.median(reference_latencies)
        / statistics.median(candidate_latencies),
        "order_balanced_speedup": math.sqrt(ab * ba),
        "ab_paired_ratio_median": ab,
        "ba_paired_ratio_median": ba,
    }
    return {
        "series_id": series["series_id"],
        "sample_pairs": len(pairs),
        "ab_pairs": len(ratios_by_order["AB"]),
        "ba_pairs": len(ratios_by_order["BA"]),
        "estimators": estimators,
        "series_passes_all_estimators": all(
            value >= THRESHOLD for value in estimators.values()
        ),
    }


def audit_result(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text())
    series = [audit_series(item) for item in result["series"]]
    candidate = result.get("implementations", {}).get("candidate", {})
    identity = bool(
        candidate.get("identity_control")
        or result.get("candidate", {}).get("identity_control")
    )
    every_passes = all(
        item["series_passes_all_estimators"] for item in series
    )
    if identity and every_passes:
        raise ValueError(
            f"{path}: identity control unexpectedly passes all estimators"
        )
    workload = result.get("workload", {})
    return {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "workload": workload.get("name"),
        "boundary": workload.get("params", {}).get("boundary"),
        "execution_mode": result.get("execution", {}).get("mode"),
        "candidate_identity": candidate.get(
            "identity", result.get("candidate", {}).get("identity")
        ),
        "identity_control": identity,
        "correctness": result.get("correctness", {}).get("status"),
        "threshold": THRESHOLD,
        "series": series,
        "every_series_passes_all_estimators": every_passes,
        "minimum_estimator": min(
            value
            for item in series
            for value in item["estimators"].values()
        ),
        "maximum_estimator": max(
            value
            for item in series
            for value in item["estimators"].values()
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audits = [audit_result(path) for path in args.results]
    document = {
        "schema_version": 1,
        "kind": "Task 12 four-estimator raw-sample audit",
        "threshold": THRESHOLD,
        "inputs": audits,
        "promotional_results_passing": [
            item["path"]
            for item in audits
            if not item["identity_control"]
            and item["every_series_passes_all_estimators"]
        ],
        "identity_controls": [
            item["path"] for item in audits if item["identity_control"]
        ],
        "no_candidate_qualifies_for_promotion": not any(
            not item["identity_control"]
            and item["every_series_passes_all_estimators"]
            for item in audits
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "audited": len(audits),
                "no_candidate_qualifies_for_promotion": document[
                    "no_candidate_qualifies_for_promotion"
                ],
                "ranges": {
                    Path(item["path"]).name: [
                        item["minimum_estimator"],
                        item["maximum_estimator"],
                    ]
                    for item in audits
                },
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
