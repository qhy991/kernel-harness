#!/usr/bin/env python3
"""Recompute the four order-aware estimators for Task 10 identity controls."""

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


def audit_series(series: dict[str, Any]) -> dict[str, Any]:
    pairs: dict[int, dict[str, Any]] = {}
    reference: list[float] = []
    candidate: list[float] = []
    for sample in series["raw_ordered_samples"]:
        implementation = sample["implementation"]
        latency = float(sample["latency_ms"])
        if implementation not in {"reference", "candidate"}:
            raise ValueError(f"unexpected implementation: {implementation!r}")
        if not math.isfinite(latency) or latency <= 0:
            raise ValueError("latencies must be finite and positive")
        pair = pairs.setdefault(
            int(sample["pair_index"]), {"order": sample["order"]}
        )
        if pair["order"] != sample["order"] or implementation in pair:
            raise ValueError("malformed alternating pair")
        pair[implementation] = latency
        (reference if implementation == "reference" else candidate).append(latency)

    ratios: dict[str, list[float]] = {"AB": [], "BA": []}
    for pair_index in sorted(pairs):
        pair = pairs[pair_index]
        if set(pair) != {"order", "reference", "candidate"}:
            raise ValueError(f"incomplete pair: {pair_index}")
        ratios[pair["order"]].append(pair["reference"] / pair["candidate"])
    if not ratios["AB"] or not ratios["BA"]:
        raise ValueError("both AB and BA observations are required")

    ab = statistics.median(ratios["AB"])
    ba = statistics.median(ratios["BA"])
    estimators = {
        "pooled_median_speedup": (
            statistics.median(reference) / statistics.median(candidate)
        ),
        "order_balanced_speedup": math.sqrt(ab * ba),
        "ab_paired_ratio_median": ab,
        "ba_paired_ratio_median": ba,
    }
    return {
        "series_id": series["series_id"],
        "sample_pairs": len(pairs),
        "ab_pairs": len(ratios["AB"]),
        "ba_pairs": len(ratios["BA"]),
        "estimators": estimators,
        "series_passes_all_estimators": all(
            value >= THRESHOLD for value in estimators.values()
        ),
    }


def audit_result(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text())
    implementation = result["implementations"]["candidate"]
    if implementation.get("identity_control") is not True:
        raise ValueError(f"{path}: candidate is not an explicit identity control")
    if result["aggregate"].get("performance_gate_passed") is not False:
        raise ValueError(f"{path}: identity control unexpectedly passed promotion")
    return {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "workload": result["workload"]["name"],
        "shape": result["workload"]["params"],
        "execution_mode": result["execution"]["mode"],
        "candidate_identity": implementation["identity"],
        "series": [audit_series(series) for series in result["series"]],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+", type=Path)
    args = parser.parse_args()
    audits = [audit_result(path) for path in args.results]
    print(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "Task 10 explicit stock-versus-stock four-estimator controls",
                "threshold": THRESHOLD,
                "inputs": audits,
                "all_controls_forced_non_promotional": all(
                    not any(
                        series["series_passes_all_estimators"]
                        for series in audit["series"]
                    )
                    for audit in audits
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
