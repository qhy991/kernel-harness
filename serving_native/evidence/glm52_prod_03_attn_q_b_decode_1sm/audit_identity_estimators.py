#!/usr/bin/env python3
"""Recompute Task 03's four order-aware estimators from raw identity samples."""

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
    samples = series["raw_ordered_samples"]
    pairs: dict[int, dict[str, Any]] = {}
    reference_latencies: list[float] = []
    candidate_latencies: list[float] = []

    for sample in samples:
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
    recorded_ratios = [float(value) for value in series["paired_speedups"]]
    if len(recorded_ratios) != len(paired_ratios) or any(
        not close(recorded, computed)
        for recorded, computed in zip(recorded_ratios, paired_ratios, strict=True)
    ):
        raise ValueError("recorded paired speedups do not close from raw samples")

    pooled = statistics.median(reference_latencies) / statistics.median(
        candidate_latencies
    )
    ab = statistics.median(ratios_by_order["AB"])
    ba = statistics.median(ratios_by_order["BA"])
    order_balanced = math.sqrt(ab * ba)
    estimators = {
        "pooled_median_speedup": pooled,
        "order_balanced_speedup": order_balanced,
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
    candidate = result["implementations"]["candidate"]
    if candidate.get("identity_control") is not True:
        raise ValueError(f"{path}: candidate is not an explicit identity control")
    if result["aggregate"].get("identity_control_forced_non_win") is not True:
        raise ValueError(f"{path}: identity control was not forced non-win")
    if result["aggregate"].get("performance_gate_passed") is not False:
        raise ValueError(f"{path}: identity control unexpectedly passed")

    series = [audit_series(item) for item in result["series"]]
    return {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "workload": result["workload"]["name"],
        "shape": result["workload"]["params"],
        "execution_mode": result["execution"]["mode"],
        "candidate_identity": candidate["identity"],
        "threshold": THRESHOLD,
        "series": series,
        "every_series_passes_all_estimators": all(
            item["series_passes_all_estimators"] for item in series
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+", type=Path)
    args = parser.parse_args()
    audits = [audit_result(path) for path in args.results]
    output = {
        "schema_version": 1,
        "kind": "Task 03 explicit identity-control four-estimator audit",
        "threshold": THRESHOLD,
        "inputs": audits,
        "all_identity_controls_are_non_wins": all(
            not audit["every_series_passes_all_estimators"] for audit in audits
        ),
    }
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
