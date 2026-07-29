#!/usr/bin/env python3
"""Recompute Task-10's four order-aware estimators from raw samples."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_series(
    series: dict[str, Any], threshold: float
) -> dict[str, Any]:
    pairs: dict[int, dict[str, Any]] = {}
    reference: list[float] = []
    candidate: list[float] = []
    for sample in series["raw_ordered_samples"]:
        implementation = sample["implementation"]
        latency = float(sample["latency_ms"])
        if implementation not in {"reference", "candidate"}:
            raise ValueError(
                f"unexpected implementation: {implementation!r}"
            )
        if not math.isfinite(latency) or latency <= 0:
            raise ValueError("latencies must be finite and positive")
        pair = pairs.setdefault(
            int(sample["pair_index"]), {"order": sample["order"]}
        )
        if pair["order"] != sample["order"] or implementation in pair:
            raise ValueError("malformed alternating pair")
        pair[implementation] = latency
        target = reference if implementation == "reference" else candidate
        target.append(latency)

    ratios: dict[str, list[float]] = {"AB": [], "BA": []}
    for pair_index in sorted(pairs):
        pair = pairs[pair_index]
        if set(pair) != {"order", "reference", "candidate"}:
            raise ValueError(f"incomplete pair: {pair_index}")
        ratios[pair["order"]].append(
            pair["reference"] / pair["candidate"]
        )
    if not ratios["AB"] or not ratios["BA"]:
        raise ValueError("both AB and BA observations are required")

    ab = statistics.median(ratios["AB"])
    ba = statistics.median(ratios["BA"])
    estimators = {
        "pooled_median_speedup": (
            statistics.median(reference)
            / statistics.median(candidate)
        ),
        "order_balanced_speedup": math.sqrt(ab * ba),
        "ab_paired_ratio_median": ab,
        "ba_paired_ratio_median": ba,
    }
    return {
        "series_id": series["series_id"],
        "series_index": int(series["series_index"]),
        "start_order": series["start_order"],
        "sample_pairs": len(pairs),
        "ab_pairs": len(ratios["AB"]),
        "ba_pairs": len(ratios["BA"]),
        "estimators": estimators,
        "series_passes_all_estimators": all(
            value >= threshold for value in estimators.values()
        ),
    }


def audit_result(path: Path, threshold: float) -> dict[str, Any]:
    resolved = path.expanduser().resolve(strict=True)
    result = json.loads(resolved.read_text())
    series = [
        audit_series(item, threshold) for item in result["series"]
    ]
    return {
        "path": str(resolved),
        "sha256": sha256_file(resolved),
        "workload": result["workload"]["name"],
        "shape": result["workload"]["params"],
        "execution_mode": result["execution"]["mode"],
        "candidate_identity": result["implementations"]["candidate"][
            "identity"
        ],
        "series": series,
        "all_series_pass_all_estimators": all(
            item["series_passes_all_estimators"] for item in series
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--threshold", type=float, default=1.03)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.threshold) or args.threshold <= 0:
        parser.error("--threshold must be finite and positive")

    audits = [
        audit_result(path, args.threshold) for path in args.results
    ]
    report = {
        "schema": "glm52-task10-four-estimator-audit-v1",
        "threshold": args.threshold,
        "inputs": audits,
        "all_lanes_pass": all(
            item["all_series_pass_all_estimators"] for item in audits
        ),
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(rendered)
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
