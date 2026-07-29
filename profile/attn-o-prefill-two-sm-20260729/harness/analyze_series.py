#!/usr/bin/env python3
"""Recompute Task-05 four-estimator A/B evidence from raw ordered samples."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any


THRESHOLD = 1.03


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite_positive(value: float) -> bool:
    return math.isfinite(value) and value > 0.0


def _analyze_series(series: dict[str, Any]) -> dict[str, Any]:
    samples = series["raw_ordered_samples"]
    by_pair: dict[int, list[dict[str, Any]]] = {}
    for sample in samples:
        pair_index = int(sample["pair_index"])
        by_pair.setdefault(pair_index, []).append(sample)

    reference: list[float] = []
    candidate: list[float] = []
    ratios_by_order: dict[str, list[float]] = {"AB": [], "BA": []}
    normalized_pairs: list[dict[str, Any]] = []
    for pair_index in sorted(by_pair):
        pair = sorted(by_pair[pair_index], key=lambda item: int(item["position"]))
        if len(pair) != 2:
            raise ValueError(f"pair {pair_index} does not contain two samples")
        orders = {str(item["order"]) for item in pair}
        if len(orders) != 1:
            raise ValueError(f"pair {pair_index} has inconsistent order labels")
        order = orders.pop()
        if order not in ratios_by_order:
            raise ValueError(f"pair {pair_index} has invalid order {order!r}")
        by_impl = {str(item["implementation"]): item for item in pair}
        if set(by_impl) != {"reference", "candidate"}:
            raise ValueError(f"pair {pair_index} does not close A/B")
        ref_ms = float(by_impl["reference"]["latency_ms"])
        cand_ms = float(by_impl["candidate"]["latency_ms"])
        if not _finite_positive(ref_ms) or not _finite_positive(cand_ms):
            raise ValueError(f"pair {pair_index} contains non-positive latency")
        ratio = ref_ms / cand_ms
        reference.append(ref_ms)
        candidate.append(cand_ms)
        ratios_by_order[order].append(ratio)
        normalized_pairs.append(
            {
                "pair_index": pair_index,
                "order": order,
                "reference_ms": ref_ms,
                "candidate_ms": cand_ms,
                "speedup": ratio,
            }
        )

    if not ratios_by_order["AB"] or not ratios_by_order["BA"]:
        raise ValueError("both AB and BA observations are required")
    pooled = statistics.median(reference) / statistics.median(candidate)
    ab = statistics.median(ratios_by_order["AB"])
    ba = statistics.median(ratios_by_order["BA"])
    balanced = math.sqrt(ab * ba)
    estimators = {
        "pooled_median_speedup": pooled,
        "order_balanced_speedup": balanced,
        "ab_median_speedup": ab,
        "ba_median_speedup": ba,
    }
    if not all(_finite_positive(value) for value in estimators.values()):
        raise ValueError("series contains a non-finite estimator")
    return {
        "series_index": int(series["series_index"]),
        "series_id": str(series["series_id"]),
        "start_order": str(series["start_order"]),
        "repeat": int(series["repeat"]),
        "pairs": normalized_pairs,
        "estimators": estimators,
        "minimum_estimator": min(estimators.values()),
        "passes_1p03": all(value >= THRESHOLD for value in estimators.values()),
    }


def _analyze(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    analyzed = [_analyze_series(series) for series in payload["series"]]
    candidate = payload["implementations"]["candidate"]
    return {
        "path": str(path.resolve()),
        "sha256": _sha256(path),
        "workload": payload["workload"]["name"],
        "family": payload["workload"]["family"],
        "execution_mode": payload["execution"]["mode"],
        "candidate_identity": candidate["identity"],
        "identity_control": bool(candidate["identity_control"]),
        "fallback_count": int(candidate["fallback_count"]),
        "reference_delegations": int(candidate["reference_delegations"]),
        "series": analyzed,
        "all_series_pass_1p03": all(item["passes_1p03"] for item in analyzed),
        "minimum_estimator": min(item["minimum_estimator"] for item in analyzed),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-repeat", type=int, default=0)
    parser.add_argument("--require-pass", action="store_true")
    args = parser.parse_args()

    records = [_analyze(path.resolve(strict=True)) for path in args.results]
    if args.require_repeat:
        for record in records:
            for series in record["series"]:
                if series["repeat"] < args.require_repeat:
                    raise ValueError(
                        f"{record['path']}: repeat {series['repeat']} is below "
                        f"{args.require_repeat}"
                    )
    if args.require_pass:
        for record in records:
            if record["identity_control"]:
                raise ValueError(f"{record['path']}: identity control cannot promote")
            if record["fallback_count"] or record["reference_delegations"]:
                raise ValueError(f"{record['path']}: fallback/delegation is nonzero")
            if not record["all_series_pass_1p03"]:
                raise ValueError(f"{record['path']}: at least one estimator fails 1.03")

    output = {
        "schema": "glm52-task05-four-estimator-v1",
        "threshold": THRESHOLD,
        "records": records,
    }
    rendered = json.dumps(output, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
