#!/usr/bin/env python3
"""Recompute all Task 11 stock identity estimators from raw ordered samples."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

THRESHOLD = 1.03
ESTIMATOR_KEYS = (
    "pooled_median_speedup",
    "order_balanced_speedup",
    "ab_paired_ratio_median",
    "ba_paired_ratio_median",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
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
            raise ValueError(f"unexpected implementation: {implementation}")
        if not math.isfinite(latency) or latency <= 0:
            raise ValueError("latencies must be positive and finite")
        pair = pairs.setdefault(int(sample["pair_index"]), {"order": sample["order"]})
        if pair["order"] != sample["order"] or implementation in pair:
            raise ValueError("malformed alternating pair")
        pair[implementation] = latency
        (reference if implementation == "reference" else candidate).append(latency)
    ratios: dict[str, list[float]] = {"AB": [], "BA": []}
    for pair_index in sorted(pairs):
        pair = pairs[pair_index]
        if set(pair) != {"order", "reference", "candidate"}:
            raise ValueError(f"incomplete pair {pair_index}")
        ratios[pair["order"]].append(pair["reference"] / pair["candidate"])
    if len(pairs) < 50 or not ratios["AB"] or not ratios["BA"]:
        raise ValueError("identity series does not satisfy 50-pair AB/BA contract")
    ab = statistics.median(ratios["AB"])
    ba = statistics.median(ratios["BA"])
    values = {
        "pooled_median_speedup": (
            statistics.median(reference) / statistics.median(candidate)
        ),
        "order_balanced_speedup": math.sqrt(ab * ba),
        "ab_paired_ratio_median": ab,
        "ba_paired_ratio_median": ba,
    }
    return {
        "series_id": series["series_id"],
        "series_index": int(series["series_index"]),
        "start_order": series["start_order"],
        "pairs": len(pairs),
        "ab_pairs": len(ratios["AB"]),
        "ba_pairs": len(ratios["BA"]),
        "estimators": values,
        "all_estimators_at_least_1_03": all(
            value >= THRESHOLD for value in values.values()
        ),
    }


def compare_embedded(
    audited: dict[str, Any], embedded: dict[str, Any] | None
) -> bool | None:
    if embedded is None:
        return None
    return all(
        math.isclose(
            audited["estimators"][key],
            float(embedded[key]),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        for key in ESTIMATOR_KEYS
    )


def audit_runner(path: Path, result: dict[str, Any]) -> dict[str, Any]:
    candidate = result["implementations"]["candidate"]
    aggregate = result["aggregate"]
    if candidate.get("identity_control") is not True:
        raise ValueError(f"{path}: runner candidate is not an identity control")
    if aggregate.get("identity_control_forced_non_win") is not True:
        raise ValueError(f"{path}: identity non-win was not forced")
    series = [audit_series(item) for item in result["series"]]
    if len(series) != 3:
        raise ValueError(f"{path}: expected three series")
    return {
        "kind": "isolated_projection_runner",
        "path": str(path.resolve()),
        "sha256": sha256(path),
        "m": int(result["workload"]["params"]["m"]),
        "mode": result["execution"]["mode"],
        "boundary": "projection",
        "identity": candidate["identity"],
        "forced_non_promotional": (
            aggregate["performance_gate_passed"] is False
            and aggregate["identity_control_forced_non_win"] is True
        ),
        "series": series,
    }


def audit_boundaries(path: Path, result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for boundary, control in sorted(result["identity_controls"].items()):
        if control.get("identity_control") is not True:
            raise ValueError(f"{path}:{boundary}: not an identity control")
        if control.get("forced_non_promotional") is not True:
            raise ValueError(f"{path}:{boundary}: not forced non-promotional")
        series = []
        for embedded_series in control["series"]:
            audited = audit_series(embedded_series)
            audited["embedded_estimators_exact"] = compare_embedded(
                audited, embedded_series.get("estimators")
            )
            series.append(audited)
        if len(series) != 3:
            raise ValueError(f"{path}:{boundary}: expected three series")
        rows.append(
            {
                "kind": "stock_production_boundary",
                "path": str(path.resolve()),
                "sha256": sha256(path),
                "m": int(result["workload"]["m"]),
                "mode": result["workload"]["mode"],
                "boundary": boundary,
                "identity": "stock-versus-stock",
                "forced_non_promotional": True,
                "series": series,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows: list[dict[str, Any]] = []
    for raw_path in args.results:
        path = raw_path.resolve(strict=True)
        result = json.loads(path.read_text())
        if result.get("schema") == "glm52-task11-stock-boundaries-v1":
            rows.extend(audit_boundaries(path, result))
        elif result.get("schema_version") == 2:
            rows.append(audit_runner(path, result))
        else:
            raise ValueError(f"{path}: unsupported result schema")
    all_embedded_exact = all(
        series.get("embedded_estimators_exact", True) is not False
        for row in rows
        for series in row["series"]
    )
    all_forced = all(row["forced_non_promotional"] for row in rows)
    false_positive_series = [
        {
            "m": row["m"],
            "mode": row["mode"],
            "boundary": row["boundary"],
            "series_id": series["series_id"],
        }
        for row in rows
        for series in row["series"]
        if series["all_estimators_at_least_1_03"]
    ]
    report = {
        "schema": "glm52-task11-identity-four-estimator-audit-v1",
        "status": ("PASS" if all_forced and all_embedded_exact else "FAIL"),
        "threshold": THRESHOLD,
        "control_count": len(rows),
        "series_count": sum(len(row["series"]) for row in rows),
        "all_controls_forced_non_promotional": all_forced,
        "all_embedded_estimators_exact": all_embedded_exact,
        "identity_noise_false_positive_series": false_positive_series,
        "controls": rows,
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "status": report["status"],
                "controls": len(rows),
                "series": report["series_count"],
                "false_positive_series": len(false_positive_series),
            },
            sort_keys=True,
        )
    )
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
