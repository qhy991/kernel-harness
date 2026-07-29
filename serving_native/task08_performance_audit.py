#!/usr/bin/env python3
"""Independently recompute Task 08 paired-performance evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

THRESHOLD = 1.03
ESTIMATE_FIELDS = (
    "pooled_speedup",
    "order_balanced_speedup",
    "ab_median_speedup",
    "ba_median_speedup",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)


def _recompute(samples: list[dict[str, Any]]) -> dict[str, float]:
    pairs: dict[int, dict[str, Any]] = {}
    for sequence, sample in enumerate(samples):
        if sample["sequence"] != sequence:
            raise ValueError("sample sequence is not contiguous")
        pair_index = int(sample["pair_index"])
        implementation = sample["implementation"]
        if implementation not in ("reference", "candidate"):
            raise ValueError("invalid implementation label")
        pair = pairs.setdefault(pair_index, {})
        if implementation in pair:
            raise ValueError("duplicate implementation in pair")
        pair[implementation] = sample
    reference: list[float] = []
    candidate: list[float] = []
    by_order: dict[str, list[float]] = {"AB": [], "BA": []}
    for pair_index in sorted(pairs):
        pair = pairs[pair_index]
        if set(pair) != {"reference", "candidate"}:
            raise ValueError("incomplete AB/BA pair")
        ref = pair["reference"]
        cand = pair["candidate"]
        order = ref["order"]
        if order != cand["order"] or order not in by_order:
            raise ValueError("pair order mismatch")
        expected_positions = (
            {"reference": 0, "candidate": 1}
            if order == "AB"
            else {"candidate": 0, "reference": 1}
        )
        if any(
            pair[name]["position"] != position
            for name, position in expected_positions.items()
        ):
            raise ValueError("sample positions break AB/BA ordering")
        ref_ms = float(ref["latency_ms"])
        cand_ms = float(cand["latency_ms"])
        if not all(
            math.isfinite(value) and value > 0.0
            for value in (ref_ms, cand_ms)
        ):
            raise ValueError("latency is non-finite")
        reference.append(ref_ms)
        candidate.append(cand_ms)
        by_order[order].append(ref_ms / cand_ms)
    if not by_order["AB"] or not by_order["BA"]:
        raise ValueError("both AB and BA strata are required")
    pooled = statistics.median(reference) / statistics.median(candidate)
    ab = statistics.median(by_order["AB"])
    ba = statistics.median(by_order["BA"])
    return {
        "pooled_speedup": pooled,
        "order_balanced_speedup": math.sqrt(ab * ba),
        "ab_median_speedup": ab,
        "ba_median_speedup": ba,
    }


def _audit_collection(
    collection: dict[str, Any],
    *,
    identity: bool,
) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for lane, result in sorted(collection.items()):
        if result.get("identity_control") is not identity:
            raise ValueError(f"{lane}: identity flag mismatch")
        series = result.get("series")
        if not isinstance(series, list) or len(series) != 3:
            raise ValueError(f"{lane}: exactly three series are required")
        expected_starts = ("AB", "BA", "AB")
        audited_series = []
        for index, item in enumerate(series):
            if item.get("series_index") != index:
                raise ValueError(f"{lane}: series index mismatch")
            if item.get("start_order") != expected_starts[index]:
                raise ValueError(f"{lane}: series initial order mismatch")
            if item.get("warmup_pairs", 0) < 3 or item.get("repeat", 0) < 10:
                raise ValueError(f"{lane}: insufficient warmup/repeat")
            samples = item.get("raw_ordered_samples")
            if not isinstance(samples, list) or len(samples) != 2 * item["repeat"]:
                raise ValueError(f"{lane}: raw sample closure failed")
            for pair_index in range(item["repeat"]):
                expected_order = (
                    expected_starts[index]
                    if pair_index % 2 == 0
                    else (
                        "BA"
                        if expected_starts[index] == "AB"
                        else "AB"
                    )
                )
                if samples[2 * pair_index]["order"] != expected_order:
                    raise ValueError(f"{lane}: order does not alternate")
            recomputed = _recompute(samples)
            recorded = item.get("performance_estimates", {})
            if any(
                not _close(float(recorded[field]), recomputed[field])
                for field in ESTIMATE_FIELDS
            ):
                raise ValueError(f"{lane}: recorded estimates do not recompute")
            passes = all(
                recomputed[field] >= THRESHOLD
                for field in ESTIMATE_FIELDS
            )
            if item.get("passes_3pct_gate") is not passes:
                raise ValueError(f"{lane}: per-series gate mismatch")
            audited_series.append(
                {
                    "series_index": index,
                    "recomputed": recomputed,
                    "passes_3pct_gate": passes,
                }
            )
        all_series = all(
            item["passes_3pct_gate"] for item in audited_series
        )
        expected_result = all_series and not identity
        if result.get("performance_gate_passed") is not expected_result:
            raise ValueError(f"{lane}: aggregate gate mismatch")
        if not result["pre_timing_correctness"]["passed"]:
            raise ValueError(f"{lane}: pre-timing correctness failed")
        if not result["post_timing_correctness"]["passed"]:
            raise ValueError(f"{lane}: post-timing correctness failed")
        report[lane] = {
            "series": audited_series,
            "all_series_pass": all_series,
            "performance_gate_passed": expected_result,
        }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result_path = args.result.resolve(strict=True)
    document = json.loads(result_path.read_text())
    if document.get("schema") != "task08_same_process_performance_v1":
        raise ValueError("unexpected Task08 performance schema")
    if document.get("threshold") != THRESHOLD:
        raise ValueError("threshold mismatch")
    if document.get("dimensions") != {
        "m": 4096,
        "merged_n": 4096,
        "fused_n": 2048,
        "k": 6144,
    }:
        raise ValueError("Task08 dimensions mismatch")
    if not document.get("abi", {}).get("passed"):
        raise ValueError("packed ABI did not pass")
    execution = document.get("execution", {})
    required_execution = (
        "same_process",
        "same_logical_device",
        "same_nondefault_stream",
        "build_and_jit_before_timing",
        "output_poison_outside_timing",
    )
    if any(execution.get(field) is not True for field in required_execution):
        raise ValueError("fair execution controls are incomplete")
    if execution.get("series_initial_orders") != ["AB", "BA", "AB"]:
        raise ValueError("initial series orders mismatch")

    lanes = _audit_collection(document["lanes"], identity=False)
    identities = _audit_collection(
        document["identity_controls"], identity=True
    )
    if set(lanes) != set(identities):
        raise ValueError("candidate/identity lane sets differ")
    if set(lanes) != {"b1_leaf", "b1_apply", "b2_enlarged"}:
        raise ValueError("mandatory predecessor lane set is incomplete")
    expected_pass = all(
        item["performance_gate_passed"] for item in lanes.values()
    )
    if document.get("passed") is not expected_pass:
        raise ValueError("document pass flag mismatch")
    if any(
        item["performance_gate_passed"] for item in identities.values()
    ):
        raise ValueError("identity control claimed a win")
    if document.get("candidate_selection", {}).get("fallback_to_stock") is not False:
        raise ValueError("candidate selection fallback is not fail-closed")

    artifact_report = {}
    for name in ("stock", "b2_module"):
        record = document["artifacts"][name]
        for kind in ("init", "extension"):
            path = Path(record[f"{kind}_path"]).resolve(strict=True)
            observed = _sha256(path)
            if observed != record[f"{kind}_sha256"]:
                raise ValueError(f"{name} {kind} hash changed")
            artifact_report[f"{name}_{kind}"] = {
                "path": str(path),
                "sha256": observed,
            }
    b1_record = document["artifacts"]["b1_module"]
    b1_path = Path(b1_record["path"]).resolve(strict=True)
    b1_hash = _sha256(b1_path)
    if b1_hash != b1_record["sha256"]:
        raise ValueError("B1 module hash changed")
    artifact_report["b1_module"] = {
        "path": str(b1_path),
        "sha256": b1_hash,
    }

    # Each implementation is called once before timing, once after timing,
    # plus once per warmup and measured pair in each of three series.
    per_callable = 2 + 3 * (
        execution["warmup_pairs"] + execution["repeat_pairs"]
    )
    for name, count in document.get("call_counts", {}).items():
        if count != per_callable:
            raise ValueError(
                f"{name}: expected {per_callable} calls, observed {count}"
            )

    report = {
        "schema": "task08_performance_audit_v1",
        "passed": True,
        "result": {
            "path": str(result_path),
            "sha256": _sha256(result_path),
        },
        "candidate_performance_passed": expected_pass,
        "required_predecessor_veto": not expected_pass,
        "lanes": lanes,
        "identity_controls": identities,
        "artifacts": artifact_report,
        "per_callable_invocations": per_callable,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "passed": True,
                "candidate_performance_passed": expected_pass,
                "required_predecessor_veto": not expected_pass,
                "lanes": {
                    name: item["performance_gate_passed"]
                    for name, item in lanes.items()
                },
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
