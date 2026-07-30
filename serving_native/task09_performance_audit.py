#!/usr/bin/env python3
"""Independently recompute Task 09's paired performance evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

PROMOTION_THRESHOLD = 1.03
IDENTITY_LOWER = 0.97
IDENTITY_UPPER = 1.03
REQUIRED_SERIES = 3
REQUIRED_PAIRS = 50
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


def _close(left: Any, right: Any) -> bool:
    try:
        return math.isclose(
            float(left),
            float(right),
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
    except (TypeError, ValueError):
        return False


def _recompute(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Recompute all four contract estimators from complete ordered pairs."""

    if not samples or len(samples) % 2:
        raise ValueError("raw samples do not contain complete pairs")
    reference_values: list[float] = []
    candidate_values: list[float] = []
    ratios_by_order: dict[str, list[float]] = {"AB": [], "BA": []}
    for offset in range(0, len(samples), 2):
        pair = samples[offset : offset + 2]
        if [sample.get("sequence") for sample in pair] != [
            offset,
            offset + 1,
        ]:
            raise ValueError("sample sequence is not contiguous")
        if [sample.get("pair_index") for sample in pair] != [
            offset // 2,
            offset // 2,
        ]:
            raise ValueError("pair indices are not contiguous")
        order = pair[0].get("order")
        if order not in ratios_by_order or pair[1].get("order") != order:
            raise ValueError("sample pair order is malformed")
        expected = (
            [("reference", "A", 0), ("candidate", "B", 1)]
            if order == "AB"
            else [("candidate", "B", 0), ("reference", "A", 1)]
        )
        observed = [
            (
                sample.get("implementation"),
                sample.get("label"),
                sample.get("position"),
            )
            for sample in pair
        ]
        if observed != expected:
            raise ValueError("AB/BA implementation order is malformed")
        values = {
            str(sample["implementation"]): float(sample["latency_ms"])
            for sample in pair
        }
        if set(values) != {"reference", "candidate"}:
            raise ValueError("sample pair is incomplete")
        if not all(
            math.isfinite(value) and value > 0.0
            for value in values.values()
        ):
            raise ValueError("sample latency is non-finite or non-positive")
        ratio = values["reference"] / values["candidate"]
        if not math.isfinite(ratio) or ratio <= 0.0:
            raise ValueError("sample ratio is invalid")
        reference_values.append(values["reference"])
        candidate_values.append(values["candidate"])
        ratios_by_order[order].append(ratio)
    if not all(ratios_by_order.values()):
        raise ValueError("both AB and BA strata are required")
    pooled = statistics.median(reference_values) / statistics.median(
        candidate_values
    )
    ab = statistics.median(ratios_by_order["AB"])
    ba = statistics.median(ratios_by_order["BA"])
    return {
        "contract": "finite_pooled_order_balanced_ab_ba_v1",
        "pair_count": len(samples) // 2,
        "pooled_speedup": pooled,
        "order_balanced_speedup": math.sqrt(ab * ba),
        "ab_median_speedup": ab,
        "ba_median_speedup": ba,
        "all_finite": True,
    }


def _audit_lane(
    lane: dict[str, Any],
    *,
    identity: bool,
) -> dict[str, Any]:
    if lane.get("identity_control") is not identity:
        raise ValueError("identity-control flag mismatch")
    if lane.get("execution_mode") != "eager":
        raise ValueError("Task 09 promotional timing must be eager")
    if float(lane.get("threshold", 0.0)) != PROMOTION_THRESHOLD:
        raise ValueError("promotion threshold mismatch")
    if lane.get("series_gate_contract") != (
        "all_four_estimates_each_series_gte_1p03_v1"
    ):
        raise ValueError("series gate contract mismatch")
    series = lane.get("series")
    if not isinstance(series, list) or len(series) != REQUIRED_SERIES:
        raise ValueError("exactly three independent series are required")
    audited = []
    starts = ("AB", "BA", "AB")
    for index, item in enumerate(series):
        if item.get("series_index") != index:
            raise ValueError("series index mismatch")
        if item.get("start_order") != starts[index]:
            raise ValueError("series initial order mismatch")
        if item.get("repeat") != REQUIRED_PAIRS:
            raise ValueError("each series must retain exactly 50 pairs")
        if int(item.get("warmup_pairs", 0)) < 3:
            raise ValueError("insufficient warmup pairs")
        samples = item.get("raw_ordered_samples")
        if (
            not isinstance(samples, list)
            or len(samples) != 2 * REQUIRED_PAIRS
        ):
            raise ValueError("raw pair closure failed")
        for pair_index in range(REQUIRED_PAIRS):
            expected_order = (
                starts[index]
                if pair_index % 2 == 0
                else ("BA" if starts[index] == "AB" else "AB")
            )
            if samples[2 * pair_index].get("order") != expected_order:
                raise ValueError("orders do not alternate")
        recomputed = _recompute(samples)
        recorded = item.get("performance_estimates", {})
        for field in (
            "pair_count",
            "contract",
            "all_finite",
            *ESTIMATE_FIELDS,
        ):
            if field in ESTIMATE_FIELDS:
                matches = _close(recorded.get(field), recomputed[field])
            else:
                matches = recorded.get(field) == recomputed[field]
            if not matches:
                raise ValueError(f"recorded estimator mismatch: {field}")
        promotes = all(
            recomputed[field] >= PROMOTION_THRESHOLD
            for field in ESTIMATE_FIELDS
        )
        neutral = all(
            IDENTITY_LOWER
            <= recomputed[field]
            <= IDENTITY_UPPER
            for field in ESTIMATE_FIELDS
        )
        if item.get("passes_3pct_gate") is not promotes:
            raise ValueError("per-series promotion flag mismatch")
        audited.append(
            {
                "series_index": index,
                "start_order": starts[index],
                "recomputed": recomputed,
                "passes_3pct_gate": promotes,
                "identity_neutral": neutral,
            }
        )
    every_promotes = all(item["passes_3pct_gate"] for item in audited)
    every_neutral = all(item["identity_neutral"] for item in audited)
    if lane.get("every_series_passes_3pct") is not every_promotes:
        raise ValueError("aggregate series gate flag mismatch")
    if lane.get("performance_gate_passed") is not (
        every_promotes and not identity
    ):
        raise ValueError("aggregate promotion flag mismatch")
    for boundary in ("pre_timing_correctness", "post_timing_correctness"):
        correctness = lane.get(boundary, {})
        if correctness.get("passed") is not True:
            raise ValueError(f"{boundary} did not pass")
        if correctness.get("bitwise") is not True:
            raise ValueError(f"{boundary} is not bitwise exact")
    if identity and not every_neutral:
        raise ValueError("identity control escaped the [0.97, 1.03] band")
    return {
        "lane": lane.get("lane"),
        "identity_control": identity,
        "all_series_promote": every_promotes,
        "all_series_identity_neutral": every_neutral,
        "performance_gate_passed": every_promotes and not identity,
        "series": audited,
    }


def audit_documents(
    *,
    a0_path: Path,
    a1_nk_path: Path,
    a1_mnk_path: Path,
    b1_path: Path,
) -> dict[str, Any]:
    paths = {
        "a0": a0_path.resolve(strict=True),
        "a1_nk": a1_nk_path.resolve(strict=True),
        "a1_mnk": a1_mnk_path.resolve(strict=True),
        "b1": b1_path.resolve(strict=True),
    }
    documents = {
        name: json.loads(path.read_text()) for name, path in paths.items()
    }
    if documents["a0"].get("schema") != "task09_a0_boundaries_v1":
        raise ValueError("unexpected A0 schema")
    if any(
        documents[name].get("schema") != "task09_a0_a1_leaf_probe_v1"
        for name in ("a1_nk", "a1_mnk")
    ):
        raise ValueError("unexpected A1 schema")
    if documents["b1"].get("schema") != "task09_b1_leaf_probe_v1":
        raise ValueError("unexpected B1 schema")
    if documents["a0"].get("dimensions") != {
        "m": 4096,
        "hidden": 6144,
        "intermediate": 2048,
        "merged_gate_up": 4096,
    }:
        raise ValueError("A0 dimensions mismatch")
    for name in ("a1_nk", "a1_mnk", "b1"):
        if documents[name].get("dimensions") != {
            "m": 4096,
            "n": 6144,
            "k": 2048,
        }:
            raise ValueError(f"{name} dimensions mismatch")

    identities = {
        f"a0_{name}": _audit_lane(lane, identity=True)
        for name, lane in sorted(documents["a0"]["identity_lanes"].items())
    }
    if set(identities) != {
        "a0_apply",
        "a0_leaf",
        "a0_merge",
        "a0_shared_mlp",
    }:
        raise ValueError("A0 boundary set is incomplete")
    candidates: dict[str, Any] = {}
    for name in ("a1_nk", "a1_mnk"):
        identities[f"{name}_identity"] = _audit_lane(
            documents[name]["identity_control"],
            identity=True,
        )
        candidates[name] = _audit_lane(
            documents[name]["candidate"],
            identity=False,
        )
    identities["b1_identity"] = _audit_lane(
        documents["b1"]["identity_control"],
        identity=True,
    )
    for variant in ("128", "256"):
        candidates[f"b1_{variant}"] = _audit_lane(
            documents["b1"]["variants"][variant],
            identity=False,
        )

    if any(
        document.get("identity_neutral") is not True
        for document in documents.values()
    ):
        raise ValueError("a recorded identity-neutral flag is false")
    if any(
        documents[name].get("valid") is not True
        for name in ("a1_nk", "a1_mnk", "b1")
    ) or documents["a0"].get("passed") is not True:
        raise ValueError("a final input document is not valid")
    if any(
        documents[name].get("performance_gate_passed") is not False
        for name in ("a1_nk", "a1_mnk", "b1")
    ):
        raise ValueError("a final candidate unexpectedly passed")
    if any(item["performance_gate_passed"] for item in candidates.values()):
        raise ValueError("an independently audited candidate passed")
    if not all(
        item["all_series_identity_neutral"] for item in identities.values()
    ):
        raise ValueError("an independently audited identity control failed")

    return {
        "schema": "task09_performance_audit_v1",
        "passed": True,
        "promotion_threshold": PROMOTION_THRESHOLD,
        "identity_band": [IDENTITY_LOWER, IDENTITY_UPPER],
        "input_artifacts": {
            name: {
                "path": str(path),
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
            }
            for name, path in paths.items()
        },
        "identities": identities,
        "candidates": candidates,
        "terminal_predecessor_gate_passed": False,
        "terminal_disposition": "no-replacement",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a0", type=Path, required=True)
    parser.add_argument("--a1-nk", type=Path, required=True)
    parser.add_argument("--a1-mnk", type=Path, required=True)
    parser.add_argument("--b1", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit_documents(
        a0_path=args.a0,
        a1_nk_path=args.a1_nk,
        a1_mnk_path=args.a1_mnk,
        b1_path=args.b1,
    )
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "passed": True,
                "output": str(output),
                "sha256": _sha256(output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
