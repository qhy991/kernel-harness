#!/usr/bin/env python3
"""Audit equal event counts and unchanged non-target order in Task-13 Nsys CSV."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def role(row: dict[str, str], implementation: str) -> str:
    name = row["Name"].split("/", 1)[-1]
    grid = tuple(int(row[key]) for key in ("GrdX", "GrdY", "GrdZ"))
    block = tuple(int(row[key]) for key in ("BlkX", "BlkY", "BlkZ"))
    if "fused_q_indexer" in name:
        return "fused_q_rope_quant_gate"
    if "fused_k_indexer" in name:
        return "fused_k_norm_rope_quant_cache_store"
    if "GemmUniversal" in name:
        if implementation != "candidate":
            raise RuntimeError("stock range unexpectedly reached candidate CUTLASS")
        return "wk_weights_proj"
    # Nsys abbreviates the extension's templated CUTLASS symbol to
    # "device_kernel". Bind that name only to the two bounded launch shapes
    # independently proven by candidate inspect and measured-cubin audits.
    if (
        implementation == "candidate"
        and name == "device_kernel"
        and grid in ((5, 32, 1), (3, 32, 1))
        and block == (256, 1, 1)
    ):
        return "wk_weights_proj"
    if grid == (512, 1, 1):
        return "wq_b_bf16_gemm"
    if implementation == "stock" and grid == (128, 1, 1):
        return "wk_weights_proj"
    raise RuntimeError(
        f"unclassified {implementation} kernel grid={grid} block={block}: {name}"
    )


def analyze(csv_path: Path) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    with csv_path.open(newline="") as handle:
        for raw in csv.DictReader(handle):
            range_name = raw["Name"].split("/", 1)[0]
            if not range_name.startswith("task13-"):
                continue
            implementation = (
                "candidate" if "candidate" in range_name else "stock"
            )
            row = {
                "range": range_name,
                "implementation": implementation,
                "start_ns": int(raw["Start (ns)"]),
                "duration_ns": int(raw["Duration (ns)"]),
                "stream": int(raw["Strm"]),
                "grid": [
                    int(raw["GrdX"]),
                    int(raw["GrdY"]),
                    int(raw["GrdZ"]),
                ],
                "block": [
                    int(raw["BlkX"]),
                    int(raw["BlkY"]),
                    int(raw["BlkZ"]),
                ],
                "name": raw["Name"].split("/", 1)[-1],
            }
            row["role"] = role(raw, implementation)
            groups.setdefault(range_name, []).append(row)

    expected_ranges = {
        "task13-stock-ab",
        "task13-candidate-ab",
        "task13-candidate-ba",
        "task13-stock-ba",
    }
    if set(groups) != expected_ranges:
        raise RuntimeError(
            f"range mismatch: expected {sorted(expected_ranges)}, got {sorted(groups)}"
        )

    reports: dict[str, Any] = {}
    for name, rows in groups.items():
        rows.sort(key=lambda row: row["start_ns"])
        roles = [row["role"] for row in rows]
        if len(rows) != 4 or sorted(roles) != sorted(
            (
                "wq_b_bf16_gemm",
                "wk_weights_proj",
                "fused_q_rope_quant_gate",
                "fused_k_norm_rope_quant_cache_store",
            )
        ):
            raise RuntimeError(f"{name}: expected four production kernels, got {roles}")
        origin = min(row["start_ns"] for row in rows)
        end = max(row["start_ns"] + row["duration_ns"] for row in rows)
        for row in rows:
            row["offset_ns"] = row["start_ns"] - origin
        overlap_ns = 0
        for index, left in enumerate(rows):
            left_end = left["start_ns"] + left["duration_ns"]
            for right in rows[index + 1 :]:
                if left["stream"] == right["stream"]:
                    continue
                right_end = right["start_ns"] + right["duration_ns"]
                overlap_ns += max(
                    0,
                    min(left_end, right_end)
                    - max(left["start_ns"], right["start_ns"]),
                )
        reports[name] = {
            "implementation": rows[0]["implementation"],
            "event_count": len(rows),
            "projected_gpu_span_ns": end - origin,
            "kernel_sum_ns": sum(row["duration_ns"] for row in rows),
            "cross_stream_overlap_ns": overlap_ns,
            "operations": rows,
            "non_target_roles": [
                row["role"] for row in rows if row["role"] != "wk_weights_proj"
            ],
            "non_target_names": [
                row["name"] for row in rows if row["role"] != "wk_weights_proj"
            ],
        }

    stock = [row for row in reports.values() if row["implementation"] == "stock"]
    candidate = [
        row for row in reports.values() if row["implementation"] == "candidate"
    ]
    reference_roles = stock[0]["non_target_roles"]
    reference_names = stock[0]["non_target_names"]
    equal_event_counts = all(row["event_count"] == 4 for row in reports.values())
    unchanged_non_target_order = all(
        row["non_target_roles"] == reference_roles
        and row["non_target_names"] == reference_names
        for row in reports.values()
    )
    both_orders_present = (
        len(stock) == 2
        and len(candidate) == 2
        and any(name.endswith("-ab") for name in reports)
        and any(name.endswith("-ba") for name in reports)
    )
    return {
        "schema": "glm52-task13-nsys-analysis-v1",
        "profiler_latency_is_promotional": False,
        "ranges": reports,
        "equal_event_counts": equal_event_counts,
        "unchanged_ordered_non_target_kernels": unchanged_non_target_order,
        "both_ab_ba_orders_present": both_orders_present,
        "passed": (
            equal_event_counts
            and unchanged_non_target_order
            and both_orders_present
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.csv.resolve(strict=True))
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "equal_event_counts": report["equal_event_counts"],
                "unchanged_ordered_non_target_kernels": report[
                    "unchanged_ordered_non_target_kernels"
                ],
                "spans_ns": {
                    name: row["projected_gpu_span_ns"]
                    for name, row in report["ranges"].items()
                },
            },
            sort_keys=True,
        )
    )
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
