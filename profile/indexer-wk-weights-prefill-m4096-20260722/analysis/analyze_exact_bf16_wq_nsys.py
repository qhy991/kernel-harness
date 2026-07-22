#!/usr/bin/env python3
"""Analyze the corrected four-kernel BF16-wq indexer timelines."""

from __future__ import annotations

import csv
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def _role(row: dict[str, str]) -> str:
    name = row["Name"]
    grid_x = int(row["GrdX"])
    if "fused_q_indexer" in name:
        return "fused_q_rope_quant_gate"
    if "fused_k_indexer" in name:
        return "fused_k_norm_rope_quant_cache_store"
    if grid_x == 512:
        return "wq_b_bf16_gemm"
    if grid_x == 128:
        return "wk_weights_proj_bf16_gemm"
    raise RuntimeError(f"unexpected corrected-region operation: grid={grid_x}: {name}")


def read_one(tag: str, prefix: str = "nsys-exact-bf16-wq") -> dict:
    trace = HERE / f"{prefix}-{tag}_cuda_gpu_trace_nvtx-name_base.csv"
    summary = HERE / f"{prefix}-{tag}_nvtx_gpu_proj_sum.csv"
    rows = []
    with trace.open(newline="") as handle:
        for raw in csv.DictReader(handle):
            if "indexer-fused-prefill" not in raw["Name"]:
                continue
            rows.append(
                {
                    "start_ns": int(raw["Start (ns)"]),
                    "duration_ns": int(raw["Duration (ns)"]),
                    "stream": int(raw["Strm"]),
                    "grid_x": int(raw["GrdX"]),
                    "role": _role(raw),
                    "name": raw["Name"].split("/", 1)[1],
                }
            )
    rows.sort(key=lambda row: row["start_ns"])
    roles = {row["role"] for row in rows}
    expected = {
        "wq_b_bf16_gemm",
        "wk_weights_proj_bf16_gemm",
        "fused_q_rope_quant_gate",
        "fused_k_norm_rope_quant_cache_store",
    }
    if len(rows) != 4 or roles != expected:
        raise RuntimeError(f"{tag}: expected corrected four-kernel sequence, got {roles}")

    origin = rows[0]["start_ns"]
    previous_end = origin
    for row in rows:
        row["offset_ns"] = row["start_ns"] - origin
        row["gap_from_previous_end_ns"] = max(0, row["start_ns"] - previous_end)
        previous_end = max(previous_end, row["start_ns"] + row["duration_ns"])

    with summary.open(newline="") as handle:
        summary_row = next(csv.DictReader(handle))
    projected_span = int(summary_row["Total Proj Time (ns)"])
    host_range = int(summary_row["Total Range Time (ns)"])
    kernel_sum = sum(row["duration_ns"] for row in rows)
    overlap_ns = 0
    for index, left in enumerate(rows):
        left_end = left["start_ns"] + left["duration_ns"]
        for right in rows[index + 1 :]:
            if left["stream"] == right["stream"]:
                continue
            right_end = right["start_ns"] + right["duration_ns"]
            overlap_ns += max(
                0,
                min(left_end, right_end) - max(left["start_ns"], right["start_ns"]),
            )
    return {
        "tag": tag,
        "nvtx_range": summary_row["Range"],
        "host_range_ns": host_range,
        "projected_gpu_span_ns": projected_span,
        "kernel_sum_ns": kernel_sum,
        "projected_idle_gap_ns": projected_span - kernel_sum,
        "projected_idle_fraction": (projected_span - kernel_sum) / projected_span,
        "cross_stream_kernel_overlap_ns": overlap_ns,
        "operations": rows,
    }


def main() -> int:
    result = {tag: read_one(tag) for tag in ("stock", "torch-mm")}
    stock = result["stock"]
    candidate = result["torch-mm"]
    stock_by_role = {row["role"]: row for row in stock["operations"]}
    candidate_by_role = {row["role"]: row for row in candidate["operations"]}
    result["comparison"] = {
        "candidate_projected_span_vs_stock": (
            candidate["projected_gpu_span_ns"] / stock["projected_gpu_span_ns"]
        ),
        "candidate_host_range_vs_stock": (
            candidate["host_range_ns"] / stock["host_range_ns"]
        ),
        "candidate_wk_kernel_vs_stock": (
            candidate_by_role["wk_weights_proj_bf16_gemm"]["duration_ns"]
            / stock_by_role["wk_weights_proj_bf16_gemm"]["duration_ns"]
        ),
        "stock_cross_stream_kernel_overlap_ns": stock[
            "cross_stream_kernel_overlap_ns"
        ],
        "candidate_cross_stream_kernel_overlap_ns": candidate[
            "cross_stream_kernel_overlap_ns"
        ],
    }
    output = HERE / "exact_bf16_wq_range_analysis.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    for tag in ("stock", "torch-mm"):
        row = result[tag]
        print(
            f"{tag}: host={row['host_range_ns']/1e3:.3f} us, "
            f"gpu-span={row['projected_gpu_span_ns']/1e3:.3f} us, "
            f"kernel-sum={row['kernel_sum_ns']/1e3:.3f} us, "
            f"idle={100*row['projected_idle_fraction']:.1f}%, "
            f"cross-stream-overlap={row['cross_stream_kernel_overlap_ns']/1e3:.3f} us"
        )
        for op in row["operations"]:
            print(
                f"  +{op['offset_ns']/1e3:8.3f} us "
                f"gap={op['gap_from_previous_end_ns']/1e3:8.3f} us "
                f"dur={op['duration_ns']/1e3:8.3f} us "
                f"stream={op['stream']} role={op['role']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
