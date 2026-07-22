#!/usr/bin/env python3
"""Extract the five profiled kernels and launch gaps inside each NVTX range."""

from __future__ import annotations

import csv
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read_one(tag: str) -> dict:
    trace_candidates = (
        HERE / f"nsys-{tag}-nvtx_cuda_gpu_trace_nvtx-name_base.csv",
        HERE / f"nsys-{tag}_cuda_gpu_trace_nvtx-name_base.csv",
    )
    trace = next((path for path in trace_candidates if path.exists()), trace_candidates[0])
    summary = HERE / f"nsys-{tag}_nvtx_gpu_proj_sum.csv"
    rows = []
    with trace.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if "indexer-fused-prefill" not in row["Name"]:
                continue
            rows.append(
                {
                    "start_ns": int(row["Start (ns)"]),
                    "duration_ns": int(row["Duration (ns)"]),
                    "stream": int(row["Strm"]),
                    "name": row["Name"].split("/", 1)[1],
                }
            )
    rows.sort(key=lambda row: row["start_ns"])
    if len(rows) != 5:
        raise RuntimeError(f"{tag}: expected five projected operations, got {len(rows)}")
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
    cross_stream_overlap_ns = 0
    for index, left in enumerate(rows):
        left_end = left["start_ns"] + left["duration_ns"]
        for right in rows[index + 1 :]:
            if left["stream"] == right["stream"]:
                continue
            right_end = right["start_ns"] + right["duration_ns"]
            cross_stream_overlap_ns += max(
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
        "cross_stream_kernel_overlap_ns": cross_stream_overlap_ns,
        "operations": rows,
    }


def main() -> int:
    tags = ("stock", "best", "schedule-stock", "k-first")
    result = {tag: read_one(tag) for tag in tags}
    stock, best = result["stock"], result["best"]
    stock_wk = stock["operations"][2]["duration_ns"]
    best_wk = best["operations"][2]["duration_ns"]
    result["backend_comparison"] = {
        "candidate_projected_span_vs_stock": best["projected_gpu_span_ns"]
        / stock["projected_gpu_span_ns"],
        "candidate_host_range_vs_stock": best["host_range_ns"]
        / stock["host_range_ns"],
        "candidate_wk_kernel_vs_stock": best_wk / stock_wk,
        "stock_has_device_kernel_overlap": stock["cross_stream_kernel_overlap_ns"] > 0,
        "candidate_has_device_kernel_overlap": best["cross_stream_kernel_overlap_ns"] > 0,
    }
    schedule_stock, k_first = result["schedule-stock"], result["k-first"]
    result["schedule_comparison"] = {
        "candidate_projected_span_vs_stock": k_first["projected_gpu_span_ns"]
        / schedule_stock["projected_gpu_span_ns"],
        "candidate_host_range_vs_stock": k_first["host_range_ns"]
        / schedule_stock["host_range_ns"],
        "candidate_kernel_sum_vs_stock": k_first["kernel_sum_ns"]
        / schedule_stock["kernel_sum_ns"],
        "stock_cross_stream_kernel_overlap_ns": schedule_stock[
            "cross_stream_kernel_overlap_ns"
        ],
        "candidate_cross_stream_kernel_overlap_ns": k_first[
            "cross_stream_kernel_overlap_ns"
        ],
    }
    (HERE / "range_analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    for tag in tags:
        row = result[tag]
        print(
            f"{tag}: host={row['host_range_ns']/1e3:.3f} us, "
            f"gpu-span={row['projected_gpu_span_ns']/1e3:.3f} us, "
            f"kernel-sum={row['kernel_sum_ns']/1e3:.3f} us, "
            f"idle={100*row['projected_idle_fraction']:.1f}%"
        )
        for op in row["operations"]:
            print(
                f"  +{op['offset_ns']/1e3:8.3f} us "
                f"gap={op['gap_from_previous_end_ns']/1e3:8.3f} us "
                f"dur={op['duration_ns']/1e3:8.3f} us "
                f"stream={op['stream']} {op['name']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
