#!/usr/bin/env python3
"""Compare matched corrected dual-stream and single-stream timelines."""

from __future__ import annotations

import json

from analyze_exact_bf16_wq_nsys import HERE, read_one


def main() -> int:
    prefix = "nsys-exact-single-stream"
    result = {
        "stock_dual_stream": read_one("stock", prefix),
        "candidate_single_stream": read_one("single-stream", prefix),
    }
    stock = result["stock_dual_stream"]
    candidate = result["candidate_single_stream"]
    stock_roles = {row["role"]: row for row in stock["operations"]}
    candidate_roles = {row["role"]: row for row in candidate["operations"]}
    result["comparison"] = {
        "single_stream_projected_span_vs_dual": (
            candidate["projected_gpu_span_ns"] / stock["projected_gpu_span_ns"]
        ),
        "single_stream_host_range_vs_dual": (
            candidate["host_range_ns"] / stock["host_range_ns"]
        ),
        "single_stream_kernel_sum_vs_dual": (
            candidate["kernel_sum_ns"] / stock["kernel_sum_ns"]
        ),
        "dual_stream_cross_stream_overlap_ns": stock[
            "cross_stream_kernel_overlap_ns"
        ],
        "single_stream_cross_stream_overlap_ns": candidate[
            "cross_stream_kernel_overlap_ns"
        ],
        "per_role_duration_ratio": {
            role: candidate_roles[role]["duration_ns"] / stock_roles[role]["duration_ns"]
            for role in sorted(stock_roles)
        },
    }
    output = HERE / "exact_single_stream_range_analysis.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    for label in ("stock_dual_stream", "candidate_single_stream"):
        row = result[label]
        print(
            f"{label}: host={row['host_range_ns']/1e3:.3f} us, "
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
