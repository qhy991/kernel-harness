#!/usr/bin/env python3
"""Strictly reduce the goal-18 four-rank eager MoE-region Nsys traces."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any


BUCKETS = ("m16", "m32")
LABELS = ("reference", "candidate")
EXPECTED_SEQUENCE = (
    "dispatch",
    "dispatch",
    "w13",
    "silu_quant",
    "w2",
    "combine",
    "combine",
)
SCALE_MARKERS = (
    "transpose_and_pack",
    "ue8m0",
    "scale_pack",
    "cast_to_fp8",
    "per_token_cast",
)
SM_RECONFIGURATION_PREFIXES = (
    "cuFuncSet",
    "cudaFuncSet",
    "cuCtxSetLimit",
    "cudaDeviceSetLimit",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_csv(path: Path, header_prefix: str) -> list[dict[str, str]]:
    lines = path.read_text(errors="replace").splitlines()
    index = next(
        (index for index, line in enumerate(lines) if line.startswith(header_prefix)),
        None,
    )
    if index is None:
        raise RuntimeError(f"{path}: CSV header {header_prefix!r} not found")
    return list(csv.DictReader(lines[index:]))


def _kind(name: str) -> str:
    if "ncclDevKernel_AllReduce_Sum_f32" in name:
        return "pre_barrier"
    if "ncclDevKernel_AllReduce_Sum_f64" in name:
        return "post_rank_max"
    if "internode_ll8dispatch" in name:
        return "dispatch"
    if "internode_ll7combine" in name:
        return "combine"
    if "ELj4096ELj6144E" in name:
        return "w13"
    if "silu_mul_quant_varlen" in name:
        return "silu_quant"
    if "ELj6144ELj2048E" in name:
        return "w2"
    if "FillFunctorIf" in name:
        return "pre_flag_fill"
    return "other"


def _is_scale_path(name: str) -> bool:
    lowered = name.lower()
    return any(marker in lowered for marker in SCALE_MARKERS)


def _select_kernels(
    rows: list[dict[str, str]], pid: str, start: int, end: int
) -> list[dict[str, Any]]:
    selected = []
    for row in rows:
        if row["PID"] != pid:
            continue
        api_start = int(row["API Start (ns)"])
        kernel_start = int(row["Kernel Start (ns)"])
        duration = int(row["Kernel Dur (ns)"])
        kernel_end = kernel_start + duration
        if not (
            start <= api_start <= end
            or (kernel_start <= end and kernel_end >= start)
        ):
            continue
        name = row["Kernel Name"]
        selected.append(
            {
                "name": name,
                "kind": _kind(name),
                "api_start_ns": api_start,
                "kernel_start_ns": kernel_start,
                "kernel_duration_ns": duration,
                "kernel_end_ns": kernel_end,
                "device_id": int(row["DevId"]),
            }
        )
    return sorted(selected, key=lambda row: row["kernel_start_ns"])


def _select_api_names(
    rows: list[dict[str, str]], pid: str, start: int, end: int
) -> list[str]:
    return [
        row["Name"]
        for row in rows
        if row["Pid"] == pid and start <= int(row["Start (ns)"]) <= end
    ]


def _reduce_window(
    *,
    bucket: str,
    label: str,
    window: dict[str, str],
    api_rows: list[dict[str, str]],
    kernel_rows: list[dict[str, str]],
) -> tuple[dict[str, Any], list[str]]:
    errors = []
    start = int(window["Start (ns)"])
    end = int(window["End (ns)"])
    pid = window["PID"]
    kernels = _select_kernels(kernel_rows, pid, start, end)
    api_names = _select_api_names(api_rows, pid, start, end)
    kinds = tuple(kernel["kind"] for kernel in kernels)
    expected_full = ("pre_flag_fill", "pre_barrier", *EXPECTED_SEQUENCE, "post_rank_max")
    if kinds != expected_full:
        errors.append(
            f"{bucket}/{label}/pid{pid}: unexpected kernel sequence {kinds}"
        )
    region = [
        kernel
        for kernel in kernels
        if kernel["kind"] in set(EXPECTED_SEQUENCE)
    ]
    region_kinds = tuple(kernel["kind"] for kernel in region)
    if region_kinds != EXPECTED_SEQUENCE:
        errors.append(
            f"{bucket}/{label}/pid{pid}: unexpected region sequence {region_kinds}"
        )
    scale_names = [kernel["name"] for kernel in region if _is_scale_path(kernel["name"])]
    if scale_names:
        errors.append(f"{bucket}/{label}/pid{pid}: timed scale-path kernel observed")
    allocations = [
        name for name in api_names if name.startswith(("cudaMalloc", "cudaFree"))
    ]
    if allocations:
        errors.append(
            f"{bucket}/{label}/pid{pid}: timed allocation API observed {allocations}"
        )
    sm_reconfiguration = [
        name
        for name in api_names
        if name.startswith(SM_RECONFIGURATION_PREFIXES)
    ]
    if sm_reconfiguration:
        errors.append(
            f"{bucket}/{label}/pid{pid}: timed SM reconfiguration observed"
        )
    tensor_maps = api_names.count("cuTensorMapEncodeTiled")
    if tensor_maps != 10:
        errors.append(
            f"{bucket}/{label}/pid{pid}: expected 10 tensor-map encodes, got {tensor_maps}"
        )
    if len(region) != len(EXPECTED_SEQUENCE):
        return (
            {
                "bucket": bucket,
                "label": label,
                "pid": pid,
                "host_range_duration_ns": end - start,
                "kernel_sequence": list(kinds),
            },
            errors,
        )

    dispatch = region[:2]
    w13 = region[2]
    silu = region[3]
    w2 = region[4]
    combine = region[5:]
    adjacent_gaps = [
        right["kernel_start_ns"] - left["kernel_end_ns"]
        for left, right in zip(region, region[1:])
    ]
    if any(gap < -1000 for gap in adjacent_gaps):
        errors.append(
            f"{bucket}/{label}/pid{pid}: material eager-kernel overlap observed"
        )
    return (
        {
            "bucket": bucket,
            "label": label,
            "pid": pid,
            "device_id": w13["device_id"],
            "host_range_duration_ns": end - start,
            "region_span_ns": combine[-1]["kernel_end_ns"]
            - dispatch[0]["kernel_start_ns"],
            "dispatch_duration_sum_ns": sum(
                kernel["kernel_duration_ns"] for kernel in dispatch
            ),
            "dispatch_to_w13_gap_ns": w13["kernel_start_ns"]
            - dispatch[-1]["kernel_end_ns"],
            "w13_duration_ns": w13["kernel_duration_ns"],
            "w13_to_silu_gap_ns": silu["kernel_start_ns"] - w13["kernel_end_ns"],
            "silu_duration_ns": silu["kernel_duration_ns"],
            "silu_to_w2_gap_ns": w2["kernel_start_ns"] - silu["kernel_end_ns"],
            "w2_duration_ns": w2["kernel_duration_ns"],
            "w2_to_combine_gap_ns": combine[0]["kernel_start_ns"]
            - w2["kernel_end_ns"],
            "combine_duration_sum_ns": sum(
                kernel["kernel_duration_ns"] for kernel in combine
            ),
            "adjacent_region_gaps_ns": adjacent_gaps,
            "material_overlap": any(gap < -1000 for gap in adjacent_gaps),
            "tensor_map_encode_count": tensor_maps,
            "allocation_api_count": len(allocations),
            "sm_reconfiguration_api_count": len(sm_reconfiguration),
            "scale_path_kernel_names": scale_names,
            "kernel_sequence": list(region_kinds),
            "w13_symbol": w13["name"],
            "w2_symbol": w2["name"],
            "region_kernels": region,
        },
        errors,
    )


def _span(rows: list[dict[str, Any]], key: str) -> str:
    values = [float(row[key]) / 1000.0 for row in rows]
    return f"{min(values):.3f}--{max(values):.3f}"


def _write_markdown(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# Goal 18 EP4 full-region Nsys reduction",
        "",
        "These single eager EP4 traces are structural diagnostics, not latency "
        "or EP8 promotion evidence. The host NVTX range includes the pre-event "
        "rank barrier and post-event rank-max reduction; the device-region span "
        "below starts at the first DeepEP dispatch kernel and ends at the last "
        "DeepEP combine kernel.",
        "",
        "| Bucket | Arm | Host NVTX us, rank range | Device region us, rank range | "
        "Dispatch-to-W13 gap us | W13 us | W2 us | W2-to-combine gap us |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for bucket in BUCKETS:
        for label in LABELS:
            rows = [
                row
                for row in summary["rows"]
                if row["bucket"] == bucket and row["label"] == label
            ]
            lines.append(
                "| {bucket} | {label} | {host} | {region} | {dispatch_gap} | "
                "{w13} | {w2} | {combine_gap} |".format(
                    bucket=bucket.upper(),
                    label=label,
                    host=_span(rows, "host_range_duration_ns"),
                    region=_span(rows, "region_span_ns"),
                    dispatch_gap=_span(rows, "dispatch_to_w13_gap_ns"),
                    w13=_span(rows, "w13_duration_ns"),
                    w2=_span(rows, "w2_duration_ns"),
                    combine_gap=_span(rows, "w2_to_combine_gap_ns"),
                )
            )
    lines.extend(
        [
            "",
            "All 16 rank-windows contain the exact sequence:",
            "",
            "`DeepEP dispatch x2 -> W13 -> SwiGLU+quant -> W2 -> DeepEP combine x2`",
            "",
            "Each window performs ten tensor-map encodes for W13 plus W2 and has "
            "zero timed scale-path kernels, CUDA allocation/free calls, SM "
            "reconfiguration calls, or material adjacent-kernel overlap.",
            "",
            f"Strict errors: {len(summary['errors'])}",
        ]
    )
    if summary["errors"]:
        lines.extend(["", *[f"- {error}" for error in summary["errors"]]])
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign")
    args = parser.parse_args()
    campaign = Path(args.campaign).expanduser().resolve()
    analysis = campaign / "profiles/analysis"
    rows = []
    errors = []
    trace_files = {}

    for bucket in BUCKETS:
        paths = {
            "nvtx": analysis / f"direct_{bucket}_nvtx_pushpop_trace.csv",
            "api": analysis / f"direct_{bucket}_cuda_api_trace.csv",
            "kernel": analysis / f"direct_{bucket}_cuda_kern_exec_trace.csv",
        }
        for name, path in paths.items():
            if not path.is_file():
                errors.append(f"{bucket}: missing {name} trace {path}")
        if any(not path.is_file() for path in paths.values()):
            continue
        trace_files[bucket] = {
            name: {"path": str(path), "sha256": _sha256(path)}
            for name, path in paths.items()
        }
        nvtx_rows = _read_csv(paths["nvtx"], "Start (ns)")
        api_rows = _read_csv(paths["api"], "Start (ns)")
        kernel_rows = _read_csv(paths["kernel"], "API Start (ns)")
        for label in LABELS:
            expected = f"serving_native/timed/{label}"
            windows = [
                row for row in nvtx_rows if row["Name"].lstrip(":") == expected
            ]
            if len(windows) != 4:
                errors.append(
                    f"{bucket}/{label}: expected four rank windows, got {len(windows)}"
                )
            for window in windows:
                row, row_errors = _reduce_window(
                    bucket=bucket,
                    label=label,
                    window=window,
                    api_rows=api_rows,
                    kernel_rows=kernel_rows,
                )
                rows.append(row)
                errors.extend(row_errors)
            device_ids = {
                row.get("device_id")
                for row in rows
                if row["bucket"] == bucket and row["label"] == label
            }
            if device_ids != {0, 1, 2, 3}:
                errors.append(
                    f"{bucket}/{label}: unexpected device identities {device_ids}"
                )

    w13_symbols = {row.get("w13_symbol") for row in rows if row.get("w13_symbol")}
    w2_symbols = {row.get("w2_symbol") for row in rows if row.get("w2_symbol")}
    if len(w13_symbols) != 1:
        errors.append(f"W13 symbol mismatch across ranks/arms: {len(w13_symbols)}")
    if len(w2_symbols) != 1:
        errors.append(f"W2 symbol mismatch across ranks/arms: {len(w2_symbols)}")
    if len(rows) != 16:
        errors.append(f"expected 16 rank windows, got {len(rows)}")

    summary = {
        "schema_version": 1,
        "scope": "eager_ep4_structural_profile_not_production",
        "rows": rows,
        "trace_files": trace_files,
        "distinct_w13_symbols": sorted(w13_symbols),
        "distinct_w2_symbols": sorted(w2_symbols),
        "errors": errors,
        "passed": not errors,
    }
    json_path = campaign / "profiles/ep4_profile_summary.json"
    markdown_path = campaign / "profiles/ep4_profile_summary.md"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    _write_markdown(summary, markdown_path)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
