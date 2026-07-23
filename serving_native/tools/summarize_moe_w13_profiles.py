#!/usr/bin/env python3
"""Strictly correlate goal-18 Nsight Systems timed windows and kernel launches."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable


ARMS = ("direct", "direct_default", "reuse", "registry", "compute_direct")
BUCKETS = ("m16", "m32")
W13_SYMBOL_MARKERS = (
    "sm100_fp8_fp4_gemm_1d1d_impl",
    "ELj4096ELj6144E",
    "GemmTypeE2",
)
SCALE_PATH_MARKERS = (
    "transform_sf",
    "ue8m0",
    "cast_to_fp8",
    "per_token_cast",
    "scale_pack",
    "pack_scale",
)
SM_RECONFIGURATION_API_PREFIXES = (
    "cuFuncSet",
    "cudaFuncSet",
    "cuCtxSetLimit",
    "cudaDeviceSetLimit",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _find_header(fieldnames: Iterable[str], *needles: str) -> str | None:
    for field in fieldnames:
        normalized = re.sub(r"[^a-z0-9]+", " ", field.lower()).strip()
        if all(needle in normalized for needle in needles):
            return field
    return None


def _number(value: Any) -> float | None:
    raw = str(value if value is not None else "").replace(",", "").strip()
    if not raw:
        return None
    try:
        result = float(raw)
    except ValueError:
        return None
    return result if math.isfinite(result) else None


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", errors="replace") as source:
        lines = source.readlines()
        header = next(
            (
                index
                for index, line in enumerate(lines)
                if "," in line and ("Start" in line or "Time" in line)
            ),
            None,
        )
        if header is None:
            raise RuntimeError(f"{path}: CSV header not found")
        reader = csv.DictReader(lines[header:])
        return list(reader.fieldnames or []), list(reader)


def _normalized_range_name(value: Any) -> str:
    return str(value).lstrip(":")


def _require_columns(
    fields: list[str], where: str, columns: dict[str, tuple[str, ...]]
) -> dict[str, str]:
    resolved = {
        name: _find_header(fields, *needles) for name, needles in columns.items()
    }
    missing = [name for name, field in resolved.items() if field is None]
    if missing:
        raise RuntimeError(f"{where}: cannot identify columns {missing}: {fields}")
    return {name: str(field) for name, field in resolved.items()}


def _is_w13(name: str) -> bool:
    return all(marker in name for marker in W13_SYMBOL_MARKERS)


def _is_scale_path(name: str) -> bool:
    lowered = name.lower()
    return any(marker in lowered for marker in SCALE_PATH_MARKERS)


def _select_window(
    nvtx_rows: list[dict[str, str]],
    columns: dict[str, str],
    label: str,
) -> tuple[float, float, str]:
    expected = f"serving_native/timed/{label}"
    matches = []
    for row in nvtx_rows:
        if _normalized_range_name(row.get(columns["name"])) != expected:
            continue
        start = _number(row.get(columns["start"]))
        end = _number(row.get(columns["end"]))
        pid = str(row.get(columns["pid"], "")).strip()
        if start is not None and end is not None and pid:
            matches.append((start, end, pid))
    if len(matches) != 1:
        raise RuntimeError(
            f"expected exactly one {expected} NVTX range, found {len(matches)}"
        )
    return matches[0]


def _reduce_window(
    *,
    label: str,
    window: tuple[float, float, str],
    api_rows: list[dict[str, str]],
    api_columns: dict[str, str],
    kernel_rows: list[dict[str, str]],
    kernel_columns: dict[str, str],
) -> dict[str, Any]:
    start, end, pid = window
    selected_apis = []
    for row in api_rows:
        event_start = _number(row.get(api_columns["start"]))
        if (
            str(row.get(api_columns["pid"], "")).strip() == pid
            and event_start is not None
            and start <= event_start <= end
        ):
            selected_apis.append(row)

    selected_kernels = []
    for row in kernel_rows:
        launch_start = _number(row.get(kernel_columns["api_start"]))
        kernel_start = _number(row.get(kernel_columns["kernel_start"]))
        kernel_duration = _number(row.get(kernel_columns["kernel_duration"])) or 0.0
        kernel_end = (
            kernel_start + kernel_duration if kernel_start is not None else None
        )
        overlaps = (
            launch_start is not None and start <= launch_start <= end
        ) or (
            kernel_start is not None
            and kernel_end is not None
            and kernel_start <= end
            and kernel_end >= start
        )
        if str(row.get(kernel_columns["pid"], "")).strip() == pid and overlaps:
            selected_kernels.append(row)
    selected_kernels.sort(
        key=lambda row: _number(row.get(kernel_columns["kernel_start"]))
        or float("inf")
    )

    allocations: dict[str, int] = {}
    api_counts: dict[str, int] = {}
    api_duration_by_name: dict[str, float] = {}
    sm_reconfiguration_counts: dict[str, int] = {}
    api_duration_sum = 0.0
    for row in selected_apis:
        function = str(row.get(api_columns["name"], ""))
        duration = _number(row.get(api_columns["duration"])) or 0.0
        api_duration_sum += duration
        api_counts[function] = api_counts.get(function, 0) + 1
        api_duration_by_name[function] = (
            api_duration_by_name.get(function, 0.0) + duration
        )
        if function.startswith(("cudaMalloc", "cudaFree")):
            allocations[function] = allocations.get(function, 0) + 1
        if function.startswith(SM_RECONFIGURATION_API_PREFIXES):
            sm_reconfiguration_counts[function] = (
                sm_reconfiguration_counts.get(function, 0) + 1
            )

    launches = []
    for row in selected_kernels:
        name = str(row.get(kernel_columns["name"], ""))
        kernel_start = _number(row.get(kernel_columns["kernel_start"]))
        kernel_duration = _number(row.get(kernel_columns["kernel_duration"])) or 0.0
        launches.append(
            {
                "name": name,
                "is_w13": _is_w13(name),
                "is_scale_path": _is_scale_path(name),
                "api_function": str(row.get(kernel_columns["api_function"], "")),
                "api_start_ns": _number(row.get(kernel_columns["api_start"])),
                "api_duration_ns": _number(row.get(kernel_columns["api_duration"])),
                "queue_start_ns": _number(row.get(kernel_columns["queue_start"])),
                "queue_duration_ns": _number(row.get(kernel_columns["queue_duration"])),
                "kernel_start_ns": kernel_start,
                "kernel_duration_ns": kernel_duration,
                "kernel_end_ns": (
                    kernel_start + kernel_duration
                    if kernel_start is not None
                    else None
                ),
            }
        )
    w13 = [launch for launch in launches if launch["is_w13"]]
    if len(w13) != 1:
        raise RuntimeError(
            f"{label}: expected one exact fused W13 launch, found {len(w13)}"
        )
    w13_index = launches.index(w13[0])
    first_start = launches[0]["kernel_start_ns"] if launches else None
    last_end = launches[-1]["kernel_end_ns"] if launches else None
    return {
        "label": label,
        "pid": pid,
        "range_start_ns": start,
        "range_end_ns": end,
        "host_range_duration_ns": end - start,
        "cuda_api_call_count": len(selected_apis),
        "cuda_api_duration_sum_ns": api_duration_sum,
        "cuda_api_counts": dict(sorted(api_counts.items())),
        "cuda_api_duration_by_name_ns": dict(sorted(api_duration_by_name.items())),
        "tensor_map_encode_count": api_counts.get("cuTensorMapEncodeTiled", 0),
        "allocation_api_counts": dict(sorted(allocations.items())),
        "sm_reconfiguration_api_counts": dict(
            sorted(sm_reconfiguration_counts.items())
        ),
        "kernel_count": len(launches),
        "kernel_execution_duration_sum_ns": sum(
            launch["kernel_duration_ns"] for launch in launches
        ),
        "first_kernel_delay_from_range_ns": (
            first_start - start if first_start is not None else None
        ),
        "last_kernel_tail_to_range_end_ns": (
            end - last_end if last_end is not None else None
        ),
        "ordered_kernel_names": [launch["name"] for launch in launches],
        "kernel_launches": launches,
        "w13_kernel": w13[0],
        "pre_w13_kernel_names": [
            launch["name"] for launch in launches[:w13_index]
        ],
        "pre_w13_scale_path_names": [
            launch["name"]
            for launch in launches[:w13_index]
            if launch["is_scale_path"]
        ],
    }


def _reduce_report(analysis: Path, arm: str, bucket: str) -> dict[str, Any]:
    base = f"{arm}_{bucket}"
    paths = {
        "nvtx": analysis / f"{base}_nvtx_pushpop_trace.csv",
        "api": analysis / f"{base}_cuda_api_trace.csv",
        "kernel": analysis / f"{base}_cuda_kern_exec_trace.csv",
    }
    for kind, path in paths.items():
        if not path.is_file():
            raise RuntimeError(f"{base}: missing {kind} trace: {path}")

    nvtx_fields, nvtx_rows = _read_csv(paths["nvtx"])
    api_fields, api_rows = _read_csv(paths["api"])
    kernel_fields, kernel_rows = _read_csv(paths["kernel"])
    nvtx_columns = _require_columns(
        nvtx_fields,
        f"{base} NVTX",
        {
            "start": ("start",),
            "end": ("end",),
            "name": ("name",),
            "pid": ("pid",),
        },
    )
    api_columns = _require_columns(
        api_fields,
        f"{base} CUDA API",
        {
            "start": ("start",),
            "duration": ("duration",),
            "name": ("name",),
            "pid": ("pid",),
        },
    )
    kernel_columns = _require_columns(
        kernel_fields,
        f"{base} kernel",
        {
            "api_start": ("api", "start"),
            "api_duration": ("api", "dur"),
            "queue_start": ("queue", "start"),
            "queue_duration": ("queue", "dur"),
            "kernel_start": ("kernel", "start"),
            "kernel_duration": ("kernel", "dur"),
            "pid": ("pid",),
            "api_function": ("api", "function"),
            "name": ("kernel", "name"),
        },
    )
    windows = {
        label: _reduce_window(
            label=label,
            window=_select_window(nvtx_rows, nvtx_columns, label),
            api_rows=api_rows,
            api_columns=api_columns,
            kernel_rows=kernel_rows,
            kernel_columns=kernel_columns,
        )
        for label in ("reference", "candidate")
    }
    reference = windows["reference"]
    candidate = windows["candidate"]
    ref_w13 = reference["w13_kernel"]
    cand_w13 = candidate["w13_kernel"]
    return {
        "arm": arm,
        "bucket": bucket,
        "trace_files": {
            kind: {"path": str(path), "sha256": _sha256(path)}
            for kind, path in paths.items()
        },
        "windows": windows,
        "comparison": {
            "single_profile_host_range_speedup": (
                reference["host_range_duration_ns"]
                / candidate["host_range_duration_ns"]
            ),
            "single_profile_w13_duration_ratio": (
                ref_w13["kernel_duration_ns"] / cand_w13["kernel_duration_ns"]
            ),
            "same_exact_w13_symbol": ref_w13["name"] == cand_w13["name"],
            "no_timed_cuda_allocation_api": not (
                reference["allocation_api_counts"]
                or candidate["allocation_api_counts"]
            ),
            "no_timed_sm_reconfiguration_api": not (
                reference["sm_reconfiguration_api_counts"]
                or candidate["sm_reconfiguration_api_counts"]
            ),
            "no_pre_w13_scale_path_kernel": not (
                reference["pre_w13_scale_path_names"]
                or candidate["pre_w13_scale_path_names"]
            ),
        },
    }


def _microseconds(value: float | None) -> str:
    return "—" if value is None else f"{value / 1000.0:.3f}"


def _write_markdown(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# Goal 18 Nsight Systems correlation",
        "",
        "Every row is one profiler sample and is diagnostic, not a latency gate. "
        "Runner paired campaigns remain the timing authority.",
        "",
        "| Arm | Bucket | Window | Host range us | W13 us | Host-to-first-kernel us | "
        "Last-kernel-to-host-end us | Kernels | Tensor-map encodes | Timed alloc APIs |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for report in summary["reports"]:
        for label in ("reference", "candidate"):
            window = report["windows"][label]
            lines.append(
                "| {arm} | {bucket} | {label} | {host} | {w13} | {first} | "
                "{tail} | {kernels} | {tensor_maps} | {allocs} |".format(
                    arm=report["arm"],
                    bucket=report["bucket"],
                    label=label,
                    host=_microseconds(window["host_range_duration_ns"]),
                    w13=_microseconds(window["w13_kernel"]["kernel_duration_ns"]),
                    first=_microseconds(window["first_kernel_delay_from_range_ns"]),
                    tail=_microseconds(window["last_kernel_tail_to_range_end_ns"]),
                    kernels=window["kernel_count"],
                    tensor_maps=window["tensor_map_encode_count"],
                    allocs=sum(window["allocation_api_counts"].values()),
                )
            )
    lines.extend(
        [
            "",
            f"Strict errors: {len(summary['errors'])}",
            "",
            "The reducer requires one exact K6144/N4096 fused-W13 launch in each "
            "timed window, identical reference/candidate W13 symbols, no timed "
            "CUDA malloc/free or SM-reconfiguration API, and no scale-path kernel "
            "before W13.",
        ]
    )
    if summary["errors"]:
        lines.extend(["", *[f"- {error}" for error in summary["errors"]]])
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired_nsys_dir")
    parser.add_argument("output_dir")
    args = parser.parse_args()
    paired = Path(args.paired_nsys_dir).expanduser().resolve()
    output = Path(args.output_dir).expanduser().resolve()
    analysis = paired / "analysis"
    reports = []
    errors = []
    for bucket in BUCKETS:
        for arm in ARMS:
            try:
                report = _reduce_report(analysis, arm, bucket)
                checks = report["comparison"]
                if checks["same_exact_w13_symbol"] is not True:
                    errors.append(f"{arm}/{bucket}: W13 symbol changed")
                if checks["no_timed_cuda_allocation_api"] is not True:
                    errors.append(f"{arm}/{bucket}: timed CUDA allocation API observed")
                if checks["no_timed_sm_reconfiguration_api"] is not True:
                    errors.append(
                        f"{arm}/{bucket}: timed SM reconfiguration API observed"
                    )
                if checks["no_pre_w13_scale_path_kernel"] is not True:
                    errors.append(f"{arm}/{bucket}: scale-path kernel precedes W13")
                reports.append(report)
            except Exception as exc:
                errors.append(f"{arm}/{bucket}: {exc}")
    summary = {
        "schema_version": 1,
        "scope": "single_gpu_nsys_diagnostic_not_latency_authority",
        "paired_profile_dir": str(paired),
        "expected_report_count": len(ARMS) * len(BUCKETS),
        "reports": reports,
        "errors": errors,
        "passed": len(reports) == len(ARMS) * len(BUCKETS) and not errors,
    }
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "nsys_correlation.json"
    markdown_path = output / "nsys_correlation.md"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    _write_markdown(summary, markdown_path)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
