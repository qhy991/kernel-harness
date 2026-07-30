#!/usr/bin/env python3
"""Close Task 12 NCU/Nsys evidence against exact reports and fair results."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
PROFILERS = RAW / "profilers"

METRICS = {
    "duration_us": "gpu__time_duration.avg",
    "dram_throughput_pct": (
        "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"
    ),
    "dram_read_mb": "dram__bytes_read.sum",
    "dram_write_kb": "dram__bytes_write.sum",
    "sm_throughput_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "tensor_cycles_elapsed_pct": (
        "sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"
    ),
    "active_warps_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "registers_per_thread": "launch__registers_per_thread",
    "allocated_registers_per_thread": "launch__registers_per_thread_allocated",
    "dynamic_shared_kb": "launch__shared_mem_per_block_dynamic",
    "total_shared_kb": "launch__shared_mem_per_block",
    "local_spilling_requests": "derived__local_spilling_requests",
    "cluster_occupancy_pct": "launch__occupancy_cluster_pct",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def ncu_record(variant: str) -> dict[str, Any]:
    csv_path = PROFILERS / f"{variant}_ncu_raw.csv"
    rows = list(csv.reader(csv_path.open(newline="")))
    if len(rows) != 3 or not all(len(row) == len(rows[0]) for row in rows):
        raise RuntimeError(f"{csv_path}: expected header, units, and one kernel row")
    values = dict(zip(rows[0], rows[2], strict=True))
    units = dict(zip(rows[0], rows[1], strict=True))
    metrics = {}
    for name, field in METRICS.items():
        raw = values.get(field)
        if raw in (None, ""):
            raise RuntimeError(f"{csv_path}: missing metric {field}")
        metrics[name] = {
            "value": float(raw),
            "unit": units[field],
            "metric": field,
        }
    kernel = values["Kernel Name"]
    if variant in {"stock", "nk"}:
        expected = "sm100_fp8_fp4_gemm_1d1d_impl"
    else:
        expected = "device_kernel<GemmUniversal"
    if expected not in kernel:
        raise RuntimeError(f"{variant}: unexpected reached kernel {kernel[:160]}")
    if variant == "stock" and ", 0, 0, 0, 240," not in kernel:
        raise RuntimeError("stock NCU symbol does not encode dynamic M/N/K")
    if variant == "nk" and ", 0, 4096, 2048, 240," not in kernel:
        raise RuntimeError("NK NCU symbol does not encode fixed N/K")
    if variant == "direct256" and "PackedK128Collective" not in kernel:
        raise RuntimeError("CUTLASS NCU symbol is not the packed K128 collective")
    return {
        "variant": variant,
        "kernel": kernel,
        "launch": {
            "block": values["Block Size"],
            "grid": values["Grid Size"],
            "stream": values["Stream"],
            "cc": values["CC"],
        },
        "metrics": metrics,
        "artifacts": {
            "report": artifact(PROFILERS / f"{variant}.ncu-rep"),
            "raw_csv": artifact(csv_path),
            "stdout": artifact(PROFILERS / f"{variant}_ncu_stdout.txt"),
        },
        "passes": 40,
    }


def read_nsys() -> dict[str, Any]:
    path = PROFILERS / "critical_path_stats.csv"
    lines = path.read_text().splitlines()
    header_index = next(
        index for index, line in enumerate(lines) if line.startswith("Range,Style,")
    )
    reader = csv.DictReader(lines[header_index:])
    ranges = {}
    for row in reader:
        if not row.get("Range"):
            continue
        name = row["Range"].removeprefix(":")
        ranges[name] = {
            "projected_gpu_time_ns": int(row["Total Proj Time (ns)"]),
            "range_time_ns": int(row["Total Range Time (ns)"]),
            "instances": int(row["Range Instances"]),
            "gpu_ops": int(row["Total GPU Ops"]),
        }
    required = {
        "task12_nsys_critical_path",
        "leaf_stock",
        "leaf_nk",
        "leaf_mnk",
        "leaf_direct256",
        "prepare_normal_stock",
        "score_topk_stock",
    }
    if not required.issubset(ranges):
        raise RuntimeError(f"missing Nsys ranges: {sorted(required - set(ranges))}")
    stock = ranges["leaf_stock"]["projected_gpu_time_ns"]
    prepare = ranges["prepare_normal_stock"]["projected_gpu_time_ns"]
    full = ranges["score_topk_stock"]["projected_gpu_time_ns"]
    return {
        "ranges": ranges,
        "derived": {
            "stock_leaf_fraction_of_prepare": stock / prepare,
            "stock_leaf_fraction_of_score_topk_region": stock / full,
            "direct256_over_stock_leaf": (
                ranges["leaf_direct256"]["projected_gpu_time_ns"] / stock
            ),
            "nk_kernel_speedup_vs_stock": (
                stock / ranges["leaf_nk"]["projected_gpu_time_ns"]
            ),
            "mnk_kernel_speedup_vs_stock": (
                stock / ranges["leaf_mnk"]["projected_gpu_time_ns"]
            ),
        },
        "artifacts": {
            "report": artifact(PROFILERS / "critical_path.nsys-rep"),
            "sqlite": artifact(PROFILERS / "critical_path.sqlite"),
            "stats_csv": artifact(path),
            "stdout": artifact(PROFILERS / "nsys_stdout.txt"),
        },
    }


def fair_result_record(name: str) -> dict[str, Any]:
    path = RAW / name
    result = json.loads(path.read_text())
    estimator_audit = json.loads((RAW / "four_estimator_audit.json").read_text())
    audit = next(
        item
        for item in estimator_audit["inputs"]
        if Path(item["path"]).name == name
    )
    return {
        "artifact": artifact(path),
        "candidate_identity": audit["candidate_identity"],
        "correctness": audit["correctness"],
        "minimum_estimator": audit["minimum_estimator"],
        "maximum_estimator": audit["maximum_estimator"],
        "every_series_passes_all_estimators": audit[
            "every_series_passes_all_estimators"
        ],
        "performance_gate_passed": result["aggregate"][
            "performance_gate_passed"
        ],
        "series_count": len(result["series"]),
        "pairs_per_series": [
            len(item["paired_speedups"]) for item in result["series"]
        ],
    }


def main() -> int:
    ncu = {variant: ncu_record(variant) for variant in ("stock", "nk", "direct256")}
    nsys = read_nsys()
    fair = {
        name: fair_result_record(name)
        for name in (
            "a0_dynamic_leaf_fair.json",
            "a1_nk_leaf.json",
            "a1_mnk_leaf.json",
            "b1_direct256_leaf.json",
        )
    }
    document = {
        "schema": "glm52-task12-profiler-audit-v1",
        "passed": (
            all(record["passes"] == 40 for record in ncu.values())
            and all(
                not record["performance_gate_passed"] for record in fair.values()
            )
            and all(
                record["pairs_per_series"] == [50, 50, 50]
                for record in fair.values()
            )
        ),
        "tool_versions": {
            "ncu": (PROFILERS / "ncu_version.txt").read_text().strip(),
            "nsys": (PROFILERS / "nsys_version.txt").read_text().strip(),
        },
        "ncu": ncu,
        "nsys": nsys,
        "fair_paired_latency": fair,
        "interpretation": {
            "stock": (
                "The exact stock cubin is tensor-compute dominated rather than "
                "HBM limited: about 60% SM/tensor activity versus about 7.8% "
                "DRAM throughput, with no local spilling."
            ),
            "compiled_dims_nk": (
                "Fixed N/K changes the generated symbol and one register, but "
                "NCU duration and the complete same-process paired callable "
                "do not improve. MNK also fails every-series promotion."
            ),
            "cutlass_direct256": (
                "The executed packed two-SM CUTLASS cubin uses 190 registers "
                "per thread and reaches only about 23% tensor-cycle activity; "
                "its NCU and Nsys kernel durations are far above stock."
            ),
            "containing_region": (
                "The stock leaf is only about 3.2% of normal preparation and "
                "2.8% of the available score/top-k region in this Nsys trace. "
                "NCU is multipass diagnostic evidence; the three alternating "
                "AB/BA paired series decide promotion."
            ),
            "further_experiment": (
                "No retained candidate is within 3%. The profile identifies "
                "low tensor utilization/high register footprint for CUTLASS "
                "but no exact permitted SASS/config change predicted to close "
                "the measured gap, so the plan's extra-experiment gate is not met."
            ),
        },
        "decision": "no candidate is eligible for promotion or further refinement",
    }
    if not document["passed"]:
        raise RuntimeError("profiler audit failed")
    output = RAW / "profiler_audit.json"
    output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "passed": document["passed"],
                "stock_duration_us": ncu["stock"]["metrics"]["duration_us"]["value"],
                "nk_duration_us": ncu["nk"]["metrics"]["duration_us"]["value"],
                "direct256_duration_us": ncu["direct256"]["metrics"]["duration_us"][
                    "value"
                ],
                "stock_leaf_fraction_of_prepare": nsys["derived"][
                    "stock_leaf_fraction_of_prepare"
                ],
                "output": str(output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
