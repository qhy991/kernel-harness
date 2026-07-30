#!/usr/bin/env python3
"""Audit Task 11's reached cuBLASLt cubin, resources, and stream placement."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

EXPECTED_BOUNDARIES = (
    "projection",
    "projection_split",
    "k_store_gates",
    "prepare",
    "score_topk",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact(path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    return {
        "path": str(resolved),
        "sha256": sha256(resolved),
        "size_bytes": resolved.stat().st_size,
    }


def integer(row: dict[str, str], key: str) -> int:
    value = row[key]
    if not value:
        return 0
    return int(float(value))


def floating(row: dict[str, str], key: str) -> float:
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"{key} is not finite")
    return value


def resource_rows(path: Path) -> list[dict[str, Any]]:
    rows = [row for row in csv.DictReader(path.open()) if row.get("Kernel Name")]
    result = []
    for row in rows:
        result.append(
            {
                "kernel": row["Kernel Name"],
                "stream": integer(row, "Stream"),
                "block": row["Block Size"],
                "grid": row["Grid Size"],
                "cluster": [
                    integer(row, "launch__cluster_dim_x"),
                    integer(row, "launch__cluster_dim_y"),
                    integer(row, "launch__cluster_dim_z"),
                ],
                "cluster_size": integer(row, "launch__cluster_size"),
                "uses_blocks_as_clusters": bool(
                    integer(row, "launch__uses_blocks_as_clusters")
                ),
                "registers_per_thread": integer(row, "launch__registers_per_thread"),
                "allocated_registers_per_thread": integer(
                    row, "launch__registers_per_thread_allocated"
                ),
                "shared_memory_kbytes": floating(row, "launch__shared_mem_per_block"),
                "dynamic_shared_memory_kbytes": floating(
                    row, "launch__shared_mem_per_block_dynamic"
                ),
                "static_shared_memory_bytes": integer(
                    row, "launch__shared_mem_per_block_static"
                ),
                "stack_size_bytes": integer(row, "launch__stack_size"),
                "barriers": integer(row, "launch__barrier_count"),
                "spill_instructions": integer(
                    row, "sass__inst_executed_register_spilling"
                ),
                "spill_local_read_bytes": integer(
                    row,
                    "sass__inst_executed_register_spilling_mem_local_op_read",
                ),
                "spill_local_write_bytes": integer(
                    row,
                    "sass__inst_executed_register_spilling_mem_local_op_write",
                ),
                "local_l2_sectors": integer(row, "memory_l2_theoretical_sectors_local"),
                "ncu_replay_duration_us": floating(row, "gpu__time_duration.sum"),
            }
        )
    return result


def sass_summary(path: Path) -> dict[str, Any]:
    text = path.read_text(errors="replace")
    instructions = re.findall(r'"[^"]*","\s*([^"]+)"', text)

    def count(pattern: str) -> int:
        regex = re.compile(pattern)
        return sum(bool(regex.search(instruction)) for instruction in instructions)

    return {
        "instruction_rows": len(instructions),
        "utchmma": count(r"\bUTCHMMA\b"),
        "utcqmma_2cta": count(r"\bUTCQMMA\.2CTA\b"),
        "utma_load": count(r"\bUTMALDG"),
        "utma_store": count(r"\bUTMASTG"),
        "tmem_operand_rows": count(r"\btmem\["),
        "local_load_store_rows": count(r"\b(?:LDL|STL)\b"),
        "mma_cta_group_disposition": (
            "NCU's imported cuBLASLt SASS renders BF16 MMA as UTCHMMA "
            "without a 1CTA/2CTA suffix; no CTA-group inference is made"
        ),
    }


def ptx_summary(path: Path) -> dict[str, Any]:
    text = path.read_text(errors="replace")
    return {
        "available": "PTX source is not available" not in text,
        "diagnostic": text.strip(),
        "disposition": (
            "closed-source cuBLASLt PTX is unavailable; compiler intent "
            "cannot be inspected, so promotion decisions use executed SASS "
            "and measured containing-region latency only"
        ),
    }


def nsys_ranges(nvtx_csv: Path, gpu_csv: Path) -> dict[str, Any]:
    ranges = list(csv.DictReader(nvtx_csv.open()))
    gpu = list(csv.DictReader(gpu_csv.open()))
    rendered: dict[str, Any] = {}
    for row in ranges:
        raw_name = row["Name"]
        if not raw_name.startswith(":task11/"):
            continue
        name = raw_name.removeprefix(":")
        start = int(row["Projected Start (ns)"])
        end = start + int(row["Projected Duration (ns)"])
        operations = []
        for operation in gpu:
            op_start = int(operation["Start (ns)"])
            op_end = op_start + int(operation["Duration (ns)"])
            if op_end < start or op_start > end:
                continue
            operations.append(
                {
                    "name": operation["Name"],
                    "stream": int(operation["Strm"]),
                    "start_ns": op_start,
                    "duration_ns": int(operation["Duration (ns)"]),
                    "grid": [
                        int(operation["GrdX"]),
                        int(operation["GrdY"]),
                        int(operation["GrdZ"]),
                    ],
                    "block": [
                        int(operation["BlkX"]),
                        int(operation["BlkY"]),
                        int(operation["BlkZ"]),
                    ],
                    "registers_per_thread": int(operation["Reg/Trd"]),
                }
            )
        rendered[name] = {
            "projected_start_ns": start,
            "projected_duration_ns": end - start,
            "reported_gpu_ops": int(row["NumGPUOps"]),
            "matched_gpu_ops": len(operations),
            "streams": sorted({item["stream"] for item in operations}),
            "operations": operations,
        }
    return rendered


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a0-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    a0 = args.a0_dir.resolve(strict=True)

    profiler_manifest_path = a0 / "task11_stock_regions.manifest.json"
    profiler_manifest = json.loads(profiler_manifest_path.read_text())
    range_rows = nsys_ranges(
        a0 / "task11_stock_regions_stats_nvtx_gpu_proj_trace.csv",
        a0 / "task11_stock_regions_stats_cuda_gpu_trace.csv",
    )
    buckets: dict[str, Any] = {}
    gates: list[bool] = []
    for m in (16, 32):
        raw_path = a0 / f"m{m}.stock_leaf.raw.csv"
        sass_path = a0 / f"m{m}.stock_leaf.sass.csv"
        ptx_path = a0 / f"m{m}.stock_leaf.ptx.csv"
        report_path = a0 / f"m{m}.stock_leaf.ncu-rep"
        resources = resource_rows(raw_path)
        sass = sass_summary(sass_path)
        ptx = ptx_summary(ptx_path)
        gemm = resources[0] if resources else {}
        reduction = resources[1] if len(resources) > 1 else {}
        bucket_pass = bool(
            len(resources) == 2
            and "nvjet_sm100" in gemm.get("kernel", "")
            and "splitKreduce_kernel" in reduction.get("kernel", "")
            and gemm.get("cluster") == [4, 1, 1]
            and sass["utchmma"] > 0
            and sass["utma_load"] > 0
            and sass["tmem_operand_rows"] > 0
            and all(
                row["spill_instructions"] == 0
                and row["spill_local_read_bytes"] == 0
                and row["spill_local_write_bytes"] == 0
                and row["local_l2_sectors"] == 0
                for row in resources
            )
        )
        gates.append(bucket_pass)
        buckets[f"m{m}"] = {
            "status": "PASS" if bucket_pass else "FAIL",
            "launch_count": len(resources),
            "resources": resources,
            "sass": sass,
            "ptx": ptx,
            "artifacts": {
                "ncu_report": artifact(report_path),
                "raw_resources": artifact(raw_path),
                "sass": artifact(sass_path),
                "ptx_diagnostic": artifact(ptx_path),
                "launch_manifest": artifact(a0 / f"m{m}.stock_leaf.launch.json"),
            },
        }

    manifest_rows = profiler_manifest["rows"]
    eager_manifest = [row for row in manifest_rows if row["mode"] == "eager"]
    graph_manifest = [row for row in manifest_rows if row["mode"] == "cuda_graph"]
    expected_eager_names = {
        f"task11/M{m}/eager/{boundary}"
        for m in (16, 32)
        for boundary in EXPECTED_BOUNDARIES
    }
    eager_ranges_complete = expected_eager_names == set(range_rows)
    eager_dual_stream_manifest = all(
        row["dual_stream_enabled"] == (row["boundary"] in {"prepare", "score_topk"})
        and row["primary_stream"] != row["alternate_stream"]
        for row in eager_manifest
    )
    eager_dual_stream_nsys = all(
        len(range_rows[f"task11/M{row['m']}/eager/{row['boundary']}"]["streams"])
        >= (2 if row["dual_stream_enabled"] else 1)
        for row in eager_manifest
    )
    graph_single_stream = all(
        row["dual_stream_enabled"] is False
        and row["graph"]["node_count"]
        == {
            "projection": 2,
            "projection_split": 2,
            "k_store_gates": 4,
            "prepare": 5,
            "score_topk": 7,
        }[row["boundary"]]
        for row in graph_manifest
    )
    stream_pass = bool(
        len(eager_manifest) == 10
        and len(graph_manifest) == 10
        and eager_ranges_complete
        and eager_dual_stream_manifest
        and eager_dual_stream_nsys
        and graph_single_stream
    )
    gates.append(stream_pass)
    report = {
        "schema": "glm52-task11-stock-binary-audit-v1",
        "status": "PASS" if all(gates) else "FAIL",
        "buckets": buckets,
        "stream_placement": {
            "status": "PASS" if stream_pass else "FAIL",
            "eager_ranges_complete": eager_ranges_complete,
            "eager_dual_stream_manifest": eager_dual_stream_manifest,
            "eager_dual_stream_observed_in_nsys": eager_dual_stream_nsys,
            "graph_single_stream": graph_single_stream,
            "ranges": range_rows,
            "manifest": artifact(profiler_manifest_path),
            "nsys_report": artifact(a0 / "task11_stock_regions.nsys-rep"),
            "nsys_sqlite": artifact(a0 / "task11_stock_regions.sqlite"),
        },
        "interpretation": {
            "ptx": "compiler intent unavailable for closed-source cuBLASLt",
            "sass": "executed truth captured from each exact NCU report",
            "timing": (
                "NCU replay durations are profiler diagnostics, not fair "
                "latency; the paired identity files retain fair raw samples"
            ),
            "stock_topology": (
                "direct NCU launch attributes show a 4x1x1 cluster for the "
                "GEMM; this is not inferred from the tactic name"
            ),
        },
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "status": report["status"],
                "buckets": {name: row["status"] for name, row in buckets.items()},
                "stream_placement": report["stream_placement"]["status"],
            },
            sort_keys=True,
        )
    )
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
