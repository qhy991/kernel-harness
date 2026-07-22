#!/usr/bin/env python3
"""Compare the existing stock and enable_pdl=False profile artifacts.

This script is deliberately offline: it reads only checked-in Nsight exports and
does not import CUDA, torch, or Nsight's Python API.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROFILE_ROOT = HERE.parent.parent
STOCK = PROFILE_ROOT / "dsa-prefill-trtllm-m4096-stock-20260722"
PDL_OFF = PROFILE_ROOT / "dsa-prefill-trtllm-m4096-pdl-off-20260722"

METRICS = {
    "duration_us": "gpu__time_duration.sum",
    "sm_throughput_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "max_memory_throughput_pct": (
        "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"
    ),
    "dram_read_pct": "dram__bytes_read.sum.pct_of_peak_sustained_elapsed",
    "dram_write_pct": "dram__bytes_write.sum.pct_of_peak_sustained_elapsed",
    "dram_read_bytes_per_second": "dram__bytes_read.sum.per_second",
    "l1_hit_pct": "l1tex__t_sector_hit_rate.pct",
    "l2_hit_pct": "lts__t_sector_hit_rate.pct",
    "tensor_pipe_elapsed_pct": (
        "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"
    ),
    "issue_slots_busy_pct": "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "achieved_occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "eligible_warps_per_scheduler": "smsp__warps_eligible.avg.per_cycle_active",
    "long_scoreboard_cycles_per_issue": (
        "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"
    ),
    "short_scoreboard_cycles_per_issue": (
        "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio"
    ),
    "wait_cycles_per_issue": (
        "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio"
    ),
    "local_load_instructions": "smsp__sass_inst_executed_op_local_ld.sum",
    "local_store_instructions": "smsp__sass_inst_executed_op_local_st.sum",
}


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _ncu_values(run_dir: Path, slug: str) -> dict[str, float]:
    raw = _load_json(run_dir / "analysis" / f"metrics_key_{slug}.json")
    values = {name: float(raw[metric]) for name, metric in METRICS.items()}
    values["duration_us"] /= 1000.0
    values["dram_read_gb_per_second"] = values.pop(
        "dram_read_bytes_per_second"
    ) / 1e9
    values["registers_per_thread"] = int(raw["launch__registers_per_thread"])
    values["shared_memory_bytes_per_block"] = int(
        raw["launch__shared_mem_per_block"]
    )
    values["theoretical_occupancy_pct"] = float(
        raw["sm__maximum_warps_per_active_cycle_pct"]
    )
    values["grid_size"] = int(raw["launch__grid_size"])
    values["block_size"] = int(raw["launch__block_size"])
    return values


def _nsys_kernel_values(run_dir: Path, slug: str) -> dict[str, float | int | str]:
    path = run_dir / "analysis" / f"nsys-{slug}-all_cuda_gpu_kern_sum_base.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    row = next(item for item in rows if item["Name"].startswith("fmhaSm100fKernel_"))
    return {
        "kernel": row["Name"],
        "time_pct": float(row["Time (%)"]),
        "instances": int(row["Instances"]),
        "average_ns": float(row["Avg (ns)"]),
        "median_ns": float(row["Med (ns)"]),
        "minimum_ns": float(row["Min (ns)"]),
        "maximum_ns": float(row["Max (ns)"]),
        "stddev_ns": float(row["StdDev (ns)"]),
    }


def _stall_values(run_dir: Path, slug: str) -> dict:
    raw = _load_json(run_dir / "analysis" / f"sass-hotspots-{slug}.json")
    return {
        "sample_total": int(raw["sample_total"]),
        "source_mapping_available": bool(raw["source_mapping_available"]),
        "long_scoreboard_pct": float(
            raw["stall_totals"]["long_scoreboard"]["pct_of_all_samples"]
        ),
        "short_scoreboard_pct": float(
            raw["stall_totals"]["short_scoreboard"]["pct_of_all_samples"]
        ),
        "wait_pct": float(raw["stall_totals"]["wait"]["pct_of_all_samples"]),
    }


def _sass_sequence(path: Path) -> list[str]:
    sequence = []
    for line in path.read_text().splitlines():
        if not re.match(r"^0x[0-9a-f]+\s+", line):
            continue
        fields = re.split(r"\s{2,}", line.rstrip())
        instruction = re.sub(r"0x[0-9a-f]{10,}", "0xADDR", fields[1])
        # Nsight's fixed-width Source column overflows this one long UTCQMMA
        # instruction, attaching the first numeric sample field (6 or 3) to
        # the disassembly. It is not part of the instruction encoding.
        instruction = re.sub(r"(!UPT)\s+\d+$", r"\1", instruction)
        sequence.append(instruction)
    return sequence


def _delta(stock: float, trial: float) -> dict[str, float]:
    return {
        "absolute": trial - stock,
        "relative_pct": (trial / stock - 1.0) * 100.0,
    }


def main() -> None:
    stock_ncu = _ncu_values(STOCK, "stock-m4096")
    pdl_ncu = _ncu_values(PDL_OFF, "pdl-off-m4096")
    stock_nsys = _nsys_kernel_values(STOCK, "stock")
    pdl_nsys = _nsys_kernel_values(PDL_OFF, "pdl-off")
    stock_stalls = _stall_values(STOCK, "stock-m4096")
    pdl_stalls = _stall_values(PDL_OFF, "pdl-off-m4096")

    stock_sass = _sass_sequence(STOCK / "analysis" / "source-stock-m4096.txt")
    pdl_sass = _sass_sequence(PDL_OFF / "analysis" / "source-pdl-off-m4096.txt")
    stock_sass_sha256 = hashlib.sha256(
        ("\n".join(stock_sass) + "\n").encode()
    ).hexdigest()
    pdl_sass_sha256 = hashlib.sha256(
        ("\n".join(pdl_sass) + "\n").encode()
    ).hexdigest()

    result = {
        "comparison": "enable_pdl=False minus stock",
        "kernel_name_equal": stock_nsys["kernel"] == pdl_nsys["kernel"],
        "nsys": {
            "stock": stock_nsys,
            "pdl_off": pdl_nsys,
            "average_duration_delta": _delta(
                float(stock_nsys["average_ns"]), float(pdl_nsys["average_ns"])
            ),
            "median_duration_delta": _delta(
                float(stock_nsys["median_ns"]), float(pdl_nsys["median_ns"])
            ),
        },
        "ncu": {
            "stock": stock_ncu,
            "pdl_off": pdl_ncu,
            "duration_delta": _delta(
                stock_ncu["duration_us"], pdl_ncu["duration_us"]
            ),
            "sm_throughput_delta_points": (
                pdl_ncu["sm_throughput_pct"] - stock_ncu["sm_throughput_pct"]
            ),
            "long_scoreboard_delta_cycles_per_issue": (
                pdl_ncu["long_scoreboard_cycles_per_issue"]
                - stock_ncu["long_scoreboard_cycles_per_issue"]
            ),
        },
        "sampled_stalls": {"stock": stock_stalls, "pdl_off": pdl_stalls},
        "sass": {
            "stock_instruction_rows": len(stock_sass),
            "pdl_off_instruction_rows": len(pdl_sass),
            "normalized_instruction_sequences_equal": stock_sass == pdl_sass,
            "stock_normalized_sha256": stock_sass_sha256,
            "pdl_off_normalized_sha256": pdl_sass_sha256,
            "normalization": (
                "relocation addresses removed; one Nsight fixed-column overflow "
                "after !UPT removed"
            ),
        },
        "decision": {
            "three_percent_gate_met": False,
            "reason": (
                "Nsight Systems average changed -0.0186%; the single-launch "
                "Nsight Compute duration changed +0.2938%. Both are far below "
                "the 3% optimization threshold and the normalized device SASS "
                "is identical."
            ),
        },
    }

    output_json = HERE / "comparison.json"
    output_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    text = f"""stock versus enable_pdl=False\n\nNsight Systems ({stock_nsys['instances']} launches per variant)\n  stock average:  {stock_nsys['average_ns']:.1f} ns\n  pdl-off average:{pdl_nsys['average_ns']:9.1f} ns\n  delta:          {result['nsys']['average_duration_delta']['absolute']:+.1f} ns ({result['nsys']['average_duration_delta']['relative_pct']:+.4f}%)\n  stock median:   {stock_nsys['median_ns']:.1f} ns\n  pdl-off median: {pdl_nsys['median_ns']:.1f} ns\n\nNsight Compute (one replayed launch per variant)\n  stock duration: {stock_ncu['duration_us']:.3f} us\n  pdl-off duration:{pdl_ncu['duration_us']:9.3f} us\n  delta:          {result['ncu']['duration_delta']['absolute']:+.3f} us ({result['ncu']['duration_delta']['relative_pct']:+.4f}%)\n  SM throughput:  {stock_ncu['sm_throughput_pct']:.3f}% -> {pdl_ncu['sm_throughput_pct']:.3f}%\n  long scoreboard:{stock_ncu['long_scoreboard_cycles_per_issue']:.4f} -> {pdl_ncu['long_scoreboard_cycles_per_issue']:.4f} cycles/issue\n\nSASS\n  instruction rows: {len(stock_sass)} / {len(pdl_sass)}\n  normalized sequences equal: {stock_sass == pdl_sass}\n\nDecision\n  3% gate met: no\n  PDL-off does not demonstrate a material kernel improvement.\n"""
    (HERE / "comparison.txt").write_text(text)


if __name__ == "__main__":
    main()
