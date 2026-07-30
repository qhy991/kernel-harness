#!/usr/bin/env python3
"""Off-lease extraction of the combine_c2 limiter metrics from ncu reports.

Answers the r4 hypothesis-2 survivor question: is the frozen combine_c2 kernel
latency/occupancy-bound (raising warp-level parallelism could help) or
memory-bandwidth-saturated / launch-drain-bound (no headroom)?
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import ncu_report


WANT = [
    # timing / geometry
    "gpu__time_duration.sum",
    "launch__grid_size",
    "launch__block_size",
    "launch__waves_per_multiprocessor",
    "launch__registers_per_thread",
    "launch__occupancy_limit_registers",
    "launch__occupancy_limit_shared_mem",
    "launch__occupancy_limit_warps",
    "launch__occupancy_limit_blocks",
    # occupancy
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "sm__maximum_warps_per_active_cycle_pct",
    "smsp__warps_active.avg.per_cycle_active",
    "smsp__warps_eligible.avg.per_cycle_active",
    "smsp__warps_eligible.max.per_cycle_active",
    "smsp__issue_active.avg.per_cycle_active",
    "smsp__issue_active.avg.pct_of_peak_sustained_active",
    # SOL / throughput
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "l1tex__throughput.avg.pct_of_peak_sustained_active",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    # DRAM bandwidth
    "dram__bytes_read.sum",
    "dram__bytes_read.sum.pct_of_peak_sustained_elapsed",
    "dram__bytes_read.sum.per_second",
    "dram__bytes_write.sum",
    # cache hit rates
    "lts__t_sector_hit_rate.pct",
    "l1tex__t_sector_hit_rate.pct",
    # pipe utilization
    "sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active",
    "sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active",
    "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active",
    "sm__inst_executed.avg.per_cycle_active",
]
STALLS = [
    "long_scoreboard", "short_scoreboard", "wait", "barrier", "membar",
    "math_pipe_throttle", "mio_throttle", "lg_throttle", "tex_throttle",
    "not_selected", "branch_resolving", "dispatch_stall", "drain",
    "no_instruction", "sleeping", "misc", "selected",
]


def get(action, name):
    try:
        m = action[name]
    except Exception:
        return None
    if m is None:
        return None
    try:
        return m.value()
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--label", required=True)
    args = ap.parse_args()
    rep = ncu_report.load_report(str(args.report))
    # last range/action = the profiled combine launch
    rng = rep.range_by_idx(rep.num_ranges() - 1)
    action = rng.action_by_idx(rng.num_actions() - 1)

    metrics = {name: get(action, name) for name in WANT}
    stalls = {
        s: get(
            action,
            f"smsp__average_warps_issue_stalled_{s}_per_issue_active.ratio",
        )
        for s in STALLS
    }
    dur = metrics.get("gpu__time_duration.sum")
    out = {
        "label": args.label,
        "kernel": action.name(),
        "duration_ns": dur,
        "metrics": metrics,
        "stall_ratios_per_issue_active": stalls,
    }
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
