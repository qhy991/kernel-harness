#!/usr/bin/env python3
"""Build the focused Task 28 PSUM-vs-XOR NCU comparison."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(tag: str) -> dict[str, float]:
    key = json.loads((HERE / f"metrics_key_{tag}.json").read_text())
    rows = json.loads((HERE / f"metrics_all_{tag}.json").read_text())
    all_metrics = {row["name"]: row["value"] for row in rows}
    return {**all_metrics, **key}


def percent(candidate: float, reference: float) -> float:
    return (candidate / reference - 1.0) * 100.0


def main() -> None:
    psum = load("psum")
    xor = load("xor")
    names = {
        "duration_ns": "gpu__time_duration.sum",
        "sm_throughput_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
        "tensor_pipe_elapsed_pct": (
            "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"
        ),
        "eligible_warps_per_cycle": "smsp__warps_eligible.avg.per_cycle_active",
        "long_scoreboard_ratio": (
            "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"
        ),
        "barrier_ratio": (
            "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio"
        ),
        "dram_read_bytes": "dram__bytes_read.sum",
        "dram_write_bytes": "dram__bytes_write.sum",
        "l1_hit_pct": "l1tex__t_sector_hit_rate.pct",
        "l2_hit_pct": "lts__t_sector_hit_rate.pct",
        "local_load_instructions": "smsp__sass_inst_executed_op_local_ld.sum",
        "local_store_instructions": "smsp__sass_inst_executed_op_local_st.sum",
        "shared_load_instructions": "smsp__sass_inst_executed_op_shared_ld.sum",
        "shared_store_instructions": "smsp__sass_inst_executed_op_shared_st.sum",
        "shared_conflicts_total": (
            "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum"
        ),
        "shared_load_conflicts": (
            "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"
        ),
        "shared_store_conflicts": (
            "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum"
        ),
        "shared_load_wavefronts": (
            "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum"
        ),
        "shared_store_wavefronts": (
            "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum"
        ),
    }
    metrics = {}
    for label, metric in names.items():
        reference = float(psum[metric])
        candidate = float(xor[metric])
        metrics[label] = {
            "metric": metric,
            "psum": reference,
            "xor": candidate,
            "xor_vs_psum_pct": (
                None if reference == 0 else percent(candidate, reference)
            ),
        }

    launch_names = (
        "launch__grid_size",
        "launch__block_size",
        "launch__waves_per_multiprocessor",
        "launch__registers_per_thread",
        "launch__shared_mem_per_block",
        "sm__maximum_warps_per_active_cycle_pct",
        "sm__warps_active.avg.pct_of_peak_sustained_active",
    )
    launch = {
        name: {"psum": psum[name], "xor": xor[name]} for name in launch_names
    }
    result = {
        "schema_version": 1,
        "question": (
            "Did the bounded XOR packed-scale transpose reduce shared-memory "
            "conflicts without introducing a larger code-generation cost?"
        ),
        "answer": (
            "No. Total shared conflicts fell 2.12% and shared-store conflicts "
            "fell 4.83%, but scalarization quadrupled shared-store instructions, "
            "introduced local loads/stores, raised long-scoreboard and barrier "
            "pressure, reduced tensor-pipe activity, and increased NCU duration."
        ),
        "metrics": metrics,
        "launch": launch,
        "fixed_launch_invariants": {
            "grid": 148,
            "block": 256,
            "cluster_size": 2,
            "waves_per_sm": 1,
            "registers_per_thread": 50,
            "shared_memory_per_block_bytes": 214828,
        },
        "source_mapping": {
            "lineinfo_available": False,
            "caveat": (
                "The exact measured JIT cubins lack debug-line mappings; source "
                "reports provide PC/SASS sampling but report ?:0 for source lines."
            ),
        },
        "decision": "reject_xor_source_attempt",
    }
    destination = HERE / "comparison.json"
    destination.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
