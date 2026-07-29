"""Extract a compact, reproducible stock-versus-Triton NCU comparison."""

from __future__ import annotations

import json
import sys
from pathlib import Path

NCU_PYTHON = Path("/opt/nvidia/nsight-compute/2026.1.1/extras/python")
sys.path.insert(0, str(NCU_PYTHON))

import ncu_report  # type: ignore  # noqa: E402


HERE = Path(__file__).resolve().parent
RUN = HERE.parent
REPORTS = RUN / "reports"

METRICS = (
    "gpu__time_duration.sum",
    "launch__grid_size",
    "launch__block_size",
    "launch__waves_per_multiprocessor",
    "launch__registers_per_thread",
    "launch__shared_mem_per_block",
    "sm__maximum_warps_per_active_cycle_pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "dram__bytes_read.sum.pct_of_peak_sustained_elapsed",
    "dram__bytes_write.sum.pct_of_peak_sustained_elapsed",
    "dram__bytes_read.sum.per_second",
    "l1tex__t_sector_hit_rate.pct",
    "lts__t_sector_hit_rate.pct",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio",
    "smsp__sass_inst_executed_op_global_ld.sum",
    "smsp__sass_inst_executed_op_global_st.sum",
    "smsp__sass_inst_executed_op_local_ld.sum",
    "smsp__sass_inst_executed_op_local_st.sum",
    "smsp__sass_inst_executed_op_shared.sum",
    "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio",
)


def safe(action, name: str):
    try:
        return action[name].value()
    except Exception:
        return None


def load(tag: str):
    report = ncu_report.load_report(str(REPORTS / f"full_{tag}.ncu-rep"))
    return report.range_by_idx(0).action_by_idx(0)


def main() -> int:
    documents = {}
    for tag in ("stock_m16", "triton_m16"):
        action = load(tag)
        values = {name: safe(action, name) for name in METRICS}
        sectors = values[
            "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"
        ]
        requests = values[
            "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum"
        ]
        values["derived_load_sectors_per_request"] = (
            sectors / requests if sectors is not None and requests else None
        )
        documents[tag] = {
            "kernel": action.name(),
            "metrics": values,
            "rules": action.rule_results_as_dicts(),
        }
    (HERE / "metrics_key.json").write_text(
        json.dumps(documents, indent=2, default=str) + "\n"
    )
    lines = []
    for name in (*METRICS, "derived_load_sectors_per_request"):
        lines.append(
            f"{name}\t"
            f"{documents['stock_m16']['metrics'].get(name)}\t"
            f"{documents['triton_m16']['metrics'].get(name)}"
        )
    (HERE / "compare_stock_vs_triton.txt").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
