#!/usr/bin/env python3
"""Extract reproducible B200 metrics from the goal-05 Nsight Compute reports.

This parser deliberately handles every action in the two-action indexer reports;
the generic ncu-report-skill helper selects only action zero.
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

NCU_PYTHON = Path("/opt/nvidia/nsight-compute/2026.1.1/extras/python")
sys.path.insert(0, str(NCU_PYTHON))
import ncu_report  # noqa: E402


RUN_DIR = Path(__file__).resolve().parents[1]
REPORT_DIR = RUN_DIR / "reports"
ANALYSIS_DIR = RUN_DIR / "analysis"

FULL_REPORTS = {
    "wk_gemm": (REPORT_DIR / "full-stock-wk-m4096.ncu-rep", 0),
    "q_prepare": (REPORT_DIR / "full-stock-indexer-post-m4096.ncu-rep", 0),
    "k_store": (REPORT_DIR / "full-stock-indexer-post-m4096.ncu-rep", 1),
}
SOURCE_REPORTS = {
    "wk_gemm": (REPORT_DIR / "source-stock-wk-m4096.ncu-rep", 0),
    "q_prepare": (REPORT_DIR / "source-stock-indexer-post-m4096.ncu-rep", 0),
    "k_store": (REPORT_DIR / "source-stock-indexer-post-m4096.ncu-rep", 1),
}

KEY_METRICS = [
    "gpu__time_duration.sum",
    "device__attribute_clock_rate",
    "device__attribute_memory_clock_rate",
    "gpc__cycles_elapsed.avg.per_second",
    "dram__cycles_elapsed.avg.per_second",
    "launch__grid_size",
    "launch__block_size",
    "launch__waves_per_multiprocessor",
    "launch__registers_per_thread",
    "launch__shared_mem_per_block",
    "launch__occupancy_limit_blocks",
    "launch__occupancy_limit_registers",
    "launch__occupancy_limit_shared_mem",
    "launch__occupancy_limit_warps",
    "device__attribute_multiprocessor_count",
    "sm__maximum_warps_per_active_cycle_pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes_read.sum",
    "dram__bytes_read.sum.per_second",
    "dram__bytes_read.sum.pct_of_peak_sustained_elapsed",
    "dram__bytes_write.sum",
    "dram__bytes_write.sum.per_second",
    "dram__bytes_write.sum.pct_of_peak_sustained_elapsed",
    "l1tex__throughput.avg.pct_of_peak_sustained_active",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1tex__t_sector_hit_rate.pct",
    "lts__t_sector_hit_rate.pct",
    "l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_st.sum",
    "smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio",
    "smsp__sass_inst_executed_op_global_ld.sum",
    "smsp__sass_inst_executed_op_global_st.sum",
    "smsp__sass_inst_executed_op_local_ld.sum",
    "smsp__sass_inst_executed_op_local_st.sum",
    "smsp__sass_inst_executed_op_shared.sum",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__pipe_tensor_subpipe_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed",
    "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "smsp__warps_eligible.avg.per_cycle_active",
]

STALL_RATIO_METRICS = [
    "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_membar_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_drain_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_selected_per_issue_active.ratio",
]

PC_STALL_METRICS = [
    "smsp__pcsamp_warps_issue_stalled_long_scoreboard",
    "smsp__pcsamp_warps_issue_stalled_short_scoreboard",
    "smsp__pcsamp_warps_issue_stalled_wait",
    "smsp__pcsamp_warps_issue_stalled_barrier",
    "smsp__pcsamp_warps_issue_stalled_membar",
    "smsp__pcsamp_warps_issue_stalled_math_pipe_throttle",
    "smsp__pcsamp_warps_issue_stalled_mio_throttle",
    "smsp__pcsamp_warps_issue_stalled_lg_throttle",
    "smsp__pcsamp_warps_issue_stalled_tex_throttle",
    "smsp__pcsamp_warps_issue_stalled_not_selected",
    "smsp__pcsamp_warps_issue_stalled_dispatch_stall",
    "smsp__pcsamp_warps_issue_stalled_drain",
    "smsp__pcsamp_warps_issue_stalled_no_instructions",
    "smsp__pcsamp_warps_issue_stalled_selected",
    "smsp__pcsamp_warps_issue_stalled_branch_resolving",
]

PM_METRICS = [
    "pmsampling:smsp__warps_issue_stalled_long_scoreboard.avg",
    "pmsampling:smsp__warps_issue_stalled_short_scoreboard.avg",
    "pmsampling:smsp__warps_issue_stalled_wait.avg",
    "pmsampling:smsp__warps_issue_stalled_barrier.avg",
    "pmsampling:smsp__warps_issue_stalled_dispatch_stall.avg",
    "pmsampling:smsp__warps_issue_stalled_math_pipe_throttle.avg",
    "pmsampling:smsp__warps_issue_stalled_mio_throttle.avg",
    "pmsampling:smsp__warps_issue_stalled_lg_throttle.avg",
]


def load_action(path: Path, action_idx: int):
    report = ncu_report.load_report(str(path))
    return report.range_by_idx(0).action_by_idx(action_idx)


def metric_value(action, name: str):
    try:
        value = action[name].value()
    except Exception:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def metric_unit(action, name: str) -> str:
    try:
        return str(action[name].unit())
    except Exception:
        return ""


def instance_value(metric, idx: int):
    for getter in (metric.as_double, metric.as_uint64, metric.as_string):
        try:
            return getter(idx)
        except Exception:
            pass
    return None


def derived_metrics(values: dict[str, object]) -> dict[str, object]:
    def ratio(numerator: str, denominator: str):
        n, d = values.get(numerator), values.get(denominator)
        if isinstance(n, (int, float)) and isinstance(d, (int, float)) and d:
            return n / d
        return None

    return {
        "global_load_sectors_per_request": ratio(
            "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
            "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
        ),
        "global_store_sectors_per_request": ratio(
            "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
            "l1tex__t_requests_pipe_lsu_mem_global_op_st.sum",
        ),
    }


def collect_full(tag: str, path: Path, action_idx: int) -> dict:
    action = load_action(path, action_idx)
    names = list(action.metric_names())
    all_metrics = {
        name: {"value": metric_value(action, name), "unit": metric_unit(action, name)}
        for name in sorted(names)
    }
    values = {name: metric_value(action, name) for name in KEY_METRICS + STALL_RATIO_METRICS}
    rules = []
    try:
        rules = list(action.rule_results_as_dicts())
    except Exception as exc:
        rules = [{"parse_error": str(exc)}]

    pm = {}
    for name in PM_METRICS:
        try:
            metric = action[name]
            raw = [instance_value(metric, i) for i in range(metric.num_instances())]
        except Exception:
            raw = []
        vals = [float(v) for v in raw if isinstance(v, (int, float)) and math.isfinite(float(v))]
        if not vals:
            pm[name] = {"samples": 0}
            continue
        nonzero = [v for v in vals if v != 0]
        leading = next((i for i, v in enumerate(vals) if v != 0), len(vals))
        trailing = next((i for i, v in enumerate(reversed(vals)) if v != 0), len(vals))
        pm[name] = {
            "samples": len(vals),
            "nonzero_samples": len(nonzero),
            "mean": sum(vals) / len(vals),
            "max": max(vals),
            "leading_zero_samples": leading,
            "trailing_zero_samples": trailing,
            "values": vals,
        }

    sass_histogram = Counter()
    try:
        for instruction in action.sass_by_pc().values():
            text = str(instruction)
            match = re.search(r"\b([A-Z][A-Z0-9_.]+)\b", text)
            if match:
                sass_histogram[match.group(1).split(".")[0]] += 1
    except Exception:
        pass

    return {
        "tag": tag,
        "report": str(path.relative_to(RUN_DIR)),
        "action_index": action_idx,
        "kernel": action.name(),
        "metric_count": len(names),
        "key_metrics": values,
        "derived": derived_metrics(values),
        "rule_results": rules,
        "pm_sampling": pm,
        "sass_opcode_histogram": dict(sass_histogram.most_common()),
        "all_metrics": all_metrics,
    }


def collect_source(tag: str, path: Path, action_idx: int) -> dict:
    action = load_action(path, action_idx)
    per_pc: dict[int, Counter] = defaultdict(Counter)
    for name in PC_STALL_METRICS:
        try:
            metric = action[name]
            if metric.num_instances() == 0 or not metric.has_correlation_ids():
                continue
            ids = metric.correlation_ids()
        except Exception:
            continue
        for idx in range(metric.num_instances()):
            try:
                pc = int(ids.as_uint64(idx))
            except Exception:
                continue
            value = instance_value(metric, idx)
            if isinstance(value, (int, float)) and value:
                per_pc[pc][name.removeprefix("smsp__pcsamp_warps_issue_stalled_")] += int(value)

    sass = {}
    try:
        sass = {int(pc): str(inst) for pc, inst in action.sass_by_pc().items()}
    except Exception:
        pass

    lines: dict[tuple[str, int], Counter] = defaultdict(Counter)
    pc_rows = []
    for pc, stalls in per_pc.items():
        try:
            info = action.source_info(pc)
            filename = str(info.file_name()) if info else "?"
            line = int(info.line()) if info else 0
        except Exception:
            filename, line = "?", 0
        lines[(filename, line)].update(stalls)
        pc_rows.append(
            {
                "pc": pc,
                "source": filename,
                "line": line,
                "sass": sass.get(pc),
                "total": sum(stalls.values()),
                "stalls": dict(stalls),
            }
        )

    line_rows = [
        {
            "source": filename,
            "line": line,
            "total": sum(stalls.values()),
            "stalls": dict(stalls),
        }
        for (filename, line), stalls in lines.items()
    ]
    line_rows.sort(key=lambda row: row["total"], reverse=True)
    pc_rows.sort(key=lambda row: row["total"], reverse=True)
    stall_totals = Counter()
    for stalls in per_pc.values():
        stall_totals.update(stalls)

    return {
        "tag": tag,
        "report": str(path.relative_to(RUN_DIR)),
        "action_index": action_idx,
        "kernel": action.name(),
        "sample_count_metric": metric_value(action, "smsp__pcsamp_sample_count"),
        "stall_totals": dict(stall_totals.most_common()),
        "line_hotspots": line_rows,
        "pc_hotspots": pc_rows,
    }


def write_key_csv(full: dict[str, dict]) -> None:
    path = ANALYSIS_DIR / "ncu_key_metrics.csv"
    fieldnames = ["metric", "unit", *full.keys()]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for metric in KEY_METRICS + STALL_RATIO_METRICS:
            row = {"metric": metric, "unit": ""}
            for tag, data in full.items():
                row[tag] = data["key_metrics"].get(metric)
                if not row["unit"]:
                    row["unit"] = data["all_metrics"].get(metric, {}).get("unit", "")
            writer.writerow(row)
        for metric in ("global_load_sectors_per_request", "global_store_sectors_per_request"):
            writer.writerow(
                {"metric": metric, "unit": "ratio", **{tag: data["derived"].get(metric) for tag, data in full.items()}}
            )


def write_text_summary(full: dict[str, dict], source: dict[str, dict]) -> None:
    out = []
    for tag, data in full.items():
        out.extend([f"[{tag}] {data['kernel']}", f"report={data['report']}"])
        for metric in KEY_METRICS + STALL_RATIO_METRICS:
            value = data["key_metrics"].get(metric)
            if value is not None:
                unit = data["all_metrics"].get(metric, {}).get("unit", "")
                out.append(f"{metric}={value} {unit}".rstrip())
        for name, value in data["derived"].items():
            out.append(f"{name}={value}")
        out.append("top_sass_opcodes=" + json.dumps(dict(list(data["sass_opcode_histogram"].items())[:15])))
        out.append("rules=" + json.dumps(data["rule_results"], default=str))
        src = source[tag]
        out.append("source_sample_count=" + str(src["sample_count_metric"]))
        out.append("stall_totals=" + json.dumps(src["stall_totals"]))
        out.append("top_source_lines=" + json.dumps(src["line_hotspots"][:10]))
        out.append("top_pcs=" + json.dumps(src["pc_hotspots"][:10]))
        out.append("")
    (ANALYSIS_DIR / "ncu_analysis.txt").write_text("\n".join(out))


def main() -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    full = {tag: collect_full(tag, *spec) for tag, spec in FULL_REPORTS.items()}
    source = {tag: collect_source(tag, *spec) for tag, spec in SOURCE_REPORTS.items()}
    archive = {"schema_version": 1, "full": full, "source": source}
    (ANALYSIS_DIR / "ncu_analysis.json").write_text(json.dumps(archive, indent=2, default=str))
    write_key_csv(full)
    write_text_summary(full, source)
    print(f"wrote {ANALYSIS_DIR / 'ncu_analysis.json'}")
    print(f"wrote {ANALYSIS_DIR / 'ncu_key_metrics.csv'}")
    print(f"wrote {ANALYSIS_DIR / 'ncu_analysis.txt'}")


if __name__ == "__main__":
    main()
