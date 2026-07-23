#!/usr/bin/env python3
"""Regenerate concise CSV summaries from this run's raw JSON/CSV artifacts."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path


RUN_DIR = Path(__file__).resolve().parents[1]
BENCH = RUN_DIR / "benchmarks"
ANALYSIS = RUN_DIR / "analysis"


def load(path: Path):
    return json.loads(path.read_text())


def write_csv(name: str, fieldnames: list[str], rows: list[dict]) -> None:
    with (ANALYSIS / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def paired_rows() -> list[dict]:
    rows = []
    for series in ("identity", "compiled_nk", "integrated"):
        for m in (16, 32):
            paths = sorted(BENCH.glob(f"{series}_m{m}_trial*.json"))
            if not paths:
                continue
            trials = [load(path) for path in paths]
            speedups = [trial["candidate"]["speedup"] for trial in trials]
            rows.append(
                {
                    "series": series,
                    "m": m,
                    "trials": len(trials),
                    "reference_median_us": statistics.median(
                        trial["reference"]["median_ms"] * 1000.0 for trial in trials
                    ),
                    "candidate_median_us": statistics.median(
                        trial["candidate"]["median_ms"] * 1000.0 for trial in trials
                    ),
                    "paired_speedup_median": statistics.median(speedups),
                    "paired_speedup_min": min(speedups),
                    "paired_speedup_max": max(speedups),
                    "worst_trial_p10_speedup": min(
                        trial["candidate"]["paired_p10_speedup"] for trial in trials
                    ),
                    "all_trials_pass_3pct": all(
                        trial["candidate"]["passes_3pct_median_gate"] for trial in trials
                    ),
                }
            )
    return rows


def component_rows() -> list[dict]:
    rows = []
    for m in (16, 32):
        payload = load(BENCH / f"components_m{m}.json")["components"]
        row = {"m": m}
        for key, value in payload.items():
            if isinstance(value, dict) and "median_us" in value:
                row[f"{key}_us"] = value["median_us"]
        row["low_level_allclose"] = payload["correctness"]["low_level_allclose"]
        row["low_level_max_abs"] = payload["correctness"]["low_level_max_abs"]
        rows.append(row)
    return rows


def graph_rows() -> list[dict]:
    rows = []
    for source in ("graph", "graph_followup"):
        for m in (16, 32):
            path = BENCH / f"{source}_m{m}.json"
            if not path.exists():
                continue
            graph = load(path)["graph"]
            rows.append(
                {
                    "source": source,
                    "m": m,
                    "stock_median_us": graph["stock"]["median_us"],
                    "candidate_median_us": graph["candidate"]["median_us"],
                    "speedup": graph["paired_speedup_from_medians"],
                    "allclose": graph["correctness"]["allclose"],
                    "max_abs": graph["correctness"]["max_abs"],
                }
            )
    return rows


def ncu_rows() -> list[dict]:
    metrics = {
        "duration_ns": "gpu__time_duration.sum",
        "dram_read_bytes": "dram__bytes_read.sum",
        "dram_read_bytes_per_s": "dram__bytes_read.sum.per_second",
        "sm_throughput_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
        "memory_throughput_pct": (
            "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"
        ),
        "instructions_per_sm": "smsp__inst_executed.avg",
        "active_cycles_per_smsp": "smsp__cycles_active.avg",
        "eligible_warps_per_cycle": "smsp__warps_eligible.avg.per_cycle_active",
        "achieved_occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
        "long_scoreboard_per_issue": (
            "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"
        ),
        "barrier_per_issue": (
            "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio"
        ),
        "registers_per_thread": "launch__registers_per_thread",
        "grid_size": "launch__grid_size",
        "block_size": "launch__block_size",
        "dynamic_shared_bytes": "launch__shared_mem_per_block",
    }
    rows = []
    for variant in ("stock", "compiled_nk"):
        for m in (16, 32):
            payload = load(ANALYSIS / f"metrics_key_{variant}_m{m}.json")
            row = {"variant": variant, "m": m}
            row.update({label: payload[name] for label, name in metrics.items()})
            rows.append(row)
    return rows


def nsys_rows() -> list[dict]:
    rows = []
    for variant in ("stock", "compiled_nk"):
        for m in (16, 32):
            pattern = (
                f"nsys_{variant}_m{m}_cuda_gpu_kern_sum_"
                "nvtx=attn_o_decode_profile.csv"
            )
            with (ANALYSIS / pattern).open(newline="") as handle:
                record = next(csv.DictReader(handle))
            rows.append(
                {
                    "variant": variant,
                    "m": m,
                    "instances": record["Instances"],
                    "kernel_median_ns": record["Med (ns)"],
                    "kernel_min_ns": record["Min (ns)"],
                    "kernel_max_ns": record["Max (ns)"],
                    "kernel_name": record["Name"],
                }
            )
    return rows


def graph_node_rows() -> list[dict]:
    rows = []
    for variant in ("stock", "candidate"):
        for m in (16, 32):
            prefix = f"nsys_layer_{variant}_graphnode_m{m}"
            with (ANALYSIS / f"{prefix}_cuda_gpu_kern_sum.csv").open(
                newline=""
            ) as handle:
                kernels = list(csv.DictReader(handle))
            gemm = next(row for row in kernels if "deep_gemm::" in row["Name"])
            quant = next(
                row for row in kernels if "per_token_group_quant_8bit" in row["Name"]
            )
            with (ANALYSIS / f"{prefix}_cuda_gpu_trace.csv").open(
                newline=""
            ) as handle:
                trace = list(csv.DictReader(handle))
            quant_ns = float(quant["Med (ns)"])
            gemm_ns = float(gemm["Med (ns)"])
            rows.append(
                {
                    "variant": variant,
                    "m": m,
                    "replays": int(gemm["Instances"]),
                    "quant_median_ns": quant_ns,
                    "gemm_median_ns": gemm_ns,
                    "kernel_sum_median_ns": quant_ns + gemm_ns,
                    "streams": "|".join(sorted({row["Strm"] for row in trace})),
                }
            )
    return rows


def synthetic_rows() -> list[dict]:
    run_ids = {
        "identity": "20260723T101611Z-24e881",
        "packed_archive": "20260723T101714Z-d25e18",
    }
    rows = []
    for label, run_id in run_ids.items():
        result = load(
            RUN_DIR.parents[1]
            / "runs"
            / "glm52"
            / "o_proj_decode"
            / run_id
            / "result.json"
        )
        for shape in result["per_shape"]:
            rows.append(
                {
                    "candidate": label,
                    "m": shape["axes"]["M"],
                    "candidate_us": shape["candidate_us"],
                    "reference_us": shape["reference_us"],
                    "speedup": shape["speedup"],
                    "conservative_speedup": shape["speedup_conservative"],
                    "calc_diff": shape["calc_diff"],
                    "verdict": shape["shape_verdict"],
                    "audit": "PROVISIONAL",
                }
            )
    return rows


def main() -> None:
    paired = paired_rows()
    components = component_rows()
    graphs = graph_rows()
    ncu = ncu_rows()
    nsys = nsys_rows()
    graph_nodes = graph_node_rows()
    synthetic = synthetic_rows()

    write_csv("paired_summary.csv", list(paired[0]), paired)
    write_csv("component_summary.csv", list(components[0]), components)
    write_csv("graph_summary.csv", list(graphs[0]), graphs)
    write_csv("ncu_summary.csv", list(ncu[0]), ncu)
    write_csv("nsys_summary.csv", list(nsys[0]), nsys)
    write_csv("graph_node_summary.csv", list(graph_nodes[0]), graph_nodes)
    write_csv("synthetic_summary.csv", list(synthetic[0]), synthetic)
    (ANALYSIS / "summary.json").write_text(
        json.dumps(
            {
                "paired": paired,
                "components": components,
                "graphs": graphs,
                "ncu": ncu,
                "nsys": nsys,
                "graph_nodes": graph_nodes,
                "synthetic": synthetic,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
