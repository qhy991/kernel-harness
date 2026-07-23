#!/usr/bin/env python3
"""Build the measured W13 evidence summary from persisted raw artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any


EVIDENCE_DIR = Path(__file__).resolve().parent
RAW_DIR = EVIDENCE_DIR / "raw"
OVERLAY_ID = (
    "731e7c7a97d269e4b9f482ea18d0e709a948f293-w13-a674bcf69"
)
MICRO_BUCKETS = (
    "m16",
    "m32",
    "m16_current_source_m5",
    "m32_current_source_m9",
)
NCU_METRICS = {
    "duration_us": "gpu__time_duration.sum",
    "dram_read_mbyte": "dram__bytes_read.sum",
    "dram_write_mbyte": "dram__bytes_write.sum",
    "l2_throughput_pct": "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "tma_global_load_mbyte": (
        "l1tex__m_xbar2l1tex_read_bytes_mem_global_op_tma_ld.sum"
    ),
    "tma_global_store_mbyte": (
        "l1tex__m_l1tex2xbar_write_bytes_mem_global_op_tma_st.sum"
    ),
    "registers_per_thread": "launch__registers_per_thread",
    "dynamic_smem_kbyte": "launch__shared_mem_per_block_dynamic",
    "spilling_instructions": "sass__inst_executed_register_spilling",
    "mem_tensor_active_pct": (
        "sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"
    ),
    "tensor_pipe_active_pct": (
        "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"
    ),
    "utcmma_instructions": "smsp__sass_inst_executed_op_utcmma.sum",
    "tma_load_instructions": "smsp__inst_executed_op_tma_ld.sum",
    "tma_store_instructions": "smsp__inst_executed_op_tma_st.sum",
    "eligible_warps_per_cycle": "smsp__warps_eligible.avg.per_cycle_active",
    "stall_barrier_per_issue": (
        "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio"
    ),
    "stall_long_scoreboard_per_issue": (
        "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"
    ),
    "stall_short_scoreboard_per_issue": (
        "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio"
    ),
    "stall_wait_per_issue": (
        "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio"
    ),
}
NCU_BYTE_METRICS = {
    "dram_read_mbyte",
    "dram_write_mbyte",
    "tma_global_load_mbyte",
    "tma_global_store_mbyte",
}
NCU_BYTE_FACTORS = {
    "byte": 1.0,
    "Kbyte": 1_000.0,
    "Mbyte": 1_000_000.0,
    "Gbyte": 1_000_000_000.0,
}


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _round(value: float) -> float:
    return round(float(value), 9)


def _summarize_trials(prefix: str, buckets: tuple[str, ...]) -> list[dict[str, Any]]:
    summaries = []
    for bucket in buckets:
        paths = [RAW_DIR / f"{prefix}_{bucket}_trial{trial}.json" for trial in range(1, 4)]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"missing paired trials: {missing}")
        trials = [_load(path) for path in paths]
        workload_names = {trial["workload"]["name"] for trial in trials}
        if len(workload_names) != 1:
            raise RuntimeError(f"workload mismatch for {prefix}/{bucket}: {workload_names}")
        speeds = [float(trial["candidate"]["speedup"]) for trial in trials]
        summaries.append(
            {
                "bucket": bucket,
                "workload": trials[0]["workload"],
                "execution_mode": trials[0]["execution_mode"],
                "trials": [
                    {
                        "trial": index,
                        "reference_median_ms": _round(trial["reference"]["median_ms"]),
                        "candidate_median_ms": _round(trial["candidate"]["median_ms"]),
                        "median_speedup": _round(trial["candidate"]["speedup"]),
                        "paired_p10_speedup": _round(
                            trial["candidate"]["paired_p10_speedup"]
                        ),
                        "paired_p90_speedup": _round(
                            trial["candidate"]["paired_p90_speedup"]
                        ),
                        "passes_3pct_median_gate": bool(
                            trial["candidate"]["passes_3pct_median_gate"]
                        ),
                    }
                    for index, trial in enumerate(trials, 1)
                ],
                "median_of_trial_reference_ms": _round(
                    statistics.median(
                        float(trial["reference"]["median_ms"]) for trial in trials
                    )
                ),
                "median_of_trial_candidate_ms": _round(
                    statistics.median(
                        float(trial["candidate"]["median_ms"]) for trial in trials
                    )
                ),
                "median_of_trial_speedups": _round(statistics.median(speeds)),
                "all_trials_pass_3pct": all(
                    trial["candidate"]["passes_3pct_median_gate"] for trial in trials
                ),
            }
        )
    return summaries


def _correctness_summary(path: Path) -> dict[str, Any]:
    payload = _load(path)
    buckets = []
    for bucket in payload["buckets"]:
        dispatch = bucket["sglang_dispatch"]
        mask_checks = bucket["mask_cases"]
        exact = (
            all(case["exact_equal"] for case in mask_checks)
            and bucket["cuda_graph"]["exact_equal"]
            and dispatch["eager"]["exact_equal"]
            and dispatch["cuda_graph"]["exact_equal"]
            and dispatch["unsupported_m64_stock_fallback"]["exact_equal"]
        )
        anomaly_count = sum(
            int(case["candidate_anomaly_count"]) for case in mask_checks
        )
        anomaly_count += int(bucket["cuda_graph"]["candidate_anomaly_count"])
        anomaly_count += int(dispatch["eager"]["candidate_anomaly_count"])
        anomaly_count += int(dispatch["cuda_graph"]["candidate_anomaly_count"])
        anomaly_count += int(
            dispatch["unsupported_m64_stock_fallback"]["candidate_anomaly_count"]
        )
        overlay_path = bucket["imports"]["overlay"]
        buckets.append(
            {
                "workload": bucket["workload"],
                "expected_m": bucket["expected_m"],
                "mask_cases": [case["case"] for case in mask_checks],
                "masked_m_sums": [case["masked_m_sum"] for case in mask_checks],
                "all_exact_equal": exact,
                "candidate_anomaly_count": anomaly_count,
                "cuda_graph_captured": bool(bucket["cuda_graph"]["captured"]),
                "sglang_cuda_graph_captured": bool(
                    dispatch["cuda_graph"]["captured"]
                ),
                "stream": bucket["stream"],
                "stock_return_type": dispatch["return_values"]["eager_type"],
                "fallback_return_type": dispatch["return_values"]["fallback_type"],
                "overlay_import": overlay_path,
                "pinned_overlay_loaded": OVERLAY_ID in overlay_path,
            }
        )
    return {
        "source": str(path),
        "abi": payload["abi"],
        "contract": payload["contract"],
        "buckets": buckets,
        "passes": all(
            bucket["all_exact_equal"]
            and bucket["candidate_anomaly_count"] == 0
            and bucket["cuda_graph_captured"]
            and bucket["sglang_cuda_graph_captured"]
            and bucket["pinned_overlay_loaded"]
            for bucket in buckets
        ),
    }


def _ncu_row(path: Path) -> dict[str, Any]:
    with path.open(newline="") as handle:
        rows = list(csv.reader(handle))
    if len(rows) != 3:
        raise RuntimeError(f"expected header, units, and one NCU row in {path}")
    header, units, values = rows
    indexes = {name: index for index, name in enumerate(header)}
    result: dict[str, Any] = {
        "source": str(path),
        "kernel_name": values[indexes["Kernel Name"]],
        "block_size": values[indexes["Block Size"]],
        "grid_size": values[indexes["Grid Size"]],
        "metrics": {},
    }
    for short_name, metric_name in NCU_METRICS.items():
        if metric_name not in indexes:
            raise RuntimeError(f"NCU metric {metric_name} missing from {path}")
        index = indexes[metric_name]
        result["metrics"][short_name] = {
            "value": _round(float(values[index])),
            "unit": units[index],
            "metric": metric_name,
        }
    return result


def _ncu_summary() -> list[dict[str, Any]]:
    records = []
    for mode in ("stock", "overlay"):
        for bucket in ("m16", "m32"):
            path = RAW_DIR / f"clean_fp8_ncu_{mode}_{bucket}.csv"
            if not path.is_file():
                raise FileNotFoundError(path)
            record = _ncu_row(path)
            record.update({"mode": mode, "bucket": bucket})
            records.append(record)
    return records


def _ncu_comparisons(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    indexed = {
        (record["mode"], record["bucket"]): record for record in records
    }
    comparisons = []
    for bucket in ("m16", "m32"):
        stock = indexed[("stock", bucket)]
        overlay = indexed[("overlay", bucket)]
        metrics = {}
        for short_name in NCU_METRICS:
            stock_metric = stock["metrics"][short_name]
            overlay_metric = overlay["metrics"][short_name]
            stock_value = float(stock_metric["value"])
            overlay_value = float(overlay_metric["value"])
            stock_unit = stock_metric["unit"]
            overlay_unit = overlay_metric["unit"]
            output_unit = stock_unit
            if short_name in NCU_BYTE_METRICS:
                try:
                    stock_value *= NCU_BYTE_FACTORS[stock_unit] / 1_000_000.0
                    overlay_value *= NCU_BYTE_FACTORS[overlay_unit] / 1_000_000.0
                except KeyError as error:
                    raise RuntimeError(
                        f"unsupported NCU byte unit for {short_name}: {error}"
                    ) from error
                output_unit = "Mbyte"
            elif stock_unit != overlay_unit:
                raise RuntimeError(
                    f"NCU unit mismatch for {short_name}: "
                    f"{stock_unit!r} != {overlay_unit!r}"
                )
            ratio = overlay_value / stock_value if stock_value else None
            metrics[short_name] = {
                "stock": _round(stock_value),
                "overlay": _round(overlay_value),
                "unit": output_unit,
                "overlay_to_stock_ratio": (
                    _round(ratio) if ratio is not None else None
                ),
                "reduction_pct": (
                    _round((1.0 - ratio) * 100.0)
                    if ratio is not None
                    else None
                ),
            }
        comparisons.append(
            {
                "bucket": bucket,
                "kernel_duration_speedup": _round(
                    metrics["duration_us"]["stock"]
                    / metrics["duration_us"]["overlay"]
                ),
                "metrics": metrics,
            }
        )
    return comparisons


def _nsys_summary() -> list[dict[str, Any]]:
    records = []
    for mode in ("stock", "overlay"):
        for bucket in ("m16", "m32"):
            path = RAW_DIR / f"clean_fp8_nsys_{mode}_{bucket}_stats.csv"
            if not path.is_file():
                raise FileNotFoundError(path)
            text = path.read_text(errors="replace")
            target = None
            rows = list(csv.reader(text.splitlines()))
            for index, row in enumerate(rows):
                if (
                    row[:2] == ["Range", "Style"]
                    and "Total Proj Time (ns)" in row
                ):
                    indexes = {name: column for column, name in enumerate(row)}
                    for values in rows[index + 1 :]:
                        if not values or values[0].startswith("Processing ["):
                            break
                        if values[0] == ":glm52_w13_profile":
                            target = {
                                "projected_gpu_time_us": _round(
                                    float(
                                        values[
                                            indexes["Total Proj Time (ns)"]
                                        ]
                                    )
                                    / 1_000.0
                                ),
                                "range_time_us": _round(
                                    float(
                                        values[
                                            indexes["Total Range Time (ns)"]
                                        ]
                                    )
                                    / 1_000.0
                                ),
                                "gpu_ops": int(
                                    values[indexes["Total GPU Ops"]]
                                ),
                            }
                            break
                    break
            records.append(
                {
                    "mode": mode,
                    "bucket": bucket,
                    "source": str(path),
                    "contains_w13_kernel": "sm100_fp8_fp4_gemm_1d1d_impl" in text,
                    "contains_target_nvtx": "glm52_w13_profile" in text,
                    "target_nvtx_projection": target,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    return records


def _nsys_comparisons(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    indexed = {
        (record["mode"], record["bucket"]): record for record in records
    }
    comparisons = []
    for bucket in ("m16", "m32"):
        stock = indexed[("stock", bucket)]["target_nvtx_projection"]
        overlay = indexed[("overlay", bucket)]["target_nvtx_projection"]
        if stock is None or overlay is None:
            raise RuntimeError(f"missing target NVTX projection for {bucket}")
        stock_time = float(stock["projected_gpu_time_us"])
        overlay_time = float(overlay["projected_gpu_time_us"])
        comparisons.append(
            {
                "bucket": bucket,
                "stock_projected_gpu_time_us": _round(stock_time),
                "overlay_projected_gpu_time_us": _round(overlay_time),
                "single_trace_kernel_speedup": _round(stock_time / overlay_time),
                "stock_gpu_ops": stock["gpu_ops"],
                "overlay_gpu_ops": overlay["gpu_ops"],
            }
        )
    return comparisons


def _region_graph() -> dict[str, Any]:
    path = RAW_DIR / "region_graph.json"
    payload = _load(path)
    return {
        "source": str(path),
        "execution_mode": "cuda_graph_replay",
        "buckets": [
            {
                "workload": bucket["workload"],
                "trial_speedups": [
                    _round(trial["paired_median_speedup"])
                    for trial in bucket["trials"]
                ],
                "all_trials_pass_3pct": all(
                    trial["passes_3pct_median_gate"]
                    for trial in bucket["trials"]
                ),
                "median_of_trial_speedups": _round(
                    bucket["median_of_trial_speedups"]
                ),
                "overall_paired_median_speedup": _round(
                    bucket["overall_paired_median_speedup"]
                ),
                "correct": bool(
                    bucket["correctness"]["allclose_rtol_2e_2_atol_2e_2"]
                ),
                "pinned_overlay_loaded": OVERLAY_ID
                in bucket["imports"]["overlay"],
            }
            for bucket in payload["buckets"]
        ],
    }


def _ep4_attempt(root: Path) -> dict[str, Any]:
    if not root.is_dir():
        return {"status": "not_run", "root": str(root)}
    results = root / "results"
    components = []
    for kind in ("dispatch", "combine"):
        for suffix in ("m16", "m32"):
            paths = sorted(
                results.glob(
                    f"ep4_deepep_ll_{kind}_decode_{suffix}_stock_trial*.json"
                )
            )
            if len(paths) != 3:
                return {
                    "status": "incomplete",
                    "root": str(root),
                    "files": [
                        str(path)
                        for path in sorted(root.rglob("*"))
                        if path.is_file()
                    ],
                }
            trials = [_load(path) for path in paths]
            medians = [
                float(trial["reference"]["median_ms"]) for trial in trials
            ]
            components.append(
                {
                    "kind": kind,
                    "bucket": suffix,
                    "reference_trial_medians_ms": [
                        _round(value) for value in medians
                    ],
                    "median_of_trial_medians_ms": _round(
                        statistics.median(medians)
                    ),
                }
            )
    region = []
    for suffix in ("m16", "m32"):
        paths = sorted(
            results.glob(
                f"ep4_deepep_ll_moe_region_decode_{suffix}_overlay_trial*.json"
            )
        )
        if len(paths) != 3:
            return {
                "status": "incomplete",
                "root": str(root),
                "files": [
                    str(path)
                    for path in sorted(root.rglob("*"))
                    if path.is_file()
                ],
            }
        trials = [_load(path) for path in paths]
        region.append(
            {
                "bucket": suffix,
                "trials": [
                    {
                        "reference_median_ms": _round(trial["reference"]["median_ms"]),
                        "candidate_median_ms": _round(trial["candidate"]["median_ms"]),
                        "median_speedup": _round(trial["candidate"]["speedup"]),
                        "passes_3pct_median_gate": bool(
                            trial["candidate"]["passes_3pct_median_gate"]
                        ),
                    }
                    for trial in trials
                ],
                "median_of_trial_speedups": _round(
                    statistics.median(
                        float(trial["candidate"]["speedup"]) for trial in trials
                    )
                ),
                "all_trials_pass_3pct": all(
                    trial["candidate"]["passes_3pct_median_gate"]
                    for trial in trials
                ),
                "correctness": (
                    "runner _compare passed before every result was persisted"
                ),
            }
        )
    return {
        "status": "complete",
        "root": str(root),
        "components": components,
        "region": region,
        "sha256s": str(root / "SHA256SUMS"),
    }


def _ep4_summary() -> dict[str, Any]:
    scope = "EP4 diagnostic only; never EP8 acceptance"
    attempts = [
        _ep4_attempt(RAW_DIR / "ep4_retry_event_sync"),
        _ep4_attempt(RAW_DIR / "ep4"),
    ]
    present = [
        attempt for attempt in attempts if attempt["status"] != "not_run"
    ]
    if not present:
        return {"status": "not_run", "scope": scope}
    complete = next(
        (attempt for attempt in present if attempt["status"] == "complete"),
        None,
    )
    if complete is None:
        return {"status": "incomplete", "scope": scope, "attempts": present}
    return {
        "status": "complete",
        "scope": scope,
        "selected_attempt": complete,
        "prior_attempts": [
            attempt for attempt in present if attempt is not complete
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=RAW_DIR / "summary.json",
    )
    args = parser.parse_args()

    micro = _summarize_trials("fp8_clean_overlay", MICRO_BUCKETS)
    region_eager = _summarize_trials("region_eager", MICRO_BUCKETS)
    correctness = _correctness_summary(
        RAW_DIR / "fp8_clean_overlay_semantics.json"
    )
    jit = _load(RAW_DIR / "jit_artifacts.json")
    ncu = _ncu_summary()
    nsys = _nsys_summary()
    payload = {
        "schema_version": 1,
        "attribution": {
            "base": "DeepGEMM v0.1.4 / 731e7c7a97d269e4b9f482ea18d0e709a948f293",
            "device_patch": "a674bcf69df64d26d0144098a66920360d2f66f3",
            "overlay_id": OVERLAY_ID,
            "superseded_runs": (
                "raw/fp8_overlay_* and raw/overlay_* used a source tree with "
                "additional disabled experimental code and are excluded from "
                "clean attribution"
            ),
        },
        "packed_fp8_microbenchmark": micro,
        "correctness_and_graph": correctness,
        "local_compute_region": {
            "scope": (
                "single-GPU W13 -> SwiGLU/quant -> W2 only; excludes DeepEP "
                "and cannot satisfy EP8/full-server acceptance"
            ),
            "eager": region_eager,
            "cuda_graph": _region_graph(),
        },
        "profiling": {
            "ncu": ncu,
            "ncu_comparison": _ncu_comparisons(ncu),
            "nsys": nsys,
            "nsys_comparison": _nsys_comparisons(nsys),
            "jit": jit,
        },
        "ep4": _ep4_summary(),
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
