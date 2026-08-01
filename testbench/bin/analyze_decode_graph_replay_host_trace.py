#!/usr/bin/env python3
"""Align opt-in SGLang decode CUDA-graph host traces across local ranks."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Sequence


def _quantile(values: Sequence[float], fraction: float) -> float:
    if not values:
        raise ValueError("quantile requires values")
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _summary_us(values_ns: Sequence[int | float]) -> dict[str, float | int]:
    values = [float(value) / 1_000.0 for value in values_ns]
    if not values:
        return {"samples": 0}
    return {
        "samples": len(values),
        "mean_us": round(sum(values) / len(values), 6),
        "p50_us": round(_quantile(values, 0.50), 6),
        "p90_us": round(_quantile(values, 0.90), 6),
        "p95_us": round(_quantile(values, 0.95), 6),
        "p99_us": round(_quantile(values, 0.99), 6),
        "max_us": round(max(values), 6),
    }


def _load(trace_dir: Path, world_size: int) -> list[dict[str, Any]]:
    traces = []
    for path in sorted(trace_dir.glob("decode-graph-replay-tp-rank-*.json")):
        trace = json.loads(path.read_text())
        if trace.get("schema_version") != 1 or trace.get("kind") != (
            "sglang_decode_cuda_graph_replay_host_trace"
        ):
            raise ValueError(f"unexpected trace schema: {path}")
        trace["_path"] = str(path)
        traces.append(trace)
    ranks = [int(trace["tp_rank"]) for trace in traces]
    if len(traces) != world_size or sorted(ranks) != list(range(world_size)):
        raise ValueError(
            f"expected exactly ranks 0..{world_size - 1}; found {sorted(ranks)}"
        )
    traces.sort(key=lambda trace: int(trace["tp_rank"]))
    sample_counts = {len(trace.get("samples") or []) for trace in traces}
    if len(sample_counts) != 1 or next(iter(sample_counts)) < 2:
        raise ValueError(f"rank sample counts differ or are too short: {sample_counts}")
    count = next(iter(sample_counts))
    for ordinal in range(count):
        samples = [trace["samples"][ordinal] for trace in traces]
        if {int(sample["ordinal"]) for sample in samples} != {ordinal}:
            raise ValueError(f"ordinal mismatch at {ordinal}")
        contract = {
            (
                int(sample["graph_key_size"]),
                int(sample["raw_bs"]),
                int(sample["padded_bs"]),
                str(sample["forward_mode"]),
            )
            for sample in samples
        }
        if len(contract) != 1:
            raise ValueError(f"rank contract mismatch at ordinal {ordinal}: {contract}")
    return traces


def analyze(trace_dir: Path, *, world_size: int, period: int) -> dict[str, Any]:
    if world_size < 2 or period < 1:
        raise ValueError("world size and period must be positive")
    traces = _load(trace_dir, world_size)
    count = len(traces[0]["samples"])
    per_sample = []
    all_durations = []
    for ordinal in range(count):
        samples = [trace["samples"][ordinal] for trace in traces]
        starts = [int(sample["call_start_ns"]) for sample in samples]
        ends = [int(sample["call_end_ns"]) for sample in samples]
        durations = [int(sample["call_duration_ns"]) for sample in samples]
        all_durations.extend(durations)
        per_sample.append(
            {
                "ordinal": ordinal,
                "call_start_skew_us": round((max(starts) - min(starts)) / 1_000, 6),
                "call_end_skew_us": round((max(ends) - min(ends)) / 1_000, 6),
                "latest_call_start_rank": max(
                    range(world_size), key=lambda rank: starts[rank]
                ),
                "rank_call_duration_us": [
                    round(duration / 1_000, 6) for duration in durations
                ],
                "contract": {
                    "graph_key_size": int(samples[0]["graph_key_size"]),
                    "raw_bs": int(samples[0]["raw_bs"]),
                    "padded_bs": int(samples[0]["padded_bs"]),
                    "forward_mode": str(samples[0]["forward_mode"]),
                },
            }
        )

    steady = per_sample[1:]
    start_skews_ns = [int(row["call_start_skew_us"] * 1_000) for row in steady]
    end_skews_ns = [int(row["call_end_skew_us"] * 1_000) for row in steady]
    latest_counts = Counter(row["latest_call_start_rank"] for row in steady)
    residues = {}
    for residue in range(period):
        rows = [row for row in steady if row["ordinal"] % period == residue]
        residues[str(residue)] = {
            "samples": len(rows),
            "call_start_skew": _summary_us(
                [int(row["call_start_skew_us"] * 1_000) for row in rows]
            ),
            "call_end_skew": _summary_us(
                [int(row["call_end_skew_us"] * 1_000) for row in rows]
            ),
            "latest_call_start_rank_counts": {
                str(rank): value
                for rank, value in sorted(
                    Counter(row["latest_call_start_rank"] for row in rows).items()
                )
            },
        }

    return {
        "schema_version": 1,
        "kind": "sglang_decode_cuda_graph_replay_host_trace_analysis",
        "source": {
            "trace_dir": str(trace_dir),
            "trace_files": [trace["_path"] for trace in traces],
        },
        "contract": {
            "world_size": world_size,
            "samples_per_rank": count,
            "clock": traces[0]["clock"],
            "periodic_diagnostic_modulus": period,
            "sample_contracts_identical_across_ranks": True,
        },
        "metrics": {
            "steady_excluding_first": {
                "call_start_skew": _summary_us(start_skews_ns),
                "call_end_skew": _summary_us(end_skews_ns),
                "rank_call_duration": _summary_us(all_durations[world_size:]),
                "latest_call_start_rank_counts": {
                    str(rank): latest_counts[rank] for rank in sorted(latest_counts)
                },
            },
            "steady_periodic_ordinal": {
                "modulus": period,
                "residues": residues,
            },
        },
        "per_sample": per_sample,
        "interpretation_guard": (
            "This measures asynchronous host cudaGraphLaunch submission without "
            "device synchronization. A small unprofiled call duration and absence "
            "of the nsys-only periodic tail reject profiler-induced API time as a "
            "production optimization target; they do not measure graph device latency."
        ),
    }


def _self_test() -> None:
    assert _quantile([0, 10], 0.5) == 5
    assert _summary_us([1_000, 3_000])["p50_us"] == 2.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--period", type=int, default=4)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        _self_test()
        print("decode graph replay host-trace analyzer self-test OK")
        return 0
    if args.trace_dir is None:
        parser.error("--trace-dir is required")
    try:
        result = analyze(
            args.trace_dir, world_size=args.world_size, period=args.period
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
        print(args.output)
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
