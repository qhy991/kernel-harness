#!/usr/bin/env python3
"""Validate and render the EP4-only DeepEP identity baselines."""

from __future__ import annotations

import json
import statistics
from pathlib import Path


HERE = Path(__file__).resolve().parent
WORKLOADS = (
    "ep4_deepep_normal_dispatch_prefill",
    "ep4_deepep_normal_combine_prefill",
)


def main() -> int:
    for workload in WORKLOADS:
        for trial in (1, 2, 3):
            path = HERE / "ep4" / f"{workload}_identity_pair_{trial}.json"
            data = json.loads(path.read_text())
            assert data["schema_version"] == 1
            assert data["workload"]["name"] == workload
            assert data["workload"]["world_size"] == 4
            assert data["correctness"]["status"] == "passed"
            assert data["execution_mode"] == "eager_cuda_event"
            assert data["environment"]["gpu_name"] == "NVIDIA B200"
            assert data["environment"]["compute_capability"] == [10, 0]
            reference = data["reference"]
            candidate = data["candidate"]
            assert len(reference["samples_ms"]) == len(candidate["samples_ms"]) == 10
            ratios = [
                ref_ms / cand_ms
                for ref_ms, cand_ms in zip(
                    reference["samples_ms"], candidate["samples_ms"]
                )
            ]
            assert abs(statistics.median(ratios) - candidate["speedup"]) < 1e-12
            assert candidate["preflight"] is None
            print(
                "| {workload} | EP4 diagnostic | {trial} | {ref:.6f} ms | "
                "{cand:.6f} ms | {speedup:.6f}x | [{name}](ep4/{name}) |".format(
                    workload=workload,
                    trial=trial,
                    ref=reference["median_ms"],
                    cand=candidate["median_ms"],
                    speedup=candidate["speedup"],
                    name=path.name,
                )
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
